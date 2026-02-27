#!/usr/bin/env python3
"""
lyte-grok — Thin wrapper around the xAI Grok API.

Usage:
    lyte-grok "your prompt here"
    lyte-grok --file path/to/prompt.md
    lyte-grok --model grok-4-1-fast-reasoning "quick question"
    echo "prompt" | lyte-grok --stdin

Reads API key from ~/.grok/user-settings.json or GROK_API_KEY env var.
"""

import argparse
import json
import sys
import urllib.request
import urllib.error
from pathlib import Path


DEFAULT_MODEL = "grok-4-1-fast-reasoning"
API_URL = "https://api.x.ai/v1/chat/completions"
CONFIG_PATH = Path.home() / ".grok" / "user-settings.json"


def load_api_key() -> str:
    """Load xAI API key from env var or config file.

    Raises RuntimeError if no key found (importable as library).
    """
    import os
    key = os.environ.get("GROK_API_KEY") or os.environ.get("XAI_API_KEY")
    if key:
        return key

    if CONFIG_PATH.exists():
        try:
            config = json.loads(CONFIG_PATH.read_text())
            key = config.get("apiKey")
            if key:
                return key
        except (json.JSONDecodeError, KeyError):
            pass

    raise RuntimeError(
        f"No xAI API key found. Set GROK_API_KEY env var or add apiKey to {CONFIG_PATH}"
    )


def call_grok(prompt: str, model: str, api_key: str, system: str | None = None,
              temperature: float = 0.85, max_tokens: int = 4096) -> str:
    """Call the xAI API and return the response text."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")

    req = urllib.request.Request(
        API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "lyte-grok/1.0",
            "Accept": "application/json",
        },
    )

    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser(
        description="Query Grok via the xAI API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", nargs="*", help="The prompt text")
    parser.add_argument("--file", "-f", help="Read prompt from a file")
    parser.add_argument("--stdin", action="store_true", help="Read prompt from stdin")
    parser.add_argument("--model", "-m", default=DEFAULT_MODEL,
                        help=f"Model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--system", "-s", help="System prompt")
    parser.add_argument("--json", action="store_true", help="Request JSON output")
    parser.add_argument("--list-models", action="store_true", help="List available models")
    args = parser.parse_args()

    try:
        api_key = load_api_key()
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.list_models:
        models = [
            "grok-4-1-fast-reasoning", "grok-4-1-fast-non-reasoning",
            "grok-4-fast-reasoning", "grok-4-fast-non-reasoning",
            "grok-4-0709",
            "grok-3", "grok-3-mini",
            "grok-code-fast-1",
        ]
        for m in models:
            marker = " (default)" if m == DEFAULT_MODEL else ""
            print(f"  {m}{marker}")
        return

    # Gather prompt — check positional args before stdin fallback
    if args.file:
        prompt = Path(args.file).read_text()
    elif args.prompt:
        prompt = " ".join(args.prompt)
    elif args.stdin or not sys.stdin.isatty():
        prompt = sys.stdin.read()
    else:
        parser.print_help()
        sys.exit(1)

    if not prompt.strip():
        print("Error: Empty prompt", file=sys.stderr)
        sys.exit(1)

    # Call API
    try:
        response = call_grok(prompt, args.model, api_key, system=args.system)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"API error ({e.code}): {body}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"Connection error: {e.reason}", file=sys.stderr)
        sys.exit(1)
    print(response)


if __name__ == "__main__":
    main()
