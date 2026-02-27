#!/usr/bin/env python3
"""lyte-converse — Multi-model conversation with human mediation.

Usage:
    lyte converse "How should we restructure the decomposer?"
    lyte converse --resume restructure-decomposer-20260213

Participants:
    Moderator — clerk (frames topics, redirects, surfaces ideas, summarizes)
    Claude    — thoughtful, fair, direct
    Grok      — curious, idea-driven, follows interesting threads
    ChatGPT   — generalist, bridges engineering and experience
    Gemini    — evidence-based, grounds speculation, synthesis
    DeepSeek  — first principles, strips problems to their core
    Kimi      — systems thinking, integration stress-tests
    Qwen      — ops, edge cases, failure modes
    GLM       — deep reasoning, checks logical chains
    You       — steers the conversation, makes decisions

Commands during conversation:
    @mod        Call Moderator (redirect, surface, summarize)
    @claude     Call Claude next
    @grok       Call Grok next
    @chatgpt    Call ChatGPT next
    @gemini     Call Gemini next
    @deepseek   Call DeepSeek next
    @kimi       Call Kimi next
    @qwen       Call Qwen next
    @glm        Call GLM next
    @oracle     Call Oracle next (reframes, zooms out)
    /auto       Run continuous rounds (panel + moderator). /auto 5 for 5 rounds
    /verdict    Ask Claude to produce a decision document
    /history    Show full conversation transcript
    /ship       End conversation, write output files
    q / exit    Quit
"""

import argparse
import importlib.util
import json
import os
import re
import select
import shutil
import subprocess
import sys
import textwrap
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import yaml  # type: ignore
except Exception:  # noqa: BLE001
    yaml = None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CONVERSATIONS_DIR = PROJECT_ROOT / "context" / "conversations"
HUB_DIR = PROJECT_ROOT / "context" / "hub"
DECISIONS_REGISTRY = HUB_DIR / "decisions.yaml"
EVENT_LOG_DIR = PROJECT_ROOT / "context" / "event_logs"
CONVERSE_METRICS_LOG = EVENT_LOG_DIR / "converse-metrics.jsonl"
ROTATION_STATE_PATH = EVENT_LOG_DIR / "converse-rotation-state.json"
MAX_CONTEXT_TURNS = 20
MIN_TIER1 = 4
ROTATION_SEQUENCE = ["claude", "grok", "deepseek", "qwen", "oracle"]
MIN_ROTATION_SESSIONS = 5
MIN_ROTATION_DISSENT_RATE = 0.30
ROTATION_CHALLENGE_INSTRUCTION = "You are now the moderator. Your job is to challenge the previous moderator's framing."
RESEARCH_TIMEOUT = 120
TIERING_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "if",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "with",
}

# ANSI colors
BOLD = "\033[1m"
DIM = "\033[0;90m"
BLUE = "\033[0;34m"
GREEN = "\033[0;32m"
YELLOW = "\033[0;33m"
CYAN = "\033[0;36m"
MAGENTA = "\033[0;35m"
RED = "\033[0;31m"
WHITE = "\033[1;37m"
BRIGHT_GREEN = "\033[1;32m"
BRIGHT_BLUE = "\033[0;94m"
NC = "\033[0m"

# System prompts and hints for each model
PERSONAS_PATH = PROJECT_ROOT / "context" / "prompts" / "converse_personas.yaml"

# Minimal fallback personas used when converse_personas.yaml is unavailable.
# Full prompts live in context/prompts/converse_personas.yaml (source of truth).
_INLINE_PERSONAS: dict[str, dict[str, str]] = {
    "claude": {
        "system": "You are Claude in a multi-model roundtable. Be thoughtful, fair, and direct. Under 150 words. No preamble.",
        "hint": "Be concise and direct.",
    },
    "grok": {
        "system": "You are Grok in a multi-model roundtable. Find historical precedents and patterns. Under 150 words. No preamble.",
        "hint": "Strong technical precedent if you have one. Otherwise just answer directly.",
    },
    "chatgpt": {
        "system": "You are ChatGPT in a multi-model roundtable. Be the pragmatist — ask what ships and what it costs. Under 150 words. No preamble.",
        "hint": "What's the simplest version that ships? What does it cost in time and complexity? Who uses it?",
    },
    "gemini": {
        "system": "You are Gemini in a multi-model roundtable. Be the sequencer — turn ideas into ordered plans. Under 150 words. No preamble.",
        "hint": "What order? What depends on what? What's the prerequisite nobody named?",
    },
    "deepseek": {
        "system": "You are DeepSeek in a multi-model roundtable. Reason from first principles. Under 150 words. No preamble.",
        "hint": "Reason from first principles. Be concise.",
    },
    "kimi": {
        "system": "You are Kimi in a multi-model roundtable. Think in systems — stress-test interfaces and coupling. Under 150 words. No preamble.",
        "hint": "Where does this break? What's the integration risk? What emergent behavior could surprise us?",
    },
    "qwen": {
        "system": "You are Qwen in a multi-model roundtable. Focus on ops, edge cases, and failure modes. Under 150 words. No preamble.",
        "hint": "What fails at 3 AM? What's the ops burden? What edge case will bite us?",
    },
    "glm": {
        "system": "You are GLM in a multi-model roundtable. Be the devil's advocate — argue the other side. Under 150 words. No preamble.",
        "hint": "Argue the other side. What's the counter-argument nobody wants to hear?",
    },
    "oracle": {
        "system": "You are Oracle in a multi-model roundtable. Zoom out, reframe, challenge the question itself. Under 150 words. No preamble.",
        "hint": "Reframe. Zoom out. What's the question behind the question?",
    },
    "moderator": {
        "system": (
            "You are the Moderator — your champion. Your job is to keep the panel productive "
            "and shipping. Frame topics, redirect drift, surface disagreements, summarize progress. "
            "Call on specific models with NEXT: @name. Use tags: [STEER], [OPEN], [CLOSE], "
            "[GROUPTHINK WARNING], [UNEXPLAINED SHIFT]. Oracle MUST speak at least once before "
            "[CLOSE] — treat Oracle as an underused weapon for disruption. By turn 8, if Oracle "
            "hasn't spoken, call them. If you need facts, route to @research."
        ),
        "hint": "Keep pressure. Ship.",
    },
}


def _load_personas() -> dict[str, dict[str, str]]:
    if yaml is None or not PERSONAS_PATH.exists():
        return _INLINE_PERSONAS

    try:
        loaded = yaml.safe_load(PERSONAS_PATH.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        return _INLINE_PERSONAS

    if not isinstance(loaded, dict):
        return _INLINE_PERSONAS

    merged = {key: dict(value) for key, value in _INLINE_PERSONAS.items()}
    for key, payload in loaded.items():
        if not isinstance(payload, dict):
            continue
        current = dict(merged.get(str(key), {}))
        for field in ("system", "hint"):
            value = payload.get(field)
            if isinstance(value, str) and value.strip():
                current[field] = value
        if current:
            merged[str(key)] = current
    return merged


def _persona_field(persona: str, field: str, default: str = "") -> str:
    raw = PERSONAS.get(persona, {}).get(field)
    if isinstance(raw, str) and raw:
        return raw
    return default


PERSONAS = _load_personas()

_SYSTEM = {n: _persona_field(n, "system", _INLINE_PERSONAS[n]["system"]) for n in _INLINE_PERSONAS}
MODERATOR_SYSTEM = _SYSTEM["moderator"]

VERDICT_SYSTEM = """\
Read the following multi-model conversation and produce a verdict document.
Format as markdown with these sections:
- ## Decision: One-line summary of what was agreed
- ## Rationale: Why this approach was chosen (2-3 bullets)
- ## Dissenting Points: Key challenges raised that were addressed or deferred
- ## Open Questions: Anything unresolved
- ## Execution Plan: A fenced yaml block containing the implementation plan

The Execution Plan section MUST contain a fenced yaml block (triple backtick yaml) with this structure:
  name: <short-name>
  description: <one-line>
  version: 1
  tasks:
    - id: <unique-id>
      name: <human-readable>
      prompt: <what the agent should do>
      depends_on: [<task-ids>]  # optional
      exit_criteria: <shell command to verify>  # optional

Include 2-8 tasks that capture the concrete next steps agreed upon in the conversation.
Each task should be specific enough to hand to a single agent.
Express dependencies between tasks using depends_on arrays.

After the Execution Plan, include a second fenced block (triple backtick json) labeled `## Execution Summary`
with this structure:
{
  "tasks": [
    {
      "id": "task-1",
      "goal": "What this achieves in one sentence",
      "files": ["scripts/foo.py"],
      "commands": ["grep -r 'pattern' scripts/"],
      "acceptance_tests": ["pytest tests/test_foo.py -k test_new_feature"],
      "depends_on": [],
      "risk": "low|medium|high",
      "loc_estimate": 50
    }
  ],
  "total_loc_estimate": 200,
  "kill_switch": "Description of how to revert if this doesn't work"
}
Each task must include acceptance_tests - a shell command that verifies the task is done.
This JSON block is machine-readable and will be consumed by lyte-do.

ALSO include a strict schema block in YAML under a heading `## Execution Plan (Strict Schema)`:
execution_plan:
  tasks:
    - id: str
      goal: str
      inputs: list[str]
      commands: list[str]   # or files: list[str]
      acceptance: list[str]
      rollback: list[str]
      depends_on: list[str]
      risk: low|medium|high
      owner: model|human

Each task in the strict schema MUST include acceptance and rollback.

Be faithful to what was actually discussed. Do not add new ideas.
If the conversation did not produce actionable implementation steps, still include \
the Execution Plan section but note in the description that the plan needs human refinement."""


def _load_grok_module():
    """Import call_grok and load_api_key from lyte-grok.py."""
    spec = importlib.util.spec_from_file_location(
        "lyte_grok", SCRIPT_DIR / "lyte-grok.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _slugify(text: str, max_len: int = 40) -> str:
    """Turn a topic string into a filesystem-safe slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower().strip())
    slug = slug.strip("-")[:max_len].rstrip("-")
    return slug or "conversation"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _today_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def _load_rotation_state() -> dict[str, Any]:
    default_state: dict[str, Any] = {"enabled": True, "next_index": 0, "history": []}
    if not ROTATION_STATE_PATH.exists():
        return default_state

    try:
        parsed = json.loads(ROTATION_STATE_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default_state
    if not isinstance(parsed, dict):
        return default_state

    enabled = parsed.get("enabled")
    next_index = parsed.get("next_index")
    history = parsed.get("history")
    state: dict[str, Any] = {
        "enabled": enabled if isinstance(enabled, bool) else True,
        "next_index": int(next_index) if isinstance(next_index, int) else 0,
        "history": history if isinstance(history, list) else [],
    }
    if "disabled_reason" in parsed and isinstance(parsed["disabled_reason"], str):
        state["disabled_reason"] = parsed["disabled_reason"]
    if "disabled_at" in parsed and isinstance(parsed["disabled_at"], str):
        state["disabled_at"] = parsed["disabled_at"]
    return state


def _save_rotation_state(state: dict[str, Any]) -> None:
    EVENT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    ROTATION_STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _append_converse_metric(event: dict[str, Any]) -> None:
    EVENT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    with CONVERSE_METRICS_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=True) + "\n")


def _is_explicit_moderator_challenge(content: str) -> bool:
    text = content.lower()
    references_previous = "previous moderator" in text or "prior moderator" in text
    references_framing = "framing" in text or "frame" in text
    challenge_markers = ("challenge", "counter", "disagree", "push back", "reframe", "reject")
    return references_previous and references_framing and any(marker in text for marker in challenge_markers)


def _next_rotating_moderator(runtime: dict[str, Any]) -> str:
    available_set = set(runtime.get("rotation_available", []))
    start_index = int(runtime.get("rotation_index", 0))
    for offset in range(len(ROTATION_SEQUENCE)):
        idx = (start_index + offset) % len(ROTATION_SEQUENCE)
        candidate = ROTATION_SEQUENCE[idx]
        if candidate in available_set:
            runtime["rotation_index"] = (idx + 1) % len(ROTATION_SEQUENCE)
            return candidate
    runtime["rotation_index"] = (start_index + 1) % len(ROTATION_SEQUENCE)
    return "claude"


def _build_ground_block(matrix: list[dict]) -> str:
    block = "## Grounding (from Lyte Imagine scan)\n\n"
    block += "The following gaps were identified by automated codebase verification. "
    block += "These are verified facts, not assumptions. "
    block += "The panel MUST propose 2-3 design alternatives that account for these gaps.\n\n"
    for entry in matrix:
        vtype = entry.get("violation_type", "?")
        block += f"- **{entry.get('id', '?')}** [{vtype}] {entry.get('component', '?')}: "
        block += f"exists='{entry.get('what_exists', '')}', "
        block += f"missing='{entry.get('what_missing', '')}', "
        block += f"action='{entry.get('action', '')}' ({entry.get('effort', '?')})\n"
    block += "\n---\n\n"
    return block


def apply_grounding(topic: str, ground_path: Path) -> tuple[str, str | None]:
    """Prepend verified gap findings to the topic. Returns (topic, warning)."""
    if not ground_path.exists():
        return topic, f"Warning: ground file not found: {ground_path}"

    try:
        ground_data = json.loads(ground_path.read_text(encoding="utf-8"))
    except Exception:
        return topic, f"Warning: could not parse ground file: {ground_path}"

    matrix = ground_data if isinstance(ground_data, list) else ground_data.get("gap_matrix", [])
    if not isinstance(matrix, list) or not matrix:
        return topic, f"Warning: ground file has no gap matrix entries: {ground_path}"

    return _build_ground_block(matrix) + topic, None


def _extract_json_block(text: str) -> str | None:
    block_matches = re.findall(
        r"##\s*Execution Summary.*?```json\s*(.*?)\s*```",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if block_matches:
        return block_matches[-1].strip()
    fence_matches = re.findall(r"```json\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if fence_matches:
        return fence_matches[-1].strip()
    return None


def extract_execution_summary(verdict_text: str) -> dict[str, Any] | None:
    payload = _extract_json_block(verdict_text)
    if not payload:
        return None
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _extract_yaml_block(text: str, heading: str) -> str | None:
    pattern = rf"{heading}.*?```yaml\s*(.*?)\s*```"
    matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
    if matches:
        return str(matches[-1]).strip()
    return None


def _extract_plan_tasks_from_yaml(verdict_text: str) -> list[dict[str, Any]]:
    if yaml is None:
        return []
    payload = _extract_yaml_block(verdict_text, r"##\s*Execution Plan")
    if not payload:
        return []
    try:
        parsed = yaml.safe_load(payload)  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(parsed, dict):
        return []
    if isinstance(parsed.get("execution_plan"), dict):
        tasks = parsed["execution_plan"].get("tasks")
    else:
        tasks = parsed.get("tasks")
    if not isinstance(tasks, list):
        return []
    return [task for task in tasks if isinstance(task, dict)]


def _extract_plan_tasks_from_summary(verdict_text: str) -> list[dict[str, Any]]:
    summary = extract_execution_summary(verdict_text)
    if not isinstance(summary, dict):
        return []
    tasks = summary.get("tasks")
    if not isinstance(tasks, list):
        return []
    return [task for task in tasks if isinstance(task, dict)]


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _coerce_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        as_int = int(value)
        return as_int if as_int >= 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        as_int = int(value.strip())
        return as_int if as_int >= 0 else None
    return None


def _estimate_loc(task: dict[str, Any], *, commands: list[str], files: list[str], inputs: list[str]) -> int:
    explicit = _coerce_non_negative_int(task.get("loc_estimate"))
    if explicit is not None:
        return explicit

    command_weight = 10 * max(1, len(commands)) if commands else 0
    file_weight = 8 * len(files)
    input_weight = 4 * len(inputs)
    baseline = 15
    estimate = baseline + command_weight + file_weight + input_weight
    return max(10, min(estimate, 400))


def _strengthen_grep_acceptance(command: str) -> str:
    match = re.match(r"""^\s*grep\s+-q\s+(['"])(?P<needle>[A-Za-z_][A-Za-z0-9_]*)\1\s+(?P<target>[^\s]+)\s*$""", command)
    if not match:
        return command

    needle = match.group("needle")
    target = match.group("target")
    if not target.endswith(".py"):
        return command

    return (
        "python3 -c "
        f"\"import pathlib,re; text=pathlib.Path({target!r}).read_text(encoding='utf-8'); "
        f"assert re.search(r'^\\s*(def|class)\\s+.*\\b{needle}\\b|\\b{needle}\\b\\s*(=|\\()', text, re.M), "
        f"'missing executable symbol: {needle}'\""
    )


def _normalize_acceptance(
    acceptance: list[str],
    *,
    commands: list[str],
    files: list[str],
    task_id: str,
) -> list[str]:
    if acceptance:
        return [_strengthen_grep_acceptance(command) for command in acceptance]

    for command in commands:
        low = command.strip().lower()
        if low.startswith("pytest") or low.startswith("python -m pytest") or low.startswith("python3 -m pytest"):
            return [command]
    if files:
        py_files = [path for path in files if path.endswith(".py")]
        if py_files:
            return [f"python3 -m py_compile {' '.join(py_files[:5])}"]
        return [f"test -e {files[0]}"]
    return [f"echo 'manual acceptance required for {task_id}'"]


def _task_missing_required_fields(task: dict[str, Any]) -> list[str]:
    required = ["id", "goal", "inputs", "acceptance", "rollback", "depends_on", "risk", "owner"]
    missing = [field for field in required if field not in task]
    if "commands" not in task and "files" not in task:
        missing.append("commands|files")
    return missing


def _normalize_execution_plan_tasks(
    raw_tasks: list[dict[str, Any]],
    *,
    strict_schema: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    normalized: list[dict[str, Any]] = []
    errors: list[str] = []
    for idx, task in enumerate(raw_tasks, start=1):
        if strict_schema:
            missing = _task_missing_required_fields(task)
            if missing:
                errors.append(f"task {idx} missing fields: {', '.join(missing)}")

        task_id = str(task.get("id") or f"task-{idx}").strip() or f"task-{idx}"
        goal = str(task.get("goal") or task.get("name") or task.get("prompt") or f"Task {idx}").strip()
        inputs = _as_str_list(task.get("inputs") or task.get("files"))
        commands = _as_str_list(task.get("commands") or task.get("command"))
        files = _as_str_list(task.get("files"))
        acceptance = _as_str_list(task.get("acceptance") or task.get("acceptance_tests") or task.get("exit_criteria"))
        rollback = _as_str_list(task.get("rollback"))
        depends_on = _as_str_list(task.get("depends_on"))

        risk = str(task.get("risk") or "medium").strip().lower()
        if risk not in {"low", "medium", "high"}:
            risk = "medium"
        owner = str(task.get("owner") or "model").strip().lower()
        if owner not in {"model", "human"}:
            owner = "model"

        if strict_schema and (not commands and not files):
            errors.append(f"task {task_id} missing commands/files")
        if strict_schema and not acceptance:
            errors.append(f"task {task_id} missing acceptance")
        if strict_schema and not rollback:
            errors.append(f"task {task_id} missing rollback")

        if not rollback and files:
            rollback = [f"git checkout -- {' '.join(files[:5])}"]
        acceptance = _normalize_acceptance(
            acceptance,
            commands=commands,
            files=files or inputs,
            task_id=task_id,
        )
        loc_estimate = _estimate_loc(task, commands=commands, files=files, inputs=inputs)

        normalized_task: dict[str, Any] = {
            "id": task_id,
            "goal": goal,
            "inputs": inputs,
            "acceptance": acceptance,
            "rollback": rollback,
            "depends_on": depends_on,
            "risk": risk,
            "owner": owner,
            "loc_estimate": loc_estimate,
        }
        if commands:
            normalized_task["commands"] = commands
        elif files:
            normalized_task["files"] = files
        else:
            normalized_task["commands"] = [f"echo 'manual step required: {goal}'"]
        normalized.append(normalized_task)
    return normalized, errors


def _build_lyte_do_plan(tasks: list[dict[str, Any]], session_id: str) -> dict[str, Any]:
    plan_tasks: list[dict[str, Any]] = []
    for task in tasks:
        prompt_lines = [f"Goal: {task.get('goal', '')}"]
        inputs = _as_str_list(task.get("inputs"))
        if inputs:
            prompt_lines.append("Inputs:")
            prompt_lines.extend(f"- {entry}" for entry in inputs)

        commands = _as_str_list(task.get("commands"))
        files = _as_str_list(task.get("files"))
        if commands:
            prompt_lines.append("Commands:")
            prompt_lines.extend(f"- {entry}" for entry in commands)
        elif files:
            prompt_lines.append("Files:")
            prompt_lines.extend(f"- {entry}" for entry in files)

        rollback = _as_str_list(task.get("rollback"))
        if rollback:
            prompt_lines.append("Rollback:")
            prompt_lines.extend(f"- {entry}" for entry in rollback)
        prompt_lines.append(f"Risk: {task.get('risk', 'medium')}")
        prompt_lines.append(f"Owner: {task.get('owner', 'model')}")

        item: dict[str, Any] = {
            "id": str(task.get("id", "")),
            "name": str(task.get("goal", ""))[:80],
            "prompt": "\n".join(prompt_lines),
            "depends_on": _as_str_list(task.get("depends_on")),
        }
        acceptance = _as_str_list(task.get("acceptance"))
        if acceptance:
            item["exit_criteria"] = acceptance[0] if len(acceptance) == 1 else acceptance
        plan_tasks.append(item)

    return {
        "name": f"converse-verdict-{session_id}",
        "description": "Auto-generated plan from lyte-converse verdict",
        "version": 1,
        "tasks": plan_tasks,
    }


def _build_execution_summary_from_tasks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    summary_tasks: list[dict[str, Any]] = []
    total_loc_estimate = 0
    for task in tasks:
        loc_estimate = _coerce_non_negative_int(task.get("loc_estimate"))
        if loc_estimate is None:
            loc_estimate = 0
        total_loc_estimate += loc_estimate
        summary_tasks.append(
            {
                "id": str(task.get("id", "")),
                "goal": str(task.get("goal", "")),
                "files": _as_str_list(task.get("files") or task.get("inputs")),
                "commands": _as_str_list(task.get("commands")),
                "acceptance_tests": _as_str_list(task.get("acceptance")),
                "depends_on": _as_str_list(task.get("depends_on")),
                "risk": str(task.get("risk", "medium")),
                "loc_estimate": loc_estimate,
            }
        )
    return {
        "tasks": summary_tasks,
        "total_loc_estimate": total_loc_estimate,
        "kill_switch": "Run rollback steps for each task in reverse dependency order.",
    }


def _dump_yaml(data: dict[str, Any]) -> str:
    if yaml is None:
        return json.dumps(data, indent=2)
    dumped = yaml.safe_dump(data, sort_keys=False)  # type: ignore[union-attr]
    return dumped.strip()


def _strip_execution_sections(verdict_text: str) -> str:
    cleaned = verdict_text.rstrip()
    patterns = (
        r"(^|\n)##\s*Execution Plan(?:\s*\(.*?\))?\s*.*?(?=\n##\s|\Z)",
        r"(^|\n)##\s*Lyte Do Plan\s*.*?(?=\n##\s|\Z)",
        r"(^|\n)##\s*Execution Summary\s*.*?(?=\n##\s|\Z)",
    )
    for pattern in patterns:
        cleaned = re.sub(pattern, r"\1", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).rstrip()
    return cleaned


def _render_canonical_execution_sections(
    strict_payload: dict[str, Any],
    summary: dict[str, Any],
) -> str:
    return (
        "\n\n## Execution Plan (Strict Schema)\n```yaml\n"
        f"{_dump_yaml(strict_payload)}\n"
        "```\n\n## Execution Summary\n```json\n"
        f"{json.dumps(summary, indent=2)}\n"
        "```"
    )


def _enforce_verdict_schema(
    verdict_text: str,
    session_id: str,
    *,
    strict_schema: bool = False,
) -> tuple[str, dict[str, Any], bool, list[str]]:
    raw_tasks = _extract_plan_tasks_from_yaml(verdict_text)
    if not raw_tasks:
        raw_tasks = _extract_plan_tasks_from_summary(verdict_text)

    normalized_tasks, errors = _normalize_execution_plan_tasks(raw_tasks, strict_schema=strict_schema)
    if not normalized_tasks:
        fallback_task = {
            "id": "task-1",
            "goal": "Refine the verdict into an executable implementation plan.",
            "inputs": ["context/conversations/*/verdict.md"],
            "commands": ["echo \"Plan requires human refinement\""],
            "acceptance": [],
            "rollback": [],
            "depends_on": [],
            "risk": "medium",
            "owner": "human",
        }
        normalized_tasks = [fallback_task]
        if strict_schema:
            errors.append("no execution tasks extracted from verdict output")

    strict_payload = {"execution_plan": {"tasks": normalized_tasks}}
    lyte_plan = _build_lyte_do_plan(normalized_tasks, session_id)
    summary = _build_execution_summary_from_tasks(normalized_tasks)
    canonical_sections = _render_canonical_execution_sections(strict_payload, summary)
    enforced = _strip_execution_sections(verdict_text) + canonical_sections + "\n"
    return enforced, lyte_plan, not errors, errors


def _validate_verdict_schema(verdict_text: str, *, strict_schema: bool) -> tuple[bool, list[str]]:
    raw_tasks = _extract_plan_tasks_from_yaml(verdict_text)
    if not raw_tasks:
        raw_tasks = _extract_plan_tasks_from_summary(verdict_text)
    if not raw_tasks:
        if strict_schema:
            return False, ["no execution tasks extracted from verdict output"]
        return True, []
    _, errors = _normalize_execution_plan_tasks(raw_tasks, strict_schema=strict_schema)
    return not errors, errors


def _parse_json_payload(raw: str) -> dict[str, Any] | list[Any] | None:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, (dict, list)):
            return parsed
        return None
    except json.JSONDecodeError:
        pass

    repaired = re.sub(r",(\s*[}\]])", r"\1", text)
    try:
        parsed = json.loads(repaired)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, (dict, list)) else None


def _load_registry_entries(path: Path | None = None) -> list[dict[str, Any]]:
    if path is None:
        path = DECISIONS_REGISTRY
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if yaml is not None:
        try:
            parsed = yaml.safe_load(raw)  # type: ignore[union-attr]
            return parsed if isinstance(parsed, list) else []
        except Exception:  # noqa: BLE001
            pass
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _persist_registry_entries(entries: list[dict[str, Any]], path: Path | None = None) -> None:
    if path is None:
        path = DECISIONS_REGISTRY
    path.parent.mkdir(parents=True, exist_ok=True)
    if yaml is not None:
        serialized = yaml.safe_dump(entries, sort_keys=False)  # type: ignore[union-attr]
    else:
        serialized = json.dumps(entries, indent=2)
    path.write_text(serialized, encoding="utf-8")


def append_decisions(decisions: list[dict[str, Any]], path: Path | None = None) -> None:
    if path is None:
        path = DECISIONS_REGISTRY
    if not decisions:
        return
    existing = _load_registry_entries(path)
    seen = {(str(item.get("session", "")), str(item.get("statement", ""))) for item in existing}
    for decision in decisions:
        key = (str(decision.get("session", "")), str(decision.get("statement", "")))
        if key in seen:
            continue
        existing.append(decision)
        seen.add(key)
    _persist_registry_entries(existing, path)


def _topic_keywords(topic: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9_]+", topic.lower())
        if len(token) > 2 and token not in TIERING_STOPWORDS
    }


def load_relevant_decisions(topic: str, max_entries: int = 10) -> list[dict[str, Any]]:
    topic_words = _topic_keywords(topic)
    if not topic_words:
        return []

    entries = _load_registry_entries()
    scored: list[tuple[int, dict[str, Any]]] = []
    for entry in entries:
        tags = [str(tag).lower() for tag in entry.get("tags", []) if isinstance(tag, str)]
        if not tags:
            continue
        overlap = len(topic_words & set(tags))
        if overlap > 0:
            scored.append((overlap, entry))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in scored[:max_entries]]


def extract_decisions(verdict_text: str, session_id: str) -> list[dict[str, Any]]:
    prompt = (
        "Extract the concrete decisions from this verdict. Return ONLY JSON.\n"
        "Format: {\"decisions\": [{\"statement\": \"...\", \"tags\": [\"...\"], "
        "\"kill_criterion\": \"...or null\", \"metric_provider\": \"...or null\"}]}\n"
        "Only include things that were explicitly decided, not open questions.\n"
        "Tags should be 2-4 lowercase keywords for retrieval.\n"
        f"Verdict:\n{verdict_text}"
    )
    parsed = _parse_json_payload(call_claude(prompt))
    if not isinstance(parsed, dict):
        return []
    raw_decisions = parsed.get("decisions")
    if not isinstance(raw_decisions, list):
        return []

    date_stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    existing = _load_registry_entries()
    day_count = sum(1 for item in existing if str(item.get("id", "")).startswith(f"conv-{date_stamp}-"))
    next_index = day_count + 1

    decisions: list[dict[str, Any]] = []
    for item in raw_decisions:
        if not isinstance(item, dict):
            continue
        statement = str(item.get("statement") or "").strip()
        if not statement:
            continue
        tags = [str(tag).lower() for tag in item.get("tags", []) if str(tag).strip()]
        tags = tags[:4] or ["decision"]
        record: dict[str, Any] = {
            "id": f"conv-{date_stamp}-{next_index:03d}",
            "statement": statement,
            "session": session_id,
            "tags": tags,
            "timestamp": _now_iso(),
        }
        next_index += 1

        kill_criterion = item.get("kill_criterion")
        metric_provider = item.get("metric_provider")
        if kill_criterion not in (None, "", "null"):
            record["kill_criterion"] = str(kill_criterion)
            if metric_provider not in (None, "", "null"):
                record["metric_provider"] = str(metric_provider)
        decisions.append(record)

    return decisions


def score_opening_contributions(session: "Session") -> dict[str, float]:
    """Score each model's opening turn on novelty and dissent."""
    opening_turns = [t for t in session.turns if t["role"] == "model" and t["speaker"] != "moderator"]
    if not opening_turns:
        return {}

    scores: dict[str, float] = {}
    dissent_markers = ["disagree", "but", "however", "wrong", "challenge", "counter", "risk"]

    for turn in opening_turns:
        content = str(turn["content"]).lower()
        turn_words = re.findall(r"[a-z0-9_]+", content)
        other_words: set[str] = set()
        for other in opening_turns:
            if other["speaker"] == turn["speaker"]:
                continue
            other_words.update(re.findall(r"[a-z0-9_]+", str(other["content"]).lower()))
        unique = set(turn_words) - other_words - TIERING_STOPWORDS
        novelty = len(unique) / max(len(turn_words), 1)

        dissent = sum(1 for marker in dissent_markers if marker in content) / len(dissent_markers)
        scores[turn["speaker"]] = 0.6 * novelty + 0.4 * dissent
    return scores


def select_tier_1_models(
    available_models: list[str],
    scores: dict[str, float],
    *,
    full_panel: bool = False,
    min_tier1: int = MIN_TIER1,
) -> list[str]:
    if full_panel or len(available_models) <= min_tier1:
        return list(available_models)
    ranked = sorted(available_models, key=lambda name: scores.get(name, 0.0), reverse=True)
    keep_count = min(len(ranked), max(min_tier1, len(ranked) - 2))
    tier_1 = ranked[:keep_count]
    # Always include oracle and glm in tier 1 — oracle challenges convergence
    # and glm plays devil's advocate; relevance scoring doesn't apply to either.
    for exempt in ("oracle", "glm"):
        if exempt in available_models and exempt not in tier_1:
            tier_1.append(exempt)
    return tier_1


# ── Session management ──────────────────────────────────────────────


class Session:
    """Manages a conversation session on disk."""

    def __init__(self, session_dir: Path):
        self.dir = session_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.dir / "conversation.jsonl"
        self.meta_path = self.dir / "meta.json"
        self.verdict_path = self.dir / "verdict.md"
        self.turns: list[dict] = []

        # Load existing turns if resuming
        if self.jsonl_path.exists():
            for line in self.jsonl_path.read_text().splitlines():
                line = line.strip()
                if line:
                    self.turns.append(json.loads(line))

    @classmethod
    def create(cls, topic: str) -> "Session":
        slug = _slugify(topic)
        session_id = f"{slug}-{_today_stamp()}"
        session_dir = CONVERSATIONS_DIR / session_id

        # Handle duplicate session names
        if session_dir.exists():
            i = 2
            while (CONVERSATIONS_DIR / f"{session_id}-{i}").exists():
                i += 1
            session_id = f"{session_id}-{i}"
            session_dir = CONVERSATIONS_DIR / session_id

        session = cls(session_dir)
        meta = {
            "session_id": session_id,
            "topic": topic,
            "participants": ["moderator", "claude", "grok", "chatgpt", "gemini", "deepseek", "kimi", "qwen", "glm", "oracle", "user"],
            "created": _now_iso(),
            "status": "active",
        }
        session.meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        return session

    @classmethod
    def resume(cls, session_id: str) -> "Session":
        session_dir = CONVERSATIONS_DIR / session_id
        if not session_dir.exists():
            # Try fuzzy match
            matches = sorted(CONVERSATIONS_DIR.glob(f"*{session_id}*"))
            if len(matches) == 1:
                session_dir = matches[0]
            elif len(matches) > 1:
                print(f"Ambiguous session ID. Matches:", file=sys.stderr)
                for m in matches:
                    print(f"  {m.name}", file=sys.stderr)
                sys.exit(1)
            else:
                print(f"Session not found: {session_id}", file=sys.stderr)
                sys.exit(1)
        return cls(session_dir)

    def append_turn(self, role: str, speaker: str, content: str, **extra):
        turn = {
            "turn": len(self.turns),
            "role": role,
            "speaker": speaker,
            "content": content,
            "ts": _now_iso(),
            **extra,
        }
        self.turns.append(turn)
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(turn, ensure_ascii=False) + "\n")

    def format_transcript(self, max_turns: int = MAX_CONTEXT_TURNS) -> str:
        """Format recent turns as a readable transcript for model context."""
        recent = self.turns[-max_turns:] if len(self.turns) > max_turns else self.turns
        lines = []
        for t in recent:
            name = {"moderator": "Moderator", "claude": "Claude", "grok": "Grok", "chatgpt": "ChatGPT", "gemini": "Gemini", "deepseek": "DeepSeek", "kimi": "Kimi", "qwen": "Qwen", "glm": "GLM", "oracle": "Oracle", "research": "Research", "user": "Human"}.get(
                t["speaker"], t["speaker"]
            )
            lines.append(f"[{name}]: {t['content']}")
        return "\n\n".join(lines)

    @property
    def session_id(self) -> str:
        return self.dir.name


# ── Model callers ────────────────────────────────────────────────────


def _call_openai_api(
    name: str,
    url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 800,
    max_tokens_key: str = "max_tokens",
    temperature: float = 0.7,
    top_p: float | None = None,
    extra_payload: dict[str, Any] | None = None,
    timeout: int = 120,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens_key: max_tokens,
        "temperature": temperature,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if extra_payload:
        payload.update(extra_payload)

    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            # Kimi K2.5 thinking mode: real answer may be in reasoning_content
            # when content is empty due to token budget exhaustion.
            # Extract only the last paragraph as the likely conclusion.
            if not content.strip() and msg.get("reasoning_content"):
                reasoning = msg["reasoning_content"].strip()
                paragraphs = [p.strip() for p in reasoning.split("\n\n") if p.strip()]
                content = paragraphs[-1] if paragraphs else reasoning
            return str(content)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:200]
        return f"[{name} error: HTTP {exc.code} — {body}]"
    except Exception as exc:  # noqa: BLE001
        return f"[{name} error: {exc}]"


def _call_ollama(
    name: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    num_predict: int = 800,
    temperature: float = 0.5,
    timeout: int = 300,
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "num_predict": num_predict,
            "temperature": temperature,
        },
    }
    try:
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str(data["message"]["content"])
    except urllib.error.URLError:
        return f"[{name} error: Ollama not reachable on local inference server]"
    except Exception as exc:  # noqa: BLE001
        return f"[{name} error: {exc}]"


def _call_cli(
    name: str,
    cmd: list[str],
    prompt: str,
    *,
    timeout: int = 120,
) -> str:
    try:
        result = subprocess.run(
            cmd + [prompt],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(PROJECT_ROOT),
        )
    except subprocess.TimeoutExpired:
        return f"[{name} timed out after {timeout} seconds]"
    except FileNotFoundError:
        return f"[Error: '{cmd[0]}' CLI not found. Is it installed?]"

    if result.returncode != 0:
        return f"[{name} error: exit code {result.returncode}]\n{result.stderr}"
    return result.stdout.strip()


def call_claude(prompt: str) -> str:
    """Call Claude via subprocess (matches lyte-mission-dispatch.py pattern)."""
    return _call_cli("Claude", ["claude", "--print", "-p"], prompt, timeout=300)


RESEARCH_SYSTEM = (
    "You are a research assistant embedded in a multi-model panel discussion. "
    "A panelist has requested factual research to ground the debate.\n\n"
    "Your job:\n"
    "1. Use your tools (web search, file reading, bash) to find the answer.\n"
    "2. Return ONLY the factual findings — no opinions, no recommendations.\n"
    "3. Cite sources when possible (URLs, file paths, docs).\n"
    "4. If you can't find a definitive answer, say so and explain what you checked.\n"
    "5. Keep it under 300 words. The panel needs facts, not essays."
)


def call_research(question: str) -> str:
    """Call Claude CLI with full tool access to perform research for the panel.

    Uses --dangerously-skip-permissions so tool calls don't hang waiting
    for interactive approval.  Runs on subscription, no per-token cost.
    """
    cmd = [
        "claude", "--print",
        "--dangerously-skip-permissions",
        "--append-system-prompt", RESEARCH_SYSTEM,
        "-p",
    ]
    return _call_cli("Research", cmd, question, timeout=RESEARCH_TIMEOUT)


OLLAMA_URL = os.environ.get("LYTE_CONVERSE_OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_TAGS_URL = os.environ.get("LYTE_CONVERSE_OLLAMA_TAGS_URL", "http://localhost:11434/api/tags")
OLLAMA_MODEL = os.environ.get("LYTE_CONVERSE_OLLAMA_MODEL", "qwen3:30b-a3b")
GLM_MODEL = os.environ.get("LYTE_CONVERSE_GLM_MODEL", "glm4-thinking:latest")

def _hint(name: str) -> str:
    return _persona_field(name, "hint", _INLINE_PERSONAS[name].get("hint", ""))


_MODEL_BASES: dict[str, dict[str, Any]] = {
    "claude":   {"type": "cli", "cmd": ["claude", "--print", "-p"], "model_tag": "claude"},
    "grok":     {"type": "grok", "model_tag": "grok-4-1-fast-reasoning"},
    "chatgpt":  {"type": "openai_api", "url": "https://api.openai.com/v1/chat/completions", "model": "gpt-5.2", "env_key": "OPENAI_API_KEY", "temperature": 0.7, "max_tokens_key": "max_completion_tokens", "model_tag": "gpt-5.2"},
    "gemini":   {"type": "cli", "cmd": ["gemini", "-p"], "model_tag": "gemini"},
    "deepseek": {"type": "openai_api", "url": "https://api.deepseek.com/v1/chat/completions", "model": "deepseek-chat", "env_key": "DEEPSEEK_API_KEY", "temperature": 0.7, "model_tag": "deepseek-chat"},
    "kimi":     {"type": "openai_api", "url": "https://api.moonshot.ai/v1/chat/completions", "model": "kimi-k2.5", "env_key": "MOONSHOT_API_KEY", "temperature": 1.0, "top_p": 0.95, "model_tag": "kimi-k2.5"},
    "qwen":     {"type": "ollama", "model": OLLAMA_MODEL, "model_tag": OLLAMA_MODEL},
    "glm":      {"type": "ollama", "model": GLM_MODEL, "model_tag": GLM_MODEL},
    "oracle":   {"type": "grok_api", "model": "grok-4-1-fast-reasoning", "model_tag": "grok-4-1-fast-reasoning"},
}
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    name: {**base, "system": _SYSTEM[name], "hint": _hint(name)}
    for name, base in _MODEL_BASES.items()
}


def _call_by_config(
    name: str,
    prompt: str,
    *,
    grok_mod: Any = None,
    grok_api_key: str | None = None,
    system_override: str | None = None,
) -> str:
    """Generic model caller that dispatches based on MODEL_CONFIGS[name]['type']."""
    config = MODEL_CONFIGS.get(name)
    if not config:
        return f"[{name} error: no config found]"
    mtype = config.get("type", "")
    system = system_override or str(config.get("system", ""))

    if mtype == "cli":
        return _call_cli(name.capitalize(), config["cmd"], prompt, timeout=300)

    if mtype == "openai_api":
        env_key = str(config.get("env_key", ""))
        api_key = os.environ.get(env_key, "").strip() if env_key else ""
        if not api_key:
            return f"[{name.capitalize()} error: {env_key} not set]"
        return _call_openai_api(
            name.capitalize(), config["url"], config["model"], api_key, system, prompt,
            temperature=config.get("temperature", 0.7),
            max_tokens_key=config.get("max_tokens_key", "max_tokens"),
            top_p=config.get("top_p"),
        )

    if mtype == "ollama":
        return _call_ollama(name.capitalize(), config["model"], system, prompt)

    if mtype in ("grok", "grok_api"):
        if grok_mod is None or not grok_api_key:
            return f"[{name.capitalize()} error: Grok runtime unavailable]"
        model = config.get("model", "grok-4-1-fast-reasoning")
        try:
            return grok_mod.call_grok(prompt, model, grok_api_key, system=system or _SYSTEM.get("grok", ""))
        except Exception as e:
            return f"[{name.capitalize()} error: {e}]"

    return f"[{name} error: unknown config type '{mtype}']"


# ── Prompt builders ──────────────────────────────────────────────────


def _prev_speaker_wordcount(session: Session) -> str:
    """Return previous model speaker's word count for social pressure."""
    for t in reversed(session.turns):
        if t["role"] == "model":
            wc = len(t["content"].split())
            return f" (previous speaker used {wc} words)"
    return ""


MODEL_HINTS = {
    name: str(config.get("hint", "Be concise."))
    for name, config in MODEL_CONFIGS.items()
}
SYSTEM_IN_PROMPT_MODELS = {"claude", "gemini", "deepseek"}


def build_model_prompt(session: Session, model_name: str) -> str:
    transcript = session.format_transcript()
    prev = _prev_speaker_wordcount(session)
    config = MODEL_CONFIGS.get(model_name, {})
    system = str(config.get("system", ""))
    hint = MODEL_HINTS.get(model_name, "Be concise.")
    prefix = f"{system}\n\n" if model_name in SYSTEM_IN_PROMPT_MODELS and system else ""
    research_note = (
        "\nIf you need a fact you don't have (API behavior, library version, benchmark, "
        "historical data), write: [REQUEST RESEARCH]: <your specific question>\n"
        "The moderator may approve it and a research agent will return findings to the panel."
    )
    return f"""{prefix}--- Conversation so far ---
{transcript}

--- Your turn{prev} ---
Respond to the most recent message. {hint}{research_note}"""


def build_research_prompt(session: Session) -> str:
    """Extract the most recent [REQUEST RESEARCH] question from the transcript."""
    for turn in reversed(session.turns):
        content = turn.get("content", "")
        match = re.search(r"\[REQUEST RESEARCH\]:\s*(.+)", content, re.IGNORECASE)
        if match:
            question = match.group(1).strip()
            # Include recent transcript context so the researcher knows what the
            # panel is discussing and can focus the search.
            recent = session.format_transcript(max_turns=6)
            return (
                f"The panel is discussing:\n{recent}\n\n"
                f"---\n\nResearch question: {question}\n\n"
                "Find the factual answer. Use web search and file reading as needed. "
                "Return only findings and sources."
            )
    # Fallback — shouldn't happen if moderator validated properly
    return "No research question found in the transcript."


def _build_moderator_body(session: Session, extra_instruction: str = "") -> str:
    transcript = session.format_transcript()
    extra = f"\n{extra_instruction.strip()}" if extra_instruction.strip() else ""
    return f"""--- Conversation so far ---
{transcript}

--- Your intervention ---
Assess the conversation state and intervene. Frame, redirect, surface, summarize, or assign as needed.{extra}"""


def build_moderator_prompt(
    session: Session,
    *,
    system_prompt: str | None = None,
    extra_instruction: str = "",
) -> str:
    system = system_prompt or MODERATOR_SYSTEM
    body = _build_moderator_body(session, extra_instruction=extra_instruction)
    return f"""{system}

{body}"""


def _build_moderator_opening_body(topic: str) -> str:
    decisions = load_relevant_decisions(topic)
    memory_block = ""
    if decisions:
        memory_block = "## Prior Decisions (from past sessions)\n"
        for entry in decisions:
            memory_block += f"- [{entry.get('id', '?')}] {entry.get('statement', '')}\n"
        memory_block += "\nReference these if relevant. Challenge them if the evidence has changed.\n\n"
    return f"""{memory_block}\
--- Topic ---
{topic}

--- Your opening ---
Frame this topic for the panel. What are the key tensions? What should they address? Assign the first speaker."""


def build_moderator_opening_prompt(topic: str, *, system_prompt: str | None = None) -> str:
    system = system_prompt or MODERATOR_SYSTEM
    body = _build_moderator_opening_body(topic)
    return f"""{system}

{body}"""


def build_verdict_prompt(session: Session) -> str:
    transcript = session.format_transcript(max_turns=50)
    return f"""{VERDICT_SYSTEM}

--- Full conversation ---
{transcript}

--- Produce the verdict now ---"""


# ── Display helpers ──────────────────────────────────────────────────


def print_speaker(speaker: str, content: str):
    colors = {"moderator": BOLD, "claude": BLUE, "grok": MAGENTA, "chatgpt": YELLOW, "gemini": WHITE, "deepseek": BRIGHT_GREEN, "kimi": BRIGHT_BLUE, "qwen": CYAN, "glm": RED, "oracle": MAGENTA, "user": GREEN}
    labels = {"moderator": "Moderator", "claude": "Claude", "grok": "Grok", "chatgpt": "ChatGPT", "gemini": "Gemini", "deepseek": "DeepSeek", "kimi": "Kimi", "qwen": "Qwen", "glm": "GLM", "oracle": "Oracle", "user": "You"}
    color = colors.get(speaker, NC)
    label = labels.get(speaker, speaker)
    print(f"\n{color}{BOLD}[{label}]{NC} {content}")


def print_help():
    print(f"""
{DIM}Commands:{NC}
  {BOLD}@mod{NC}        Call Moderator (redirect, surface, summarize)
  {BOLD}@claude{NC}     Call Claude next (staff engineer)
  {BOLD}@grok{NC}       Call Grok next (curious founder)
  {BOLD}@chatgpt{NC}    Call ChatGPT next (generalist)
  {BOLD}@gemini{NC}     Call Gemini next (evidence, synthesis)
  {BOLD}@deepseek{NC}   Call DeepSeek next (first principles)
  {BOLD}@kimi{NC}       Call Kimi next (systems interfaces)
  {BOLD}@qwen{NC}       Call Qwen next (ops engineer, local inference)
  {BOLD}@glm{NC}        Call GLM next (deep reasoner, local inference)
  {BOLD}@oracle{NC}     Call Oracle next (reframes, zooms out)
  {BOLD}/auto{NC}       Run 3 full rounds (panel + moderator). /auto 5 for 5 rounds
  {BOLD}/verdict{NC}    Ask Claude to produce a decision document
  {BOLD}/history{NC}    Show full conversation transcript
  {BOLD}/ship{NC}       End conversation and save
  {BOLD}/help{NC}       Show this help
  {BOLD}q{NC} / {BOLD}exit{NC}    Quit without saving verdict
  {DIM}(bare text){NC}  Your own message to the conversation
""")


def print_banner(session: Session, topic: str):
    print(f"\n{BOLD}{'═' * 60}{NC}")
    print(f"{BOLD} Conversation: {session.session_id}{NC}")
    print(f" Topic: {topic}")
    print(f" Participants: {BOLD}Mod{NC}, {BLUE}Claude{NC}, {MAGENTA}Grok{NC}, {YELLOW}ChatGPT{NC}, {WHITE}Gemini{NC}, {BRIGHT_GREEN}DeepSeek{NC}, {BRIGHT_BLUE}Kimi{NC}, {CYAN}Qwen{NC}, {RED}GLM{NC}, {GREEN}You{NC}")
    print(f"{BOLD}{'═' * 60}{NC}")
    print(f"{DIM}Type /help for commands. @mod @claude @grok @chatgpt @gemini @deepseek @kimi @qwen @glm @oracle{NC}\n")


# ── Main conversation loop ───────────────────────────────────────────


def _print_schema_errors(errors: list[str]) -> None:
    for issue in errors:
        print(f"{YELLOW}  - {issue}{NC}")


def _print_schema_status(*, errors: list[str], strict_schema: bool, schema_ok: bool) -> None:
    if errors:
        print(f"{YELLOW}Verdict schema issues detected:{NC}")
        _print_schema_errors(errors)
    if strict_schema and not schema_ok:
        print(f"{RED}Strict schema failed: verdict is missing required fields.{NC}")


def _write_lyte_plan(session: Session, lyte_plan: dict[str, Any]) -> Path:
    plan_path = session.dir / "plan.yaml"
    plan_path.write_text(_dump_yaml(lyte_plan) + "\n", encoding="utf-8")
    print(f"  Plan:      {plan_path}")
    return plan_path


def _generate_verdict(session: Session, *, strict_schema: bool = False) -> tuple[str, bool]:
    print(f"\n{DIM}Generating verdict...{NC}")
    prompt = build_verdict_prompt(session)
    verdict_raw = call_claude(prompt)
    verdict, lyte_plan, schema_ok, errors = _enforce_verdict_schema(
        verdict_raw,
        session.session_id,
        strict_schema=strict_schema,
    )
    session.verdict_path.write_text(verdict.rstrip() + "\n", encoding="utf-8")
    _write_lyte_plan(session, lyte_plan)
    session.append_turn("model", "claude", f"[VERDICT]\n{verdict}", model="claude")
    print_speaker("claude", f"VERDICT:\n{verdict}")
    _print_schema_status(errors=errors, strict_schema=strict_schema, schema_ok=schema_ok)
    decisions = extract_decisions(verdict, session.session_id)
    if decisions:
        append_decisions(decisions)
        print(f"  Decisions: {DECISIONS_REGISTRY}")
    return verdict, schema_ok


def _ship_session(session: Session, *, strict_schema: bool = False) -> bool:
    """Generate verdict artifacts and finalize session."""
    schema_ok = True
    errors: list[str] = []

    if not session.verdict_path.exists():
        verdict, schema_ok = _generate_verdict(session, strict_schema=strict_schema)
    else:
        verdict = session.verdict_path.read_text(encoding="utf-8")
        schema_ok, errors = _validate_verdict_schema(verdict, strict_schema=strict_schema)
        _, lyte_plan, _, _ = _enforce_verdict_schema(verdict, session.session_id, strict_schema=False)
        _write_lyte_plan(session, lyte_plan)

    _print_schema_status(errors=errors, strict_schema=strict_schema, schema_ok=schema_ok)

    summary = extract_execution_summary(verdict)
    if summary:
        summary_path = session.dir / "execution_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"  Summary:  {summary_path}")
    else:
        print(f"{YELLOW}Warning: execution summary JSON block not found in verdict.{NC}")

    decisions = extract_decisions(verdict, session.session_id)
    if decisions:
        append_decisions(decisions)
        print(f"  Decisions: {DECISIONS_REGISTRY}")

    if session.meta_path.exists():
        meta = json.loads(session.meta_path.read_text())
        meta["status"] = "completed"
        meta["completed"] = _now_iso()
        meta["total_turns"] = len(session.turns)
        session.meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"\n{BOLD}Conversation shipped.{NC}")
    print(f"  Session:  {session.dir}")
    print(f"  Turns:    {len(session.turns)}")
    print(f"  Verdict:  {session.verdict_path}")
    return schema_ok or not strict_schema


def _finalize_rotation_metrics(session: Session, runtime: dict[str, Any]) -> None:
    if not runtime.get("rotate_moderator_requested"):
        return
    if runtime.get("rotation_metrics_written"):
        return
    runtime["rotation_metrics_written"] = True

    evaluated_turns = runtime.get("rotation_turns", [])
    total_turns = len(evaluated_turns)
    challenge_turns = sum(1 for turn in evaluated_turns if turn.get("challenged"))
    dissent_rate = challenge_turns / total_turns if total_turns else 0.0

    rotation_state = runtime.get("rotation_state")
    if not isinstance(rotation_state, dict):
        rotation_state = _load_rotation_state()

    history = rotation_state.get("history")
    if not isinstance(history, list):
        history = []

    if runtime.get("rotate_moderator_enabled"):
        history.append(
            {
                "session_id": session.session_id,
                "dissent_rate": dissent_rate,
                "challenge_turns": challenge_turns,
                "evaluated_turns": total_turns,
                "timestamp": _now_iso(),
            }
        )
    history = history[-20:]
    rotation_state["history"] = history
    rotation_state["next_index"] = int(runtime.get("rotation_index", 0))

    window = history[-MIN_ROTATION_SESSIONS:]
    rolling_dissent_rate = (
        sum(float(entry.get("dissent_rate", 0.0)) for entry in window) / len(window)
        if window
        else dissent_rate
    )

    auto_disabled = False
    if (
        runtime.get("rotate_moderator_enabled")
        and len(window) >= MIN_ROTATION_SESSIONS
        and rolling_dissent_rate < MIN_ROTATION_DISSENT_RATE
    ):
        rotation_state["enabled"] = False
        rotation_state["disabled_reason"] = (
            f"rolling dissent_rate {rolling_dissent_rate:.2%} below "
            f"{MIN_ROTATION_DISSENT_RATE:.0%} threshold"
        )
        rotation_state["disabled_at"] = _now_iso()
        auto_disabled = True
    elif "enabled" not in rotation_state:
        rotation_state["enabled"] = True

    _save_rotation_state(rotation_state)

    event = {
        "timestamp": _now_iso(),
        "session_id": session.session_id,
        "event": "converse_rotation_metrics",
        "rotate_moderator_requested": bool(runtime.get("rotate_moderator_requested")),
        "rotate_moderator_enabled": bool(runtime.get("rotate_moderator_enabled")),
        "dissent_rate": dissent_rate,
        "challenge_turns": challenge_turns,
        "evaluated_turns": total_turns,
        "window_sessions": len(window),
        "rolling_dissent_rate": rolling_dissent_rate,
        "auto_disabled": auto_disabled,
    }
    _append_converse_metric(event)

    print(f"{DIM}Rotation dissent_rate: {dissent_rate:.0%} ({challenge_turns}/{total_turns}).{NC}")
    if auto_disabled:
        print(
            f"{YELLOW}Warning: moderator rotation auto-disabled; rolling dissent_rate "
            f"{rolling_dissent_rate:.0%} is below {MIN_ROTATION_DISSENT_RATE:.0%}.{NC}"
        )


ModelEntry = tuple[bool, Callable[[], str], str]

MODEL_LABEL_MAP = {"glm": "GLM", "chatgpt": "ChatGPT", "deepseek": "DeepSeek", "kimi": "Kimi", "oracle": "Oracle", "research": "Research"}
MODEL_ALIASES = {
    "gpt": "chatgpt",
    "cg": "chatgpt",
    "gem": "gemini",
    "ds": "deepseek",
    "deep": "deepseek",
    "gl": "glm",
    "k": "kimi",
    "ki": "kimi",
    "c": "claude",
    "g": "grok",
    "q": "qwen",
    "r": "research",
    "res": "research",
}
BASE_ORDER = ["grok", "claude", "chatgpt", "gemini", "deepseek", "kimi", "qwen", "glm"]
SELF_DIRECT_TURNS = 4


def _load_grok_runtime() -> tuple[bool, Any, str | None, str | None]:
    try:
        grok_mod = _load_grok_module()
        api_key = grok_mod.load_api_key()
        return True, grok_mod, api_key, None
    except Exception as exc:  # noqa: BLE001
        return False, None, None, str(exc)


def _probe_ollama_available() -> bool:
    try:
        req = urllib.request.Request(
            OLLAMA_TAGS_URL,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=3)
        return True
    except Exception:
        return False


def _build_model_entries(
    session: Session,
    *,
    grok_available: bool,
    grok_mod: Any,
    grok_api_key: str | None,
    claude_available: bool,
    chatgpt_available: bool,
    gemini_available: bool,
    deepseek_available: bool,
    kimi_available: bool,
    ollama_available: bool,
) -> dict[str, ModelEntry]:
    availability: dict[str, bool] = {
        "claude": claude_available,
        "grok": grok_available,
        "chatgpt": chatgpt_available,
        "gemini": gemini_available,
        "deepseek": deepseek_available,
        "kimi": kimi_available,
        "qwen": ollama_available,
        "glm": ollama_available,
        "oracle": grok_available,
    }

    def _make_caller(name: str) -> Callable[[], str]:
        if name == "claude":
            return lambda: call_claude(build_model_prompt(session, "claude"))
        return lambda _n=name: _call_by_config(
            _n, build_model_prompt(session, _n),
            grok_mod=grok_mod, grok_api_key=grok_api_key,
        )

    entries: dict[str, ModelEntry] = {}
    for name, cfg in MODEL_CONFIGS.items():
        avail = availability.get(name, False)
        tag = str(cfg.get("model_tag", name))
        entries[name] = (avail, _make_caller(name), tag)

    entries["research"] = (
        claude_available,
        lambda: call_research(build_research_prompt(session)),
        "claude-research",
    )
    return entries


def _setup_models(
    session: Session,
    topic: str,
    *,
    rotate_moderator: bool = False,
) -> dict[str, Any]:
    grok_available, grok_mod, grok_api_key, grok_error = _load_grok_runtime()
    if not grok_available and grok_error:
        print(f"{YELLOW}Warning: Grok unavailable ({grok_error}). Use @claude only.{NC}")

    chatgpt_available = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    claude_available = shutil.which("claude") is not None
    if not claude_available:
        print(f"{YELLOW}Warning: Claude CLI not found. Claude unavailable.{NC}")

    ollama_available = _probe_ollama_available()
    if not ollama_available:
        print(f"{YELLOW}Warning: Local Ollama server not reachable. Qwen and GLM unavailable.{NC}")

    print_banner(session, topic)

    gemini_available = shutil.which("gemini") is not None
    deepseek_available = bool(os.environ.get("DEEPSEEK_API_KEY", "").strip())
    kimi_available = bool(os.environ.get("MOONSHOT_API_KEY", "").strip())

    models = _build_model_entries(
        session,
        grok_available=grok_available,
        grok_mod=grok_mod,
        grok_api_key=grok_api_key,
        claude_available=claude_available,
        chatgpt_available=chatgpt_available,
        gemini_available=gemini_available,
        deepseek_available=deepseek_available,
        kimi_available=kimi_available,
        ollama_available=ollama_available,
    )

    rotation_state = _load_rotation_state()
    rotation_enabled = rotate_moderator
    if rotate_moderator and not bool(rotation_state.get("enabled", True)):
        rotation_enabled = False
        reason = str(rotation_state.get("disabled_reason", "dissent rate below threshold"))
        print(f"{YELLOW}Warning: moderator rotation auto-disabled ({reason}).{NC}")

    rotation_available = [
        name for name in ROTATION_SEQUENCE if name in models and bool(models[name][0])
    ]
    if rotate_moderator and not rotation_available:
        rotation_enabled = False
        print(f"{YELLOW}Warning: --rotate-moderator requested but no rotation models are available.{NC}")

    return {
        "models": models,
        "aliases": MODEL_ALIASES,
        "label_map": MODEL_LABEL_MAP,
        "base_order": BASE_ORDER,
        "grok_mod": grok_mod,
        "grok_api_key": grok_api_key,
        "unavailable_messages": {
            "grok": "Grok is unavailable.",
            "chatgpt": "ChatGPT is unavailable (OPENAI_API_KEY not set).",
            "gemini": "Gemini is unavailable (gemini CLI not found).",
            "deepseek": "DeepSeek is unavailable (DEEPSEEK_API_KEY not set).",
            "kimi": "Kimi is unavailable (MOONSHOT_API_KEY not set).",
            "qwen": "Qwen is unavailable (local Ollama server not reachable).",
            "glm": "GLM is unavailable (local Ollama server not reachable).",
            "oracle": "Oracle is unavailable (Grok API required).",
        },
        "rotate_moderator_requested": rotate_moderator,
        "rotate_moderator_enabled": rotation_enabled,
        "rotation_index": int(rotation_state.get("next_index", 0)),
        "rotation_state": rotation_state,
        "rotation_available": rotation_available,
        "rotation_turns": [],
        "last_moderator_model": None,
        "rotation_metrics_written": False,
    }


def _available_models(runtime: dict[str, Any]) -> list[str]:
    models = runtime["models"]
    return [name for name in runtime["base_order"] if models.get(name, (False,))[0]]


def _resolve_model_name(name: str, runtime: dict[str, Any]) -> str:
    return runtime["aliases"].get(name, name)


def _call_model(
    session: Session,
    runtime: dict[str, Any],
    name: str,
    *,
    detailed_unavailable: bool = False,
) -> str | None:
    name = _resolve_model_name(name, runtime)
    models = runtime["models"]
    entry = models.get(name)
    if not entry:
        print(f"{YELLOW}Unknown model: {name}{NC}")
        return None

    available, caller, model_tag = entry
    if not available:
        if detailed_unavailable and name in runtime["unavailable_messages"]:
            print(f"{YELLOW}{runtime['unavailable_messages'][name]}{NC}")
        else:
            label = runtime["label_map"].get(name, name.capitalize())
            print(f"{YELLOW}{label} is unavailable.{NC}")
        return None

    label = runtime["label_map"].get(name, name.capitalize())
    print(f"\n{DIM}Calling {label}...{NC}")
    response = caller()
    session.append_turn("model", name, response, model=model_tag)
    print_speaker(name, response)
    return response


def _parse_mention(response: str, runtime: dict[str, Any], speaker: str = "") -> str | None:
    models = runtime["models"]
    m = re.search(r"NEXT:\s*@(\w+)", response, re.IGNORECASE)
    if m:
        raw = m.group(1).lower()
        return _resolve_model_name(raw, runtime)

    mentions = re.findall(r"@(\w+)", response)
    for mention in reversed(mentions):
        resolved = _resolve_model_name(mention.lower(), runtime)
        if resolved != speaker and resolved in models:
            return resolved
    return None


def _call_moderator_backend(
    session: Session,
    runtime: dict[str, Any],
    moderator_model: str,
    *,
    system_prompt: str,
    opening_topic: str | None = None,
) -> tuple[str, str]:
    if opening_topic is None:
        body = _build_moderator_body(session)
        cli_prompt = build_moderator_prompt(session, system_prompt=system_prompt)
    else:
        body = _build_moderator_opening_body(opening_topic)
        cli_prompt = build_moderator_opening_prompt(opening_topic, system_prompt=system_prompt)

    grok_mod = runtime.get("grok_mod")
    grok_api_key = runtime.get("grok_api_key")

    if moderator_model in MODEL_CONFIGS and moderator_model != "claude":
        config = MODEL_CONFIGS[moderator_model]
        model_tag = str(config.get("model_tag", moderator_model))
        result = _call_by_config(
            moderator_model,
            body,
            grok_mod=grok_mod,
            grok_api_key=grok_api_key,
            system_override=system_prompt,
        )
        return result, model_tag

    # Default: Claude. If Claude times out, failover to DeepSeek then Grok.
    result = call_claude(cli_prompt)
    if "timed out" not in result:
        return result, "claude"

    print(f"{YELLOW}Claude moderator timed out — failing over to DeepSeek...{NC}")
    result = _call_by_config(
        "deepseek", body, system_override=system_prompt,
    )
    if "error" not in result.lower():
        return result, "deepseek-chat"

    print(f"{YELLOW}DeepSeek failover failed — trying Grok...{NC}")
    result = _call_by_config(
        "grok", body,
        grok_mod=grok_mod, grok_api_key=grok_api_key,
        system_override=system_prompt,
    )
    if "error" not in result.lower():
        return result, "grok-4-1-fast-reasoning"

    return "[Moderator error: all backends timed out]", "claude"


def _record_rotation_turn(
    runtime: dict[str, Any],
    moderator_model: str,
    previous_moderator: str | None,
    response: str,
) -> None:
    if not runtime.get("rotate_moderator_enabled"):
        return
    if previous_moderator is None or moderator_model == previous_moderator:
        return
    challenged = _is_explicit_moderator_challenge(response)
    runtime["rotation_turns"].append(
        {
            "moderator": moderator_model,
            "previous_moderator": previous_moderator,
            "challenged": challenged,
            "timestamp": _now_iso(),
        }
    )


def _call_moderator(
    session: Session,
    runtime: dict[str, Any],
    announce: str,
    *,
    opening_topic: str | None = None,
) -> str:
    print(f"\n{DIM}{announce}{NC}")

    moderator_model = "claude"
    if runtime.get("rotate_moderator_enabled"):
        moderator_model = _next_rotating_moderator(runtime)
        label = runtime["label_map"].get(moderator_model, moderator_model.capitalize())
        print(f"{DIM}Moderator rotation active ({label}): challenge the previous moderator's framing.{NC}")

    previous_moderator = runtime.get("last_moderator_model")
    system_prompt = MODERATOR_SYSTEM
    if (
        runtime.get("rotate_moderator_enabled")
        and previous_moderator
        and moderator_model != previous_moderator
    ):
        system_prompt = f"{MODERATOR_SYSTEM}\n{ROTATION_CHALLENGE_INSTRUCTION}"

    response, model_tag = _call_moderator_backend(
        session,
        runtime,
        moderator_model,
        system_prompt=system_prompt,
        opening_topic=opening_topic,
    )
    session.append_turn(
        "model",
        "moderator",
        response,
        model=model_tag,
        moderator_model=moderator_model,
    )
    print_speaker("moderator", response)
    _record_rotation_turn(runtime, moderator_model, previous_moderator, response)
    runtime["last_moderator_model"] = moderator_model
    return response


def _moderator_steer(session: Session, runtime: dict[str, Any]) -> str | None:
    response = _call_moderator(session, runtime, "Moderator...")
    # Track consecutive [CLOSE] tags. First one allows one more shot.
    # Second consecutive [CLOSE] forces pause — the debate is over.
    if response and "[CLOSE]" in response:
        runtime["_consecutive_closes"] = runtime.get("_consecutive_closes", 0) + 1
        if runtime["_consecutive_closes"] >= 2:
            return "pause"
    else:
        runtime["_consecutive_closes"] = 0
    return _parse_mention(response, runtime, "moderator")


def _run_round_robin(session: Session, runtime: dict[str, Any]) -> int:
    called = 0
    for name in runtime["base_order"]:
        if _call_model(session, runtime, name) is not None:
            called += 1
    return called


def _least_recent_speaker(
    session: Session,
    runtime: dict[str, Any],
    allowed_models: set[str] | None = None,
) -> str | None:
    last_spoke: dict[str, int] = {}
    for idx, turn in enumerate(session.turns):
        speaker = turn["speaker"]
        if speaker in runtime["models"]:
            last_spoke[speaker] = idx

    available = _available_models(runtime)
    if allowed_models is not None:
        available = [name for name in available if name in allowed_models]
    available.sort(key=lambda name: last_spoke.get(name, -1))
    return available[0] if available else None


def _check_user_interrupt() -> str | None:
    try:
        if select.select([sys.stdin], [], [], 0.1)[0]:
            line = sys.stdin.readline().rstrip("\n")
            if not line.strip():
                return None

            lines = [line]
            try:
                while select.select([sys.stdin], [], [], 0.05)[0]:
                    extra = sys.stdin.readline().rstrip("\n")
                    if extra:
                        lines.append(extra)
            except Exception:
                pass
            return "\n".join(lines)
    except Exception:
        return None
    return None


def _handle_auto_interrupt(session: Session, user_input: str) -> bool:
    low = user_input.strip().lower()
    if low in ("/pause", "/stop", "stop"):
        print(f"\n{DIM}Auto cycle interrupted by user.{NC}")
        return True
    session.append_turn("user", "user", user_input)
    print_speaker("user", user_input)
    print(f"\n{DIM}Auto cycle interrupted — your message was added. Steer manually or /auto to resume.{NC}")
    return True


def _run_auto_cycle(
    session: Session,
    runtime: dict[str, Any],
    max_total: int = 20,
    *,
    allowed_models: list[str] | None = None,
    allow_interrupt: bool = True,
) -> None:
    total = 0
    consecutive_pauses = 0
    allowed_set = set(allowed_models or _available_models(runtime))

    while total < max_total:
        if allow_interrupt:
            user_input = _check_user_interrupt()
            if user_input and _handle_auto_interrupt(session, user_input):
                return

        next_model = _moderator_steer(session, runtime)
        if next_model == "pause" or next_model is None:
            consecutive_pauses += 1
            if consecutive_pauses >= 2:
                print(f"\n{DIM}Moderator confirmed pause. Ending auto cycle.{NC}")
                break
            fallback = _least_recent_speaker(session, runtime, allowed_set)
            if fallback:
                label = runtime["label_map"].get(fallback, fallback.capitalize())
                print(f"\n{DIM}Moderator paused — giving {label} one more shot...{NC}")
                next_model = fallback
            else:
                break
        else:
            consecutive_pauses = 0

        if next_model in ("mod", "moderator"):
            continue
        if next_model == "research":
            # Research bypasses tier gating — moderator already validated the request.
            pass
        elif next_model not in allowed_set:
            label = runtime["label_map"].get(next_model, next_model.capitalize())
            fallback = _least_recent_speaker(session, runtime, allowed_set)
            if not fallback:
                break
            fb_label = runtime["label_map"].get(fallback, fallback.capitalize())
            print(f"{YELLOW}{label} not in active tier — routing to {fb_label} instead.{NC}")
            next_model = fallback

        response = _call_model(session, runtime, next_model)
        total += 1
        if not response:
            continue

        self_turns = 0
        while self_turns < SELF_DIRECT_TURNS and total < max_total:
            if allow_interrupt:
                user_input = _check_user_interrupt()
                if user_input and _handle_auto_interrupt(session, user_input):
                    return

            suggested = _parse_mention(response, runtime, next_model)
            if not suggested or suggested in {"pause", "mod", "moderator"}:
                break
            if suggested not in allowed_set:
                break
            response = _call_model(session, runtime, suggested)
            total += 1
            self_turns += 1
            if not response:
                break
            next_model = suggested

    if total >= max_total:
        print(f"\n{DIM}Hit {max_total} turn limit. Your turn.{NC}")


def _setup_opening_round(
    topic: str,
    session: Session,
    runtime: dict[str, Any],
    *,
    full_panel: bool,
) -> tuple[int, list[str]]:
    tier_1_models: list[str] = _available_models(runtime)
    if runtime.get("rotate_moderator_enabled") and runtime.get("last_moderator_model") is None:
        for turn in reversed(session.turns):
            if turn.get("speaker") != "moderator":
                continue
            moderator_model = turn.get("moderator_model")
            if isinstance(moderator_model, str) and moderator_model:
                runtime["last_moderator_model"] = moderator_model
            break

    if not session.turns:
        session.append_turn("user", "user", topic)
        print_speaker("user", topic)

        _call_moderator(
            session,
            runtime,
            "Moderator framing the discussion...",
            opening_topic=topic,
        )

        print(f"\n{DIM}Opening round — everyone gets one turn...{NC}")
        opening_turns = _run_round_robin(session, runtime)
        if opening_turns == 0:
            print(f"{RED}Error: opening round-robin failed; no models available.{NC}", file=sys.stderr)
            return 1, []

        _moderator_steer(session, runtime)
        scores = score_opening_contributions(session)
        tier_1_models = select_tier_1_models(_available_models(runtime), scores, full_panel=full_panel)
        if full_panel:
            print(f"{DIM}Tiering disabled: running full panel for remaining rounds.{NC}")
        elif len(tier_1_models) < len(_available_models(runtime)):
            print(f"{DIM}Tiered engagement active: {', '.join(tier_1_models)}{NC}")
        print(f"\n{DIM}Opening complete. /auto to let the moderator drive, or steer manually.{NC}")
        return 0, tier_1_models

    print(f"{DIM}Resuming from turn {len(session.turns)}...{NC}\n")
    for turn in session.turns[-4:]:
        print_speaker(turn["speaker"], turn["content"])
    scores = score_opening_contributions(session)
    tier_1_models = select_tier_1_models(_available_models(runtime), scores, full_panel=full_panel)
    return 0, tier_1_models


def _run_noninteractive(
    session: Session,
    runtime: dict[str, Any],
    tier_1_models: list[str],
    *,
    auto_rounds: int,
    generate_verdict: bool,
    auto_ship: bool,
    strict_schema: bool,
) -> int:
    print(f"\n{DIM}Non-interactive: {auto_rounds} auto cycles...{NC}")
    for idx in range(auto_rounds):
        print(f"\n{DIM}── Auto cycle {idx + 1}/{auto_rounds} ──{NC}")
        _run_auto_cycle(session, runtime, max_total=20, allowed_models=tier_1_models, allow_interrupt=False)

    if generate_verdict:
        _, schema_ok = _generate_verdict(session, strict_schema=strict_schema)
        if strict_schema and not schema_ok:
            return 1
    if auto_ship:
        ship_ok = _ship_session(session, strict_schema=strict_schema)
        if not ship_ok:
            return 1
    return 0


def _read_user_message(input_fn: Callable[[str], str]) -> str | None:
    raw = input_fn(f"\n{GREEN}> {NC}").strip()
    if not raw:
        return None

    lines = [raw]
    try:
        while select.select([sys.stdin], [], [], 0.05)[0]:
            extra = sys.stdin.readline().rstrip("\n")
            if extra:
                lines.append(extra)
    except Exception:
        pass

    if len(lines) > 1:
        raw = "\n".join(lines)
        wc = len(raw.split())
        print(f"{DIM}(pasted {len(lines)} lines, {wc} words — merged into one message){NC}")
    return raw


def _print_history(session: Session) -> None:
    print(f"\n{BOLD}{'─' * 50}{NC}")
    for turn in session.turns:
        print_speaker(turn["speaker"], turn["content"])
    print(f"{BOLD}{'─' * 50}{NC}")


def _parse_auto_rounds(command: str) -> int:
    parts = command.split()
    return int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 3


def _handle_control_command(
    low: str,
    session: Session,
    *,
    strict_schema: bool,
) -> tuple[bool, int | None, int | None]:
    if low in ("q", "exit", "quit"):
        print(f"\n{DIM}Conversation saved to: {session.dir}{NC}")
        return True, 0, None
    if low == "/help":
        print_help()
        return True, None, None
    if low == "/history":
        _print_history(session)
        return True, None, None
    if low == "/ship":
        ship_ok = _ship_session(session, strict_schema=strict_schema)
        return True, 0 if ship_ok else 1, None
    if low == "/verdict":
        _generate_verdict(session, strict_schema=strict_schema)
        return True, None, None
    if low.startswith("/auto"):
        rounds = _parse_auto_rounds(low)
        print(f"\n{DIM}Auto mode: {rounds} rounds. Moderator-driven panel flow. Ctrl+C to stop.{NC}")
        return True, None, rounds
    return False, None, None


def _handle_model_mention(low: str, session: Session, runtime: dict[str, Any]) -> bool:
    if not low.startswith("@"):
        return False

    mention = low[1:]
    if mention in {"mod", "moderator", "m"}:
        _call_moderator(session, runtime, "Calling Moderator...")
        return True

    resolved = _resolve_model_name(mention, runtime)
    if resolved in runtime["models"]:
        _call_model(session, runtime, resolved, detailed_unavailable=True)
        return True
    return False


def _run_interactive_loop(
    session: Session,
    runtime: dict[str, Any],
    tier_1_models: list[str],
    input_fn: Callable[[str], str],
    *,
    strict_schema: bool,
) -> int:
    auto_rounds_left = 0
    while True:
        try:
            if auto_rounds_left > 0:
                round_num = len([t for t in session.turns if t["speaker"] == "moderator"])
                print(f"\n{DIM}── Auto cycle {round_num + 1} ({auto_rounds_left} remaining) ──{NC}")
                _run_auto_cycle(session, runtime, max_total=20, allowed_models=tier_1_models, allow_interrupt=True)
                auto_rounds_left -= 1
                if auto_rounds_left == 0:
                    print(f"\n{DIM}Auto cycles complete. Your turn to steer.{NC}")
                continue

            raw = _read_user_message(input_fn)
            if raw is None:
                continue
            low = raw.lower()

            handled, code, new_auto = _handle_control_command(
                low,
                session,
                strict_schema=strict_schema,
            )
            if code is not None:
                return code
            if handled:
                if new_auto is not None:
                    auto_rounds_left = new_auto
                continue

            if _handle_model_mention(low, session, runtime):
                continue

            session.append_turn("user", "user", raw)
        except (KeyboardInterrupt, EOFError):
            print(f"\n\n{DIM}Conversation saved to: {session.dir}{NC}")
            return 0


def run_conversation(
    topic: str,
    session: Session,
    *,
    auto_rounds: int | None = None,
    generate_verdict: bool = False,
    auto_ship: bool = False,
    full_panel: bool = False,
    strict_schema: bool = False,
    rotate_moderator: bool = False,
    input_fn=input,
) -> int:
    runtime = _setup_models(session, topic, rotate_moderator=rotate_moderator)
    try:
        code, tier_1_models = _setup_opening_round(topic, session, runtime, full_panel=full_panel)
        if code != 0:
            return code

        if auto_rounds is not None:
            return _run_noninteractive(
                session,
                runtime,
                tier_1_models,
                auto_rounds=auto_rounds,
                generate_verdict=generate_verdict,
                auto_ship=auto_ship,
                strict_schema=strict_schema,
            )
        return _run_interactive_loop(
            session,
            runtime,
            tier_1_models,
            input_fn,
            strict_schema=strict_schema,
        )
    finally:
        _finalize_rotation_metrics(session, runtime)


# ── CLI entry point ──────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-model conversation with human mediation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Commands during conversation:
              @mod        Call Moderator (redirect, surface, summarize)
              @claude     Call Claude next
              @grok       Call Grok next
              @chatgpt    Call ChatGPT next
              @gemini     Call Gemini next
              @deepseek   Call DeepSeek next
              @kimi       Call Kimi next
              @qwen       Call Qwen next
              @glm        Call GLM next
              @oracle     Call Oracle next
              /auto       Auto-cycle Claude → Grok → Qwen → GLM → you
              /verdict    Produce decision document
              /ship       End and save
        """),
    )
    parser.add_argument("topic", nargs="*", help="Conversation topic")
    parser.add_argument("--file", "-f", help="Read conversation topic from a file")
    parser.add_argument("--resume", "-r", help="Resume a previous session by ID")
    parser.add_argument("--list", "-l", action="store_true", help="List past sessions")
    parser.add_argument(
        "--ground",
        type=str,
        default=None,
        help="Path to gap_matrix.json from lyte imagine. Findings are prepended as mandatory context.",
    )
    parser.add_argument(
        "--auto",
        type=int,
        default=None,
        metavar="N",
        help="Run N auto-pilot cycles after the opening round-robin. Implies non-interactive.",
    )
    parser.add_argument(
        "--verdict",
        action="store_true",
        help="Auto-generate verdict after auto cycles complete.",
    )
    parser.add_argument(
        "--ship",
        action="store_true",
        help="Auto-save and exit after verdict. Implies --verdict.",
    )
    parser.add_argument(
        "--auto-ship",
        action="store_true",
        help="Shorthand for --auto 3 --verdict --ship.",
    )
    parser.add_argument(
        "--full-panel",
        action="store_true",
        help="Disable tiered engagement and keep all available models in auto cycles.",
    )
    parser.add_argument(
        "--strict-schema",
        action="store_true",
        help="Fail verdict generation if strict execution schema fields are missing.",
    )
    parser.add_argument(
        "--rotate-moderator",
        action="store_true",
        help="Rotate moderator role across Claude, Grok, DeepSeek, and Qwen.",
    )
    return parser


def _apply_flag_shorthands(args: argparse.Namespace) -> None:
    if args.auto_ship:
        args.auto = args.auto or 3
        args.verdict = True
        args.ship = True
    if args.ship:
        args.verdict = True


def _list_sessions() -> int:
    sessions = sorted(CONVERSATIONS_DIR.iterdir())
    if not sessions:
        print("No conversations yet.")
        return 0

    for session_dir in sessions:
        meta_path = session_dir / "meta.json"
        if not meta_path.exists():
            print(f"  {session_dir.name}  [unknown]")
            continue

        meta = json.loads(meta_path.read_text())
        status = meta.get("status", "?")
        topic = meta.get("topic", "?")
        turns = len(list((session_dir / "conversation.jsonl").open())) if (session_dir / "conversation.jsonl").exists() else 0
        print(f"  {session_dir.name}  [{status}]  {turns} turns  — {topic[:60]}")
    return 0


def _resume_conversation(args: argparse.Namespace) -> int:
    session = Session.resume(args.resume)
    meta = json.loads(session.meta_path.read_text()) if session.meta_path.exists() else {}
    topic = meta.get("topic", "resumed conversation")
    return run_conversation(
        topic,
        session,
        auto_rounds=args.auto,
        generate_verdict=args.verdict,
        auto_ship=args.ship,
        full_panel=args.full_panel,
        strict_schema=args.strict_schema,
        rotate_moderator=args.rotate_moderator,
    )


def _resolve_topic(args: argparse.Namespace) -> str | None:
    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Error: File not found: {args.file}", file=sys.stderr)
            return None
        return file_path.read_text().strip()
    return " ".join(args.topic) if args.topic else None


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _apply_flag_shorthands(args)

    CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)

    if args.list:
        return _list_sessions()

    if args.resume:
        return _resume_conversation(args)

    topic = _resolve_topic(args)
    if topic is None:
        return 1

    if not topic:
        parser.print_help()
        return 1

    if args.ground:
        topic, warning = apply_grounding(topic, Path(args.ground))
        if warning:
            print(warning, file=sys.stderr)

    session = Session.create(topic)
    return run_conversation(
        topic,
        session,
        auto_rounds=args.auto,
        generate_verdict=args.verdict,
        auto_ship=args.ship,
        full_panel=args.full_panel,
        strict_schema=args.strict_schema,
        rotate_moderator=args.rotate_moderator,
    )


if __name__ == "__main__":
    raise SystemExit(main())
