# lyte-converse

A multi-model AI roundtable CLI. Run a structured panel discussion across 8+ LLMs simultaneously — Claude, Grok, ChatGPT, Gemini, DeepSeek, Kimi, Qwen, GLM — with an AI moderator that frames topics, prevents groupthink, and drives toward decisions.

## What it does

lyte-converse orchestrates a "panel of experts" conversation where each AI model plays a distinct role. A moderator steers the discussion, calls on specific models, flags groupthink, and — when you're ready — produces a structured verdict document with an execution plan.

Use it for: architecture decisions, strategy sessions, debugging hypotheses, research synthesis, writing critiques.

## Panel members

| Handle | Model | Role |
|--------|-------|------|
| `@claude` | Claude (Anthropic CLI) | Staff engineer — precise, cautious |
| `@grok` | Grok 4.1 (xAI) | Curious founder — bold, contrarian |
| `@chatgpt` | GPT-5.2 (OpenAI) | Generalist — broad synthesis |
| `@gemini` | Gemini (Google CLI) | Evidence + synthesis |
| `@deepseek` | DeepSeek | First principles reasoning |
| `@kimi` | Kimi (Moonshot) | Systems + interfaces |
| `@qwen` | Qwen (Ollama, local) | Ops engineering |
| `@glm` | GLM (Ollama, local) | Deep reasoning |
| `@oracle` | Oracle (Grok-powered) | Reframes, zooms out |
| `@mod` | Moderator | Keeps the panel on track |

Models with missing API keys or unavailable CLIs are skipped automatically — you don't need all of them.

## Install

```bash
git clone https://github.com/YOUR_USERNAME/lyte-converse.git
cd lyte-converse
pip install -r requirements.txt

cp .env.example .env
# Edit .env with your API keys
```

### Provider setup

**Claude** (required for `@claude` and `@research`):
```bash
# Install the Anthropic Claude CLI
# https://claude.ai/download
```

**Gemini** (optional):
```bash
pip install google-generativeai
```

**Ollama** (optional, for `@qwen` and `@glm`):
```bash
# Install Ollama: https://ollama.ai
ollama pull qwen3:30b-a3b
ollama pull glm4-thinking:latest
```

**Cloud APIs** — set in `.env`:
- `OPENAI_API_KEY` — ChatGPT
- `GROK_API_KEY` — Grok (xAI)
- `DEEPSEEK_API_KEY` — DeepSeek
- `MOONSHOT_API_KEY` — Kimi

## Usage

```bash
# Start a new session
python lyte-converse.py "Should we use Postgres or SQLite for this project?"

# Resume a previous session
python lyte-converse.py --resume <session-id>

# Enable rotating moderator (prevents moderator drift)
python lyte-converse.py --rotate-moderator "Topic here"
```

### In-session commands

| Command | Effect |
|---------|--------|
| `@claude`, `@grok`, etc. | Call a specific model next |
| `@mod` | Call the moderator |
| `/auto` | Run 3 full rounds automatically |
| `/auto N` | Run N rounds automatically |
| `/verdict` | Produce a structured decision document |
| `/ship` | End the session and save all outputs |
| `/history` | Show full transcript |
| `/help` | Show command reference |

## Output

Sessions are saved to `context/conversations/<session-id>/`:
- `conversation.jsonl` — full turn-by-turn transcript
- `verdict.md` — decision document (when `/verdict` is called)
- `execution_plan.yaml` — structured action plan (when `/ship` is called)

## Architecture

```
lyte-converse.py
├── Session class — state management, transcript persistence
├── _MODEL_BASES — provider config (URL, auth, model tag)
├── _INLINE_PERSONAS — system prompts per model
├── Moderator loop — frames, redirects, closes
├── Research agent — Claude with tool access
└── CLI — argparse, interactive prompt loop

lyte-grok.py — xAI Grok API wrapper (imported at runtime)
```

Model calls are sequential to preserve conversational coherence. Each model receives the full conversation transcript as context, up to the last 20 turns.

## Configuration

All config via environment variables. See `.env.example` for the full list.

| Variable | Default | Description |
|----------|---------|-------------|
| `LYTE_CONVERSE_OLLAMA_URL` | `http://localhost:11434/api/chat` | Ollama inference server |
| `LYTE_CONVERSE_OLLAMA_MODEL` | `qwen3:30b-a3b` | Model for `@qwen` |
| `LYTE_CONVERSE_GLM_MODEL` | `glm4-thinking:latest` | Model for `@glm` |

## License

MIT
