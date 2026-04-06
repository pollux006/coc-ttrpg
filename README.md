# coc-ttrpg

**GitHub**: [https://github.com/yanzcc/coc-ttrpg](https://github.com/yanzcc/coc-ttrpg)

A **multi-agent TTRPG framework** based on *Call of Cthulhu* rules: FastAPI + WebSocket real-time narration, LLM-powered Keeper, skill & sanity checks, combat rounds, module import, and character sheets.

## Quick Start

```bash
git clone https://github.com/yanzcc/coc-ttrpg.git
cd coc-ttrpg

# Install uv (one-time) — see install.md for Windows instructions
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync

# Set up your API key
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# Run
uv run python run.py
```

Open **http://127.0.0.1:8000** in your browser.

> For detailed setup instructions (Windows/macOS/Linux), see [install.md](install.md).
> For local LLM setup (vLLM, Ollama, LM Studio), see [llm.md](llm.md).

## Features

- **Hierarchical Keeper (KP)**
  - **`UnifiedKP`** — top-level coordinator routing between narration and NPC dialogue
  - **Scene narration** — environment descriptions with mechanism markers (`【技能检定：侦查】`, `【进入战斗】`)
  - **NPC acting** — in-character dialogue via dedicated NPC agents
  - **Optional Haiku supervisor** — lightweight classifier for routing decisions; falls back to rule-based router
- **Multiplayer** — multiple players via WebSocket in the same session; structured combat turns
- **CoC 7e rules** — dice, skill checks, pushed rolls, sanity, combat, luck (pure Python, no LLM)
- **Persistence** — SQLite storage for sessions, investigators, and narrative logs
- **Multi-LLM support** — Anthropic Claude, vLLM, Ollama, LM Studio, or any OpenAI-compatible API

## Project Structure

```
coc-ttrpg/
├── run.py                      # Server entry point
├── config/app.yaml             # App configuration
├── src/
│   ├── agents/                 # LLM agent definitions
│   ├── llm/                    # Provider abstraction (Anthropic, OpenAI-compat)
│   ├── api/                    # FastAPI routes, templates, static assets
│   ├── middleware/             # Game loop, context builder, token tracking
│   ├── models/                 # Pydantic data models
│   ├── rules/                  # CoC 7e mechanics (pure Python)
│   ├── modules/                # Story module loading & validation
│   └── storage/                # Database repositories
└── tests/
```

## Development

```bash
uv sync --extra dev
uv run pytest
```

Tests run without an API key — the Haiku supervisor is disabled automatically in test mode.

## License

No license specified. Add a `LICENSE` file if you wish to open-source this project.
