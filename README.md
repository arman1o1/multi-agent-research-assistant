# Multi-Agent Research Assistant

[![CI](https://github.com/arman1o1/multi-agent-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/multi-agent-research-assistant/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Google ADK](https://img.shields.io/badge/Google%20ADK-2.2.0%2B-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A multi-agent system where 5 specialized AI agents collaborate to produce comprehensive, cited research reports on any topic. Built with Google ADK, Gemini, and FastAPI, with a deterministic offline demo mode for zero-API-key testing and previews.

---

## Architecture

```mermaid
graph TD
    User[User Browser] <-->|SSE / WebSocket| Server[FastAPI Server]
    Server -->|ADK Runner| Workflow[Workflow: research_pipeline]

    subgraph Pipeline [Research Pipeline]
        Workflow --> Planner[Planner Agent]
        Planner --> Researcher[Researcher Agent]
        Researcher --> Critic[Critic Agent]
        Critic --> Route{route_research}
        Route -->|continue| Researcher
        Route -->|complete| FactChecker[Fact-Checker Agent]
        FactChecker --> Writer[Writer Agent]
    end
```

### Agent Roles

| Agent | Model | Role |
|-------|-------|------|
| **Planner** | Gemini 4 Neon | Decomposes topic into sub-questions and research plan |
| **Researcher** | Gemini Helium | Searches web, reads documents, gathers findings |
| **Critic** | Gemini Helium | Reviews findings for gaps, decides if more research is needed |
| **Fact-Checker** | Gemini Helium | Verifies claims against independent sources |
| **Writer** | Gemini 4 Neon | Synthesizes findings into a polished, cited report |
| **Evaluator** | Gemini Helium | Scores finished reports across 4 rubric dimensions (LLM-as-judge) |

The Researcher and Critic work in a bounded loop (`MAX_RESEARCH_ITERATIONS`, default `3`) – the Critic reviews findings and either requests more research or escalates to fact-checking.

---

## Features

- **5 Specialized Agents** – each with distinct tools, prompts, and output keys
- **Bounded Research Loop** – Researcher-Critic loop with automatic convergence and strict iteration caps
- **Fact-Checking** – independent cross-referencing of key claims
- **Web Search** – Tavily (primary) with automatic DuckDuckGo fallback (no API key needed)
- **Hardened Document Parsing** – SSRF-protected webpage extraction (`trafilatura`) and workspace-scoped PDF reading (`pymupdf`)
- **Event-Driven Streaming** – `asyncio.Condition`-backed SSE activity feed and WebSocket approval gates
- **Offline Demo Mode** – run the full server, CLI, SSE stream, approval workflow, and benchmark suite without API keys (`--demo` or `OFFLINE_DEMO=true`)
- **Evaluation Framework** – Gemini LLM-as-judge with a 4-dimension rubric plus an offline heuristic evaluator
- **Export** – Markdown, styled HTML, and non-blocking PDF report download (`fpdf2`)

---

## Setup and Installation

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (recommended) or `pip` + `venv`

### Installing Dependencies

Using **uv** (recommended):
```bash
git clone https://github.com/arman1o1/multi-agent-research-assistant.git
cd multi-agent-research-assistant
uv sync --extra dev
```

Using standard **pip** and **venv**:
```bash
git clone https://github.com/arman1o1/multi-agent-research-assistant.git
cd multi-agent-research-assistant
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### Configuration

Copy the example environment file and configure your API keys:
```bash
cp .env.example .env
```

Key environment variables in `.env`:
- `GOOGLE_API_KEY` – required for live Gemini + Google ADK runs
- `TAVILY_API_KEY` – optional; automatically falls back to DuckDuckGo when unset
- `OFFLINE_DEMO` – set to `true` to run the deterministic offline demo pipeline without API keys
- `CORS_ORIGINS` – comma-separated allowed browser origins (defaults to `http://localhost:8000,http://127.0.0.1:8000`)

---

## Running the Application

### Unified CLI (`research-assistant`)

```bash
# Start the FastAPI dashboard (live mode)
research-assistant serve

# Start in offline demo mode (no API keys required)
research-assistant serve --demo --reload

# Run a single research topic from the terminal and export to PDF
research-assistant run "Impact of quantum computing on cryptography" --demo --output report.pdf --format pdf

# Run the evaluation benchmark in offline demo mode
research-assistant benchmark --demo --indices 0 1 --output demo_bench.csv
```

Once the server is running, open `http://localhost:8000` in your browser, or check `GET /api/health`.

### Module & ADK CLI Interfaces

```bash
# Start the FastAPI server directly via module
python -m src.api.server

# Terminal-based ADK interaction
adk run src.agents

# ADK built-in web UI
adk web src.agents
```

---

## Testing & Quality Checks

All tests run deterministically on CPU without external API calls:

```bash
# Run full test suite
pytest -v

# Lint, format, and type checks
ruff check src tests
ruff format --check src tests
mypy src
```

---

## Evaluation

The evaluation framework scores reports across 4 dimensions (1–5 scale):

| Dimension | What It Measures |
|-----------|------------------|
| **Factual Accuracy** | Are claims supported by cited sources? |
| **Comprehensiveness** | Does the report cover the topic thoroughly? |
| **Coherence** | Is the report well-structured and logical? |
| **Citation Quality** | Are sources diverse, reliable, and properly attributed? |

```bash
# Run on all benchmark topics
python -m src.eval.benchmark

# Filter by complexity or topic indices
python -m src.eval.benchmark --complexity medium
python -m src.eval.benchmark --indices 0 1 2

# Smoke-test offline without API keys
python -m src.eval.benchmark --demo --indices 0 1
```

---

## Project Structure

```
├── .github/workflows/ci.yml    # GitHub Actions CI (Python 3.10-3.12)
├── pyproject.toml              # Build config, CLI entry point, lint/type/test settings
├── uv.lock                     # Locked dependency graph
├── .env.example                # Environment variable template
├── LICENSE                     # MIT License
├── src/
│   ├── cli.py                  # Unified `research-assistant` CLI
│   ├── config.py               # Settings (Pydantic)
│   ├── agents/
│   │   ├── planner.py          # Topic decomposition
│   │   ├── researcher.py       # Web research + document reading
│   │   ├── critic.py           # Quality review + loop control
│   │   ├── fact_checker.py     # Claim verification
│   │   ├── writer.py           # Report synthesis
│   │   └── pipeline.py         # Graph-based Workflow assembly
│   ├── tools/
│   │   ├── search.py           # Tavily + DuckDuckGo fallback
│   │   ├── documents.py        # SSRF-safe webpage + workspace-scoped PDF parsing
│   │   └── state_tools.py      # State helpers + escalation
│   ├── api/
│   │   ├── server.py           # FastAPI + event-driven SSE + WebSocket + /api/health
│   │   ├── runner.py           # ADK ResearchRunner + OfflineDemoRunner
│   │   └── export.py           # Markdown -> HTML & PDF (fpdf2)
│   ├── frontend/
│   │   ├── index.html          # SPA
│   │   ├── styles.css          # Dark/light glassmorphism theme
│   │   └── app.js              # SSE/WS client + DOMPurify-sanitized Markdown
│   └── eval/
│       ├── evaluator.py        # Gemini LLM-as-judge + OfflineDemoEvaluator
│       ├── benchmark.py        # Batch evaluation runner
│       └── topics.json         # 24 benchmark topics
└── tests/
    ├── test_tools.py           # Tool, SSRF, and fallback unit tests
    ├── test_agents.py          # Agent config, routing bounds, and pipeline tests
    ├── test_api.py             # FastAPI, SSE, approval, cancel, and export tests
    ├── test_eval.py            # Evaluator and benchmark tests
    └── test_cli.py             # CLI smoke tests
```

---

## License

MIT – see [LICENSE](LICENSE).
