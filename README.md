# AI Agent Builder — Multi-Agent System

A multi-agent system that generates complete, tested LangGraph agents from a single plain-English description.

Describe what you want in one sentence. The system designs it, writes the code, runs it, and fixes errors automatically.

## Demo

```
Input:  "Build me an agent that monitors a folder for new CSV files and summarizes their contents"

Output: A 500+ line, fully tested LangGraph agent saved to output/generated_agent.py
```

## How it works

Five specialised agents collaborate under a supervisor:

```
User request
     ↓
Supervisor (orchestrator)
     ↓
Analyst    → extracts structured requirements (tools needed, inputs, outputs, challenges)
     ↓
Architect  → designs LangGraph architecture (nodes, state schema, tool signatures, flow)
     ↓
Code Gen   → writes complete Python implementation
     ↓
Tester     → executes the code via subprocess
     ↓ (if FAIL)
Code Gen   → reads the error, rewrites and fixes (up to 2 retries)
     ↓
Done       → tested agent saved to output/
```

## Architecture — Supervisor pattern

```
START → supervisor → analyst ──────┐
              ↑                    │
              └──── architect ─────┤
              ↑                    │
              └──── code_generator ┤
              ↑                    │
              └──── tester ────────┘
              ↓
             END
```

## Stack

- **LangGraph** — supervisor multi-agent pattern
- **LangChain** — ChatAnthropic, SystemMessage, HumanMessage
- **Claude Sonnet** — analyst and architect (reasoning-heavy tasks)
- **Claude Haiku** — code generator (fast, cost-efficient)
- **Pydantic** — structured agent specs passed between agents
- **subprocess** — sandboxed code execution for testing
- **Python**

## Setup

```bash
pip install -r requirements.txt
# Add your ANTHROPIC_API_KEY to a .env file
python 04_tester.py
```

## Build progression

| File | What it covers |
|------|---------------|
| `01_supervisor.py` | Pure supervisor pattern — no LLMs, just routing logic |
| `02_claude.py` | Adds real Claude calls to analyst and architect |
| `03_codegen.py` | Adds Haiku-powered code generation, saves to disk |
| `04_tester.py` | Adds subprocess execution + auto-fix feedback loop |

## Key concepts demonstrated

- LangGraph multi-agent supervisor pattern
- Multi-model orchestration (Sonnet for reasoning, Haiku for speed)
- Pydantic structured output passed between agents
- Subprocess sandboxed code execution
- Automated error recovery loop
