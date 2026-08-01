# Agent-Basis

A small Python library for building simple agents and experimenting with LLM-backed clients.

## Overview

- Core package: `agent_basis/`
- Example script: `execute.py`
- Packaging metadata: `pyproject.toml`

## Quick start

1. Create and activate a virtual environment:

```bash
python3 -m venv .
source ./bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the example:

```bash
python execute.py
```

## Project layout

- `agent_basis/agents/` — agent abstractions and example thermostat agent
- `agent_basis/llm/` — LLM client abstractions and concrete clients
- `agent_basis/environment.py` — simple environment wrapper
- `examples/` — runnable usage examples
- `tests/` — package regression tests
