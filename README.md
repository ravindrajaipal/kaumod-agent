# KAUMOD (`v1.0.69`)

Zero-dependency, pure Python standard-library autonomous cognitive execution engine (`apex_core` + `apex_standalone.py`).

## Highlights
- **Zero External Dependencies**: Runs on Python 3.8+ standard library alone.
- **Modular Core + Single-File Standalone Parity**: Full parity between `apex_core/` and `apex_standalone.py`.
- **Hybrid Memory & Retrieval**: BM25 + RRF vector retrieval (`VectorMemory`, `HybridRRFRetriever`) and episodic session memory (`EpisodicMemory`).
- **Deterministic DAG & ReAct Orchestration**: Topological `DAGTaskGraph`, `ReActReflexionEngine`, AST-hardened `CodeRunnerTool`, and `ScientificMathEngine` with O(1) fast-path solvers.
- **Hardened Local Web UI**: Built-in HTTP dashboard and REST API (`apex_core/ui/server.py`).

## Quickstart

### 1. Run Standalone CLI
```bash
python3 apex_standalone.py --version
python3 apex_standalone.py --command "Report telemetry status"
python3 apex_standalone.py --benchmark
python3 apex_standalone.py   # interactive shell
```

### 2. Launch Web UI Dashboard
```bash
python3 apex_core/ui/server.py
```
Open `http://localhost:8080` in your browser (override port with `APEX_PORT=9000`).

### 3. Install as Python Package
```bash
pip install -e .
kaumod --version
kaumod-ui
```

## Optional Live LLM Configuration
By default KAUMOD runs offline with its local deterministic orchestrator. To connect a live LLM provider, set environment variables:

```bash
# Gemini API
export APEX_LLM_PROVIDER=gemini
export GEMINI_API_KEY="your-key"
export APEX_LLM_MODEL="gemini-2.5-flash"
export APEX_LLM_TIMEOUT="20"

# Local Ollama
export APEX_LLM_PROVIDER=ollama
export APEX_LLM_BASE_URL="http://localhost:11434"
export APEX_LLM_MODEL="llama3"

# OpenAI-Compatible API
export APEX_LLM_PROVIDER=openai
export APEX_LLM_API_KEY="your-key"
export APEX_LLM_MODEL="gpt-4o-mini"
```

## Verification & Tests
```bash
python3 -m unittest apex_core/benchmarks/security_audit_test.py
python3 apex_core/benchmarks/test_suite.py
python3 apex_core/benchmarks/stress_test_suite.py
python3 apex_standalone.py --benchmark
```

## Project Structure
- `apex_core/` — Modular engine (`brain/`, `core/`, `memory/`, `tools/`, `audio/`, `ui/`, `benchmarks/`)
- `apex_standalone.py` — Single-file portable CLI distribution
- `pyproject.toml` — PEP 621 package configuration
- `.github/workflows/ci.yml` — Automated GitHub Actions test & build workflow
