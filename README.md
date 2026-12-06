<div align="center">

# KAUMOD — Autonomous Cognitive Execution Engine

**Zero-dependency, pure Python standard-library AI agent framework (`apex_core` + `apex_standalone.py`).**

[![Version](https://img.shields.io/badge/version-1.0.69%20(Kaumod)-2563EB?style=for-the-badge)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![Dependencies](https://img.shields.io/badge/dependencies-0%20external-16A34A?style=for-the-badge)](pyproject.toml)
[![Tests](https://img.shields.io/badge/unit%20tests-3%2C656%20passing-16A34A?style=for-the-badge)](apex_core/benchmarks/security_audit_test.py)
[![Evals](https://img.shields.io/badge/evals-20%2F20%20passing-0D9488?style=for-the-badge)](evals/kaumod_eval.py)
[![License](https://img.shields.io/badge/license-MIT-475569?style=for-the-badge)](LICENSE)

[Quickstart](#-quickstart) · [Architecture](#-architecture) · [REST API](#-web-ui--rest-api) · [Security](#-security--risk-controls) · [Benchmarks](#-verification--benchmarks) · [Contributing](CONTRIBUTING.md)

</div>

---

## Overview

**KAUMOD** (Project A.P.E.X.) is a deterministic, local-first autonomous cognitive execution engine built entirely on the Python standard library. It ships in two synchronized forms with **100% Core-to-Standalone parity**:

- **`apex_core/`** — Modular package architecture for production integration, testing, and extension.
- **`apex_standalone.py`** — Single-file portable CLI distribution ready to run anywhere without setup or third-party installs.

## Key Capabilities

| Subsystem | What It Provides |
| :--- | :--- |
| **Cognitive Orchestration** | Deterministic intent planner with L1/L2 LRU caching, `ReActReflexionEngine`, and topological `DAGTaskGraph` execution. |
| **Hybrid Memory & Retrieval** | `VectorMemory` (BM25 + TAAT scoring), `HybridRRFRetriever` (Reciprocal Rank Fusion), and `EpisodicMemory` with atomic stat-validated persistence. |
| **Scientific Computing Engine** | `ScientificMathEngine` with **157 O(1) fast-path solvers** across physics, orbital mechanics, bio-ecology, solar/wind energy, and statistics—hardened with domain and zero-division guards. |
| **Code-Enforced Security** | AST-validated Python sandbox (`SecurityASTValidator` + `LoopGuardTransformer`), canonical `realpath`/`commonpath` file jail, Anti-SSRF private-IP blocklist, and hardened HTTP request validation. |
| **Web UI & REST API** | Threaded local HTTP dashboard and JSON API (`apex_core/ui/server.py`) with 14+ health, telemetry, swarm, memory, audit, and command endpoints. |
| **Audio & Event Bus** | Modular `EventBus` pub/sub backbone plus `VoiceActivityDetector` (VAD), `STTStream`, and `TTSStream` interfaces. |

## Quickstart

### 1. Run Standalone CLI (No Install Required)
```bash
python3 apex_standalone.py --version
python3 apex_standalone.py --command "Report telemetry status"
python3 apex_standalone.py --benchmark
python3 apex_standalone.py   # interactive shell
```

### 2. Install as a Python Package
```bash
pip install --no-build-isolation --no-deps -e .

kaumod --version
kaumod --command "calculate mass energy"
kaumod-ui                    # launches Web UI on http://localhost:8080
```

### 3. Launch Web UI Dashboard Directly
```bash
python3 apex_core/ui/server.py
# Override default port (8080):
APEX_PORT=9000 python3 apex_core/ui/server.py
```

## Optional Live LLM Configuration

By default KAUMOD runs **100% offline** with its local deterministic orchestrator. To connect a live LLM provider, export the relevant environment variables:

```bash
# Google Gemini API
export APEX_LLM_PROVIDER=gemini
export GEMINI_API_KEY="your-api-key"
export APEX_LLM_MODEL="gemini-2.5-flash"
export APEX_LLM_TIMEOUT="20"

# Local Ollama
export APEX_LLM_PROVIDER=ollama
export APEX_LLM_BASE_URL="http://localhost:11434"
export APEX_LLM_MODEL="llama3"

# OpenAI-Compatible API
export APEX_LLM_PROVIDER=openai
export APEX_LLM_API_KEY="your-api-key"
export APEX_LLM_MODEL="gpt-4o-mini"
```

## Web UI & REST API

Start the server (`kaumod-ui` or `python3 apex_core/ui/server.py`) and access:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive KAUMOD Web Dashboard (`apex_core/ui/index.html`) |
| `POST` | `/api/command` | Execute a command (`{"command": "..."}`; 1 MB limit, JSON object validated) |
| `GET` | `/api/health` | Service health, version, and build metadata |
| `GET` | `/api/version` | Full active release payload from `version.json` |
| `GET` | `/api/status` | Operational status, registered tools, and memory document count |
| `GET` | `/api/state` | Current session state summary |
| `GET` | `/api/telemetry` | Recent orchestrator telemetry history (last 50 entries) |
| `GET` | `/api/tools` | Registered tool inventory |
| `GET` | `/api/memory` | Vector index and episodic memory statistics |
| `GET` | `/api/audit` | Autonomous proactive system audit report |
| `GET` | `/api/heartbeat` | Live telemetry + edge swarm health probe |
| `GET` | `/api/swarm` | Edge swarm cluster status (also `/api/swarm/nodes`, `/api/swarm/status`) |
| `GET` | `/api/benchmark` | Run the 20-tier stress benchmark suite and return composite score |

## Security & Risk Controls

All safety guardrails are enforced **in Python code**, not solely in prompts. See [`docs/agent-risks.md`](docs/agent-risks.md) for the complete risk matrix and [`SECURITY.md`](SECURITY.md) for vulnerability reporting:

- **Sandbox Isolation**: Blocks dangerous imports (`os`, `subprocess`, `sys`, `__import__`), dunder attribute escapes, and infinite loops.
- **File & HTTP Path Jail**: Canonical `os.path.realpath` and `os.path.commonpath` checks block LFI and sibling-directory prefix traversal.
- **Anti-SSRF Shield**: Blocks loopback (`127.0.0.1`), link-local/cloud metadata (`169.254.169.254`), and private RFC-1918 networks.
- **Input Hardening**: Rejects negative/oversized `Content-Length` headers, non-object JSON payloads, and out-of-domain numerical inputs.

## Verification & Benchmarks

Run the full local verification suite (also automated via [GitHub Actions](.github/workflows/ci.yml) across Python 3.9–3.12):

```bash
python3 -m unittest apex_core/benchmarks/security_audit_test.py   # 3,656 unit & security tests
python3 evals/kaumod_eval.py                                      # 20 deterministic & adversarial evals
python3 apex_core/benchmarks/test_suite.py                        # Core benchmark suite
python3 apex_core/benchmarks/stress_test_suite.py                 # 20-tier stress benchmark
python3 apex_standalone.py --benchmark                            # Standalone 20-tier benchmark
```

| Suite | Verified Score | Notes |
| :--- | :--- | :--- |
| Unit & Security Audit (`security_audit_test.py`) | **3,656 / 3,656 PASS** | Core + Standalone parity, security, UI, and solver guards |
| Eval Harness (`evals/kaumod_eval.py`) | **20 / 20 (100.0%)** | `p50=0.02 ms`, `p95=0.55 ms` (offline deterministic + adversarial) |
| Core Test Suite (`test_suite.py`) | **100.0 / 100.0** | `EXCELLENT` |
| 20-Tier Stress Suite (`stress_test_suite.py`) | **100.0 / 100.0** | `OPTIMAL MAXIMUM` |
| Standalone Benchmark (`--benchmark`) | **100.0 / 100.0** | `20/20` scenarios, `100.0%` tool accuracy & self-healing |

## Architecture

```text
kaumod/
├── apex_core/
│   ├── audio/          # VAD, STTStream, TTSStream
│   ├── benchmarks/     # security_audit_test.py, test_suite.py, stress_test_suite.py
│   ├── brain/          # Orchestrator, ReActReflexionEngine, DAGTaskGraph, prompts
│   ├── core/           # SystemConfig, EventBus, SystemState
│   ├── memory/         # VectorMemory (BM25), HybridRRFRetriever, EpisodicMemory
│   ├── tools/          # BaseTool, ToolRegistry, CodeRunnerTool, ScientificMathEngine
│   └── ui/             # Hardened HTTP server & local web dashboard
├── docs/
│   └── agent-risks.md  # Code-enforced controls & accepted risks
├── evals/
│   ├── cases.json      # 20 core, edge, parity & adversarial eval cases
│   └── kaumod_eval.py  # Zero-dependency eval runner
├── .github/
│   ├── workflows/ci.yml
│   ├── ISSUE_TEMPLATE/bug_report.md
│   └── pull_request_template.md
├── apex_standalone.py  # Single-file portable CLI engine (100% parity)
├── pyproject.toml      # PEP 621 package build configuration
├── AGENTS.md           # Repo invariants & contributor workflow
├── CHANGELOG.md        # Release notes
├── CONTRIBUTING.md     # Contribution guide
├── SECURITY.md         # Security policy
└── LICENSE             # MIT License
```

## Contributing & License

Contributions are welcome—please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md) before opening a pull request. Released under the [MIT License](LICENSE).
