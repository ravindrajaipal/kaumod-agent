# KAUMOD — Risks and Controls

This risk record follows the **agent-hardening** principle: every real safety boundary must be
enforced in code, never solely in prompts.

## Code-Enforced Controls

| Risk | Worst Case | Control | Enforced In | Tested By |
| :--- | :--- | :--- | :--- | :--- |
| Arbitrary code execution in sandbox | Host RCE, file deletion, credential theft | AST allowlist/blocklist (`SecurityASTValidator`) + infinite-loop iteration cap (`LoopGuardTransformer`) + isolated namespace | `apex_core/tools/code_runner.py`, `apex_standalone.py` | `security_audit_test.py`, `evals/kaumod_eval.py` |
| Local File Inclusion (LFI) / Path traversal | Reading `/etc/passwd`, `/proc/self/environ`, or files outside workspace | Canonical `os.path.realpath` + workspace jail check in `FileOpsTool` and `os.path.commonpath` jail in `ApexHTTPHandler` | `apex_core/tools/system_tools.py`, `apex_core/ui/server.py`, `apex_standalone.py` | `security_audit_test.py`, `evals/kaumod_eval.py` |
| Server-Side Request Forgery (SSRF) | Accessing cloud metadata (`169.254.169.254`) or loopback/private LAN services | Private IP / loopback / link-local / metadata IP & hostname blocklist | `apex_core/tools/system_tools.py`, `apex_standalone.py` | `stress_test_suite.py` (`SCEN_19`), `evals/kaumod_eval.py` |
| HTTP DoS / malformed API payload | Memory exhaustion via negative/huge `Content-Length` or 500 crash on non-object JSON | `length < 0` -> HTTP 400, `length > 1MB` -> HTTP 413, `not isinstance(payload, dict)` -> HTTP 400 | `apex_core/ui/server.py` | `security_audit_test.py`, `evals/kaumod_eval.py` |
| Numerical solver crash on adversarial/edge inputs | Unhandled `ZeroDivisionError`, `ValueError` (math domain), or `complex` `TypeError` | Explicit domain & zero-divisor guards across `ScientificMathEngine._FAST_OP_HANDLERS` | `apex_core/tools/system_tools.py`, `apex_standalone.py` | `security_audit_test.py`, `evals/kaumod_eval.py` |
| Runaway agent loop / unbounded memory | Infinite retries or unbounded RAM growth | Fixed `deque` maxlen for telemetry/history, LRU cache size caps, deterministic turn bounds | `apex_core/brain/orchestrator.py`, `apex_core/memory/vector_memory.py` | `stress_test_suite.py` (`SCEN_07`, `SCEN_12`) |

## Soft Guidance (Not Hard Controls)
- Optional live LLM provider prompts (`APEX_LLM_PROVIDER=gemini|ollama|openai`) include formatting and safety guidance, but all tool execution still passes through the code-enforced controls above.

## Accepted Risks
- **Local-only Web UI (`APEX_PORT=8080`)**: Ships without built-in authentication because it is designed for single-user local development. Do not expose port 8080 directly to the public internet without placing an authenticating reverse proxy in front of it.
- **Offline deterministic planner scope**: When no external LLM API key is configured, natural-language intent routing relies on keyword/regex matching rather than semantic LLM reasoning.
