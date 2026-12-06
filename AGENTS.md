# Working in This Repository (`KAUMOD`)

Read this before modifying `apex_core/` or `apex_standalone.py`.

## Core Invariants
1. **100% Core <-> Standalone Parity**: Every public capability, security guardrail, and `_FAST_OP_HANDLERS` entry in `apex_core/` must remain in parity with `apex_standalone.py`.
2. **Zero External Dependencies**: Only Python 3.10+ standard library modules are allowed in runtime code.
3. **Code-Enforced Safety**: Security controls (AST sandbox, LFI path jail, SSRF private-IP blocklist, HTTP payload/path guards) live in code — see `docs/agent-risks.md`.

## Required Verification Before Merging
```bash
python3 -m unittest apex_core/benchmarks/security_audit_test.py
python3 evals/kaumod_eval.py
python3 apex_core/benchmarks/test_suite.py
python3 apex_core/benchmarks/stress_test_suite.py
python3 apex_standalone.py --benchmark
python3 apex_standalone.py --version
```
