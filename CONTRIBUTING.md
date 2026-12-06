# Contributing to KAUMOD

1. Keep runtime code **100% Python standard library** (zero third-party dependencies).
2. Maintain parity between `apex_core/` and `apex_standalone.py`.
3. Add a regression test in `apex_core/benchmarks/security_audit_test.py` (and an eval case in `evals/cases.json` for behavioral or security fixes).
4. Run all verification commands in `AGENTS.md` and confirm `pip install --no-build-isolation --no-deps .` succeeds before opening a pull request.
