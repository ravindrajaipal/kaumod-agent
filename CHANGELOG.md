# Changelog

## Maintenance hardening (2026-12-06)
- Restored the modular `apex_core/`, `docs/`, `evals/`, and `.github/` directory layout in the repository without deleting the previously uploaded root-level files.
- Restricted the local dashboard to loopback interfaces, blocked non-loopback Host/origin requests, removed wildcard CORS, required JSON command requests, and added request timeouts.
- Added dedicated UI binding/origin regression tests and included them in CI.


## v1.0.69 (Kaumod) — 2026-12-06
- Added O(1) `_FAST_OP_HANDLERS` dispatch for 6 bio-ecological, solar, aerodynamics, and astrophysics solvers (`157/157` Core <-> Standalone parity).
- Fixed zero-division, math-domain, and negative-mass complex-number edge cases across `ScientificMathEngine` in both `apex_core` and `apex_standalone.py`.
- Hardened `apex_core/ui/server.py`: fixed `GET /api/telemetry` `deque` slicing crash, drained pending asyncio tasks on `GET /api/benchmark`, added `commonpath` path-traversal jail, and rejected negative `Content-Length` and non-object JSON payloads with HTTP `400`.
- Fixed wheel-installed CLI version detection (`_load_version_banner` fallback to packaged `apex_core/version.json`) and universal `pyproject.toml` license metadata.
- Added `docs/agent-risks.md`, `evals/kaumod_eval.py` (`20/20` deterministic + adversarial eval suite), `AGENTS.md`, `SECURITY.md`, `CONTRIBUTING.md`, and GitHub Actions CI.
