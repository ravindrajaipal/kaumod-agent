# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.0.x` (`Kaumod`) | Yes |

## Reporting a Vulnerability
Please report security issues privately via GitHub Security Advisories instead of opening a public issue. Include reproduction steps and affected module (`code_runner.py`, `system_tools.py`, `ui/server.py`, or `apex_standalone.py`).

## Security Model
The built-in dashboard is local-only and binds to `127.0.0.1` by default. Non-loopback
bind addresses are rejected because the dashboard does not include user authentication.
It also validates browser origins and does not enable wildcard CORS. Do not expose or
reverse-proxy the dashboard unless the proxy enforces authentication and access controls.

See [`docs/agent-risks.md`](docs/agent-risks.md) for the full risk matrix of code-enforced controls and accepted risks.
