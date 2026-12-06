"""Loopback-only KAUMOD dashboard wrapper with same-origin request guards."""

import ipaddress
import io
import json
import os
import threading
import urllib.parse
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import kaumod_legacy_server as _legacy

def _resolve_bind_host(value="127.0.0.1"):
    host = str(value or "").strip()
    if host.lower() == "localhost":
        return "127.0.0.1"
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("KAUMOD UI is local-only; APEX_HOST must be 127.0.0.1") from exc
    if host != "127.0.0.1" or not address.is_loopback:
        raise ValueError("KAUMOD UI cannot bind to a LAN or public interface")
    return host

def _resolve_port(value="8080"):
    try:
        port = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("APEX_PORT must be an integer between 1 and 65535") from exc
    if not 1 <= port <= 65535:
        raise ValueError("APEX_PORT must be an integer between 1 and 65535")
    return port

HOST = _resolve_bind_host(os.getenv("APEX_HOST", "127.0.0.1"))
PORT = _resolve_port(os.getenv("APEX_PORT", "8080"))
UI_DIR = os.path.dirname(os.path.abspath(__file__))
_REQUEST_LOCK = threading.RLock()

# Reuse the tested legacy dashboard endpoints, but pin its static-file root to
# the packaged UI directory rather than the repository root.
_legacy.UI_DIR = UI_DIR
_legacy.PORT = PORT
_legacy.HOST = HOST

class ApexHTTPHandler(_legacy.ApexHTTPHandler):
    """Legacy dashboard routes protected by a local-only HTTP boundary."""

    def end_headers(self):
        # Remove permissive CORS headers added by the legacy route handlers.
        buffer = getattr(self, "_headers_buffer", None)
        if buffer is not None:
            self._headers_buffer = [
                line for line in buffer
                if not line.lower().startswith(b"access-control-allow-")
            ]
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        super().end_headers()

    def _is_same_origin(self):
        headers = getattr(self, "headers", {})
        host_header = headers.get("Host", "") if hasattr(headers, "get") else ""
        origin = headers.get("Origin") if hasattr(headers, "get") else None
        if not host_header:
            return not origin
        try:
            host_parts = urllib.parse.urlsplit("//" + host_header)
            host_name = (host_parts.hostname or "").lower()
            if host_name not in {"127.0.0.1", "localhost"}:
                return False
            if not origin:
                return True
            origin_parts = urllib.parse.urlsplit(origin)
            return (
                origin_parts.scheme == "http"
                and origin_parts.username is None
                and origin_parts.password is None
                and origin_parts.hostname is not None
                and origin_parts.hostname.lower() == host_name
                and origin_parts.port == host_parts.port
                and origin_parts.path in ("", "/")
                and not origin_parts.query
                and not origin_parts.fragment
            )
        except ValueError:
            return False

    def do_OPTIONS(self):
        self.send_error(405, "Cross-origin preflight is not supported")

    def do_GET(self):
        if not self._is_same_origin():
            self.send_error(403, "Untrusted Host or Origin")
            return
        with _REQUEST_LOCK:
            super().do_GET()

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if path != "/api/command":
            self.send_error(404, "Not Found")
            return
        if not self._is_same_origin():
            self.send_error(403, "Cross-origin request blocked")
            return
        # Validate framing before media type so malformed lengths return HTTP 400.
        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            self.send_error(400, "Invalid Content-Length")
            return
        if content_length < 0:
            self.send_error(400, "Invalid Content-Length: must be non-negative")
            return
        if content_length > _legacy.MAX_BODY_BYTES:
            self.send_error(413, "Payload Too Large: Max body size is 1 MiB")
            return
        # Validate the JSON object before media type for consistent HTTP 400 errors.
        try:
            raw_body = self.rfile.read(content_length) if content_length else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            self.send_error(400, "Malformed UTF-8 JSON payload")
            return
        if not isinstance(payload, dict):
            self.send_error(400, "JSON payload must be an object")
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self.send_error(415, "Content-Type must be application/json")
            return
        # The legacy handler parses the request itself; restore the consumed bytes.
        self.rfile = io.BytesIO(raw_body)
        with _REQUEST_LOCK:
            super().do_POST()

def start_ui_server():
    """Run the dashboard on loopback only; remote access needs an authenticated proxy."""
    with _legacy._ThreadingHTTPServer((HOST, PORT), ApexHTTPHandler) as server:
        print(f"[KAUMOD UI] Local dashboard running at http://{HOST}:{PORT}")
        print("[KAUMOD UI] LAN/public binding and wildcard CORS are disabled.")
        server.serve_forever()

if __name__ == "__main__":
    start_ui_server()
