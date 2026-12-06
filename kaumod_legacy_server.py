import http.server
import socketserver
import json
import asyncio
import os
import sys
import time
import urllib.parse

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJECT_ROOT)
from apex_core.brain.orchestrator import Orchestrator
from apex_core.benchmarks.stress_test_suite import ApexStressBenchmarkSuite

PORT = int(os.getenv('APEX_PORT', '8080'))
MAX_BODY_BYTES = 1024 * 1024  # 1 MB boundary
UI_DIR = os.path.dirname(os.path.abspath(__file__))
orchestrator = Orchestrator()

class ApexHTTPHandler(http.server.SimpleHTTPRequestHandler):
    @staticmethod
    def _get_version_info() -> dict:
        v_path = os.path.join(os.path.dirname(UI_DIR), 'version.json')
        if os.path.exists(v_path):
            try:
                with open(v_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data.get('current', {})
            except Exception:
                pass
        return {'version': '1.0.0', 'codename': 'Kaumod', 'build': '1000.261129.1513'}


    """
    Hardened HTTP server handler with body size limits,
    directory jail, sanitization, and Cross-Origin Resource Sharing (CORS).
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=UI_DIR, **kwargs)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-Requested-With')
        self.send_header('Access-Control-Max-Age', '86400')
        self.end_headers()

    def do_POST(self):
        if self.path == '/api/command':
            try:
                length = int(self.headers.get('Content-Length', 0))
            except ValueError:
                self.send_error(400, "Invalid Content-Length")
                return

            if length < 0:
                self.send_error(400, "Invalid Content-Length: must be non-negative")
                return
            if length > MAX_BODY_BYTES:
                self.send_error(413, "Payload Too Large: Max body size is 1MB")
                return

            try:
                body = self.rfile.read(length).decode('utf-8', errors='ignore') if length > 0 else ''
                payload = json.loads(body) if body else {}
            except Exception:
                self.send_error(400, "Malformed JSON payload")
                return
            if not isinstance(payload, dict):
                self.send_error(400, "JSON payload must be an object")
                return

            command = str(payload.get('command', 'Report telemetry status'))[:2000]

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                res = loop.run_until_complete(orchestrator.process_command(command))
                pending = asyncio.all_tasks(loop)
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            finally:
                loop.close()

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps(res).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        if self.path == '/api/benchmark':
            suite = ApexStressBenchmarkSuite()
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                report = loop.run_until_complete(suite.run_all())
                pending = asyncio.all_tasks(loop)
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            finally:
                loop.close()

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps({
                'composite_score': report.composite_apex_score,
                'passed': f'{report.passed_scenarios}/{report.total_scenarios}',
                'avg_latency_ms': report.average_latency_ms,
                'status': report.status
            }).encode('utf-8'))
        elif self.path == '/api/health':
            v_info = self._get_version_info()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps({
                'status': 'HEALTHY',
                'service': f"KAUMOD ({v_info.get('codename', 'Kaumod')})",
                'version': v_info.get('version', '1.0.0'),
                'build': v_info.get('build', '1000.261129.1513'),
                'uptime_nominal': True
            }).encode('utf-8'))
        elif self.path == '/api/version':
            v_info = self._get_version_info()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps(v_info).encode('utf-8'))
        elif self.path == '/api/tools':
            from apex_core.tools import REGISTRY
            tools_data = REGISTRY.list_tools()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps({
                'total_tools': len(tools_data),
                'tools': tools_data
            }).encode('utf-8'))
        elif self.path == '/api/status':
            from apex_core.tools import REGISTRY
            v_info = self._get_version_info()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps({
                'status': 'OPERATIONAL',
                'tier': f"Release 1.0 ({v_info.get('codename', 'Kaumod')})",
                'version': v_info.get('version', '1.0.0'),
                'tools_registered': len(REGISTRY.list_tools()),
                'tool_names': list(REGISTRY.list_tools().keys()),
                'memory_documents': orchestrator.vector_memory.doc_count
            }).encode('utf-8'))
        elif self.path in ['/api/swarm/status', '/api/swarm/nodes']:
            from apex_core.tools import REGISTRY
            tool = REGISTRY.get('edge_swarm')
            res = tool.execute(action='cluster_status') if tool else {'status': 'OFFLINE', 'nodes': []}
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps(res).encode('utf-8'))
        elif self.path == '/api/state':
            from apex_core.core.state import GLOBAL_STATE
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps(GLOBAL_STATE.get_summary()).encode('utf-8'))
        elif self.path == '/api/telemetry':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps({
                'history_count': len(orchestrator.telemetry_history),
                'telemetry': list(orchestrator.telemetry_history)[-50:]
            }).encode('utf-8'))
        elif self.path == '/api/memory':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps({
                'vector_documents': orchestrator.vector_memory.doc_count,
                'avg_doc_len': round(orchestrator.vector_memory.avg_doc_len, 2),
                'unique_terms': len(orchestrator.vector_memory.term_doc_freq),
                'dialogue_turns': len(orchestrator.episodic_memory.history),
                'user_facts_count': len(orchestrator.episodic_memory.user_facts)
            }).encode('utf-8'))
        elif self.path == '/api/heartbeat':
            from apex_core.tools import REGISTRY
            t0 = time.time()
            res = REGISTRY.execute("system_telemetry")
            swarm_res = REGISTRY.execute("edge_swarm", action="cluster_status")
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps({
                'status': 'HEALTHY' if res.get('success', False) else 'DEGRADED',
                'timestamp': time.time(),
                'telemetry': res,
                'edge_swarm': swarm_res,
                'active_tools_count': len(REGISTRY.list_tools()),
                'latency_ms': round((time.time() - t0) * 1000.0, 3)
            }).encode('utf-8'))
        elif self.path == '/api/swarm':
            from apex_core.tools import REGISTRY
            swarm_res = REGISTRY.execute("edge_swarm", action="cluster_status")
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps(swarm_res).encode('utf-8'))
        elif self.path == '/api/audit':
            from apex_core.brain.prompt_templates import ProactiveAgent
            agent = ProactiveAgent(orchestrator)
            audit_res = agent.run_autonomous_audit()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(json.dumps(audit_res).encode('utf-8'))
        elif self.path in ['/', '/index.html']:
            self.path = '/index.html'
            return super().do_GET()
        else:
            # Defensive path traversal check (immune to sibling prefix collisions)
            req_path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path).lstrip('/')
            real_ui_dir = os.path.realpath(UI_DIR)
            resolved = os.path.realpath(os.path.join(real_ui_dir, req_path))
            try:
                in_jail = os.path.commonpath([real_ui_dir, resolved]) == real_ui_dir
            except ValueError:
                in_jail = False
            if not in_jail:
                self.send_error(403, "Access Denied: Path Traversal Forbidden")
                return
            return super().do_GET()

class _ThreadingHTTPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

def start_ui_server():
    with _ThreadingHTTPServer(('', PORT), ApexHTTPHandler) as httpd:
        print(f'[KAUMOD UI] Web Command Server running at http://localhost:{PORT}')
        httpd.serve_forever()

if __name__ == "__main__":
    raise SystemExit("Use apex_core.ui.server for the hardened local-only dashboard.")
