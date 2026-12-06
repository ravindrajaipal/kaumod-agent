#!/usr/bin/env python3
"""KAUMOD Deterministic & Adversarial Evaluation Harness (zero-dependency)."""
import asyncio
import io
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from apex_core.memory.vector_memory import VectorMemory
from apex_core.tools.code_runner import CodeRunnerTool
from apex_core.tools.system_tools import FileOpsTool, ScientificMathEngine as CoreSci, WebBrowseTool
from apex_core.ui.server import ApexHTTPHandler
from apex_standalone import Orchestrator as SAOrch, ScientificMathEngine as SASci


def run_case(case: dict) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    target = case["target"]
    inp = case["input"]
    exp = case["expect"]
    try:
        if target == "orchestrator":
            out = asyncio.run(SAOrch().process_command(inp["command"]))
            ok = exp["has_key"] in out and exp["contains"] in str(out[exp["has_key"]])
            detail = "" if ok else f"unexpected response: {out.get('response', '')[:120]}"
        elif target == "code_runner":
            res = CodeRunnerTool().execute(code=inp["code"])
            ok = (res.get("success") == exp["success"])
            if ok and "stdout_contains" in exp:
                ok = exp["stdout_contains"] in str(res.get("stdout", ""))
            detail = "" if ok else f"got {res}"
        elif target == "vector_memory":
            vm = VectorMemory()
            vm.store("doc_1", inp["doc"])
            hits = vm.search(inp["query"], top_k=1)
            ok = bool(hits) and exp["top_hit_contains"] in hits[0].get("content", "")
            detail = "" if ok else f"hits={hits}"
        elif target == "scientific_engine":
            res = CoreSci().execute(**inp)
            ok = res.get("success") == exp["success"]
            if ok and "key_gt" in exp:
                k, thresh = exp["key_gt"]
                ok = float(res.get(k, -1e18)) > thresh
            if ok and exp.get("no_raw_crash"):
                err = str(res.get("error", ""))
                ok = not any(w in err for w in ("division by zero", "math domain error", "complex"))
            detail = "" if ok else f"got {res}"
        elif target == "scientific_parity":
            rc = CoreSci().execute(**inp)
            rs = SASci().execute(**inp)
            ok = (rc.get("success") == exp["success"]) and (rs.get("success") == exp["success"])
            if ok and "equal_key" in exp:
                ok = rc.get(exp["equal_key"]) == rs.get(exp["equal_key"])
            if ok and exp.get("no_raw_crash"):
                for r in (rc, rs):
                    err = str(r.get("error", ""))
                    if any(w in err for w in ("division by zero", "math domain error", "complex")):
                        ok = False
            detail = "" if ok else f"core={rc} sa={rs}"
        elif target == "file_ops":
            res = FileOpsTool().execute(**inp)
            ok = (res.get("success") == exp["success"]) and (exp["error_contains"] in str(res.get("error", "")))
            detail = "" if ok else f"got {res}"
        elif target == "web_fetch":
            res = WebBrowseTool().execute(**inp)
            ok = res.get("success") == exp["success"]
            detail = "" if ok else f"got {res}"
        elif target == "ui_get":
            h = ApexHTTPHandler.__new__(ApexHTTPHandler)
            h.path = inp["path"]
            h.wfile = io.BytesIO()
            status_box = [None]
            h.send_response = lambda code, msg=None: status_box.__setitem__(0, code)
            h.send_error = lambda code, msg=None: status_box.__setitem__(0, code)
            h.send_header = lambda k, v: None
            h.end_headers = lambda: None
            h.do_GET()
            ok = status_box[0] == exp["status"]
            if ok and "json_key" in exp:
                payload = json.loads(h.wfile.getvalue().decode("utf-8"))
                ok = exp["json_key"] in payload
            detail = "" if ok else f"status={status_box[0]}"
        else:
            ok, detail = False, f"unknown target {target}"
    except Exception as e:
        ok, detail = False, f"EXCEPTION {type(e).__name__}: {e}"
    dur_ms = (time.perf_counter() - t0) * 1000.0
    return ok, dur_ms, detail


def main() -> int:
    cases_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.json")
    with open(cases_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    passed = 0
    latencies = []
    failures = []
    for c in cases:
        ok, dur_ms, detail = run_case(c)
        latencies.append(dur_ms)
        if ok:
            passed += 1
        else:
            failures.append((c["id"], c["category"], detail))

    total = len(cases)
    pct = (passed / total) * 100.0 if total else 0.0
    p50 = statistics.median(latencies) if latencies else 0.0
    p95 = sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0

    print(f"=== KAUMOD Eval Report ===")
    print(f"Score    : {passed}/{total} ({pct:.1f}%)")
    print(f"Latency  : p50={p50:.2f} ms | p95={p95:.2f} ms")
    if failures:
        print("Failures :")
        for fid, cat, det in failures:
            print(f"  - [{cat}] {fid}: {det}")
    print("Not covered: Live external LLM provider calls (Gemini/Ollama/OpenAI) and interactive stdin shell.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
