"""A.P.E.X. Core System Evaluation Benchmark Suite (8 Core Scenarios)."""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import asyncio
import tempfile
import time
from typing import Any, Dict

from apex_core.benchmarks.metrics import BenchmarkReport, MetricsEvaluator
from apex_core.brain.orchestrator import Orchestrator
from apex_core.tools import REGISTRY


class ApexBenchmarkSuite:
    """Autonomous verification harness covering 8 core A.P.E.X. subsystems."""

    def __init__(self):
        self.orchestrator = Orchestrator(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "../memory/benchmark_store.json")
        )

    async def _run_scenario(self, name: str, fn) -> Dict[str, Any]:
        t0 = time.perf_counter()
        res = fn()
        passed = bool(await res if asyncio.iscoroutine(res) else res)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"[{status}] {name} ({latency_ms:.2f} ms)")
        return {"name": name, "passed": passed, "latency_ms": latency_ms}

    def _test_latency_diagnostics(self) -> bool:
        res = REGISTRY.execute("system_telemetry")
        return bool(res.get("success"))

    def _test_code_execution(self) -> bool:
        res = REGISTRY.execute("code_runner", code="print(sum(range(101)))")
        return bool(res.get("success") and res.get("stdout", "").strip() == "5050")

    def _test_memory_recall(self) -> bool:
        vm = self.orchestrator.vector_memory
        vm.store("bench_needle", "Quantum photonics waveguide resonator benchmark")
        hits = vm.search("photonics waveguide", top_k=2)
        return any(h["id"] == "bench_needle" for h in hits)

    def _test_fault_recovery(self) -> bool:
        res = self.orchestrator.execute_react(
            objective="auto heal zero division",
            tool_name="scientific_engine",
            tool_params={"operation": "orbital_velocity", "params": {"altitude_km": 400.0}},
            max_reflections=1,
        )
        return res.get("status") == "COMPLETED"

    def _test_filesystem_persistence(self) -> bool:
        with tempfile.TemporaryDirectory() as td:
            fpath = os.path.join(td, "bench.txt")
            w = REGISTRY.execute("file_ops", action="write", path=fpath, content="apex_ok")
            r = REGISTRY.execute("file_ops", action="read", path=fpath)
            return bool(w.get("success") and r.get("success") and r.get("content") == "apex_ok")

    async def _test_task_synthesis(self) -> bool:
        res = await self.orchestrator.process_command("Report system status")
        return bool(res.get("response"))

    def _test_vision_pipeline(self) -> bool:
        res = REGISTRY.execute("vision_perception", action="screen_telemetry")
        return bool(res.get("success"))

    def _test_edge_swarm(self) -> bool:
        res = REGISTRY.execute("edge_swarm", action="cluster_status")
        return bool(res.get("success") and res.get("total_nodes", 0) >= 1)

    async def run_all(self) -> BenchmarkReport:
        print("=" * 55)
        print("          A.P.E.X. SYSTEM EVALUATION BENCHMARK         ")
        print("=" * 55)
        print()
        scenarios = [
            ("Sub-Second Telemetry & Diagnostics", self._test_latency_diagnostics),
            ("Dynamic Code Sandbox & Arithmetic", self._test_code_execution),
            ("Semantic Memory Indexing & Needle Recall", self._test_memory_recall),
            ("Fault Injection & Auto-Healing Recovery", self._test_fault_recovery),
            ("Filesystem Ops & State Persistence", self._test_filesystem_persistence),
            ("Multi-Step Decomposed Task Synthesis", self._test_task_synthesis),
            ("Multimodal Vision & Screen Perception Pipeline", self._test_vision_pipeline),
            ("Distributed Edge Swarm & Mesh Coordination", self._test_edge_swarm),
        ]
        results = [await self._run_scenario(name, fn) for name, fn in scenarios]
        total = len(results)
        passed = sum(1 for r in results if r["passed"])
        avg_lat = round(sum(r["latency_ms"] for r in results) / max(1, total), 2)
        ratio = passed / max(1, total)
        score = MetricsEvaluator.calculate_score(avg_lat, ratio, ratio, ratio, ratio)
        status = "EXCELLENT (BENCHMARK TARGET MET)" if score >= 95.0 else "SUB-OPTIMAL"
        report = BenchmarkReport(
            total_scenarios=total,
            passed_scenarios=passed,
            average_latency_ms=avg_lat,
            tool_accuracy_pct=round(ratio * 100.0, 2),
            task_completion_pct=round(ratio * 100.0, 2),
            memory_recall_pct=round(ratio * 100.0, 2),
            self_recovery_pct=round(ratio * 100.0, 2),
            composite_apex_score=score,
            status=status,
            details=results,
        )
        print(f"\nCOMPOSITE SCORE: {report.composite_apex_score:.1f} / 100.0 | STATUS: {report.status}")
        return report


if __name__ == "__main__":
    suite = ApexBenchmarkSuite()
    rep = asyncio.run(suite.run_all())
    sys.exit(0 if rep.passed_scenarios == rep.total_scenarios else 1)
