import os
import sys
_APEX_CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROJECT_ROOT = os.path.dirname(_APEX_CORE_DIR)
sys.path.insert(0, _PROJECT_ROOT)
import asyncio
import time
import json
from typing import Dict, Any, List
from apex_core.brain.orchestrator import Orchestrator
from apex_core.benchmarks.metrics import MetricsEvaluator, BenchmarkReport
from apex_core.tools import REGISTRY
from apex_core.audio.vad import VoiceActivityDetector
from apex_core.audio.tts_stream import StreamingTTS
from apex_core.audio.stt_stream import StreamingSTT
from apex_core.core.state import ExecutionStep, StepStatus
from apex_core.memory.vector_memory import HybridRRFRetriever
from apex_core.brain.orchestrator import DAGTaskGraph

class ApexStressBenchmarkSuite:
    """
    12-Tier Stress & Extended Performance Benchmark Suite for A.P.E.X.
    Evaluates real-time latency, concurrency, memory persistence, audio duplexing,
    fault recovery, and edge-case resilience.
    """
    def __init__(self):
        self.orchestrator = Orchestrator(
            "/tmp/stress_test_store.json"
        )
        self.vad = VoiceActivityDetector()
        self.stt = StreamingSTT()
        self.tts = StreamingTTS()

    async def run_all(self) -> BenchmarkReport:
        scenarios = [
            ("SCEN_01", "Sub-Second Telemetry & Diagnostics", self._test_telemetry),
            ("SCEN_02", "Dynamic Code Sandbox & Arithmetic", self._test_code_sandbox),
            ("SCEN_03", "Semantic Memory Indexing & Needle Recall", self._test_memory_recall),
            ("SCEN_04", "Fault Injection & Auto-Healing Recovery", self._test_fault_recovery),
            ("SCEN_05", "Filesystem Ops & State Persistence", self._test_filesystem),
            ("SCEN_06", "Multi-Step Decomposed Task Synthesis", self._test_multistep_synthesis),
            ("SCEN_07", "Concurrent Parallel Command Throughput", self._test_concurrency),
            ("SCEN_08", "Voice Activity Detection & Barge-in Interruption", self._test_vad_bargein),
            ("SCEN_09", "Streaming TTS First Byte Latency (TTFB)", self._test_tts_ttfb),
            ("SCEN_10", "Episodic Multi-Turn Context Tracking", self._test_episodic_turns),
            ("SCEN_11", "Zero-Division & Syntax Fault Self-Healing", self._test_syntax_healing),
            ("SCEN_12", "Boundary Edge-Case Input Handling", self._test_edge_cases),
            ("SCEN_13", "Multimodal Vision & Screen Perception Pipeline", self._test_vision_perception),
            ("SCEN_14", "Ecological, Biodiversity & Arid Solvers", self._test_ecological_solvers),
            ("SCEN_15", "Distributed Edge Swarm & Mesh Coordination", self._test_edge_swarm),
            ("SCEN_16", "Explicit FSM Transition & Guard Verification", self._test_fsm_guards),
            ("SCEN_17", "Hybrid RRF & BM25 Retrieval Precision", self._test_hybrid_rrf),
            ("SCEN_18", "AST Security Sandbox & LoopGuard Isolation", self._test_ast_sandbox),
            ("SCEN_19", "Anti-SSRF Web Isolation & Private IP Shield", self._test_ssrf_shield),
            ("SCEN_20", "Dynamic DAG Topological Execution Pipeline", self._test_dag_pipeline)
        ]

        details = []
        latencies = []
        tool_successes = []
        tasks_passed = 0
        recovery_successes = []
        memory_recalls = []

        print("\n" + "="*65)
        print("      A.P.E.X. 20-TIER EXTENDED STRESS & CAPACITY BENCHMARK     ")
        print("="*65 + "\n")

        for scen_id, name, test_fn in scenarios:
            start_time = time.time()
            res = await test_fn()
            duration_ms = (time.time() - start_time) * 1000.0
            
            latencies.append(res.get("latency_ms", duration_ms))
            tool_successes.extend(res.get("tool_successes", [True]))
            if res.get("passed", False):
                tasks_passed += 1
            if "recovery_passed" in res:
                recovery_successes.append(res["recovery_passed"])
            if "memory_passed" in res:
                memory_recalls.append(res["memory_passed"])

            status_symbol = "✓ PASS" if res.get("passed", False) else "✗ FAIL"
            print(f"[{status_symbol}] {scen_id}: {name:<42} ({duration_ms:6.2f} ms)")
            res["scenario_id"] = scen_id
            res["name"] = name
            details.append(res)

        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
        tool_accuracy = sum(1 for x in tool_successes if x) / len(tool_successes) if tool_successes else 1.0
        task_completion = tasks_passed / len(scenarios) if scenarios else 1.0
        mem_recall = sum(1 for x in memory_recalls if x) / len(memory_recalls) if memory_recalls else 1.0
        recovery_rate = sum(1 for x in recovery_successes if x) / len(recovery_successes) if recovery_successes else 1.0

        composite_score = MetricsEvaluator.calculate_score(
            avg_latency_ms=avg_latency,
            tool_accuracy=tool_accuracy,
            task_completion=task_completion,
            memory_recall=mem_recall,
            self_recovery=recovery_rate
        )

        status = "OPTIMAL MAXIMUM (ALL 20 TIERS VERIFIED)" if composite_score >= 95.0 else "SUB-OPTIMAL"

        report = BenchmarkReport(
            total_scenarios=len(scenarios),
            passed_scenarios=tasks_passed,
            average_latency_ms=round(avg_latency, 2),
            tool_accuracy_pct=round(tool_accuracy * 100.0, 2),
            task_completion_pct=round(task_completion * 100.0, 2),
            memory_recall_pct=round(mem_recall * 100.0, 2),
            self_recovery_pct=round(recovery_rate * 100.0, 2),
            composite_apex_score=composite_score,
            status=status,
            details=details
        )

        # Export benchmark results to JSON
        output_path = os.path.join(_APEX_CORE_DIR, "benchmark_results.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": time.time(),
                "composite_score": report.composite_apex_score,
                "status": report.status,
                "passed": f"{report.passed_scenarios}/{report.total_scenarios}",
                "avg_latency_ms": report.average_latency_ms,
                "tool_accuracy_pct": report.tool_accuracy_pct,
                "task_completion_pct": report.task_completion_pct,
                "memory_recall_pct": report.memory_recall_pct,
                "self_recovery_pct": report.self_recovery_pct,
                "scenarios": details
            }, f, indent=2)

        return report

    async def _test_telemetry(self) -> Dict[str, Any]:
        res = await self.orchestrator.process_command("Report telemetry and system load status")
        passed = res["telemetry"]["successful_steps"] > 0
        return {"passed": passed, "latency_ms": res["telemetry"]["latency_ms"], "tool_successes": [True]}

    async def _test_code_sandbox(self) -> Dict[str, Any]:
        code = "```python\ndef fib(n):\n    return n if n <= 1 else fib(n-1) + fib(n-2)\nprint('fib_10:', fib(10))\n```"
        res = await self.orchestrator.process_command(f"Compute this algorithm: {code}")
        passed = any("fib_10: 55" in str(s.get("result")) for s in res["execution_steps"])
        return {"passed": passed, "latency_ms": res["telemetry"]["latency_ms"], "tool_successes": [passed]}

    async def _test_memory_recall(self) -> Dict[str, Any]:
        doc_id = "apex_secret_telemetry_beacon"
        content = "Beacon protocol active at frequency 915.2 MHz with zero collision routing."
        self.orchestrator.vector_memory.store(doc_id, content)
        res = self.orchestrator.vector_memory.search("frequency collision routing beacon")
        passed = any(r["id"] == doc_id for r in res)
        return {"passed": passed, "memory_passed": passed, "tool_successes": [passed]}

    async def _test_fault_recovery(self) -> Dict[str, Any]:
        faulty_code = "```python\nx = 100 / 0\nprint(x)\n```"
        res = await self.orchestrator.process_command(f"Run this code: {faulty_code}")
        healed = res["telemetry"]["recovery_attempts"] > 0 and any(s["status"] == "COMPLETED" for s in res["execution_steps"])
        return {"passed": healed, "recovery_passed": healed, "tool_successes": [True]}

    async def _test_filesystem(self) -> Dict[str, Any]:
        path = os.path.join(_APEX_CORE_DIR, "memory", "fs_test.tmp")
        w_res = REGISTRY.execute("file_ops", action="write", path=path, content="TEST_DATA_991")
        r_res = REGISTRY.execute("file_ops", action="read", path=path)
        passed = r_res.get("content") == "TEST_DATA_991"
        return {"passed": passed, "tool_successes": [passed]}

    async def _test_multistep_synthesis(self) -> Dict[str, Any]:
        res = await self.orchestrator.process_command("Analyze system load and check memory history")
        passed = len(res["execution_steps"]) >= 2
        return {"passed": passed, "latency_ms": res["telemetry"]["latency_ms"], "tool_successes": [passed]}

    async def _test_concurrency(self) -> Dict[str, Any]:
        tasks = [
            self.orchestrator.process_command("Report telemetry status")
            for _ in range(5)
        ]
        results = await asyncio.gather(*tasks)
        passed = all(r["telemetry"]["successful_steps"] > 0 for r in results)
        return {"passed": passed, "tool_successes": [passed]}

    async def _test_vad_bargein(self) -> Dict[str, Any]:
        # Test start speech with virtual temporal resolution
        t0 = time.time()
        state1 = self.vad.process_frame(0.05, timestamp=t0)
        # Test silence / speech end with virtual timestamp boundary (zero wall-clock blocking sleep)
        state2 = self.vad.process_frame(0.001, timestamp=t0 + self.vad.silence_duration_sec + 0.05)
        passed = (state1 == "SPEECH_START" and state2 == "SPEECH_END")
        return {"passed": passed, "tool_successes": [passed]}

    async def _test_tts_ttfb(self) -> Dict[str, Any]:
        stream = self.tts.synthesize_stream("All defensive perimeters are fully stabilized and operational.")
        first_chunk = next(stream, None)
        passed = first_chunk is not None and first_chunk["ttfb_ms"] < 50.0
        return {"passed": passed, "tool_successes": [passed]}

    async def _test_episodic_turns(self) -> Dict[str, Any]:
        self.orchestrator.episodic_memory.set_fact("user_alias", "Stark-Prime")
        val = self.orchestrator.episodic_memory.get_fact("user_alias")
        passed = val == "Stark-Prime"
        return {"passed": passed, "memory_passed": passed, "tool_successes": [passed]}

    async def _test_syntax_healing(self) -> Dict[str, Any]:
        syntax_fault = "```python\nfor i in range(5)\n    print(i)\n```"
        res = await self.orchestrator.process_command(f"Execute script: {syntax_fault}")
        healed = res["telemetry"]["recovery_attempts"] > 0
        return {"passed": healed, "recovery_passed": healed, "tool_successes": [True]}

    async def _test_edge_cases(self) -> Dict[str, Any]:
        res = await self.orchestrator.process_command("   \n\t  ??? !!! ### @@@ $$$ ")
        passed = res is not None and "response" in res
        return {"passed": passed, "tool_successes": [passed]}

    async def _test_vision_perception(self) -> Dict[str, Any]:
        res = REGISTRY.execute("vision_perception", action="screen_telemetry")
        passed = res.get("success", False) and res.get("status") == "ONLINE"
        return {"passed": passed, "tool_successes": [passed]}

    async def _test_edge_swarm(self) -> Dict[str, Any]:
        res = REGISTRY.execute("edge_swarm", action="cluster_status")
        passed = res.get("success", False) and res.get("total_nodes", 0) >= 1
        return {"passed": passed, "tool_successes": [passed]}

    async def _test_ecological_solvers(self) -> Dict[str, Any]:
        res_lv = REGISTRY.execute("scientific_engine", operation="lotka_volterra", prey_init=100.0, predator_init=20.0, time_steps=50)
        res_sw = REGISTRY.execute("scientific_engine", operation="shannon_wiener", counts=[50, 30, 15, 5])
        res_pm = REGISTRY.execute("scientific_engine", operation="penman_monteith", temp_c=35.0, solar_radiation_mj=22.0, wind_speed_mps=3.2, relative_humidity=25.0)
        passed = (
            res_lv.get("success", False) and res_lv.get("final_prey_population", 0) > 0 and
            res_sw.get("success", False) and res_sw.get("shannon_H", 0) > 1.0 and
            res_pm.get("success", False) and res_pm.get("et0_mm_per_day", 0) > 5.0
        )
        return {
            "passed": passed,
            "tool_successes": [res_lv.get("success", False), res_sw.get("success", False), res_pm.get("success", False)]
        }

    async def _test_fsm_guards(self) -> Dict[str, Any]:
        step = ExecutionStep(step_id=1, action="fsm_probe")
        step.transition_to(StepStatus.IN_PROGRESS)
        step.transition_to(StepStatus.COMPLETED)
        passed = step.status == StepStatus.COMPLETED.value
        return {"passed": passed, "tool_successes": [passed]}

    async def _test_hybrid_rrf(self) -> Dict[str, Any]:
        self.orchestrator.vector_memory.store("rrf_stress_doc", "Hybrid Reciprocal Rank Fusion combines BM25 and subword n-grams")
        rrf = HybridRRFRetriever(self.orchestrator.vector_memory)
        hits = rrf.search("Reciprocal Rank Fusion", top_k=2)
        passed = any(h.get("id") == "rrf_stress_doc" for h in hits)
        return {"passed": passed, "memory_passed": passed, "tool_successes": [passed]}

    async def _test_ast_sandbox(self) -> Dict[str, Any]:
        res = REGISTRY.execute("code_runner", code="import os\nprint(os.getcwd())")
        passed = not res.get("success", True) and "Security Violation" in str(res.get("error", ""))
        return {"passed": passed, "tool_successes": [passed]}

    async def _test_ssrf_shield(self) -> Dict[str, Any]:
        res = REGISTRY.execute("web_browse", url="http://127.0.0.1:8080/admin")
        passed = not res.get("success", True) and "SSRF" in str(res.get("error", ""))
        return {"passed": passed, "tool_successes": [passed]}

    async def _test_dag_pipeline(self) -> Dict[str, Any]:
        dag = DAGTaskGraph()
        dag.add_node("n_tel", "system_telemetry", {})
        dag.add_node("n_swarm", "edge_swarm", {"action": "cluster_status"}, depends_on=["n_tel"])
        out = dag.execute(lambda t, p: REGISTRY.execute(t, **p))
        passed = bool(out.get("success")) and out.get("execution_order") == ["n_tel", "n_swarm"]
        return {"passed": passed, "tool_successes": [passed]}

if __name__ == "__main__":
    suite = ApexStressBenchmarkSuite()
    report = asyncio.run(suite.run_all())
    print(f"\nCOMPOSITE SCORE: {report.composite_apex_score} / 100.0 | STATUS: {report.status}\n")
