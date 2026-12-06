"""Metrics evaluation and benchmark reporting for A.P.E.X. Core."""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class BenchmarkReport:
    """Structured report produced by A.P.E.X. benchmark and stress test suites."""
    total_scenarios: int
    passed_scenarios: int
    average_latency_ms: float
    tool_accuracy_pct: float
    task_completion_pct: float
    memory_recall_pct: float
    self_recovery_pct: float
    composite_apex_score: float
    status: str
    details: List[Dict[str, Any]] = field(default_factory=list)


class MetricsEvaluator:
    """Computes composite A.P.E.X. performance scores from latency and accuracy metrics."""

    @staticmethod
    def calculate_score(
        avg_latency_ms: float,
        tool_accuracy: float,
        task_completion: float,
        memory_recall: float,
        self_recovery: float,
    ) -> float:
        """Calculate a 0-100 composite score across latency, accuracy, completion, recall, and recovery."""
        # Latency component (100% if <= 800 ms, degrades linearly down to 0 at 5000 ms)
        if avg_latency_ms <= 800.0:
            latency_score = 1.0
        elif avg_latency_ms >= 5000.0:
            latency_score = 0.0
        else:
            latency_score = max(0.0, 1.0 - (avg_latency_ms - 800.0) / 4200.0)

        weighted = (
            0.20 * latency_score
            + 0.25 * max(0.0, min(1.0, float(tool_accuracy)))
            + 0.25 * max(0.0, min(1.0, float(task_completion)))
            + 0.15 * max(0.0, min(1.0, float(memory_recall)))
            + 0.15 * max(0.0, min(1.0, float(self_recovery)))
        )
        return round(weighted * 100.0, 2)
