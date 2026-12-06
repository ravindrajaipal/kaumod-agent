import os
import json
from dataclasses import dataclass, field
from typing import Dict, Any

@dataclass
class BenchmarkTargets:
    max_latency_ms: float = 800.0
    min_task_success_rate: float = 0.95
    min_tool_accuracy: float = 0.98
    min_memory_recall: float = 0.90
    min_self_recovery_rate: float = 0.85

@dataclass
class SystemConfig:
    assistant_name: str = "KAUMOD"
    version: str = "1.0.0"
    mark: str = "Release 1.0"
    codename: str = "Kaumod"
    debug_mode: bool = False
    workspace_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_level: str = "INFO"
    targets: BenchmarkTargets = field(default_factory=BenchmarkTargets)
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        v_path = os.path.join(self.workspace_root, "version.json")
        if os.path.exists(v_path):
            try:
                with open(v_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    curr = data.get("current", {})
                    if curr:
                        self.version = curr.get("version", self.version)
                        self.mark = curr.get("mark", self.mark)
                        self.codename = curr.get("codename", self.codename)
                        self.assistant_name = f"KAUMOD v{self.version} ({self.codename})"
            except Exception:
                pass

CONFIG = SystemConfig()
