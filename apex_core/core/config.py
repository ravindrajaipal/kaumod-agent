"""Runtime configuration and writable workspace discovery for KAUMOD."""

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict

_PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROJECT_ROOT = os.path.dirname(_PACKAGE_ROOT)


def _user_data_root():
    """Return the conventional per-user application data directory."""
    if os.name == "nt":
        base = os.getenv("LOCALAPPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Local"
        )
    elif os.sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Application Support")
    else:
        base = os.getenv("XDG_DATA_HOME") or os.path.join(
            os.path.expanduser("~"), ".local", "share"
        )
    return os.path.join(os.path.abspath(os.path.expanduser(base)), "kaumod")


def _default_workspace_root(package_root=None):
    """Use the source checkout for development and a user-writable path in wheels."""
    override = os.getenv("APEX_WORKSPACE_ROOT")
    if override:
        return os.path.abspath(os.path.expanduser(override))

    package_root = os.path.realpath(package_root or _PACKAGE_ROOT)
    project_root = os.path.dirname(package_root)
    if os.path.isfile(os.path.join(project_root, "pyproject.toml")):
        return project_root
    return _user_data_root()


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
    workspace_root: str = field(default_factory=_default_workspace_root)
    log_level: str = "INFO"
    targets: BenchmarkTargets = field(default_factory=BenchmarkTargets)
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.workspace_root = os.path.abspath(os.path.expanduser(self.workspace_root))
        # The packaged version manifest belongs to the installed module, not the
        # writable user workspace. This keeps CLI metadata correct in wheel installs.
        version_paths = (
            os.path.join(_PACKAGE_ROOT, "version.json"),
            os.path.join(_PROJECT_ROOT, "version.json"),
            os.path.join(self.workspace_root, "version.json"),
        )
        for version_path in version_paths:
            if not os.path.isfile(version_path):
                continue
            try:
                with open(version_path, "r", encoding="utf-8") as file_obj:
                    data = json.load(file_obj)
                current = data.get("current", {})
                if current:
                    self.version = current.get("version", self.version)
                    self.mark = current.get("mark", self.mark)
                    self.codename = current.get("codename", self.codename)
                    self.assistant_name = f"KAUMOD v{self.version} ({self.codename})"
                    break
            except (OSError, ValueError, TypeError, AttributeError):
                continue


CONFIG = SystemConfig()
