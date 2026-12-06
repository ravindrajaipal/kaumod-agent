"""Built-in KAUMOD tool registry.

Keep tool construction centralized here so all runtime entry points share the
same registry and tool instances.
"""

from .base import BaseTool, ToolRegistry
from .code_runner import CodeRunnerTool
from .system_tools import (
    AppLauncherTool,
    DynamicToolSynthesizer,
    EdgeSwarmTool,
    FileOpsTool,
    NotificationTool,
    OSCommandTool,
    ScientificMathEngine,
    SmartHomeTool,
    SystemTelemetryTool,
    VisionPerceptionTool,
    WebBrowseTool,
)

REGISTRY = ToolRegistry()

for _tool_type in (
    CodeRunnerTool,
    OSCommandTool,
    SystemTelemetryTool,
    FileOpsTool,
    WebBrowseTool,
    AppLauncherTool,
    SmartHomeTool,
    NotificationTool,
    ScientificMathEngine,
    DynamicToolSynthesizer,
    VisionPerceptionTool,
    EdgeSwarmTool,
):
    REGISTRY.register(_tool_type())

__all__ = ["BaseTool", "ToolRegistry", "REGISTRY"]
