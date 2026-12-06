import time
import json
_COMPACT_JSON_ENCODER = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
import os
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Set


class StepStatus(str, Enum):
    """Explicit Finite State Machine states for ExecutionStep lifecycle."""
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


VALID_STEP_TRANSITIONS: Dict[StepStatus, Set[StepStatus]] = {
    StepStatus.PENDING: {StepStatus.IN_PROGRESS, StepStatus.COMPLETED, StepStatus.FAILED},
    StepStatus.IN_PROGRESS: {StepStatus.COMPLETED, StepStatus.FAILED},
    StepStatus.COMPLETED: set(),
    StepStatus.FAILED: {StepStatus.IN_PROGRESS, StepStatus.COMPLETED},
}
_VALID_STEP_STR_TRANSITIONS: Dict[str, frozenset] = {
    k.value: frozenset(v.value for v in vs) for k, vs in VALID_STEP_TRANSITIONS.items()
}
_VALID_STEP_STATUS_SET: frozenset = frozenset(_VALID_STEP_STR_TRANSITIONS.keys())
_VALID_STEP_TRANSITION_PAIRS: frozenset = frozenset(
    (k, t)
    for k, vs in _VALID_STEP_STR_TRANSITIONS.items()
    for t in (vs | {k})
)


@dataclass(slots=True)
class ExecutionStep:
    step_id: int
    action: str
    status: str = StepStatus.PENDING.value  # PENDING, IN_PROGRESS, COMPLETED, FAILED
    result: Optional[Any] = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0

    def transition_to(self, next_status: Any, result: Optional[Any] = None, error: Optional[str] = None) -> str:
        """Validates and executes an explicit FSM state transition for this step."""
        target = next_status._value_ if type(next_status) is StepStatus else str(next_status)
        curr = self.status
        if (curr, target) not in _VALID_STEP_TRANSITION_PAIRS:
            if target not in _VALID_STEP_STATUS_SET:
                raise ValueError(f"Invalid ExecutionStep target status: {target}")
            if curr not in _VALID_STEP_STR_TRANSITIONS:
                if target not in _VALID_STEP_STR_TRANSITIONS["PENDING"]:
                    raise ValueError(f"Invalid ExecutionStep state transition: PENDING -> {target}")
            else:
                raise ValueError(f"Invalid ExecutionStep state transition: {curr} -> {target}")
        self.status = target
        if result is not None:
            self.result = result
        if error is not None:
            self.error = error
        return target


@dataclass
class RuntimeState:
    session_id: str = "default_session"
    current_intent: Optional[str] = None
    active_plan: List[ExecutionStep] = field(default_factory=list)
    variables: Dict[str, Any] = field(default_factory=dict)
    conversation_turns: int = 0
    start_time: float = field(default_factory=time.time)
    last_action_time: float = field(default_factory=time.time)
    _checkpoint_sig: Dict[str, tuple] = field(default_factory=dict, repr=False)
    _loaded_checkpoint_sig: Dict[str, tuple] = field(default_factory=dict, repr=False)
    _checkpoint_fp: Dict[str, tuple] = field(default_factory=dict, repr=False)

    def add_step(self, action: str) -> ExecutionStep:
        step = ExecutionStep(
            step_id=len(self.active_plan) + 1,
            action=action,
            status="PENDING"
        )
        self.active_plan.append(step)
        return step

    def reset_plan(self):
        self.active_plan.clear()
        self.current_intent = None

    def save_checkpoint(self, path: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "state_checkpoint.json")) -> bool:
        fp = None
        if not self.variables:
            fp = (
                self.session_id,
                self.current_intent,
                self.conversation_turns,
                tuple((s.step_id, s.action, s.status, s.error, s.execution_time_ms) for s in self.active_plan),
            )
            try:
                st_cur = os.stat(path)
                if self._checkpoint_fp.get(path) == (fp, st_cur.st_mtime_ns, st_cur.st_size):
                    return True
            except OSError:
                pass
        else:
            self._checkpoint_fp.pop(path, None)
        data = {
            "session_id": self.session_id,
            "current_intent": self.current_intent,
            "conversation_turns": self.conversation_turns,
            "variables": self.variables,
            "active_plan": [
                {
                    "step_id": s.step_id,
                    "action": s.action,
                    "status": s.status,
                    "error": s.error,
                    "execution_time_ms": s.execution_time_ms
                }
                for s in self.active_plan
            ]
        }
        tmp_path = f"{path}.tmp"
        try:
            serialized = _COMPACT_JSON_ENCODER.encode(data)
            try:
                st_cur = os.stat(path)
                if self._checkpoint_sig.get(path) == (serialized, st_cur.st_mtime_ns, st_cur.st_size):
                    if fp is not None:
                        self._checkpoint_fp[path] = (fp, st_cur.st_mtime_ns, st_cur.st_size)
                    return True
            except OSError:
                pass
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(serialized)
            os.replace(tmp_path, path)
            try:
                st_new = os.stat(path)
                sig = (st_new.st_mtime_ns, st_new.st_size)
                self._checkpoint_sig[path] = (serialized, sig[0], sig[1])
                self._loaded_checkpoint_sig[path] = sig
                if fp is not None:
                    self._checkpoint_fp[path] = (fp, sig[0], sig[1])
            except OSError:
                pass
            return True
        except Exception:
            if os.path.exists(tmp_path):
                try: os.remove(tmp_path)
                except Exception: pass
            return False

    def load_checkpoint(self, path: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "state_checkpoint.json")) -> bool:
        try:
            st_cur = os.stat(path)
        except OSError:
            return False
        sig = (st_cur.st_mtime_ns, st_cur.st_size)
        if self._loaded_checkpoint_sig.get(path) == sig:
            return True
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.session_id = data.get("session_id", "default_session")
            self.current_intent = data.get("current_intent")
            self.conversation_turns = data.get("conversation_turns", 0)
            self.variables = data.get("variables", {})
            self.active_plan = [
                ExecutionStep(
                    step_id=s["step_id"],
                    action=s["action"],
                    status=s["status"],
                    error=s.get("error"),
                    execution_time_ms=s.get("execution_time_ms", 0.0)
                )
                for s in data.get("active_plan", [])
            ]
            self._loaded_checkpoint_sig[path] = sig
            return True
        except Exception:
            return False

    def _count_completed_steps(self) -> int:
        completed = 0
        for s in self.active_plan:
            if s.status == "COMPLETED":
                completed += 1
        return completed

    def get_summary(self) -> Dict[str, Any]:
        uptime_sec = time.time() - self.start_time
        return {
            "session_id": self.session_id,
            "current_intent": self.current_intent,
            "conversation_turns": self.conversation_turns,
            "uptime_seconds": round(uptime_sec, 2),
            "active_plan_steps": len(self.active_plan),
            "completed_steps": self._count_completed_steps(),
            "variables_count": len(self.variables)
        }


GLOBAL_STATE = RuntimeState()
