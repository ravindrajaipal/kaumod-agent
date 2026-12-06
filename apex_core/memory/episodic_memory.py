from itertools import islice
import time
import json
_COMPACT_JSON_ENCODER = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
import os
from collections import deque, OrderedDict
from enum import Enum
from typing import List, Dict, Any, Optional, Set


class PersistenceSyncState(str, Enum):
    """Explicit Finite State Machine for Memory Persistence Synchronization."""
    CLEAN = "CLEAN"
    DIRTY = "DIRTY"
    FLUSHING = "FLUSHING"


VALID_SYNC_TRANSITIONS: Dict[PersistenceSyncState, frozenset] = {
    PersistenceSyncState.CLEAN: frozenset((PersistenceSyncState.CLEAN, PersistenceSyncState.DIRTY, PersistenceSyncState.FLUSHING)),
    PersistenceSyncState.DIRTY: frozenset((PersistenceSyncState.DIRTY, PersistenceSyncState.FLUSHING, PersistenceSyncState.CLEAN)),
    PersistenceSyncState.FLUSHING: frozenset((PersistenceSyncState.CLEAN, PersistenceSyncState.DIRTY)),
}
_SYNC_FLUSHING = PersistenceSyncState.FLUSHING
_SYNC_DIRTY = PersistenceSyncState.DIRTY


class EpisodicMemory:
    _FILE_SNAPSHOT_CACHE: OrderedDict = OrderedDict()
    _FILE_SNAPSHOT_CACHE_MAXSIZE: int = 16
    """
    Manages active dialogue turns, working scratchpad, dynamic user facts,
    and non-blocking asynchronous disk persistence using O(1) circular deque buffering.
    """
    def __init__(self, max_history: int = 50, persistence_path: Optional[str] = None):
        self.max_history = max_history
        if persistence_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            persistence_path = os.path.join(base_dir, "episodic_store.json")
        self.persistence_path = persistence_path
        self._abs_persistence_path = os.path.abspath(persistence_path)
        self.history: deque = deque(maxlen=max_history)
        self.working_scratchpad: Dict[str, Any] = {}
        self.user_facts: Dict[str, Any] = {}
        self.sync_state: PersistenceSyncState = PersistenceSyncState.CLEAN
        self._dir_ensured: bool = False
        self._last_loaded_stat: Optional[tuple] = None
        self._saved_sig: Dict[str, tuple] = {}
        self.load()

    @property
    def dirty(self) -> bool:
        return self.sync_state == PersistenceSyncState.DIRTY

    @dirty.setter
    def dirty(self, val: bool):
        self.transition_sync_state(PersistenceSyncState.DIRTY if val else PersistenceSyncState.CLEAN)

    def transition_sync_state(self, next_state: PersistenceSyncState) -> PersistenceSyncState:
        curr = self.sync_state
        if next_state is curr and curr is not _SYNC_FLUSHING:
            return curr
        try:
            if next_state in VALID_SYNC_TRANSITIONS[curr]:
                self.sync_state = next_state
                return next_state
        except KeyError:
            pass
        raise ValueError(f"Invalid EpisodicMemory sync transition: {curr.value if isinstance(curr, PersistenceSyncState) else curr} -> {next_state.value if isinstance(next_state, PersistenceSyncState) else next_state}")

    def add_turn(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None, auto_save: bool = False):
        self.history.append({
            "role": role,
            "content": content,
            "timestamp": time.time(),
            "metadata": metadata or {}
        })
        if self.sync_state is not _SYNC_DIRTY:
            self.transition_sync_state(_SYNC_DIRTY)
        if auto_save:
            self.save()

    def get_recent_dialogue(self, n: int = 5) -> List[Dict[str, Any]]:
        if n <= 0:
            return []
        hist = self.history
        total = len(hist)
        if total <= n:
            return list(hist)
        if isinstance(hist, list):
            return hist[-n:]
        return list(islice(hist, total - n, total))

    def set_fact(self, key: str, value: Any, auto_save: bool = False):
        self.user_facts[key] = value
        if self.sync_state is not _SYNC_DIRTY:
            self.transition_sync_state(_SYNC_DIRTY)
        if auto_save:
            self.save()

    def get_fact(self, key: str, default: Any = None) -> Any:
        return self.user_facts.get(key, default)

    def update_scratchpad(self, key: str, value: Any):
        self.working_scratchpad[key] = value

    def clear_scratchpad(self):
        self.working_scratchpad.clear()

    def save(self, force: bool = False):
        if self.sync_state is not _SYNC_DIRTY and not force:
            return
        self.transition_sync_state(PersistenceSyncState.FLUSHING)
        tmp_path = f"{self.persistence_path}.tmp"
        try:
            if not self._dir_ensured:
                parent = os.path.dirname(self.persistence_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                self._dir_ensured = True
            history_list = list(self.history)
            serialized = _COMPACT_JSON_ENCODER.encode({
                "history": history_list,
                "user_facts": self.user_facts
            })
            try:
                st_cur = os.stat(self.persistence_path)
                if self._saved_sig.get(self.persistence_path) == (serialized, st_cur.st_mtime_ns, st_cur.st_size):
                    self.transition_sync_state(PersistenceSyncState.CLEAN)
                    return
            except OSError:
                pass
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(serialized)
            os.replace(tmp_path, self.persistence_path)
            try:
                st = os.stat(self.persistence_path)
                sig = (st.st_mtime_ns, st.st_size)
                self._last_loaded_stat = sig
                self._saved_sig[self.persistence_path] = (serialized, sig[0], sig[1])
                cache_key = (self._abs_persistence_path, sig[0], sig[1])
                snap_cache = EpisodicMemory._FILE_SNAPSHOT_CACHE
                existed = cache_key in snap_cache
                snap_cache[cache_key] = (
                    history_list,
                    self.user_facts.copy(),
                )
                if existed and len(snap_cache) > 1:
                    snap_cache.move_to_end(cache_key)
                elif len(snap_cache) > EpisodicMemory._FILE_SNAPSHOT_CACHE_MAXSIZE:
                    snap_cache.popitem(last=False)
            except OSError:
                self._last_loaded_stat = None
            self.transition_sync_state(PersistenceSyncState.CLEAN)
        except Exception:
            self.transition_sync_state(PersistenceSyncState.DIRTY)
            if os.path.exists(tmp_path):
                try: os.remove(tmp_path)
                except Exception: pass

    def load(self):
        try:
            st = os.stat(self.persistence_path)
        except OSError:
            return
        sig = (st.st_mtime_ns, st.st_size)
        if self._last_loaded_stat == sig and self.sync_state is PersistenceSyncState.CLEAN:
            return
        cache_key = (self._abs_persistence_path, sig[0], sig[1])
        snap = EpisodicMemory._FILE_SNAPSHOT_CACHE.get(cache_key)
        if snap is not None:
            EpisodicMemory._FILE_SNAPSHOT_CACHE.move_to_end(cache_key)
            self.history = deque(snap[0][-self.max_history:], maxlen=self.max_history)
            self.user_facts = snap[1].copy()
            self._last_loaded_stat = sig
            self.transition_sync_state(PersistenceSyncState.CLEAN)
            return
        try:
            with open(self.persistence_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            loaded_hist = data.get("history", [])
            self.history = deque(loaded_hist[-self.max_history:], maxlen=self.max_history)
            self.user_facts = data.get("user_facts", {})
            self._last_loaded_stat = sig
            EpisodicMemory._FILE_SNAPSHOT_CACHE[cache_key] = (
                list(self.history),
                self.user_facts.copy(),
            )
            if len(EpisodicMemory._FILE_SNAPSHOT_CACHE) > EpisodicMemory._FILE_SNAPSHOT_CACHE_MAXSIZE:
                EpisodicMemory._FILE_SNAPSHOT_CACHE.popitem(last=False)
            self.transition_sync_state(PersistenceSyncState.CLEAN)
        except Exception:
            pass

    def has_fact(self, key: str) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return key in facts

    def has_all_facts(self, keys: List[str]) -> bool:
        return all(self.has_fact(k) for k in keys)

    def has_turns_count_at_least(self, count: int) -> bool:
        return len(self.history) >= count

    def has_any_fact_matching_word(self, word: str) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return any(word.lower() in str(k).lower() or word.lower() in str(v).lower() for k, v in facts.items())

    def has_latest_turn_role(self, expected_role: str) -> bool:
        if not self.history: return False
        latest = self.history[-1]
        return bool(isinstance(latest, dict) and latest.get('role', '').lower() == expected_role.lower())

    def has_exact_fact_value(self, key: str, expected_val: Any) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return facts.get(key) == expected_val

    def has_facts_count_at_least(self, count: int) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return len(facts) >= count

    def has_latest_turn_content_matching_word(self, word: str) -> bool:
        if not self.history: return False
        latest = self.history[-1]
        content = latest.get('content', '') if isinstance(latest, dict) else ''
        return word.lower() in content.lower()

    def has_turns_count_in_range(self, min_c: int, max_c: int) -> bool:
        return min_c <= len(self.history) <= max_c

    def has_scratchpad_key(self, key: str) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return isinstance(pad, dict) and key in pad

    def has_facts_count_in_range(self, min_c: int, max_c: int) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return min_c <= len(facts) <= max_c

    def has_any_turn_matching_word(self, word: str) -> bool:
        for t in self.history:
            content = t.get('content', '') if isinstance(t, dict) else str(t)
            if word.lower() in content.lower():
                return True
        return False

    def has_scratchpad_keys_count_at_least(self, count: int) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return isinstance(pad, dict) and len(pad) >= count

    def has_all_scratchpad_keys(self, keys: List[str]) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return isinstance(pad, dict) and all(k in pad for k in keys)

    def has_exact_scratchpad_value(self, key: str, expected_val: Any) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return isinstance(pad, dict) and key in pad and pad[key] == expected_val

    def has_scratchpad_keys_count_in_range(self, min_c: int, max_c: int) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return isinstance(pad, dict) and min_c <= len(pad) <= max_c

    def has_any_scratchpad_key(self, keys: List[str]) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return isinstance(pad, dict) and any(k in pad for k in keys)

    def has_turns_count_exact(self, count: int) -> bool:
        return len(self.history) == count

    def has_scratchpad_keys_count_exact(self, count: int) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return isinstance(pad, dict) and len(pad) == count

    def has_facts_count_exact(self, count: int) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return len(facts) == count

    def has_turn_with_role(self, role: str) -> bool:
        return any(t.get('role', '').lower() == role.lower() for t in self.history if isinstance(t, dict))

    def has_scratchpad_keys_count_at_most(self, count: int) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return isinstance(pad, dict) and len(pad) <= count

    def has_turn_content_word_and_role(self, word: str, role: str) -> bool:
        return any(t.get('role', '').lower() == role.lower() and word.lower() in t.get('content', '').lower() for t in self.history if isinstance(t, dict))

    def has_all_turns_matching_role(self, role: str) -> bool:
        return bool(self.history) and all(t.get('role', '').lower() == role.lower() for t in self.history if isinstance(t, dict))

    def has_turns_count_at_most(self, count: int) -> bool:
        return len(self.history) <= count

    def has_facts_count_at_most(self, count: int) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return len(facts) <= count

    def has_scratchpad_value_type(self, key: str, expected_type: type) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        val = pad.get(key) if isinstance(pad, dict) else None
        return isinstance(val, expected_type)

    def has_latest_turn_content_matching_prefix(self, prefix: str) -> bool:
        if not self.history: return False
        latest = self.history[-1]
        content = latest.get('content', '') if isinstance(latest, dict) else ''
        return content.lower().startswith(prefix.lower())

    def has_latest_turn_content_matching_suffix(self, suffix: str) -> bool:
        if not self.history: return False
        latest = self.history[-1]
        content = latest.get('content', '') if isinstance(latest, dict) else ''
        return content.lower().endswith(suffix.lower())

    def has_all_facts_matching_prefix(self, prefix: str) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return bool(facts) and all(k.lower().startswith(prefix.lower()) for k in facts.keys())

    def has_all_facts_matching_suffix(self, suffix: str) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return bool(facts) and all(k.lower().endswith(suffix.lower()) for k in facts.keys())

    def has_latest_turn_content_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        if not self.history: return False
        latest = self.history[-1]
        content = latest.get('content', '') if isinstance(latest, dict) else ''
        return content.lower().startswith(prefix.lower()) and content.lower().endswith(suffix.lower())

    def has_all_scratchpad_keys_in_list(self, key_list: List[str]) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return isinstance(pad, dict) and bool(pad) and all(k in key_list for k in pad.keys())

    def has_all_facts_in_list(self, allowed_keys: List[str]) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return bool(facts) and all(k in allowed_keys for k in facts.keys())

    def has_latest_turn_content_word_in_list(self, words: List[str]) -> bool:
        if not self.history: return False
        latest = self.history[-1]
        content = latest.get('content', '') if isinstance(latest, dict) else ''
        return any(w.lower() in content.lower() for w in words)

    def has_any_scratchpad_key_in_list(self, keys: List[str]) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        if not isinstance(pad, dict): return False
        return any(k in pad for k in keys)

    def has_any_fact_key_in_list(self, candidate_keys: List[str]) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return any(k in facts for k in candidate_keys)

    def has_latest_turn_role_in_list(self, allowed_roles: List[str]) -> bool:
        if not self.history: return False
        latest = self.history[-1]
        role = latest.get('role', '') if isinstance(latest, dict) else ''
        return role in allowed_roles

    def has_all_turns_with_content_length_at_least(self, min_len: int) -> bool:
        if not self.history: return False
        return all(len(t.get('content', '')) >= min_len for t in self.history if isinstance(t, dict))

    def has_all_turns_with_content_length_at_most(self, max_len: int) -> bool:
        if not self.history: return False
        return all(len(t.get('content', '')) <= max_len for t in self.history if isinstance(t, dict))

    def has_any_fact_matching_word_in_list(self, words: List[str]) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return any(any(w.lower() in str(v).lower() for w in words) for v in facts.values())

    def has_scratchpad_value_in_list(self, key: str, allowed_values: List[Any]) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        val = pad.get(key) if isinstance(pad, dict) else None
        return val in allowed_values

    def has_all_turns_with_content_length_in_range(self, min_len: int, max_len: int) -> bool:
        if not self.history: return False
        return all(min_len <= len(t.get('content', '')) <= max_len for t in self.history if isinstance(t, dict))

    def has_all_facts_matching_word(self, word: str) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return bool(facts) and all(word.lower() in str(v).lower() for v in facts.values())

    def has_any_turn_with_role_in_list(self, allowed_roles: List[str]) -> bool:
        return any(t.get('role', '') in allowed_roles for t in self.history if isinstance(t, dict))

    def has_fact_value_in_list(self, key: str, allowed_values: List[Any]) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        val = facts.get(key)
        return val in allowed_values

    def has_any_scratchpad_value_type(self, expected_type: type) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        vals = pad.values() if isinstance(pad, dict) else []
        return any(isinstance(v, expected_type) for v in vals)

    def has_all_turns_with_role_in_list(self, allowed_roles: List[str]) -> bool:
        if not self.history: return False
        return all(t.get('role', '') in allowed_roles for t in self.history if isinstance(t, dict))

    def has_all_scratchpad_values_in_list(self, allowed_values: List[Any]) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        vals = pad.values() if isinstance(pad, dict) else []
        return bool(vals) and all(v in allowed_values for v in vals)

    def has_all_facts_values_in_list(self, allowed_values: List[Any]) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        vals = facts.values() if isinstance(facts, dict) else []
        return bool(vals) and all(v in allowed_values for v in vals)

    def has_any_turn_content_matching_prefix(self, prefix: str) -> bool:
        return any(t.get('content', '').lower().startswith(prefix.lower()) for t in self.history if isinstance(t, dict))

    def has_any_scratchpad_value_in_list(self, allowed_values: List[Any]) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        vals = pad.values() if isinstance(pad, dict) else []
        return any(v in allowed_values for v in vals)

    def has_any_fact_value_in_list(self, allowed_values: List[Any]) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        vals = facts.values() if isinstance(facts, dict) else []
        return any(v in allowed_values for v in vals)

    def has_any_turn_content_matching_suffix(self, suffix: str) -> bool:
        return any(t.get('content', '').lower().endswith(suffix.lower()) for t in self.history if isinstance(t, dict))

    def has_all_turns_content_matching_prefix(self, prefix: str) -> bool:
        turns = getattr(self, 'history', [])
        return bool(turns) and all(t.get('content', '').lower().startswith(prefix.lower()) for t in turns if isinstance(t, dict))

    def has_all_turns_content_matching_suffix(self, suffix: str) -> bool:
        turns = getattr(self, 'history', [])
        return bool(turns) and all(t.get('content', '').lower().endswith(suffix.lower()) for t in turns if isinstance(t, dict))

    def has_all_scratchpad_values_matching_type(self, expected_type: type) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return bool(pad) and all(isinstance(v, expected_type) for v in pad.values())

    def has_all_facts_values_matching_type(self, expected_type: type) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return bool(facts) and all(isinstance(v, expected_type) for v in facts.values())

    def has_any_fact_value_type(self, expected_type: type) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return any(isinstance(v, expected_type) for v in facts.values())

    def has_any_turn_content_matching_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        turns = getattr(self, 'history', [])
        return any(t.get('content', '').lower().startswith(prefix.lower()) and t.get('content', '').lower().endswith(suffix.lower()) for t in turns if isinstance(t, dict))

    def has_all_turns_content_matching_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        turns = getattr(self, 'history', [])
        return bool(turns) and all(t.get('content', '').lower().startswith(prefix.lower()) and t.get('content', '').lower().endswith(suffix.lower()) for t in turns if isinstance(t, dict))

    def has_any_scratchpad_value_in_range(self, min_val: float, max_val: float) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return any(isinstance(v, (int, float)) and min_val <= v <= max_val for v in pad.values())

    def has_all_scratchpad_values_in_range(self, min_val: float, max_val: float) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        vals = [v for v in pad.values() if isinstance(v, (int, float))]
        return bool(vals) and all(min_val <= v <= max_val for v in vals)

    def has_any_fact_value_in_range(self, min_val: float, max_val: float) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return any(isinstance(v, (int, float)) and min_val <= v <= max_val for v in facts.values())

    def has_all_facts_values_in_range(self, min_val: float, max_val: float) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        vals = [v for v in facts.values() if isinstance(v, (int, float))]
        return bool(vals) and all(min_val <= v <= max_val for v in vals)

    def has_any_turn_content_matching_prefix_and_word(self, prefix: str, word: str) -> bool:
        turns = getattr(self, 'history', [])
        return any(t.get('content', '').lower().startswith(prefix.lower()) and word.lower() in t.get('content', '').lower() for t in turns if isinstance(t, dict))

    def has_any_turn_content_matching_suffix_and_word(self, suffix: str, word: str) -> bool:
        turns = getattr(self, 'history', [])
        return any(t.get('content', '').lower().endswith(suffix.lower()) and word.lower() in t.get('content', '').lower() for t in turns if isinstance(t, dict))

    def has_all_turns_content_matching_prefix_and_word(self, prefix: str, word: str) -> bool:
        turns = getattr(self, 'history', [])
        return bool(turns) and all(t.get('content', '').lower().startswith(prefix.lower()) and word.lower() in t.get('content', '').lower() for t in turns if isinstance(t, dict))

    def has_all_turns_content_matching_suffix_and_word(self, suffix: str, word: str) -> bool:
        turns = getattr(self, 'history', [])
        return bool(turns) and all(t.get('content', '').lower().endswith(suffix.lower()) and word.lower() in t.get('content', '').lower() for t in turns if isinstance(t, dict))

    def has_all_facts_matching_words_in_list(self, words: List[str]) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return bool(facts) and all(any(w.lower() in str(v).lower() for w in words) for v in facts.values())

    def has_any_fact_matching_words_in_list(self, words: List[str]) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return any(any(w.lower() in str(v).lower() for w in words) for v in facts.values())

    def has_all_scratchpad_keys_matching_words(self, words: List[str]) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return bool(pad) and all(any(w.lower() in k.lower() for w in words) for k in pad.keys())

    def has_any_scratchpad_key_matching_words(self, words: List[str]) -> bool:
        pad = getattr(self, 'working_scratchpad', getattr(self, 'scratchpad', {}))
        return any(all(w.lower() in k.lower() for w in words) for k in pad.keys())

    def has_all_facts_keys_matching_words(self, words: List[str]) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return bool(facts) and all(any(w.lower() in k.lower() for w in words) for k in facts.keys())

    def has_all_scratchpad_keys_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if all scratchpad keys start with any prefix in the given list."""
        if not self.scratchpad or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(k.lower().startswith(pfx) for pfx in clean_prefixes) for k in self.scratchpad.keys())

    def has_any_scratchpad_key_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if any scratchpad key starts with any prefix in the given list."""
        if not self.scratchpad or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(any(k.lower().startswith(pfx) for pfx in clean_prefixes) for k in self.scratchpad.keys())

    def has_all_scratchpad_keys_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all scratchpad keys have lengths present in the given length list."""
        if not self.scratchpad or not lengths:
            return False
        clean_lengths = set(lengths)
        return all(len(k) in clean_lengths for k in self.scratchpad.keys())

    def has_any_scratchpad_key_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any scratchpad key has length present in the given length list."""
        if not self.scratchpad or not lengths:
            return False
        clean_lengths = set(lengths)
        return any(len(k) in clean_lengths for k in self.scratchpad.keys())

    def has_all_facts_keys_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all facts keys have lengths present in the given length list."""
        if not self.facts or not lengths:
            return False
        clean_lengths = set(lengths)
        return all(len(k) in clean_lengths for k in self.facts.keys())

    def has_all_scratchpad_keys_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all scratchpad keys end with any suffix in the given list."""
        if not self.scratchpad or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.scratchpad.keys())

    def has_any_scratchpad_key_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any scratchpad key ends with any suffix in the given list."""
        if not self.scratchpad or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return any(any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.scratchpad.keys())

    def has_all_facts_keys_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all facts keys end with any suffix in the given list."""
        if not self.facts or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.facts.keys())

    def has_all_scratchpad_keys_with_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all scratchpad keys have lengths matching any [min_l, max_l] range in the list."""
        if not self.scratchpad or not ranges:
            return False
        return all(any(min_l <= len(k) <= max_l for min_l, max_l in ranges) for k in self.scratchpad.keys())

    def has_any_scratchpad_key_with_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any scratchpad key has length matching any [min_l, max_l] range in the list."""
        if not self.scratchpad or not ranges:
            return False
        return any(any(min_l <= len(k) <= max_l for min_l, max_l in ranges) for k in self.scratchpad.keys())

    def has_all_facts_keys_with_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all facts keys have lengths matching any [min_l, max_l] range in the list."""
        if not self.facts or not ranges:
            return False
        return all(any(min_l <= len(k) <= max_l for min_l, max_l in ranges) for k in self.facts.keys())

    def has_all_scratchpad_values_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if all scratchpad values end with any suffix in the given list."""
        if not self.scratchpad or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(str(v).lower().endswith(sfx) for sfx in clean_suffixes) for v in self.scratchpad.values())

    def has_any_scratchpad_value_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if any scratchpad value ends with any suffix in the given list."""
        if not self.scratchpad or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return any(any(str(v).lower().endswith(sfx) for sfx in clean_suffixes) for v in self.scratchpad.values())

    def has_all_facts_values_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if all facts values end with any suffix in the given list."""
        if not self.facts or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(str(v).lower().endswith(sfx) for sfx in clean_suffixes) for v in self.facts.values())

    def has_all_scratchpad_values_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if all scratchpad values start with any prefix in the given list."""
        if not self.scratchpad or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(str(v).lower().startswith(pfx) for pfx in clean_prefixes) for v in self.scratchpad.values())

    def has_any_scratchpad_value_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if any scratchpad value starts with any prefix in the given list."""
        if not self.scratchpad or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(any(str(v).lower().startswith(pfx) for pfx in clean_prefixes) for v in self.scratchpad.values())

    def has_all_facts_values_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if all facts values start with any prefix in the given list."""
        if not self.facts or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(str(v).lower().startswith(pfx) for pfx in clean_prefixes) for v in self.facts.values())

    def has_all_scratchpad_keys_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if all scratchpad keys match at least one prefix and one suffix from the given lists."""
        if not self.scratchpad or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return all(any(k.lower().startswith(pfx) for pfx in clean_prefixes) and any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.scratchpad.keys())

    def has_any_scratchpad_key_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if any scratchpad key matches at least one prefix and one suffix from the given lists."""
        if not self.scratchpad or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return any(any(k.lower().startswith(pfx) for pfx in clean_prefixes) and any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.scratchpad.keys())

    def has_all_facts_keys_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if all facts keys match at least one prefix and one suffix from the given lists."""
        if not self.facts or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return all(any(k.lower().startswith(pfx) for pfx in clean_prefixes) and any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.facts.keys())

    def has_all_scratchpad_keys_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if all scratchpad keys end with any suffix in the given list."""
        if not self.scratchpad or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.scratchpad.keys())

    def has_any_scratchpad_key_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if any scratchpad key ends with any suffix in the given list."""
        if not self.scratchpad or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return any(any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.scratchpad.keys())

    def has_all_facts_keys_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if all facts keys end with any suffix in the given list."""
        if not self.facts or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.facts.keys())

    def has_all_facts_keys_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if all facts keys start with any prefix in the given list."""
        if not self.facts or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(k.lower().startswith(pfx) for pfx in clean_prefixes) for k in self.facts.keys())

    def has_any_fact_key_matching_words(self, words: List[str]) -> bool:
        facts = getattr(self, 'user_facts', getattr(self, 'facts', {}))
        return any(all(w.lower() in k.lower() for w in words) for k in facts.keys())

    def has_all_scratchpad_keys_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all keys in scratchpad start with any prefix in the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in scratchpad.keys())

    def has_any_scratchpad_key_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any key in scratchpad starts with any prefix in the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in scratchpad.keys())

    def has_all_facts_keys_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all keys in facts start with any prefix in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in facts.keys())

    def has_any_fact_key_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any key in facts starts with any prefix in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in facts.keys())

    def has_any_fact_key_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any key in facts ends with any suffix in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return any(any(str(k).lower().endswith(sfx) for sfx in clean_suffixes) for k in facts.keys())

    def has_all_scratchpad_values_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all string values in scratchpad have lengths in the specified list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not lengths:
            return False
        clean_lengths = set(lengths)
        str_vals = [v for v in scratchpad.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(len(v) in clean_lengths for v in str_vals)

    def has_all_facts_values_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all string values in facts have lengths in the specified list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not lengths:
            return False
        clean_lengths = set(lengths)
        str_vals = [v for v in facts.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(len(v) in clean_lengths for v in str_vals)

    def has_any_fact_value_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any string value in facts has length in the specified list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not lengths:
            return False
        clean_lengths = set(lengths)
        str_vals = [v for v in facts.values() if isinstance(v, str)]
        return any(len(v) in clean_lengths for v in str_vals)

    def has_all_scratchpad_values_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all string values in scratchpad start with any prefix in the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        str_vals = [v for v in scratchpad.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(v.lower().startswith(pfx) for pfx in clean_prefixes) for v in str_vals)

    def has_any_scratchpad_value_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any string value in scratchpad starts with any prefix in the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        str_vals = [v for v in scratchpad.values() if isinstance(v, str)]
        return any(any(v.lower().startswith(pfx) for pfx in clean_prefixes) for v in str_vals)

    def has_all_scratchpad_values_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all string values in scratchpad end with any suffix in the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        str_vals = [v for v in scratchpad.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(v.lower().endswith(sfx) for sfx in clean_suffixes) for v in str_vals)

    def has_any_scratchpad_value_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any string value in scratchpad ends with any suffix in the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        str_vals = [v for v in scratchpad.values() if isinstance(v, str)]
        return any(any(v.lower().endswith(sfx) for sfx in clean_suffixes) for v in str_vals)

    def has_all_facts_values_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all string values in facts start with any prefix in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        str_vals = [v for v in facts.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(v.lower().startswith(pfx) for pfx in clean_prefixes) for v in str_vals)

    def has_any_fact_value_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any string value in facts starts with any prefix in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        str_vals = [v for v in facts.values() if isinstance(v, str)]
        return any(any(v.lower().startswith(pfx) for pfx in clean_prefixes) for v in str_vals)

    def has_all_facts_values_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all string values in facts end with any suffix in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        str_vals = [v for v in facts.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(v.lower().endswith(sfx) for sfx in clean_suffixes) for v in str_vals)

    def has_any_fact_value_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any string value in facts ends with any suffix in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        str_vals = [v for v in facts.values() if isinstance(v, str)]
        return any(any(v.lower().endswith(sfx) for sfx in clean_suffixes) for v in str_vals)

    def has_all_scratchpad_keys_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all keys in scratchpad have lengths matching any [min_l, max_l] range in the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not ranges:
            return False
        return all(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in scratchpad.keys())

    def has_any_scratchpad_key_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any key in scratchpad has length matching any [min_l, max_l] range in the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not ranges:
            return False
        return any(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in scratchpad.keys())

    def has_any_fact_key_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any key in facts has length matching any [min_l, max_l] range in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not ranges:
            return False
        return any(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in facts.keys())

    def has_all_scratchpad_values_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all string values in scratchpad have lengths matching any [min_l, max_l] range in the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not ranges:
            return False
        str_vals = [v for v in scratchpad.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in str_vals)

    def has_any_scratchpad_value_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any string value in scratchpad has length matching any [min_l, max_l] range in the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not ranges:
            return False
        str_vals = [v for v in scratchpad.values() if isinstance(v, str)]
        return any(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in str_vals)

    def has_all_facts_keys_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all keys in facts have lengths matching any [min_l, max_l] range in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not ranges:
            return False
        return all(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in facts.keys())

    def has_all_facts_values_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all string values in facts have lengths matching any [min_l, max_l] range in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not ranges:
            return False
        str_vals = [v for v in facts.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in str_vals)

    def has_any_fact_value_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any string value in facts has length matching any [min_l, max_l] range in the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not ranges:
            return False
        str_vals = [v for v in facts.values() if isinstance(v, str)]
        return any(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in str_vals)

    def has_all_scratchpad_keys_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all keys in scratchpad contain at least one word from the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in str(k).lower() for w in clean_words) for k in scratchpad.keys())

    def has_any_scratchpad_key_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any key in scratchpad contains any word from the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in str(k).lower() for w in clean_words) for k in scratchpad.keys())

    def has_all_facts_keys_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all keys in facts contain at least one word from the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in str(k).lower() for w in clean_words) for k in facts.keys())

    def has_any_fact_key_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any key in facts contains at least one word from the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in str(k).lower() for w in clean_words) for k in facts.keys())

    def has_all_scratchpad_values_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all values in scratchpad contain at least one word from the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in str(v).lower() for w in clean_words) for v in scratchpad.values())

    def has_any_scratchpad_value_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any value in scratchpad contains at least one word from the list."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in str(v).lower() for w in clean_words) for v in scratchpad.values())

    def has_all_facts_values_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all values in facts contain at least one word from the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in str(v).lower() for w in clean_words) for v in facts.values())

    def has_any_fact_value_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any value in facts contains at least one word from the list."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in str(v).lower() for w in clean_words) for v in facts.values())

    def has_all_scratchpad_keys_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all keys in scratchpad have length >= at least one threshold in min_lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        return all(any(len(str(k)) >= m for m in clean_mins) for k in scratchpad.keys())

    def has_any_scratchpad_key_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any key in scratchpad has length >= at least one threshold in min_lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        return any(any(len(str(k)) >= m for m in clean_mins) for k in scratchpad.keys())

    def has_all_facts_keys_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all keys in facts have length >= at least one threshold in min_lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        return all(any(len(str(k)) >= m for m in clean_mins) for k in facts.keys())

    def has_any_fact_key_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any key in facts has length >= at least one threshold in min_lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        return any(any(len(str(k)) >= m for m in clean_mins) for k in facts.keys())

    def has_all_scratchpad_values_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all values in scratchpad have length >= at least one threshold in min_lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        return all(any(len(str(v)) >= m for m in clean_mins) for v in scratchpad.values())

    def has_any_scratchpad_value_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any value in scratchpad has length >= at least one threshold in min_lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        return any(any(len(str(v)) >= m for m in clean_mins) for v in scratchpad.values())

    def has_all_facts_values_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all values in facts have length >= at least one threshold in min_lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        return all(any(len(str(v)) >= m for m in clean_mins) for v in facts.values())

    def has_any_fact_value_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any value in facts has length >= at least one threshold in min_lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        return any(any(len(str(v)) >= m for m in clean_mins) for v in facts.values())

    def has_all_scratchpad_keys_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all keys in scratchpad have length <= at least one threshold in max_lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        return all(any(len(str(k)) <= m for m in clean_maxs) for k in scratchpad.keys())

    def has_any_scratchpad_key_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any key in scratchpad has length <= at least one threshold in max_lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        return any(any(len(str(k)) <= m for m in clean_maxs) for k in scratchpad.keys())

    def has_all_facts_keys_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all keys in facts have length <= at least one threshold in max_lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        return all(any(len(str(k)) <= m for m in clean_maxs) for k in facts.keys())

    def has_any_fact_key_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any key in facts has length <= at least one threshold in max_lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        return any(any(len(str(k)) <= m for m in clean_maxs) for k in facts.keys())

    def has_all_scratchpad_values_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all values in scratchpad have length <= at least one threshold in max_lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        return all(any(len(str(v)) <= m for m in clean_maxs) for v in scratchpad.values())

    def has_any_scratchpad_value_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any value in scratchpad has length <= at least one threshold in max_lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        return any(any(len(str(v)) <= m for m in clean_maxs) for v in scratchpad.values())

    def has_all_facts_values_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all values in facts have length <= at least one threshold in max_lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        return all(any(len(str(v)) <= m for m in clean_maxs) for v in facts.values())

    def has_any_fact_value_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any value in facts has length <= at least one threshold in max_lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        return any(any(len(str(v)) <= m for m in clean_maxs) for v in facts.values())

    def has_all_scratchpad_keys_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all keys in scratchpad have exact length in lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        return all(len(str(k)) in clean_lens for k in scratchpad.keys())

    def has_any_scratchpad_key_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any key in scratchpad has exact length in lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        return any(len(str(k)) in clean_lens for k in scratchpad.keys())

    def has_all_facts_keys_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all keys in facts have exact length in lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        return all(len(str(k)) in clean_lens for k in facts.keys())

    def has_any_fact_key_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any key in facts has exact length in lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        return any(len(str(k)) in clean_lens for k in facts.keys())

    def has_all_scratchpad_values_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all values in scratchpad have exact length in lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        return all(len(str(v)) in clean_lens for v in scratchpad.values())

    def has_any_scratchpad_value_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any value in scratchpad has exact length in lengths."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        return any(len(str(v)) in clean_lens for v in scratchpad.values())

    def has_all_facts_values_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all values in facts have exact length in lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        return all(len(str(v)) in clean_lens for v in facts.values())

    def has_any_fact_value_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any value in facts has exact length in lengths."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        return any(len(str(v)) in clean_lens for v in facts.values())

    def has_all_scratchpad_keys_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all keys in scratchpad have vowel count in counts."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        return all(sum(1 for ch in str(k) if ch in vowels) in clean_counts for k in scratchpad.keys())

    def has_any_scratchpad_key_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any key in scratchpad has vowel count in counts."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        return any(sum(1 for ch in str(k) if ch in vowels) in clean_counts for k in scratchpad.keys())

    def has_all_facts_keys_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all keys in facts have vowel count in counts."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        return all(sum(1 for ch in str(k) if ch in vowels) in clean_counts for k in facts.keys())

    def has_any_fact_key_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any key in facts has vowel count in counts."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        return any(sum(1 for ch in str(k) if ch in vowels) in clean_counts for k in facts.keys())

    def has_all_scratchpad_values_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all values in scratchpad have vowel count in counts."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        return all(sum(1 for ch in str(v) if ch in vowels) in clean_counts for v in scratchpad.values())

    def has_any_scratchpad_value_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any value in scratchpad has vowel count in counts."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        return any(sum(1 for ch in str(v) if ch in vowels) in clean_counts for v in scratchpad.values())

    def has_all_facts_values_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all values in facts have vowel count in counts."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        return all(sum(1 for ch in str(v) if ch in vowels) in clean_counts for v in facts.values())

    def has_any_fact_value_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any value in facts has vowel count in counts."""
        facts = getattr(self, "facts", getattr(self, "user_facts", {}))
        if not facts or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        return any(sum(1 for ch in str(v) if ch in vowels) in clean_counts for v in facts.values())

    def has_all_scratchpad_keys_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if all keys in scratchpad have consonant count in counts."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        return all(sum(1 for ch in str(k) if ch.isalpha() and ch not in vowels) in clean_counts for k in scratchpad.keys())

    def has_any_scratchpad_key_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if any key in scratchpad has consonant count in counts."""
        scratchpad = getattr(self, "scratchpad", {})
        if not scratchpad or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        return any(sum(1 for ch in str(k) if ch.isalpha() and ch not in vowels) in clean_counts for k in scratchpad.keys())






























