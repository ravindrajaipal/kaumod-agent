import asyncio
import inspect
from collections import deque
import time
from enum import Enum
from typing import Callable, Dict, List, Any, Optional, Tuple

class EventTopic(Enum):
    USER_INPUT = "user_input"
    SPEECH_DETECTED = "speech_detected"
    PLAN_GENERATED = "plan_generated"
    TOOL_EXECUTE_START = "tool_execute_start"
    TOOL_EXECUTE_END = "tool_execute_end"
    SYSTEM_RESPONSE = "system_response"
    ERROR_OCCURRED = "error_occurred"
    RECOVERY_ATTEMPT = "recovery_attempt"
    BENCHMARK_SAMPLE = "benchmark_sample"

class Event:
    __slots__ = ("topic", "payload", "timestamp")

    def __init__(self, topic: EventTopic, payload: Any, timestamp: Optional[float] = None):
        self.topic = topic
        self.payload = payload
        self.timestamp = time.time() if timestamp is None else timestamp


    def has_matching_topic_in_list(self, topics):
        return any(self.topic == t or (hasattr(self.topic, 'value') and getattr(t, 'value', t) == self.topic.value) for t in topics)

    def has_matching_topic_and_payload_word(self, topic_word: str, payload_key: str, payload_word: str) -> bool:
        top_str = self.topic.value if hasattr(self.topic, 'value') else str(self.topic)
        val = self.payload.get(payload_key) if isinstance(self.payload, dict) else None
        return topic_word.lower() in top_str.lower() and bool(val and payload_word.lower() in str(val).lower())

    def has_matching_payload_value_word_in_list(self, key: str, words) -> bool:
        val = self.payload.get(key) if isinstance(self.payload, dict) else None
        return bool(val and any(w.lower() in str(val).lower() for w in words))
    def has_matching_payload_key(self, key: str) -> bool:
        return isinstance(self.payload, dict) and key in self.payload

    def has_all_payload_keys(self, keys: List[str]) -> bool:
        return isinstance(self.payload, dict) and all(k in self.payload for k in keys)

    def has_payload_key_prefix(self, key: str, prefix: str) -> bool:
        val = self.payload.get(key) if isinstance(self.payload, dict) else None
        return bool(val and str(val).lower().startswith(prefix.lower()))

    def has_exact_payload_value(self, key: str, expected_val: Any) -> bool:
        return isinstance(self.payload, dict) and self.payload.get(key) == expected_val

    def has_payload_keys_count_at_least(self, count: int) -> bool:
        return isinstance(self.payload, dict) and len(self.payload) >= count

    def has_topic_match(self, topic: Any) -> bool:
        top_str = self.topic.value if hasattr(self.topic, 'value') else str(self.topic)
        expected_str = topic.value if hasattr(topic, 'value') else str(topic)
        return self.topic == topic or top_str == expected_str

    def has_timestamp_at_least(self, min_timestamp: float) -> bool:
        return getattr(self, 'timestamp', 0.0) >= min_timestamp

    def has_non_empty_payload(self) -> bool:
        return bool(self.payload)

    def has_any_payload_key(self, keys: List[str]) -> bool:
        return isinstance(self.payload, dict) and any(k in self.payload for k in keys)

    def has_payload_keys_count_in_range(self, min_c: int, max_c: int) -> bool:
        payload = self.payload if isinstance(self.payload, dict) else {}
        return min_c <= len(payload) <= max_c

    def has_matching_payload_value_suffix(self, key: str, suffix: str) -> bool:
        val = self.payload.get(key) if isinstance(self.payload, dict) else None
        return bool(val and str(val).lower().endswith(suffix.lower()))

    def has_timestamp_in_range(self, min_ts: float, max_ts: float) -> bool:
        ts = getattr(self, 'timestamp', 0.0)
        return min_ts <= ts <= max_ts

    def has_matching_payload_key_word(self, key: str, word: str) -> bool:
        val = self.payload.get(key) if isinstance(self.payload, dict) else None
        return bool(val and word.lower() in str(val).lower())

    def has_payload_value_type(self, key: str, expected_type: type) -> bool:
        val = self.payload.get(key) if isinstance(self.payload, dict) else None
        return isinstance(val, expected_type)

    def has_exact_timestamp(self, expected_ts: float) -> bool:
        return getattr(self, 'timestamp', 0.0) == expected_ts

    def has_matching_payload_value_prefix(self, key: str, prefix: str) -> bool:
        val = self.payload.get(key) if isinstance(self.payload, dict) else None
        return bool(val and str(val).lower().startswith(prefix.lower()))

    def has_all_payload_keys_matching_prefix(self, prefix: str) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return bool(keys) and all(k.lower().startswith(prefix.lower()) for k in keys)

    def has_payload_keys_count_exact(self, count: int) -> bool:
        keys = self.payload if isinstance(self.payload, dict) else {}
        return len(keys) == count

    def has_matching_payload_value_prefix_and_suffix(self, key: str, prefix: str, suffix: str) -> bool:
        val = self.payload.get(key) if isinstance(self.payload, dict) else None
        if not val: return False
        s = str(val).lower()
        return s.startswith(prefix.lower()) and s.endswith(suffix.lower())

    def has_all_payload_keys_matching_suffix(self, suffix: str) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return bool(keys) and all(k.lower().endswith(suffix.lower()) for k in keys)

    def has_empty_payload(self) -> bool:
        return not bool(self.payload)

    def has_any_payload_key_matching_prefix(self, prefix: str) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return any(k.lower().startswith(prefix.lower()) for k in keys)

    def has_any_payload_key_matching_suffix(self, suffix: str) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return any(k.lower().endswith(suffix.lower()) for k in keys)

    def has_matching_topic_word(self, word: str) -> bool:
        top_str = self.topic.value if hasattr(self.topic, 'value') else str(self.topic)
        return word.lower() in top_str.lower()

    def has_payload_keys_count_at_most(self, count: int) -> bool:
        keys = self.payload if isinstance(self.payload, dict) else {}
        return len(keys) <= count

    def has_timestamp_at_most(self, max_timestamp: float) -> bool:
        return getattr(self, 'timestamp', 0.0) <= max_timestamp

    def has_exact_topic(self, expected_topic: Any) -> bool:
        return self.topic == expected_topic

    def has_matching_topic_prefix(self, prefix: str) -> bool:
        top_str = self.topic.value if hasattr(self.topic, 'value') else str(self.topic)
        return top_str.lower().startswith(prefix.lower())

    def has_matching_topic_suffix(self, suffix: str) -> bool:
        top_str = self.topic.value if hasattr(self.topic, 'value') else str(self.topic)
        return top_str.lower().endswith(suffix.lower())

    def has_all_payload_values_matching_type(self, expected_type: type) -> bool:
        vals = list(self.payload.values()) if isinstance(self.payload, dict) else []
        return bool(vals) and all(isinstance(v, expected_type) for v in vals)

    def has_matching_topic_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        top_str = self.topic.value if hasattr(self.topic, 'value') else str(self.topic)
        s = top_str.lower()
        return s.startswith(prefix.lower()) and s.endswith(suffix.lower())

    def has_any_payload_value_matching_type(self, expected_type: type) -> bool:
        vals = self.payload.values() if isinstance(self.payload, dict) else []
        return any(isinstance(v, expected_type) for v in vals)

    def has_all_payload_keys_in_list(self, allowed_keys: List[str]) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return bool(keys) and all(k in allowed_keys for k in keys)

    def has_payload_key_in_list(self, keys: List[str]) -> bool:
        p_keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return any(k in keys for k in p_keys)

    def has_payload_value_in_list(self, key: str, allowed_values: List[Any]) -> bool:
        val = self.payload.get(key) if isinstance(self.payload, dict) else None
        return val in allowed_values

    def has_matching_topic_word_in_list(self, words: List[str]) -> bool:
        top_str = self.topic.value if hasattr(self.topic, 'value') else str(self.topic)
        return any(w.lower() in top_str.lower() for w in words)

    def has_all_payload_values_matching_type_in_list(self, allowed_types: List[type]) -> bool:
        vals = self.payload.values() if isinstance(self.payload, dict) else []
        return bool(vals) and all(any(isinstance(v, t) for t in allowed_types) for v in vals)

    def has_payload_value_prefix(self, key: str, prefix: str) -> bool:
        val = str(self.payload.get(key, '')) if isinstance(self.payload, dict) else ''
        return bool(val) and val.lower().startswith(prefix.lower())

    def has_payload_value_suffix(self, key: str, suffix: str) -> bool:
        val = str(self.payload.get(key, '')) if isinstance(self.payload, dict) else ''
        return bool(val) and val.lower().endswith(suffix.lower())

    def has_payload_value_word(self, key: str, word: str) -> bool:
        val = self.payload.get(key) if isinstance(self.payload, dict) else None
        return bool(val and word.lower() in str(val).lower())

    def has_all_payload_values_matching_prefix(self, prefix: str) -> bool:
        vals = [str(v) for v in self.payload.values()] if isinstance(self.payload, dict) else []
        return bool(vals) and all(v.lower().startswith(prefix.lower()) for v in vals)

    def has_all_payload_values_matching_suffix(self, suffix: str) -> bool:
        vals = [str(v) for v in self.payload.values()] if isinstance(self.payload, dict) else []
        return bool(vals) and all(v.lower().endswith(suffix.lower()) for v in vals)

    def has_any_payload_key_matching_word(self, word: str) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return any(word.lower() in k.lower() for k in keys)

    def has_all_payload_keys_matching_word(self, word: str) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return bool(keys) and all(word.lower() in k.lower() for k in keys)

    def has_topic_in_list(self, allowed_topics: List[Any]) -> bool:
        return self.topic in allowed_topics

    def has_all_payload_values_matching_word(self, word: str) -> bool:
        vals = [str(v) for v in self.payload.values()] if isinstance(self.payload, dict) else []
        return bool(vals) and all(word.lower() in v.lower() for v in vals)

    def has_any_payload_value_matching_word(self, word: str) -> bool:
        vals = [str(v) for v in self.payload.values()] if isinstance(self.payload, dict) else []
        return any(word.lower() in v.lower() for v in vals)

    def has_matching_topic_prefix_and_word(self, prefix: str, word: str) -> bool:
        top_str = self.topic.value if hasattr(self.topic, 'value') else str(self.topic)
        return top_str.lower().startswith(prefix.lower()) and word.lower() in top_str.lower()

    def has_all_payload_values_matching_words(self, words: List[str]) -> bool:
        vals = [str(v) for v in self.payload.values()] if isinstance(self.payload, dict) else []
        return bool(vals) and all(all(w.lower() in v.lower() for w in words) for v in vals)


    def has_matching_topic_suffix_and_word(self, suffix: str, word: str) -> bool:
        top_str = self.topic.value if hasattr(self.topic, 'value') else str(self.topic)
        return top_str.lower().endswith(suffix.lower()) and word.lower() in top_str.lower()

    def has_payload_value_prefix_and_word(self, key: str, prefix: str, word: str) -> bool:
        val = str(self.payload.get(key, '')) if isinstance(self.payload, dict) else ''
        return val.lower().startswith(prefix.lower()) and word.lower() in val.lower()

    def has_payload_value_suffix_and_word(self, key: str, suffix: str, word: str) -> bool:
        val = str(self.payload.get(key, '')) if isinstance(self.payload, dict) else ''
        return val.lower().endswith(suffix.lower()) and word.lower() in val.lower()

    def has_any_payload_key_matching_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return any(k.lower().startswith(prefix.lower()) and k.lower().endswith(suffix.lower()) for k in keys)

    def has_all_payload_keys_matching_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return bool(keys) and all(k.lower().startswith(prefix.lower()) and k.lower().endswith(suffix.lower()) for k in keys)

    def has_any_payload_value_matching_prefix_and_word(self, prefix: str, word: str) -> bool:
        payload = getattr(self, 'payload', {})
        return any(isinstance(v, str) and v.lower().startswith(prefix.lower()) and word.lower() in v.lower() for v in payload.values())

    def has_any_payload_value_matching_suffix_and_word(self, suffix: str, word: str) -> bool:
        payload = getattr(self, 'payload', {})
        return any(isinstance(v, str) and v.lower().endswith(suffix.lower()) and word.lower() in v.lower() for v in payload.values())

    def has_all_payload_values_matching_prefix_and_word(self, prefix: str, word: str) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return bool(str_vals) and all(v.lower().startswith(prefix.lower()) and word.lower() in v.lower() for v in str_vals)

    def has_all_payload_values_matching_suffix_and_word(self, suffix: str, word: str) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return bool(str_vals) and all(v.lower().endswith(suffix.lower()) and word.lower() in v.lower() for v in str_vals)

    def has_all_payload_keys_matching_words(self, words: List[str]) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return bool(keys) and all(all(w.lower() in k.lower() for w in words) for k in keys)

    def has_any_payload_key_matching_words(self, words: List[str]) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return any(all(w.lower() in k.lower() for w in words) for k in keys)

    def has_all_payload_values_with_length_in_range(self, min_len: int, max_len: int) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return bool(str_vals) and all(min_len <= len(v) <= max_len for v in str_vals)

    def has_any_payload_value_with_length_in_range(self, min_len: int, max_len: int) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return any(min_len <= len(v) <= max_len for v in str_vals)

    def has_any_payload_key_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return any(any(k.lower().startswith(p.lower()) for p in prefixes) for k in keys)

    def has_all_payload_keys_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return bool(keys) and all(any(k.lower().startswith(p.lower()) for p in prefixes) for k in keys)

    def has_any_payload_value_matching_words(self, words: List[str]) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return any(all(w.lower() in v.lower() for w in words) for v in str_vals)

    def has_any_payload_key_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return any(any(k.lower().endswith(s.lower()) for s in suffixes) for k in keys)

    def has_all_payload_keys_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return bool(keys) and all(any(k.lower().endswith(s.lower()) for s in suffixes) for k in keys)

    def has_all_payload_values_matching_all_words(self, words: List[str]) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return bool(str_vals) and all(all(w.lower() in v.lower() for w in words) for v in str_vals)

    def has_all_payload_values_matching_words_in_list(self, words: List[str]) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return bool(str_vals) and all(any(w.lower() in v.lower() for w in words) for v in str_vals)

    def has_any_payload_value_matching_words_in_list(self, words: List[str]) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return any(any(w.lower() in v.lower() for w in words) for v in str_vals)

    def has_all_payload_keys_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        keys = list(self.payload.keys()) if isinstance(self.payload, dict) else []
        return bool(keys) and all(any(k.lower().startswith(p.lower()) for p in prefixes) and any(k.lower().endswith(s.lower()) for s in suffixes) for k in keys)

    def has_all_payload_values_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return bool(str_vals) and all(any(v.lower().startswith(p.lower()) for p in prefixes) for v in str_vals)

    def has_any_payload_value_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return any(any(v.lower().startswith(p.lower()) for p in prefixes) for v in str_vals)

    def has_all_payload_values_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return bool(str_vals) and all(any(v.lower().endswith(s.lower()) for s in suffixes) for v in str_vals)

    def has_any_payload_value_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return any(any(v.lower().endswith(s.lower()) for s in suffixes) for v in str_vals)

    def has_all_payload_values_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return bool(str_vals) and all(any(v.lower().startswith(p.lower()) for p in prefixes) and any(v.lower().endswith(s.lower()) for s in suffixes) for v in str_vals)

    def has_all_payload_values_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all payload values have string lengths present in the given length list."""
        if not self.payload or not isinstance(self.payload, dict) or not lengths:
            return False
        vals = [str(v) for v in self.payload.values()]
        if not vals:
            return False
        clean_lengths = set(lengths)
        return all(len(v) in clean_lengths for v in vals)

    def has_any_payload_value_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any payload value has string length present in the given length list."""
        if not self.payload or not isinstance(self.payload, dict) or not lengths:
            return False
        vals = [str(v) for v in self.payload.values()]
        clean_lengths = set(lengths)
        return any(len(v) in clean_lengths for v in vals)

    def has_all_payload_keys_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all payload keys have lengths present in the given length list."""
        if not self.payload or not isinstance(self.payload, dict) or not lengths:
            return False
        clean_lengths = set(lengths)
        return all(len(k) in clean_lengths for k in self.payload.keys())



    def has_all_payload_values_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all payload values contain at least one word from the given list."""
        if not self.payload or not isinstance(self.payload, dict) or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in str(v).lower() for w in clean_words) for v in self.payload.values())

    def has_all_payload_values_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all payload values end with any suffix in the given list."""
        if not self.payload or not isinstance(self.payload, dict) or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(str(v).lower().endswith(sfx) for sfx in clean_suffixes) for v in self.payload.values())

    def has_any_payload_value_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any payload value ends with any suffix in the given list."""
        if not self.payload or not isinstance(self.payload, dict) or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return any(any(str(v).lower().endswith(sfx) for sfx in clean_suffixes) for v in self.payload.values())

    def has_all_payload_keys_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all payload keys end with any suffix in the given list."""
        if not self.payload or not isinstance(self.payload, dict) or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.payload.keys())

    def has_all_payload_values_with_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all payload values have string lengths matching any [min_l, max_l] range."""
        if not self.payload or not isinstance(self.payload, dict) or not ranges:
            return False
        vals = [str(v) for v in self.payload.values()]
        if not vals:
            return False
        return all(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in vals)

    def has_any_payload_value_with_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any payload value has string length matching any [min_l, max_l] range."""
        if not self.payload or not isinstance(self.payload, dict) or not ranges:
            return False
        vals = [str(v) for v in self.payload.values()]
        return any(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in vals)


    def has_all_payload_keys_matching_words_in_list(self, words: List[str]) -> bool:
        """Check if all payload keys contain at least one word from the given list."""
        if not self.payload or not isinstance(self.payload, dict) or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in k.lower() for w in clean_words) for k in self.payload.keys())

    def has_any_payload_key_matching_words_in_list(self, words: List[str]) -> bool:
        """Check if any payload key contains at least one word from the given list."""
        if not self.payload or not isinstance(self.payload, dict) or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in k.lower() for w in clean_words) for k in self.payload.keys())

    def has_all_payload_keys_with_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all payload keys have lengths matching any [min_l, max_l] range in the list."""
        if not self.payload or not isinstance(self.payload, dict) or not ranges:
            return False
        return all(any(min_l <= len(k) <= max_l for min_l, max_l in ranges) for k in self.payload.keys())

    def has_matching_topic_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if event topic matches at least one prefix and one suffix from the given lists."""
        if not prefixes or not suffixes or not self.topic:
            return False
        t_str = (self.topic.value if hasattr(self.topic, "value") else str(self.topic)).lower()
        return any(t_str.startswith(pfx.lower()) for pfx in prefixes if pfx) and any(t_str.endswith(sfx.lower()) for sfx in suffixes if sfx)

    def has_any_payload_key_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if any payload key matches at least one prefix and one suffix from the given lists."""
        if not self.payload or not isinstance(self.payload, dict) or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return any(any(k.lower().startswith(pfx) for pfx in clean_prefixes) and any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in self.payload.keys())

    def has_matching_topic_words_in_list(self, words: List[str]) -> bool:
        """Check if any word in the given list appears in the event topic."""
        if not words or not self.topic:
            return False
        t_str = (self.topic.value if hasattr(self.topic, "value") else str(self.topic)).lower()
        return any(w.lower() in t_str for w in words if w)

    def has_matching_topic_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if event topic starts with any prefix in the given list."""
        if not prefixes or not self.topic:
            return False
        t_str = self.topic.value if hasattr(self.topic, "value") else str(self.topic)
        t_lower = t_str.lower()
        return any(t_lower.startswith(pfx.lower()) for pfx in prefixes if pfx)

    def has_matching_topic_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if event topic ends with any suffix in the given list."""
        if not suffixes or not self.topic:
            return False
        t_str = self.topic.value if hasattr(self.topic, "value") else str(self.topic)
        t_lower = t_str.lower()
        return any(t_lower.endswith(sfx.lower()) for sfx in suffixes if sfx)

    def has_matching_topic_and_payload_value_words(self, words: List[str]) -> bool:
        """Check if any word in the given list appears in both topic and any payload value."""
        if not words or not self.topic or not self.payload or not isinstance(self.payload, dict):
            return False
        t_str = (self.topic.value if hasattr(self.topic, "value") else str(self.topic)).lower()
        vals = [str(v).lower() for v in self.payload.values()]
        for word in words:
            if word:
                w_lower = word.lower()
                if w_lower in t_str and any(w_lower in val for val in vals):
                    return True
        return False

    def has_any_payload_value_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        payload = getattr(self, 'payload', {})
        str_vals = [v for v in payload.values() if isinstance(v, str)] if isinstance(payload, dict) else []
        return any(any(v.lower().startswith(p.lower()) for p in prefixes) and any(v.lower().endswith(s.lower()) for s in suffixes) for v in str_vals)

    def has_all_payload_values_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all string values in payload start with any prefix in the list."""
        payload = getattr(self, "payload", {})
        if not payload or not prefixes or not isinstance(payload, dict):
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(v.lower().startswith(pfx) for pfx in clean_prefixes) for v in str_vals)

    def has_any_payload_value_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any string value in payload starts with any prefix in the list."""
        payload = getattr(self, "payload", {})
        if not payload or not prefixes or not isinstance(payload, dict):
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        return any(any(v.lower().startswith(pfx) for pfx in clean_prefixes) for v in str_vals)

    def has_all_payload_keys_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all keys in payload start with any prefix in the list."""
        payload = getattr(self, "payload", {})
        if not payload or not prefixes or not isinstance(payload, dict):
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in payload.keys())

    def has_any_payload_key_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any key in payload starts with any prefix in the list."""
        payload = getattr(self, "payload", {})
        if not payload or not prefixes or not isinstance(payload, dict):
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in payload.keys())

    def has_any_payload_key_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any key in payload ends with any suffix in the list."""
        payload = getattr(self, "payload", {})
        if not payload or not suffixes or not isinstance(payload, dict):
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return any(any(str(k).lower().endswith(sfx) for sfx in clean_suffixes) for k in payload.keys())

    def has_any_payload_key_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any key in payload has exact length present in the given list."""
        payload = getattr(self, "payload", {})
        if not payload or not lengths or not isinstance(payload, dict):
            return False
        clean_lengths = set(lengths)
        return any(len(str(k)) in clean_lengths for k in payload.keys())

    def has_any_payload_value_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any string value in payload contains any word from the list."""
        payload = getattr(self, "payload", {})
        if not payload or not words or not isinstance(payload, dict):
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        return any(any(w in v.lower() for w in clean_words) for v in str_vals)

    def has_all_payload_keys_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all keys in payload contain at least one word from the list."""
        payload = getattr(self, "payload", {})
        if not payload or not words or not isinstance(payload, dict):
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in str(k).lower() for w in clean_words) for k in payload.keys())

    def has_any_payload_key_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any key in payload contains any word from the list."""
        payload = getattr(self, "payload", {})
        if not payload or not words or not isinstance(payload, dict):
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in str(k).lower() for w in clean_words) for k in payload.keys())

    def has_all_payload_values_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all string values in payload have lengths matching any [min_l, max_l] range in the list."""
        payload = getattr(self, "payload", {})
        if not payload or not ranges or not isinstance(payload, dict):
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in str_vals)

    def has_any_payload_value_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any string value in payload has length matching any [min_l, max_l] range in the list."""
        payload = getattr(self, "payload", {})
        if not payload or not ranges or not isinstance(payload, dict):
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        return any(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in str_vals)

    def has_matching_topic_and_payload_keys_in_list(self, topics: List[Any], keys: List[str]) -> bool:
        """Check if event topic is in topics list and all specified keys exist in payload."""
        payload = getattr(self, "payload", {})
        if not topics or not keys or not isinstance(payload, dict):
            return False
        if self.topic not in topics:
            return False
        return all(k in payload for k in keys)

    def has_all_payload_keys_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all keys in payload have lengths matching any [min_l, max_l] range in the list."""
        payload = getattr(self, "payload", {})
        if not payload or not ranges or not isinstance(payload, dict):
            return False
        return all(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in payload.keys())

    def has_any_payload_key_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any key in payload has length matching any [min_l, max_l] range in the list."""
        payload = getattr(self, "payload", {})
        if not payload or not ranges or not isinstance(payload, dict):
            return False
        return any(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in payload.keys())

    def has_matching_topic_and_any_payload_key_in_list(self, topics: List[Any], keys: List[str]) -> bool:
        """Check if event topic is in topics list and at least one specified key exists in payload."""
        payload = getattr(self, "payload", {})
        if not topics or not keys or not isinstance(payload, dict):
            return False
        if self.topic not in topics:
            return False
        return any(k in payload for k in keys)

    def has_matching_topic_and_payload_value_prefix_in_list(self, topics: List[Any], prefixes: List[str]) -> bool:
        """Check if event topic is in topics list and all string payload values start with any prefix."""
        payload = getattr(self, "payload", {})
        if not topics or not prefixes or not isinstance(payload, dict):
            return False
        if self.topic not in topics:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(v.lower().startswith(pfx) for pfx in clean_prefixes) for v in str_vals)

    def has_matching_topic_and_payload_value_suffix_in_list(self, topics: List[Any], suffixes: List[str]) -> bool:
        """Check if event topic is in topics list and all string payload values end with any suffix."""
        payload = getattr(self, "payload", {})
        if not topics or not suffixes or not isinstance(payload, dict):
            return False
        if self.topic not in topics:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(v.lower().endswith(sfx) for sfx in clean_suffixes) for v in str_vals)

    def has_matching_topic_and_payload_value_words_in_list(self, topics: List[Any], words: List[str]) -> bool:
        """Check if event topic is in topics list and all string payload values contain at least one word."""
        payload = getattr(self, "payload", {})
        if not topics or not words or not isinstance(payload, dict):
            return False
        if self.topic not in topics:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(w in v.lower() for w in clean_words) for v in str_vals)

    def has_matching_topic_and_payload_key_words_in_list(self, topics: List[Any], words: List[str]) -> bool:
        """Check if event topic is in topics list and all payload keys contain at least one word."""
        payload = getattr(self, "payload", {})
        if not topics or not words or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in str(k).lower() for w in clean_words) for k in payload.keys())

    def has_matching_topic_and_payload_key_prefix_in_list(self, topics: List[Any], prefixes: List[str]) -> bool:
        """Check if event topic is in topics list and all payload keys start with any prefix."""
        payload = getattr(self, "payload", {})
        if not topics or not prefixes or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in payload.keys())

    def has_matching_topic_and_payload_key_suffix_in_list(self, topics: List[Any], suffixes: List[str]) -> bool:
        """Check if event topic is in topics list and all payload keys end with any suffix."""
        payload = getattr(self, "payload", {})
        if not topics or not suffixes or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(str(k).lower().endswith(sfx) for sfx in clean_suffixes) for k in payload.keys())

    def has_matching_topic_and_any_payload_key_prefix_in_list(self, topics: List[Any], prefixes: List[str]) -> bool:
        """Check if event topic is in topics list and at least one payload key starts with any prefix."""
        payload = getattr(self, "payload", {})
        if not topics or not prefixes or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in payload.keys())

    def has_matching_topic_and_any_payload_key_suffix_in_list(self, topics: List[Any], suffixes: List[str]) -> bool:
        """Check if event topic is in topics list and at least one payload key ends with any suffix."""
        payload = getattr(self, "payload", {})
        if not topics or not suffixes or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return any(any(str(k).lower().endswith(sfx) for sfx in clean_suffixes) for k in payload.keys())

    def has_matching_topic_and_any_payload_key_words_in_list(self, topics: List[Any], words: List[str]) -> bool:
        """Check if event topic is in topics list and at least one payload key contains any word."""
        payload = getattr(self, "payload", {})
        if not topics or not words or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in str(k).lower() for w in clean_words) for k in payload.keys())

    def has_matching_topic_and_any_payload_value_prefix_in_list(self, topics: List[Any], prefixes: List[str]) -> bool:
        """Check if event topic is in topics list and at least one string payload value starts with any prefix."""
        payload = getattr(self, "payload", {})
        if not topics or not prefixes or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        return any(any(v.lower().startswith(pfx) for pfx in clean_prefixes) for v in str_vals)

    def has_matching_topic_and_any_payload_value_suffix_in_list(self, topics: List[Any], suffixes: List[str]) -> bool:
        """Check if event topic is in topics list and at least one string payload value ends with any suffix."""
        payload = getattr(self, "payload", {})
        if not topics or not suffixes or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        return any(any(v.lower().endswith(sfx) for sfx in clean_suffixes) for v in str_vals)

    def has_matching_topic_and_any_payload_value_words_in_list(self, topics: List[Any], words: List[str]) -> bool:
        """Check if event topic is in topics list and at least one string payload value contains any word."""
        payload = getattr(self, "payload", {})
        if not topics or not words or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        return any(any(w in v.lower() for w in clean_words) for v in str_vals)

    def has_matching_topic_and_payload_value_length_in_range_list(self, topics: List[Any], ranges: List[Any]) -> bool:
        """Check if event topic is in topics list and all string payload values match any [min_l, max_l] range."""
        payload = getattr(self, "payload", {})
        if not topics or not ranges or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        if not str_vals:
            return False
        return all(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in str_vals)

    def has_matching_topic_and_any_payload_value_length_in_range_list(self, topics: List[Any], ranges: List[Any]) -> bool:
        """Check if event topic is in topics list and at least one string payload value matches any [min_l, max_l] range."""
        payload = getattr(self, "payload", {})
        if not topics or not ranges or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        str_vals = [v for v in payload.values() if isinstance(v, str)]
        return any(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in str_vals)

    def has_matching_topic_and_payload_key_length_in_range_list(self, topics: List[Any], ranges: List[Any]) -> bool:
        """Check if event topic is in topics list and all payload keys match any [min_l, max_l] range."""
        payload = getattr(self, "payload", {})
        if not topics or not ranges or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        return all(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in payload.keys())

    def has_matching_topic_and_any_payload_key_length_in_range_list(self, topics: List[Any], ranges: List[Any]) -> bool:
        """Check if event topic is in topics list and any payload key matches any [min_l, max_l] range."""
        payload = getattr(self, "payload", {})
        if not topics or not ranges or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        return any(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in payload.keys())

    def has_matching_topic_and_payload_value_length_at_least_in_list(self, topics: List[Any], min_lengths: List[int]) -> bool:
        """Check if event topic is in topics list and all payload values have length >= at least one threshold."""
        payload = getattr(self, "payload", {})
        if not topics or not min_lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        return all(any(len(str(v)) >= m for m in min_lengths) for v in payload.values())

    def has_matching_topic_and_any_payload_value_length_at_least_in_list(self, topics: List[Any], min_lengths: List[int]) -> bool:
        """Check if event topic is in topics list and any payload value has length >= at least one threshold."""
        payload = getattr(self, "payload", {})
        if not topics or not min_lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        return any(any(len(str(v)) >= m for m in min_lengths) for v in payload.values())

    def has_matching_topic_and_payload_key_length_at_least_in_list(self, topics: List[Any], min_lengths: List[int]) -> bool:
        """Check if event topic is in topics list and all payload keys have length >= at least one threshold."""
        payload = getattr(self, "payload", {})
        if not topics or not min_lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        return all(any(len(str(k)) >= m for m in min_lengths) for k in payload.keys())

    def has_matching_topic_and_any_payload_key_length_at_least_in_list(self, topics: List[Any], min_lengths: List[int]) -> bool:
        """Check if event topic is in topics list and any payload key has length >= at least one threshold."""
        payload = getattr(self, "payload", {})
        if not topics or not min_lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        return any(any(len(str(k)) >= m for m in min_lengths) for k in payload.keys())

    def has_matching_topic_and_payload_value_length_at_most_in_list(self, topics: List[Any], max_lengths: List[int]) -> bool:
        """Check if event topic is in topics list and all payload values have length <= at least one threshold."""
        payload = getattr(self, "payload", {})
        if not topics or not max_lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        return all(any(len(str(v)) <= m for m in max_lengths) for v in payload.values())

    def has_matching_topic_and_any_payload_value_length_at_most_in_list(self, topics: List[Any], max_lengths: List[int]) -> bool:
        """Check if event topic is in topics list and any payload value has length <= at least one threshold."""
        payload = getattr(self, "payload", {})
        if not topics or not max_lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        return any(any(len(str(v)) <= m for m in max_lengths) for v in payload.values())

    def has_matching_topic_and_payload_key_length_at_most_in_list(self, topics: List[Any], max_lengths: List[int]) -> bool:
        """Check if event topic is in topics list and all payload keys have length <= at least one threshold."""
        payload = getattr(self, "payload", {})
        if not topics or not max_lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        return all(any(len(str(k)) <= m for m in max_lengths) for k in payload.keys())

    def has_matching_topic_and_any_payload_key_length_at_most_in_list(self, topics: List[Any], max_lengths: List[int]) -> bool:
        """Check if event topic is in topics list and any payload key has length <= at least one threshold."""
        payload = getattr(self, "payload", {})
        if not topics or not max_lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        return any(any(len(str(k)) <= m for m in max_lengths) for k in payload.keys())

    def has_matching_topic_and_payload_key_exact_length_in_list(self, topics: List[Any], lengths: List[int]) -> bool:
        """Check if event topic is in topics list and all payload keys have exact length in lengths."""
        payload = getattr(self, "payload", {})
        if not topics or not lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_lens = set(lengths)
        return all(len(str(k)) in clean_lens for k in payload.keys())

    def has_matching_topic_and_any_payload_key_exact_length_in_list(self, topics: List[Any], lengths: List[int]) -> bool:
        """Check if event topic is in topics list and any payload key has exact length in lengths."""
        payload = getattr(self, "payload", {})
        if not topics or not lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_lens = set(lengths)
        return any(len(str(k)) in clean_lens for k in payload.keys())

    def has_matching_topic_and_payload_value_exact_length_in_list(self, topics: List[Any], lengths: List[int]) -> bool:
        """Check if event topic is in topics list and all payload values have exact length in lengths."""
        payload = getattr(self, "payload", {})
        if not topics or not lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_lens = set(lengths)
        return all(len(str(v)) in clean_lens for v in payload.values())

    def has_matching_topic_and_any_payload_value_exact_length_in_list(self, topics: List[Any], lengths: List[int]) -> bool:
        """Check if event topic is in topics list and any payload value has exact length in lengths."""
        payload = getattr(self, "payload", {})
        if not topics or not lengths or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_lens = set(lengths)
        return any(len(str(v)) in clean_lens for v in payload.values())

    def has_matching_topic_and_payload_key_vowel_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload keys have vowel count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in str(k) if c in vowels) in clean_counts for k in payload.keys())

    def has_matching_topic_and_any_payload_key_vowel_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload key has vowel count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in str(k) if c in vowels) in clean_counts for k in payload.keys())

    def has_matching_topic_and_payload_value_vowel_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload values have vowel count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in str(v) if c in vowels) in clean_counts for v in payload.values())

    def has_matching_topic_and_any_payload_value_vowel_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload value has vowel count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in str(v) if c in vowels) in clean_counts for v in payload.values())

    def has_matching_topic_and_payload_key_consonant_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload keys have consonant count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in str(k) if c.isalpha() and c not in vowels) in clean_counts for k in payload.keys())

    def has_matching_topic_and_any_payload_key_consonant_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload key has consonant count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in str(k) if c.isalpha() and c not in vowels) in clean_counts for k in payload.keys())

    def has_matching_topic_and_payload_value_consonant_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload values have consonant count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in str(v) if c.isalpha() and c not in vowels) in clean_counts for v in payload.values())

    def has_matching_topic_and_any_payload_value_consonant_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload value has consonant count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in str(v) if c.isalpha() and c not in vowels) in clean_counts for v in payload.values())

    def has_matching_topic_and_payload_key_digit_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload keys have digit count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in str(k) if c.isdigit()) in clean_counts for k in payload.keys())

    def has_matching_topic_and_any_payload_key_digit_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload key has digit count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in str(k) if c.isdigit()) in clean_counts for k in payload.keys())

    def has_matching_topic_and_payload_value_digit_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload values have digit count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in str(v) if c.isdigit()) in clean_counts for v in payload.values())

    def has_matching_topic_and_any_payload_value_digit_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload value has digit count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in str(v) if c.isdigit()) in clean_counts for v in payload.values())

    def has_matching_topic_and_payload_key_uppercase_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload keys have uppercase letter count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in str(k) if c.isupper()) in clean_counts for k in payload.keys())

    def has_matching_topic_and_any_payload_key_uppercase_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload key has uppercase letter count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in str(k) if c.isupper()) in clean_counts for k in payload.keys())

    def has_matching_topic_and_payload_value_uppercase_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload values have uppercase letter count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in str(v) if c.isupper()) in clean_counts for v in payload.values())

    def has_matching_topic_and_any_payload_value_uppercase_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload value has uppercase letter count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in str(v) if c.isupper()) in clean_counts for v in payload.values())

    def has_matching_topic_and_payload_key_lowercase_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload keys have lowercase letter count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in str(k) if c.islower()) in clean_counts for k in payload.keys())

    def has_matching_topic_and_any_payload_key_lowercase_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload key has lowercase letter count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in str(k) if c.islower()) in clean_counts for k in payload.keys())

    def has_matching_topic_and_payload_value_lowercase_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload values have lowercase letter count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in str(v) if c.islower()) in clean_counts for v in payload.values())

    def has_matching_topic_and_any_payload_value_lowercase_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload value has lowercase letter count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in str(v) if c.islower()) in clean_counts for v in payload.values())

    def has_matching_topic_and_payload_key_alnum_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload keys have alphanumeric character count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in str(k) if c.isalnum()) in clean_counts for k in payload.keys())

    def has_matching_topic_and_any_payload_key_alnum_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and any payload key has alphanumeric character count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in str(k) if c.isalnum()) in clean_counts for k in payload.keys())

    def has_matching_topic_and_payload_value_alnum_count_in_list(self, topics: List[Any], counts: List[int]) -> bool:
        """Check if event topic is in topics list and all payload values have alphanumeric character count in counts."""
        payload = getattr(self, "payload", {})
        if not topics or not counts or not isinstance(payload, dict) or not payload:
            return False
        if self.topic not in topics:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in str(v) if c.isalnum()) in clean_counts for v in payload.values())































    def __repr__(self):
        return f"<Event {self.topic.value} at {self.timestamp:.4f}>"

class EventBus:
    """
    High-throughput asynchronous pub/sub message broker with pre-cached
    coroutine inspection to eliminate dynamic introspection latency during dispatch.
    """
    def __init__(self):
        self._subscribers: Dict[EventTopic, List[Tuple[Callable, bool]]] = {topic: [] for topic in EventTopic}
        self._sub_by_val: Dict[str, List[Tuple[Callable, bool]]] = {t._value_: lst for t, lst in self._subscribers.items()}
        self._has_async_topics: set = set()
        self.event_log: deque = deque(maxlen=1000)
        self._log_append = self.event_log.append

    def subscribe(self, topic: EventTopic, handler: Callable):
        subs = self._subscribers.get(topic)
        if subs is None:
            subs = []
            self._subscribers[topic] = subs
            if isinstance(topic, EventTopic):
                self._sub_by_val[topic._value_] = subs
        for h, _ in subs:
            if h == handler:
                return
        is_async = inspect.iscoroutinefunction(handler) or asyncio.iscoroutinefunction(handler)
        if is_async:
            self._has_async_topics.add(topic)
        subs.append((handler, is_async))

    def unsubscribe(self, topic: EventTopic, handler: Callable):
        subs = self._subscribers.get(topic)
        if subs is None:
            return
        new_lst = [(h, a) for h, a in subs if h != handler]
        self._subscribers[topic] = new_lst
        if isinstance(topic, EventTopic):
            self._sub_by_val[topic._value_] = new_lst
        if any(a for _, a in new_lst):
            self._has_async_topics.add(topic)
        else:
            self._has_async_topics.discard(topic)

    async def publish(self, topic: EventTopic, payload: Any) -> Event:
        event = Event(topic, payload)
        self._log_append(event)
        subs = self._sub_by_val.get(topic._value_) if type(topic) is EventTopic else self._subscribers.get(topic)
        if not subs:
            return event
        if len(subs) == 1:
            handler, is_async = subs[0]
            if is_async:
                try:
                    await handler(event)
                except Exception as e:
                    print(f"[EventBus] Error in async handler {handler}: {e}")
            else:
                try:
                    handler(event)
                except Exception as e:
                    print(f"[EventBus] Error in sync handler {handler}: {e}")
            return event

        if not self._has_async_topics or topic not in self._has_async_topics:
            for handler, _ in subs:
                try:
                    handler(event)
                except Exception as e:
                    print(f"[EventBus] Error in sync handler {handler}: {e}")
            return event

        async_handlers = None
        for handler, is_async in subs:
            if is_async:
                if async_handlers is None:
                    async_handlers = [handler]
                else:
                    async_handlers.append(handler)
            else:
                try:
                    handler(event)
                except Exception as e:
                    print(f"[EventBus] Error in sync handler {handler}: {e}")

        if async_handlers is not None:
            if len(async_handlers) == 1:
                try:
                    await async_handlers[0](event)
                except Exception as e:
                    print(f"[EventBus] Error in async handler {async_handlers[0]}: {e}")
            else:
                await asyncio.gather(*(h(event) for h in async_handlers), return_exceptions=True)
        return event


    def has_subscribers_for_topic(self, topic: Any) -> bool:
        subs = self._subscribers.get(topic, []) if hasattr(self, '_subscribers') else []
        return len(subs) > 0

    def has_subscriber_count_for_topic(self, topic: Any, count: int) -> bool:
        subs = self._subscribers.get(topic, []) if hasattr(self, '_subscribers') else []
        return len(subs) == count

    def has_all_topics_subscribed(self, topics: List[Any]) -> bool:
        return all(self.has_subscribers_for_topic(t) for t in topics)
    def has_total_subscribers_count_at_least(self, count: int) -> bool:
        total = sum(len(subs) for subs in self._subscribers.values()) if hasattr(self, '_subscribers') else 0
        return total >= count

    def has_any_topic_with_subscribers(self, topics: List[Any]) -> bool:
        return any(self.has_subscribers_for_topic(t) for t in topics)

    def has_subscribers_for_topic_count_range(self, topic: Any, min_c: int, max_c: int) -> bool:
        subs = self._subscribers.get(topic, []) if hasattr(self, '_subscribers') else []
        return min_c <= len(subs) <= max_c

    def has_no_subscribers_for_topic(self, topic: Any) -> bool:
        subs = self._subscribers.get(topic, []) if hasattr(self, '_subscribers') else []
        return len(subs) == 0

    def has_events_in_log_count_at_least(self, count: int) -> bool:
        log = getattr(self, 'event_log', [])
        return len(log) >= count

    def has_subscriber_parity(self, topic_a: Any, topic_b: Any) -> bool:
        subs_a = self._subscribers.get(topic_a, []) if hasattr(self, '_subscribers') else []
        subs_b = self._subscribers.get(topic_b, []) if hasattr(self, '_subscribers') else []
        return len(subs_a) == len(subs_b)

    def has_events_in_log_count_in_range(self, min_c: int, max_c: int) -> bool:
        log = getattr(self, 'event_log', [])
        return min_c <= len(log) <= max_c

    def has_event_with_topic_in_log(self, topic: Any) -> bool:
        log = getattr(self, 'event_log', [])
        return any(getattr(e, 'topic', None) == topic for e in log)

    def has_total_subscribers_count_in_range(self, min_c: int, max_c: int) -> bool:
        subs = self._subscribers if hasattr(self, '_subscribers') else {}
        total = sum(len(h) for h in subs.values())
        return min_c <= total <= max_c

    def has_no_events_in_log(self) -> bool:
        log = getattr(self, 'event_log', [])
        return len(log) == 0

    def has_events_in_log_with_all_topics(self, topics: List[Any]) -> bool:
        log = getattr(self, 'event_log', [])
        logged_topics = {getattr(e, 'topic', None) for e in log}
        return all(t in logged_topics for t in topics)

    def has_subscriber_count_range_across_topics(self, topics: List[Any], min_c: int, max_c: int) -> bool:
        return all(self.has_subscribers_for_topic_count_range(t, min_c, max_c) for t in topics)

    def has_events_in_log_count_exact(self, count: int) -> bool:
        log = getattr(self, 'event_log', [])
        return len(log) == count

    def has_any_topic_in_log(self, topics: List[Any]) -> bool:
        log = getattr(self, 'event_log', [])
        logged_topics = {getattr(e, 'topic', None) for e in log}
        return any(t in logged_topics for t in topics)

    def has_total_subscribers_count_exact(self, count: int) -> bool:
        subs = self._subscribers if hasattr(self, '_subscribers') else {}
        total = sum(len(h) for h in subs.values())
        return total == count

    def has_subscriber_count_exact_across_topics(self, topics: List[Any], count: int) -> bool:
        return all(self.has_subscriber_count_for_topic(t, count) for t in topics)

    def has_all_events_in_log_matching_topic(self, topic: Any) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(getattr(e, 'topic', None) == topic for e in log)

    def has_subscribers_for_all_topics(self) -> bool:
        subs = self._subscribers if hasattr(self, '_subscribers') else {}
        return bool(subs) and all(len(h) > 0 for h in subs.values())

    def has_events_in_log_count_at_most(self, count: int) -> bool:
        log = getattr(self, 'event_log', [])
        return len(log) <= count

    def has_topic_with_subscriber_count_at_least(self, topic: Any, count: int) -> bool:
        subs = self._subscribers.get(topic, []) if hasattr(self, '_subscribers') else []
        return len(subs) >= count

    def has_subscriber_parity_across_topics(self, topics: List[Any]) -> bool:
        if not topics: return True
        subs = [len(self._subscribers.get(t, [])) if hasattr(self, '_subscribers') else 0 for t in topics]
        return len(set(subs)) <= 1

    def has_total_subscribers_count_at_most(self, count: int) -> bool:
        subs = self._subscribers if hasattr(self, '_subscribers') else {}
        total = sum(len(h) for h in subs.values())
        return total <= count

    def has_all_topics_in_log(self, topics: List[Any]) -> bool:
        log = getattr(self, 'event_log', [])
        logged_topics = {getattr(e, 'topic', None) for e in log}
        return all(t in logged_topics for t in topics)

    def has_topic_with_subscriber_count_exact(self, topic: Any, count: int) -> bool:
        subs = self._subscribers.get(topic, []) if hasattr(self, '_subscribers') else []
        return len(subs) == count

    def has_all_topics_without_subscribers(self, topics: List[Any]) -> bool:
        return all(self.has_no_subscribers_for_topic(t) for t in topics)

    def has_topic_with_subscriber_count_at_most(self, topic: Any, count: int) -> bool:
        subs = self._subscribers.get(topic, []) if hasattr(self, '_subscribers') else []
        return len(subs) <= count

    def has_matching_event_payload_word_in_log(self, word: str) -> bool:
        log = getattr(self, 'event_log', [])
        return any(word.lower() in str(getattr(e, 'payload', '')).lower() for e in log)

    def has_all_topics_with_subscribers(self, topics: List[Any]) -> bool:
        return bool(topics) and all(self.has_subscribers_for_topic(t) for t in topics)

    def has_any_event_with_topic_prefix_in_log(self, prefix: str) -> bool:
        log = getattr(self, 'event_log', [])
        for e in log:
            topic = getattr(e, 'topic', None)
            top_str = topic.value if hasattr(topic, 'value') else str(topic)
            if top_str.lower().startswith(prefix.lower()):
                return True
        return False

    def has_any_event_with_topic_suffix_in_log(self, suffix: str) -> bool:
        log = getattr(self, 'event_log', [])
        for e in log:
            topic = getattr(e, 'topic', None)
            top_str = topic.value if hasattr(topic, 'value') else str(topic)
            if top_str.lower().endswith(suffix.lower()):
                return True
        return False

    def has_any_event_with_topic_word_in_log(self, word: str) -> bool:
        log = getattr(self, 'event_log', [])
        for e in log:
            topic = getattr(e, 'topic', None)
            top_str = topic.value if hasattr(topic, 'value') else str(topic)
            if word.lower() in top_str.lower():
                return True
        return False

    def has_all_events_in_log_with_payload_key(self, key: str) -> bool:
        log = getattr(self, 'event_log', [])
        if not log: return False
        return all(isinstance(getattr(e, 'payload', None), dict) and key in e.payload for e in log)

    def has_topic_with_subscriber_count_in_range(self, topic: Any, min_c: int, max_c: int) -> bool:
        subs = self._subscribers.get(topic, []) if hasattr(self, '_subscribers') else []
        return min_c <= len(subs) <= max_c

    def has_any_event_with_payload_key_in_log(self, key: str) -> bool:
        log = getattr(self, 'event_log', [])
        return any(isinstance(getattr(e, 'payload', None), dict) and key in e.payload for e in log)

    def has_all_events_in_log_matching_topic_in_list(self, allowed_topics: List[Any]) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(getattr(e, 'topic', None) in allowed_topics for e in log)

    def has_topic_with_subscribers_in_list(self, allowed_topics: List[Any]) -> bool:
        return any(self.has_subscribers_for_topic(t) for t in allowed_topics)

    def has_any_event_with_payload_value_in_list(self, key: str, allowed_values: List[Any]) -> bool:
        log = getattr(self, 'event_log', [])
        return any(isinstance(getattr(e, 'payload', None), dict) and e.payload.get(key) in allowed_values for e in log)

    def has_all_events_in_log_with_payload_keys_in_list(self, allowed_keys: List[str]) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(isinstance(getattr(e, 'payload', None), dict) and all(k in allowed_keys for k in e.payload.keys()) for e in log)

    def has_all_topics_with_subscriber_count_in_range(self, topics: List[Any], min_c: int, max_c: int) -> bool:
        return bool(topics) and all(min_c <= len(self._subscribers.get(t, [])) <= max_c for t in topics)

    def has_all_events_in_log_with_payload_value_in_list(self, key: str, allowed_values: List[Any]) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(isinstance(getattr(e, 'payload', None), dict) and e.payload.get(key) in allowed_values for e in log)

    def has_any_topic_with_subscriber_count_in_range(self, topics: List[Any], min_c: int, max_c: int) -> bool:
        return any(min_c <= len(self._subscribers.get(t, [])) <= max_c for t in topics)

    def has_matching_event_payload_words_in_log(self, words: List[str]) -> bool:
        log = getattr(self, 'event_log', [])
        return any(all(w.lower() in str(getattr(e, 'payload', '')).lower() for w in words) for e in log)

    def has_any_event_with_payload_words_in_log(self, key: str, words: List[str]) -> bool:
        log = getattr(self, 'event_log', [])
        return any(isinstance(getattr(e, 'payload', None), dict) and any(w.lower() in str(e.payload.get(key, '')).lower() for w in words) for e in log)

    def has_all_events_in_log_with_payload_value_type(self, key: str, expected_type: type) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(isinstance(getattr(e, 'payload', None), dict) and isinstance(e.payload.get(key), expected_type) for e in log)

    def has_any_topic_without_subscribers(self, topics: List[Any]) -> bool:
        return any(self.has_no_subscribers_for_topic(t) for t in topics)

    def has_any_event_with_payload_value_type(self, key: str, expected_type: type) -> bool:
        log = getattr(self, 'event_log', [])
        return any(isinstance(getattr(e, 'payload', None), dict) and isinstance(e.payload.get(key), expected_type) for e in log)

    def has_all_events_in_log_with_payload_words_in_log(self, key: str, words: List[str]) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(isinstance(getattr(e, 'payload', None), dict) and any(w.lower() in str(e.payload.get(key, '')).lower() for w in words) for e in log)

    def has_all_events_in_log_with_exact_payload_value(self, key: str, value: Any) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(isinstance(getattr(e, 'payload', None), dict) and e.payload.get(key) == value for e in log)

    def has_any_event_with_exact_payload_value(self, key: str, value: Any) -> bool:
        log = getattr(self, 'event_log', [])
        return any(isinstance(getattr(e, 'payload', None), dict) and e.payload.get(key) == value for e in log)

    def has_all_topics_with_exact_subscriber_count(self, topics: List[Any], count: int) -> bool:
        return bool(topics) and all(len(self._subscribers.get(t, [])) == count for t in topics)

    def has_any_topic_with_exact_subscriber_count(self, topics: List[Any], count: int) -> bool:
        return any(len(self._subscribers.get(t, [])) == count for t in topics)

    def has_any_event_in_log_matching_topic(self, topic: Any) -> bool:
        log = getattr(self, 'event_log', [])
        return any(getattr(e, 'topic', None) == topic for e in log)

    def has_all_topics_with_subscriber_count_at_least(self, topics: List[Any], min_c: int) -> bool:
        subs = getattr(self, '_subscribers', getattr(self, 'subscribers', {}))
        return bool(topics) and all(len(subs.get(t, [])) >= min_c for t in topics)

    def has_any_topic_with_subscriber_count_at_least(self, topics: List[Any], min_c: int) -> bool:
        subs = getattr(self, '_subscribers', getattr(self, 'subscribers', {}))
        return any(len(subs.get(t, [])) >= min_c for t in topics)

    def has_all_topics_with_subscriber_count_at_most(self, topics: List[Any], max_c: int) -> bool:
        subs = getattr(self, '_subscribers', getattr(self, 'subscribers', {}))
        return bool(topics) and all(len(subs.get(t, [])) <= max_c for t in topics)

    def has_any_topic_with_subscriber_count_at_most(self, topics: List[Any], max_c: int) -> bool:
        subs = getattr(self, '_subscribers', getattr(self, 'subscribers', {}))
        return any(len(subs.get(t, [])) <= max_c for t in topics)

    def has_any_event_in_log_matching_topics(self, topics: List[Any]) -> bool:
        log = getattr(self, 'event_log', [])
        return any(getattr(e, 'topic', None) in topics for e in log)

    def has_all_events_in_log_matching_topics(self, topics: List[Any]) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(getattr(e, 'topic', None) in topics for e in log)

    def has_any_event_with_payload_keys_count_in_range(self, min_k: int, max_k: int) -> bool:
        log = getattr(self, 'event_log', [])
        return any(isinstance(getattr(e, 'payload', None), dict) and min_k <= len(e.payload) <= max_k for e in log)

    def has_all_events_with_payload_keys_count_in_range(self, min_k: int, max_k: int) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(isinstance(getattr(e, 'payload', None), dict) and min_k <= len(e.payload) <= max_k for e in log)

    def has_all_events_in_log_matching_payload_keys(self, keys: List[str]) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(isinstance(getattr(e, 'payload', None), dict) and all(k in e.payload for k in keys) for e in log)

    def has_any_event_in_log_matching_payload_keys(self, keys: List[str]) -> bool:
        log = getattr(self, 'event_log', [])
        return any(isinstance(getattr(e, 'payload', None), dict) and all(k in e.payload for k in keys) for e in log)

    def has_all_topics_with_exact_subscriber_counts(self, topic_count_dict: Dict[Any, int]) -> bool:
        subs = getattr(self, '_subscribers', getattr(self, 'subscribers', {}))
        return bool(topic_count_dict) and all(len(subs.get(t, [])) == cnt for t, cnt in topic_count_dict.items())

    def has_any_topic_with_exact_subscriber_count_in_dict(self, topic_count_dict: Dict[Any, int]) -> bool:
        subs = getattr(self, '_subscribers', getattr(self, 'subscribers', {}))
        return any(len(subs.get(t, [])) == cnt for t, cnt in topic_count_dict.items())

    def has_all_events_with_exact_payload_key_count(self, count: int) -> bool:
        log = getattr(self, 'event_log', [])
        return bool(log) and all(isinstance(getattr(e, 'payload', None), dict) and len(e.payload) == count for e in log)

    def has_any_event_with_exact_payload_key_count(self, count: int) -> bool:
        log = getattr(self, 'event_log', [])
        return any(isinstance(getattr(e, 'payload', None), dict) and len(e.payload) == count for e in log)

    def has_all_events_matching_topic_and_keys(self, topic: Any, keys: List[str]) -> bool:
        log = getattr(self, 'event_log', [])
        matching = [e for e in log if getattr(e, 'topic', None) == topic]
        return bool(matching) and all(isinstance(getattr(e, 'payload', None), dict) and all(k in e.payload for k in keys) for e in matching)

    def has_any_event_matching_topic_and_keys(self, topic: Any, keys: List[str]) -> bool:
        log = getattr(self, 'event_log', [])
        return any(getattr(e, 'topic', None) == topic and isinstance(getattr(e, 'payload', None), dict) and all(k in e.payload for k in keys) for e in log)

    def has_all_topics_with_subscriber_count_in_range_dict(self, range_dict: Dict[Any, Tuple[int, int]]) -> bool:
        subs = getattr(self, '_subscribers', getattr(self, 'subscribers', {}))
        return bool(range_dict) and all(min_c <= len(subs.get(t, [])) <= max_c for t, (min_c, max_c) in range_dict.items())

    def has_any_topic_with_subscriber_count_in_range_dict(self, range_dict: Dict[Any, Tuple[int, int]]) -> bool:
        subs = getattr(self, '_subscribers', getattr(self, 'subscribers', {}))
        return any(min_c <= len(subs.get(t, [])) <= max_c for t, (min_c, max_c) in range_dict.items())

    def has_all_events_matching_topic_and_payload_value(self, topic: Any, key: str, value: Any) -> bool:
        log = getattr(self, 'event_log', [])
        matching = [e for e in log if getattr(e, 'topic', None) == topic]
        return bool(matching) and all(isinstance(getattr(e, 'payload', None), dict) and e.payload.get(key) == value for e in matching)

    def has_all_events_matching_topic_and_payload_value_type(self, topic: Any, key: str, expected_type: type) -> bool:
        """Check if all events for a topic have payload[key] matching expected_type."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        return bool(matching) and all(isinstance(getattr(e, "payload", None), dict) and isinstance(e.payload.get(key), expected_type) for e in matching)

    def has_any_event_matching_topic_and_payload_value_type(self, topic: Any, key: str, expected_type: type) -> bool:
        """Check if any event for a topic has payload[key] matching expected_type."""
        log = getattr(self, "event_log", [])
        for e in log:
            if getattr(e, "topic", None) == topic:
                if isinstance(getattr(e, "payload", None), dict) and isinstance(e.payload.get(key), expected_type):
                    return True
        return False

    def has_all_events_matching_topic_and_payload_value_prefix_and_suffix(self, topic: Any, key: str, prefix: str, suffix: str) -> bool:
        """Check if all events for a topic have payload[key] matching prefix and suffix."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching:
            return False
        p_lower = prefix.lower()
        s_lower = suffix.lower()
        return all(isinstance(getattr(e, "payload", None), dict) and key in e.payload and str(e.payload[key]).lower().startswith(p_lower) and str(e.payload[key]).lower().endswith(s_lower) for e in matching)

    def has_any_event_matching_topic_and_payload_value_prefix_and_suffix(self, topic: Any, key: str, prefix: str, suffix: str) -> bool:
        """Check if any event for a topic has payload[key] matching prefix and suffix."""
        log = getattr(self, "event_log", [])
        p_lower = prefix.lower()
        s_lower = suffix.lower()
        for e in log:
            if getattr(e, "topic", None) == topic:
                if isinstance(getattr(e, "payload", None), dict) and key in e.payload:
                    val = str(e.payload[key]).lower()
                    if val.startswith(p_lower) and val.endswith(s_lower):
                        return True
        return False

    def has_all_events_matching_topic_and_payload_keys_exact_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have payload key count present in the given list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(counts)
        return all(isinstance(getattr(e, "payload", None), dict) and len(e.payload) in clean_counts for e in matching)

    def has_all_events_matching_topic_and_payload_keys_count_in_range_list(self, topic: Any, ranges: List[Any]) -> bool:
        """Check if all events for a topic have payload key counts matching any [min_k, max_k] range."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not ranges:
            return False
        return all(isinstance(getattr(e, "payload", None), dict) and any(min_k <= len(e.payload) <= max_k for min_k, max_k in ranges) for e in matching)

    def has_any_event_matching_topic_and_payload_keys_count_in_range_list(self, topic: Any, ranges: List[Any]) -> bool:
        """Check if any event for a topic has payload key count matching any [min_k, max_k] range."""
        log = getattr(self, "event_log", [])
        if not ranges:
            return False
        for e in log:
            if getattr(e, "topic", None) == topic:
                if isinstance(getattr(e, "payload", None), dict) and any(min_k <= len(e.payload) <= max_k for min_k, max_k in ranges):
                    return True
        return False

    def has_all_events_matching_topic_and_keys_count_exact(self, topic: Any, count: int) -> bool:
        """Check if all events for a topic have exactly count payload keys."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching:
            return False
        return all(isinstance(getattr(e, "payload", None), dict) and len(e.payload) == count for e in matching)

    def has_all_events_matching_topic_and_payload_value_type_in_list(self, topic: Any, key: str, types: List[type]) -> bool:
        """Check if all events for a topic have payload[key] matching any type in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not types:
            return False
        clean_types = tuple(types)
        return all(isinstance(getattr(e, "payload", None), dict) and key in e.payload and isinstance(e.payload[key], clean_types) for e in matching)

    def has_any_event_matching_topic_and_payload_value_type_in_list(self, topic: Any, key: str, types: List[type]) -> bool:
        """Check if any event for a topic has payload[key] matching any type in the list."""
        log = getattr(self, "event_log", [])
        if not types:
            return False
        clean_types = tuple(types)
        for e in log:
            if getattr(e, "topic", None) == topic:
                if isinstance(getattr(e, "payload", None), dict) and key in e.payload:
                    if isinstance(e.payload[key], clean_types):
                        return True
        return False

    def has_any_topic_with_subscriber_count_in_range_list(self, triplets: List[Tuple[Any, int, int]]) -> bool:
        """Check if any given (topic, min_count, max_count) triplet has subscriber count in range."""
        if not triplets:
            return False
        for topic, min_c, max_c in triplets:
            subs = self._subscribers.get(topic, [])
            if min_c <= len(subs) <= max_c:
                return True
        return False

    def has_all_events_matching_topic_and_payload_value_suffix_in_list(self, topic: Any, key: str, suffixes: List[str]) -> bool:
        """Check if all events for a topic have payload[key] ending with any suffix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(isinstance(getattr(e, "payload", None), dict) and key in e.payload and any(str(e.payload[key]).lower().endswith(sfx) for sfx in clean_suffixes) for e in matching)

    def has_any_event_matching_topic_and_payload_value_suffix_in_list(self, topic: Any, key: str, suffixes: List[str]) -> bool:
        """Check if any event for a topic has payload[key] ending with any suffix in the list."""
        log = getattr(self, "event_log", [])
        if not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        for e in log:
            if getattr(e, "topic", None) == topic:
                if isinstance(getattr(e, "payload", None), dict) and key in e.payload:
                    if any(str(e.payload[key]).lower().endswith(sfx) for sfx in clean_suffixes):
                        return True
        return False

    def has_all_topics_with_subscriber_count_at_most_in_list(self, pairs: List[Tuple[Any, int]]) -> bool:
        """Check if all given (topic, max_count) pairs have at most max_count subscribers."""
        if not pairs:
            return False
        return all(len(self._subscribers.get(t, [])) <= max_c for t, max_c in pairs)

    def has_all_events_matching_topic_and_payload_value_prefix_in_list(self, topic: Any, key: str, prefixes: List[str]) -> bool:
        """Check if all events for a topic have payload[key] starting with any prefix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(isinstance(getattr(e, "payload", None), dict) and key in e.payload and any(str(e.payload[key]).lower().startswith(pfx) for pfx in clean_prefixes) for e in matching)

    def has_any_event_matching_topic_and_payload_value_prefix_in_list(self, topic: Any, key: str, prefixes: List[str]) -> bool:
        """Check if any event for a topic has payload[key] starting with any prefix in the list."""
        log = getattr(self, "event_log", [])
        if not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for e in log:
            if getattr(e, "topic", None) == topic:
                if isinstance(getattr(e, "payload", None), dict) and key in e.payload:
                    if any(str(e.payload[key]).lower().startswith(pfx) for pfx in clean_prefixes):
                        return True
        return False

    def has_all_topics_with_subscriber_count_at_least_in_list(self, pairs: List[Tuple[Any, int]]) -> bool:
        """Check if all given (topic, min_count) pairs have at least min_count subscribers."""
        if not pairs:
            return False
        return all(len(self._subscribers.get(t, [])) >= min_c for t, min_c in pairs)

    def has_all_events_matching_topic_and_payload_value_in_list(self, topic: Any, key: str, allowed_values: List[Any]) -> bool:
        """Check if all events for a topic have payload[key] in allowed_values."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not allowed_values:
            return False
        return all(isinstance(getattr(e, "payload", None), dict) and e.payload.get(key) in allowed_values for e in matching)

    def has_any_event_matching_topic_and_payload_value_in_list(self, topic: Any, key: str, allowed_values: List[Any]) -> bool:
        """Check if any event for a topic has payload[key] in allowed_values."""
        log = getattr(self, "event_log", [])
        if not allowed_values:
            return False
        for e in log:
            if getattr(e, "topic", None) == topic:
                if isinstance(getattr(e, "payload", None), dict) and e.payload.get(key) in allowed_values:
                    return True
        return False

    def has_all_topics_with_exact_subscriber_count_in_list(self, topics: List[Any], count: int) -> bool:
        """Check if all given topics have exactly count subscribers."""
        if not topics:
            return False
        return all(len(self._subscribers.get(t, [])) == count for t in topics)

    def has_all_topics_with_subscriber_count_in_range_list(self, triplets: List[Tuple[Any, int, int]]) -> bool:
        """Check if all given (topic, min_count, max_count) triplets have subscriber counts in range."""
        if not triplets:
            return False
        for topic, min_c, max_c in triplets:
            subs = self._subscribers.get(topic, [])
            if not (min_c <= len(subs) <= max_c):
                return False
        return True

    def has_all_events_matching_topic_and_keys_in_list(self, topic: Any, keys: List[str]) -> bool:
        """Check if all events for a topic have payloads containing all given keys."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not keys:
            return False
        clean_keys = set(keys)
        return all(isinstance(getattr(e, "payload", None), dict) and clean_keys.issubset(e.payload.keys()) for e in matching)

    def has_any_event_matching_topic_and_keys_in_list(self, topic: Any, keys: List[str]) -> bool:
        """Check if any event for a topic has payload containing all given keys."""
        log = getattr(self, "event_log", [])
        if not keys:
            return False
        clean_keys = set(keys)
        for e in log:
            if getattr(e, "topic", None) == topic:
                if isinstance(getattr(e, "payload", None), dict) and clean_keys.issubset(e.payload.keys()):
                    return True
        return False

    def has_all_topics_with_exact_subscriber_counts_in_list(self, pairs: List[Tuple[Any, int]]) -> bool:
        """Check if all given (topic, count) pairs have exact subscriber counts."""
        if not pairs:
            return False
        return all(len(self._subscribers.get(topic, [])) == count for topic, count in pairs)

    def has_any_event_matching_topic_and_payload_value(self, topic: Any, key: str, value: Any) -> bool:
        log = getattr(self, 'event_log', [])
        return any(getattr(e, 'topic', None) == topic and isinstance(getattr(e, 'payload', None), dict) and e.payload.get(key) == value for e in log)








    def has_all_events_matching_topic_and_payload_key_prefix_in_list(self, topic: Any, prefixes: List[str]) -> bool:
        """Check if all events for a topic have all payload keys starting with any prefix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_key_prefix_in_list(self, topic: Any, prefixes: List[str]) -> bool:
        """Check if any event for a topic has any payload key starting with any prefix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_exact_length_in_list(self, topic: Any, lengths: List[int]) -> bool:
        """Check if all events for a topic have all string payload values with lengths in the given list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not lengths:
            return False
        clean_lengths = set(lengths)
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            str_vals = [v for v in payload.values() if isinstance(v, str)]
            if not str_vals or not all(len(v) in clean_lengths for v in str_vals):
                return False
        return True

    def has_all_events_matching_topic_and_payload_key_suffix_in_list(self, topic: Any, suffixes: List[str]) -> bool:
        """Check if all events for a topic have all payload keys ending with any suffix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(any(str(k).lower().endswith(sfx) for sfx in clean_suffixes) for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_key_suffix_in_list(self, topic: Any, suffixes: List[str]) -> bool:
        """Check if any event for a topic has any payload key ending with any suffix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(any(str(k).lower().endswith(sfx) for sfx in clean_suffixes) for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have number of payload keys present in counts list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(counts)
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict):
                return False
            if len(payload) not in clean_counts:
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has number of payload keys present in counts list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(counts)
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and len(payload) in clean_counts:
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_exact_length_in_list(self, topic: Any, lengths: List[int]) -> bool:
        """Check if all events for a topic have all payload key lengths present in lengths list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not lengths:
            return False
        clean_lengths = set(lengths)
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(len(str(k)) in clean_lengths for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_exact_length_in_list(self, topic: Any, lengths: List[int]) -> bool:
        """Check if any event for a topic has any payload key length present in lengths list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not lengths:
            return False
        clean_lengths = set(lengths)
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(len(str(k)) in clean_lengths for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_value_words_in_list(self, topic: Any, words: List[str]) -> bool:
        """Check if all events for a topic have all string payload values containing at least one word from the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            str_vals = [v for v in payload.values() if isinstance(v, str)]
            if not str_vals or not all(any(w in v.lower() for w in clean_words) for v in str_vals):
                return False
        return True

    def has_any_event_matching_topic_and_payload_value_words_in_list(self, topic: Any, words: List[str]) -> bool:
        """Check if any event for a topic has any string payload value containing any word from the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict):
                for v in payload.values():
                    if isinstance(v, str) and any(w in v.lower() for w in clean_words):
                        return True
        return False

    def has_all_events_matching_topic_and_payload_key_words_in_list(self, topic: Any, words: List[str]) -> bool:
        """Check if all events for a topic have all payload keys containing at least one word from the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(any(w in str(k).lower() for w in clean_words) for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_key_words_in_list(self, topic: Any, words: List[str]) -> bool:
        """Check if any event for a topic has any payload key containing any word from the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(any(w in str(k).lower() for w in clean_words) for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_value_length_in_range_list(self, topic: Any, ranges: List[Any]) -> bool:
        """Check if all events for a topic have all string payload values matching any [min_l, max_l] range."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not ranges:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            str_vals = [v for v in payload.values() if isinstance(v, str)]
            if not str_vals or not all(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in str_vals):
                return False
        return True

    def has_any_event_matching_topic_and_payload_value_length_in_range_list(self, topic: Any, ranges: List[Any]) -> bool:
        """Check if any event for a topic has any string payload value matching any [min_l, max_l] range."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not ranges:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict):
                for v in payload.values():
                    if isinstance(v, str) and any(min_l <= len(v) <= max_l for min_l, max_l in ranges):
                        return True
        return False

    def has_all_events_matching_topic_and_payload_key_length_in_range_list(self, topic: Any, ranges: List[Any]) -> bool:
        """Check if all events for a topic have all payload keys matching any [min_l, max_l] range."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not ranges:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_key_length_in_range_list(self, topic: Any, ranges: List[Any]) -> bool:
        """Check if any event for a topic has any payload key matching any [min_l, max_l] range."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not ranges:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_value_exact_length_in_list(self, topic: Any, lengths: List[int]) -> bool:
        """Check if all events for a topic have all string payload values with lengths in the given list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not lengths:
            return False
        clean_lengths = set(lengths)
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            str_vals = [v for v in payload.values() if isinstance(v, str)]
            if not str_vals or not all(len(v) in clean_lengths for v in str_vals):
                return False
        return True

    def has_any_event_matching_topic_and_payload_value_exact_length_in_list(self, topic: Any, lengths: List[int]) -> bool:
        """Check if any event for a topic has any string payload value with length in the given list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not lengths:
            return False
        clean_lengths = set(lengths)
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict):
                for v in payload.values():
                    if isinstance(v, str) and len(v) in clean_lengths:
                        return True
        return False

    def has_all_events_matching_topic_and_payload_value_prefix_in_prefix_list(self, topic: Any, prefixes: List[str]) -> bool:
        """Check if all events for a topic have all string payload values starting with any prefix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            str_vals = [v for v in payload.values() if isinstance(v, str)]
            if not str_vals or not all(any(v.lower().startswith(pfx) for pfx in clean_prefixes) for v in str_vals):
                return False
        return True

    def has_any_event_matching_topic_and_payload_value_prefix_in_prefix_list(self, topic: Any, prefixes: List[str]) -> bool:
        """Check if any event for a topic has any string payload value starting with any prefix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict):
                for v in payload.values():
                    if isinstance(v, str) and any(v.lower().startswith(pfx) for pfx in clean_prefixes):
                        return True
        return False

    def has_all_events_matching_topic_and_payload_key_prefix_in_prefix_list(self, topic: Any, prefixes: List[str]) -> bool:
        """Check if all events for a topic have all payload keys starting with any prefix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_key_prefix_in_prefix_list(self, topic: Any, prefixes: List[str]) -> bool:
        """Check if any event for a topic has any payload key starting with any prefix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_value_suffix_in_suffix_list(self, topic: Any, suffixes: List[str]) -> bool:
        """Check if all events for a topic have all string payload values ending with any suffix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            str_vals = [v for v in payload.values() if isinstance(v, str)]
            if not str_vals or not all(any(v.lower().endswith(sfx) for sfx in clean_suffixes) for v in str_vals):
                return False
        return True

    def has_any_event_matching_topic_and_payload_value_suffix_in_suffix_list(self, topic: Any, suffixes: List[str]) -> bool:
        """Check if any event for a topic has any string payload value ending with any suffix in the list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict):
                for v in payload.values():
                    if isinstance(v, str) and any(v.lower().endswith(sfx) for sfx in clean_suffixes):
                        return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_words_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with word count in counts list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(counts)
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(len([w for w in str(k).replace("_", " ").split() if w]) in clean_counts for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_words_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload key with word count in counts list."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(counts)
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(len([w for w in str(k).replace("_", " ").split() if w]) in clean_counts for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_length_at_least_in_list(self, topic: Any, min_lengths: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with length >= at least one value in min_lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(any(len(str(k)) >= m for m in clean_mins) for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_length_at_least_in_list(self, topic: Any, min_lengths: List[int]) -> bool:
        """Check if any event for a topic has any payload key with length >= at least one value in min_lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(any(len(str(k)) >= m for m in clean_mins) for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_matching_length_at_least_in_list(self, topic: Any, min_lengths: List[int]) -> bool:
        """Check if all events for a topic have all payload values with length >= at least one value in min_lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(any(len(str(v)) >= m for m in clean_mins) for v in payload.values()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_values_matching_length_at_least_in_list(self, topic: Any, min_lengths: List[int]) -> bool:
        """Check if any event for a topic has any payload value with length >= at least one value in min_lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not min_lengths:
            return False
        clean_mins = [int(m) for m in min_lengths if isinstance(m, (int, float))]
        if not clean_mins:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(any(len(str(v)) >= m for m in clean_mins) for v in payload.values()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_length_at_most_in_list(self, topic: Any, max_lengths: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with length <= at least one value in max_lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(any(len(str(k)) <= m for m in clean_maxs) for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_length_at_most_in_list(self, topic: Any, max_lengths: List[int]) -> bool:
        """Check if any event for a topic has any payload key with length <= at least one value in max_lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(any(len(str(k)) <= m for m in clean_maxs) for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_matching_length_at_most_in_list(self, topic: Any, max_lengths: List[int]) -> bool:
        """Check if all events for a topic have all payload values with length <= at least one value in max_lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(any(len(str(v)) <= m for m in clean_maxs) for v in payload.values()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_values_matching_length_at_most_in_list(self, topic: Any, max_lengths: List[int]) -> bool:
        """Check if any event for a topic has any payload value with length <= at least one value in max_lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not max_lengths:
            return False
        clean_maxs = [int(m) for m in max_lengths if isinstance(m, (int, float))]
        if not clean_maxs:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(any(len(str(v)) <= m for m in clean_maxs) for v in payload.values()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_exact_length_in_list(self, topic: Any, lengths: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with exact length in lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(len(str(k)) in clean_lens for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_exact_length_in_list(self, topic: Any, lengths: List[int]) -> bool:
        """Check if any event for a topic has any payload key with exact length in lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(len(str(k)) in clean_lens for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_matching_exact_length_in_list(self, topic: Any, lengths: List[int]) -> bool:
        """Check if all events for a topic have all payload values with exact length in lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(len(str(v)) in clean_lens for v in payload.values()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_values_matching_exact_length_in_list(self, topic: Any, lengths: List[int]) -> bool:
        """Check if any event for a topic has any payload value with exact length in lengths."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not lengths:
            return False
        clean_lens = set(int(l) for l in lengths if isinstance(l, (int, float)))
        if not clean_lens:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(len(str(v)) in clean_lens for v in payload.values()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_vowel_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with vowel count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(k) if ch in vowels) in clean_counts for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_vowel_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload key with vowel count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(k) if ch in vowels) in clean_counts for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_matching_vowel_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload values with vowel count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(v) if ch in vowels) in clean_counts for v in payload.values()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_values_matching_vowel_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload value with vowel count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(v) if ch in vowels) in clean_counts for v in payload.values()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_consonant_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with consonant count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(k) if ch.isalpha() and ch not in vowels) in clean_counts for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_consonant_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload key with consonant count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(k) if ch.isalpha() and ch not in vowels) in clean_counts for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_matching_consonant_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload values with consonant count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(v) if ch.isalpha() and ch not in vowels) in clean_counts for v in payload.values()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_values_matching_consonant_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload value with consonant count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        vowels = set("aeiouAEIOU")
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(v) if ch.isalpha() and ch not in vowels) in clean_counts for v in payload.values()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_digit_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with digit count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(k) if ch.isdigit()) in clean_counts for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_digit_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload key with digit count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(k) if ch.isdigit()) in clean_counts for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_matching_digit_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload values with digit count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(v) if ch.isdigit()) in clean_counts for v in payload.values()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_values_matching_digit_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload value with digit count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(v) if ch.isdigit()) in clean_counts for v in payload.values()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_uppercase_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with uppercase letter count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(k) if ch.isupper()) in clean_counts for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_uppercase_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload key with uppercase letter count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(k) if ch.isupper()) in clean_counts for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_matching_uppercase_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload values with uppercase letter count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(v) if ch.isupper()) in clean_counts for v in payload.values()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_values_matching_uppercase_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload value with uppercase letter count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(v) if ch.isupper()) in clean_counts for v in payload.values()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_lowercase_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with lowercase letter count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(k) if ch.islower()) in clean_counts for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_lowercase_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload key with lowercase letter count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(k) if ch.islower()) in clean_counts for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_matching_lowercase_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload values with lowercase letter count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(v) if ch.islower()) in clean_counts for v in payload.values()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_values_matching_lowercase_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload value with lowercase letter count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(v) if ch.islower()) in clean_counts for v in payload.values()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_alnum_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with alphanumeric character count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(k) if ch.isalnum()) in clean_counts for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_alnum_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload key with alphanumeric character count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(k) if ch.isalnum()) in clean_counts for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_matching_alnum_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload values with alphanumeric character count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(v) if ch.isalnum()) in clean_counts for v in payload.values()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_values_matching_alnum_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload value with alphanumeric character count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(v) if ch.isalnum()) in clean_counts for v in payload.values()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_keys_matching_alpha_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload keys with alphabetic character count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(k) if ch.isalpha()) in clean_counts for k in payload.keys()):
                return False
        return True

    def has_any_event_matching_topic_and_payload_keys_matching_alpha_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if any event for a topic has any payload key with alphabetic character count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if isinstance(payload, dict) and any(sum(1 for ch in str(k) if ch.isalpha()) in clean_counts for k in payload.keys()):
                return True
        return False

    def has_all_events_matching_topic_and_payload_values_matching_alpha_count_in_list(self, topic: Any, counts: List[int]) -> bool:
        """Check if all events for a topic have all payload values with alphabetic character count in counts."""
        log = getattr(self, "event_log", [])
        matching = [e for e in log if getattr(e, "topic", None) == topic]
        if not matching or not counts:
            return False
        clean_counts = set(int(c) for c in counts if isinstance(c, (int, float)))
        if not clean_counts:
            return False
        for e in matching:
            payload = getattr(e, "payload", {})
            if not isinstance(payload, dict) or not payload:
                return False
            if not all(sum(1 for ch in str(v) if ch.isalpha()) in clean_counts for v in payload.values()):
                return False
        return True























EVENT_BUS = EventBus()


