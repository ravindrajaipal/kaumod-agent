import inspect
import time
from collections import deque
from typing import Dict, Any, Callable, Optional, List

class BaseTool:
    def __init__(self, name: str, description: str, parameters: Optional[Dict[str, Any]] = None):
        self.name = name
        self.description = description
        self.parameters = parameters or {}

    def execute(self, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError

    def get_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters
        }


    def has_name_prefix(self, prefix: str) -> bool:
        return bool(self.name and self.name.lower().startswith(prefix.lower()))

    def has_description_word(self, word: str) -> bool:
        return bool(self.description and word.lower() in self.description.lower())

    def has_matching_name_and_description(self, name_word: str, desc_word: str) -> bool:
        return bool(self.name and name_word.lower() in self.name.lower() and self.description and desc_word.lower() in self.description.lower())

    def has_exact_name(self, expected_name: str) -> bool:
        return bool(self.name == expected_name)

    def has_description_length_at_least(self, length: int) -> bool:
        return len(self.description or '') >= length

    def has_name_suffix(self, suffix: str) -> bool:
        return bool(self.name and self.name.lower().endswith(suffix.lower()))


    def has_name_length_at_least(self, length: int) -> bool:
        return len(self.name or '') >= length

    def has_description_prefix(self, prefix: str) -> bool:
        return bool(self.description and self.description.lower().startswith(prefix.lower()))

    def has_all_name_words(self, words: List[str]) -> bool:
        name_lower = (self.name or '').lower()
        return all(w.lower() in name_lower for w in words)

    def has_description_suffix(self, suffix: str) -> bool:
        return bool(self.description and self.description.lower().endswith(suffix.lower()))

    def has_name_length_in_range(self, min_len: int, max_len: int) -> bool:
        return min_len <= len(getattr(self, 'name', '')) <= max_len

    def has_all_description_words(self, words: List[str]) -> bool:
        desc = getattr(self, 'description', '').lower()
        return bool(desc) and all(w.lower() in desc for w in words)

    def has_description_length_in_range(self, min_len: int, max_len: int) -> bool:
        return min_len <= len(getattr(self, 'description', '')) <= max_len

    def has_matching_name_word(self, word: str) -> bool:
        return bool(self.name and word.lower() in self.name.lower())

    def has_exact_description(self, expected_desc: str) -> bool:
        return bool(self.description == expected_desc)

    def has_matching_name_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        name = (self.name or '').lower()
        return name.startswith(prefix.lower()) and name.endswith(suffix.lower())

    def has_any_name_word(self, words: List[str]) -> bool:
        name = (self.name or '').lower()
        return any(w.lower() in name for w in words)

    def has_name_and_description_word(self, word: str) -> bool:
        w = word.lower()
        return bool(self.name and w in self.name.lower() and self.description and w in self.description.lower())

    def has_name_length_exact(self, length: int) -> bool:
        return len(getattr(self, 'name', '')) == length

    def has_description_length_exact(self, length: int) -> bool:
        return len(getattr(self, 'description', '')) == length

    def has_any_description_word(self, words: List[str]) -> bool:
        desc = getattr(self, 'description', '').lower()
        return any(w.lower() in desc for w in words)

    def has_matching_description_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        desc = getattr(self, 'description', '').lower()
        return desc.startswith(prefix.lower()) and desc.endswith(suffix.lower())

    def has_all_words_in_name_and_description(self, words: List[str]) -> bool:
        combined = f"{getattr(self, 'name', '')} {getattr(self, 'description', '')}".lower()
        return all(w.lower() in combined for w in words)

    def has_non_empty_description(self) -> bool:
        return bool(getattr(self, 'description', None))

    def has_name_length_at_most(self, length: int) -> bool:
        return len(getattr(self, 'name', '')) <= length

    def has_description_length_at_most(self, length: int) -> bool:
        return len(getattr(self, 'description', '')) <= length

    def has_any_word_in_name_and_description(self, words: List[str]) -> bool:
        combined = f"{getattr(self, 'name', '')} {getattr(self, 'description', '')}".lower()
        return any(w.lower() in combined for w in words)

    def has_non_empty_name(self) -> bool:
        return bool(getattr(self, 'name', None))

    def has_all_name_words_in_description(self) -> bool:
        name_words = [w for w in (self.name or '').lower().replace('_', ' ').split() if w]
        desc = (self.description or '').lower()
        return bool(name_words) and all(w in desc for w in name_words)

    def has_matching_name_and_description_prefix(self, prefix: str) -> bool:
        return bool(self.name and self.name.lower().startswith(prefix.lower()) and self.description and self.description.lower().startswith(prefix.lower()))

    def has_matching_name_and_description_suffix(self, suffix: str) -> bool:
        return bool(self.name and self.name.lower().endswith(suffix.lower()) and self.description and self.description.lower().endswith(suffix.lower()))

    def has_all_description_words_in_name(self, words: List[str]) -> bool:
        name = (self.name or '').lower()
        desc = (self.description or '').lower()
        return all(w.lower() in name and w.lower() in desc for w in words)

    def has_description_word_count_at_least(self, count: int) -> bool:
        words = [w for w in (self.description or '').split() if w]
        return len(words) >= count

    def has_description_word_count_at_most(self, count: int) -> bool:
        words = [w for w in (self.description or '').split() if w]
        return len(words) <= count

    def has_name_word_in_list(self, words: List[str]) -> bool:
        name = (self.name or '').lower()
        return any(w.lower() in name for w in words)

    def has_description_word_in_list(self, words: List[str]) -> bool:
        desc = (self.description or '').lower()
        return any(w.lower() in desc for w in words)

    def has_description_word_count_in_range(self, min_c: int, max_c: int) -> bool:
        words = [w for w in (self.description or '').split() if w]
        return min_c <= len(words) <= max_c

    def has_name_in_list(self, allowed_names: List[str]) -> bool:
        name = getattr(self, 'name', '') or ''
        return name in allowed_names

    def has_exact_description_word_count(self, count: int) -> bool:
        words = [w for w in (self.description or '').split() if w]
        return len(words) == count

    def has_name_word_count_at_least(self, count: int) -> bool:
        words = [w for w in (self.name or '').replace('_', ' ').replace('-', ' ').split() if w]
        return len(words) >= count

    def has_name_word_count_at_most(self, count: int) -> bool:
        words = [w for w in (self.name or '').replace('_', ' ').replace('-', ' ').split() if w]
        return len(words) <= count

    def has_description_in_list(self, allowed_descriptions: List[str]) -> bool:
        desc = getattr(self, 'description', '') or ''
        return desc in allowed_descriptions

    def has_name_word_count_in_range(self, min_c: int, max_c: int) -> bool:
        words = [w for w in (self.name or '').replace('_', ' ').replace('-', ' ').split() if w]
        return min_c <= len(words) <= max_c

    def has_exact_name_word_count(self, count: int) -> bool:
        words = [w for w in (self.name or '').replace('_', ' ').replace('-', ' ').split() if w]
        return len(words) == count

    def has_description_suffix_in_list(self, suffixes: List[str]) -> bool:
        desc = (self.description or '').lower()
        return any(desc.endswith(s.lower()) for s in suffixes)

    def has_description_prefix_in_list(self, prefixes: List[str]) -> bool:
        desc = (self.description or '').lower()
        return any(desc.startswith(p.lower()) for p in prefixes)

    def has_name_prefix_in_list(self, prefixes: List[str]) -> bool:
        name = (self.name or '').lower()
        return any(name.startswith(p.lower()) for p in prefixes)

    def has_name_suffix_in_list(self, suffixes: List[str]) -> bool:
        name = (self.name or '').lower()
        return any(name.endswith(s.lower()) for s in suffixes)

    def has_all_name_words_in_list(self, words: List[str]) -> bool:
        name_words = [w for w in (self.name or '').replace('_', ' ').replace('-', ' ').split() if w]
        allowed = [x.lower() for x in words]
        return bool(name_words) and all(w.lower() in allowed for w in name_words)

    def has_all_description_words_in_list(self, words: List[str]) -> bool:
        desc_words = [w for w in (self.description or '').split() if w]
        allowed = [x.lower() for x in words]
        return bool(desc_words) and all(w.lower() in allowed for w in desc_words)

    def has_matching_name_prefix_and_word(self, prefix: str, word: str) -> bool:
        name = (self.name or '').lower()
        return name.startswith(prefix.lower()) and word.lower() in name

    def has_matching_name_suffix_and_word(self, suffix: str, word: str) -> bool:
        name = (self.name or '').lower()
        return name.endswith(suffix.lower()) and word.lower() in name

    def has_matching_description_prefix_and_word(self, prefix: str, word: str) -> bool:
        desc = (self.description or '').lower()
        return desc.startswith(prefix.lower()) and word.lower() in desc

    def has_matching_description_suffix_and_word(self, suffix: str, word: str) -> bool:
        desc = (self.description or '').lower()
        return desc.endswith(suffix.lower()) and word.lower() in desc

    def has_matching_name_prefix_and_description_word(self, prefix: str, word: str) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '').lower()
        return name.startswith(prefix) and word.lower() in desc

    def has_matching_name_suffix_and_description_word(self, suffix: str, word: str) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '').lower()
        return name.endswith(suffix) and word.lower() in desc

    def has_matching_name_and_description_prefixes(self, name_prefix: str, desc_prefix: str) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '')
        return name.startswith(name_prefix) and desc.startswith(desc_prefix)

    def has_matching_name_and_description_suffixes(self, name_suffix: str, desc_suffix: str) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '')
        return name.endswith(name_suffix) and desc.endswith(desc_suffix)

    def has_matching_name_word_and_description_prefix(self, name_word: str, desc_prefix: str) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '')
        return name_word.lower() in name.lower() and desc.startswith(desc_prefix)

    def has_matching_name_word_and_description_suffix(self, name_word: str, desc_suffix: str) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '')
        return name_word.lower() in name.lower() and desc.endswith(desc_suffix)

    def has_matching_name_prefix_and_description_suffix(self, name_prefix: str, desc_suffix: str) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '')
        return name.startswith(name_prefix) and desc.endswith(desc_suffix)

    def has_matching_name_suffix_and_description_prefix(self, name_suffix: str, desc_prefix: str) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '')
        return name.endswith(name_suffix) and desc.startswith(desc_prefix)

    def has_matching_name_word_and_description_words(self, name_word: str, desc_words: List[str]) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '').lower()
        return name_word.lower() in name.lower() and all(w.lower() in desc for w in desc_words)

    def has_matching_name_words_and_description_word(self, name_words: List[str], desc_word: str) -> bool:
        name = getattr(self, 'name', '').lower()
        desc = getattr(self, 'description', '').lower()
        return all(w.lower() in name for w in name_words) and desc_word.lower() in desc

    def has_matching_name_prefix_and_description_prefix(self, name_prefix: str, desc_prefix: str) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '')
        return name.startswith(name_prefix) and desc.startswith(desc_prefix)

    def has_matching_name_suffix_and_description_suffix(self, name_suffix: str, desc_suffix: str) -> bool:
        name = getattr(self, 'name', '')
        desc = getattr(self, 'description', '')
        return name.endswith(name_suffix) and desc.endswith(desc_suffix)

    def has_matching_name_words_and_description_words(self, name_words: List[str], desc_words: List[str]) -> bool:
        name = getattr(self, 'name', '').lower()
        desc = getattr(self, 'description', '').lower()
        return all(nw.lower() in name for nw in name_words) and all(dw.lower() in desc for dw in desc_words)

    def has_name_word_count_exact(self, count: int) -> bool:
        name = getattr(self, 'name', '')
        words = name.replace('_', ' ').split()
        return len(words) == count

    def has_name_and_description_word_joint(self, word: str) -> bool:
        name = getattr(self, 'name', '').lower()
        desc = getattr(self, 'description', '').lower()
        w = word.lower()
        return w in name and w in desc

    def has_matching_name_prefix_and_words(self, prefix: str, words: List[str]) -> bool:
        name = getattr(self, 'name', '').lower()
        return name.startswith(prefix.lower()) and all(w.lower() in name for w in words)

    def has_matching_name_suffix_and_words(self, suffix: str, words: List[str]) -> bool:
        name = getattr(self, 'name', '').lower()
        return name.endswith(suffix.lower()) and all(w.lower() in name for w in words)

    def has_matching_name_word_and_description_word_joint(self, name_word: str, desc_word: str) -> bool:
        name = getattr(self, 'name', '').lower()
        desc = getattr(self, 'description', '').lower()
        return name_word.lower() in name and desc_word.lower() in desc

    def has_matching_name_prefix_and_description_word_joint(self, name_prefix: str, desc_word: str) -> bool:
        name = getattr(self, 'name', '').lower()
        desc = getattr(self, 'description', '').lower()
        return name.startswith(name_prefix.lower()) and desc_word.lower() in desc

    def has_matching_name_suffix_and_description_word_joint(self, name_suffix: str, desc_word: str) -> bool:
        name = getattr(self, 'name', '').lower()
        desc = getattr(self, 'description', '').lower()
        return name.endswith(name_suffix.lower()) and desc_word.lower() in desc

    def has_all_name_words_matching_length_at_least(self, min_len: int) -> bool:
        name = getattr(self, 'name', '')
        words = name.replace('_', ' ').split()
        return bool(words) and all(len(w) >= min_len for w in words)

    def has_all_name_words_matching_length_at_most(self, max_len: int) -> bool:
        name = getattr(self, 'name', '')
        words = name.replace('_', ' ').split()
        return bool(words) and all(len(w) <= max_len for w in words)

    def has_all_description_words_matching_length_at_least(self, min_len: int) -> bool:
        desc = getattr(self, 'description', '')
        words = desc.split()
        return bool(words) and all(len(w) >= min_len for w in words)

    def has_all_name_words_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all words in name have length >= at least one minimum in the given list."""
        if not self.name or not min_lengths:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        return all(any(len(w) >= ml for ml in min_lengths) for w in words)

    def has_any_name_word_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any word in name has length >= at least one minimum in the given list."""
        if not self.name or not min_lengths:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        return any(any(len(w) >= ml for ml in min_lengths) for w in words)

    def has_all_description_words_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all words in description start with any prefix in the given list."""
        if not self.description or not prefixes:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(w.lower().startswith(pfx) for pfx in clean_prefixes) for w in words)

    def has_all_description_words_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if all words in description start with any prefix in the given list."""
        if not self.description or not prefixes:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(w.lower().startswith(pfx) for pfx in clean_prefixes) for w in words)

    def has_any_description_word_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if any word in description starts with any prefix in the given list."""
        if not self.description or not prefixes:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(any(w.lower().startswith(pfx) for pfx in clean_prefixes) for w in words)

    def has_all_description_words_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if all words in description end with any suffix in the given list."""
        if not self.description or not suffixes:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(w.lower().endswith(sfx) for sfx in clean_suffixes) for w in words)

    def has_all_name_words_matching_length_in_length_list(self, lengths: List[int]) -> bool:
        """Check if all words in name have lengths present in the given length list."""
        if not self.name or not lengths:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_lengths = set(lengths)
        return all(len(w) in clean_lengths for w in words)

    def has_any_name_word_matching_length_in_length_list(self, lengths: List[int]) -> bool:
        """Check if any word in name has length present in the given length list."""
        if not self.name or not lengths:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        clean_lengths = set(lengths)
        return any(len(w) in clean_lengths for w in words)

    def has_all_description_words_matching_length_in_length_list(self, lengths: List[int]) -> bool:
        """Check if all words in description have lengths present in the given length list."""
        if not self.description or not lengths:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_lengths = set(lengths)
        return all(len(w) in clean_lengths for w in words)

    def has_all_name_words_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if all words in name match at least one prefix and one suffix from the given lists."""
        if not self.name or not prefixes or not suffixes:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return all(any(w.lower().startswith(pfx) for pfx in clean_prefixes) and any(w.lower().endswith(sfx) for sfx in clean_suffixes) for w in words)

    def has_any_name_word_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if any word in name matches at least one prefix and one suffix from the given lists."""
        if not self.name or not prefixes or not suffixes:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return any(any(w.lower().startswith(pfx) for pfx in clean_prefixes) and any(w.lower().endswith(sfx) for sfx in clean_suffixes) for w in words)

    def has_all_description_words_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if all words in description match at least one prefix and one suffix from the given lists."""
        if not self.description or not prefixes or not suffixes:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return all(any(w.lower().startswith(pfx) for pfx in clean_prefixes) and any(w.lower().endswith(sfx) for sfx in clean_suffixes) for w in words)

    def has_all_name_words_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if all words in name start with any prefix in the given list."""
        if not self.name or not prefixes:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(w.lower().startswith(pfx) for pfx in clean_prefixes) for w in words)

    def has_any_name_word_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if any word in name starts with any prefix in the given list."""
        if not self.name or not prefixes:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(any(w.lower().startswith(pfx) for pfx in clean_prefixes) for w in words)

    def has_all_name_words_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if all words in name end with any suffix in the given list."""
        if not self.name or not suffixes:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(w.lower().endswith(sfx) for sfx in clean_suffixes) for w in words)

    def has_all_name_words_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all words in name have lengths matching any [min_l, max_l] range in the list."""
        if not self.name or not ranges:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        return all(any(min_l <= len(w) <= max_l for min_l, max_l in ranges) for w in words)

    def has_any_name_word_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any word in name has length matching any [min_l, max_l] range in the list."""
        if not self.name or not ranges:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        return any(any(min_l <= len(w) <= max_l for min_l, max_l in ranges) for w in words)

    def has_all_description_words_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all words in description have lengths matching any [min_l, max_l] range in the list."""
        if not self.description or not ranges:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        return all(any(min_l <= len(w) <= max_l for min_l, max_l in ranges) for w in words)

    def has_all_name_words_matching_length_in_range(self, min_len: int, max_len: int) -> bool:
        """Check if all words in name have length within [min_len, max_len]."""
        if not self.name:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        return all(min_len <= len(w) <= max_len for w in words)

    def has_any_name_word_matching_length_in_range(self, min_len: int, max_len: int) -> bool:
        """Check if any word in name has length within [min_len, max_len]."""
        if not self.name:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        return any(min_len <= len(w) <= max_len for w in words)

    def has_all_description_words_matching_length_in_range(self, min_len: int, max_len: int) -> bool:
        """Check if all words in description have length within [min_len, max_len]."""
        if not self.description:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        return all(min_len <= len(w) <= max_len for w in words)

    def has_all_description_words_matching_length_at_most(self, max_len: int) -> bool:
        desc = getattr(self, 'description', '')
        words = desc.split()
        return bool(words) and all(len(w) <= max_len for w in words)

    def has_all_name_words_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all words in tool name end with any suffix in the list."""
        if not self.name or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        return all(any(w.lower().endswith(sfx) for sfx in clean_suffixes) for w in words)

    def has_any_name_word_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any word in tool name ends with any suffix in the list."""
        if not self.name or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        return any(any(w.lower().endswith(sfx) for sfx in clean_suffixes) for w in words)

    def has_all_description_words_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all words in description end with any suffix in the list."""
        if not self.description or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        return all(any(w.lower().endswith(sfx) for sfx in clean_suffixes) for w in words)

    def has_all_name_words_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all words in tool name start with any prefix in the list."""
        if not self.name or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        return all(any(w.lower().startswith(pfx) for pfx in clean_prefixes) for w in words)

    def has_any_name_word_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any word in tool name starts with any prefix in the list."""
        if not self.name or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        return any(any(w.lower().startswith(pfx) for pfx in clean_prefixes) for w in words)

    def has_any_description_word_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any word in description ends with any suffix in the list."""
        if not self.description or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        return any(any(w.lower().endswith(sfx) for sfx in clean_suffixes) for w in words)

    def has_any_description_word_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any word in description starts with any prefix in the list."""
        if not self.description or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        return any(any(w.lower().startswith(pfx) for pfx in clean_prefixes) for w in words)

    def has_all_name_words_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all words in tool name have lengths present in the given list."""
        if not self.name or not lengths:
            return False
        clean_lengths = set(lengths)
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        return all(len(w) in clean_lengths for w in words)

    def has_any_name_word_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any word in tool name has length present in the given list."""
        if not self.name or not lengths:
            return False
        clean_lengths = set(lengths)
        words = [w for w in self.name.replace("_", " ").split() if w]
        return any(len(w) in clean_lengths for w in words)

    def has_all_description_words_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all words in description have lengths present in the given list."""
        if not self.description or not lengths:
            return False
        clean_lengths = set(lengths)
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        return all(len(w) in clean_lengths for w in words)

    def has_any_description_word_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any word in description has length present in the given list."""
        if not self.description or not lengths:
            return False
        clean_lengths = set(lengths)
        words = [w for w in self.description.replace("_", " ").split() if w]
        return any(len(w) in clean_lengths for w in words)

    def has_all_name_words_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all words in tool name contain at least one substring from the word list."""
        if not self.name or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        name_words = [w for w in self.name.replace("_", " ").split() if w]
        if not name_words:
            return False
        return all(any(cw in nw.lower() for cw in clean_words) for nw in name_words)

    def has_any_name_word_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any word in tool name contains any substring from the word list."""
        if not self.name or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        name_words = [w for w in self.name.replace("_", " ").split() if w]
        return any(any(cw in nw.lower() for cw in clean_words) for nw in name_words)

    def has_all_description_words_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all words in description contain at least one substring from the word list."""
        if not self.description or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        desc_words = [w for w in self.description.replace("_", " ").split() if w]
        if not desc_words:
            return False
        return all(any(cw in dw.lower() for cw in clean_words) for dw in desc_words)

    def has_any_description_word_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any word in description contains any substring from the word list."""
        if not self.description or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        desc_words = [w for w in self.description.replace("_", " ").split() if w]
        return any(any(cw in dw.lower() for cw in clean_words) for dw in desc_words)

    def has_any_description_word_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any word in description has length matching any [min_l, max_l] range in the list."""
        if not self.description or not ranges:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        return any(any(min_l <= len(w) <= max_l for min_l, max_l in ranges) for w in words)

    def has_all_name_words_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all words in tool name have length <= at least one threshold in max_lengths."""
        if not self.name or not max_lengths:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        return all(any(len(w) <= m for m in max_lengths) for w in words)

    def has_any_name_word_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any word in tool name has length <= any threshold in max_lengths."""
        if not self.name or not max_lengths:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        return any(any(len(w) <= m for m in max_lengths) for w in words)

    def has_all_description_words_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all words in description have length <= at least one threshold in max_lengths."""
        if not self.description or not max_lengths:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        return all(any(len(w) <= m for m in max_lengths) for w in words)

    def has_any_description_word_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any word in description has length <= any threshold in max_lengths."""
        if not self.description or not max_lengths:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        return any(any(len(w) <= m for m in max_lengths) for w in words)

    def has_all_description_words_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all words in description have length >= at least one threshold in min_lengths."""
        if not self.description or not min_lengths:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        return all(any(len(w) >= m for m in min_lengths) for w in words)

    def has_any_description_word_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any word in description has length >= any threshold in min_lengths."""
        if not self.description or not min_lengths:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        return any(any(len(w) >= m for m in min_lengths) for w in words)

    def has_all_name_words_matching_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all words in tool name match at least one (prefix, word) pair in pairs."""
        if not self.name or not pairs:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        return all(
            any(
                w.lower().startswith(pfx.lower()) and cw.lower() in w.lower()
                for pfx, cw in pairs if pfx and cw
            )
            for w in words
        )

    def has_any_name_word_matching_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any word in tool name matches at least one (prefix, word) pair in pairs."""
        if not self.name or not pairs:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        return any(
            any(
                w.lower().startswith(pfx.lower()) and cw.lower() in w.lower()
                for pfx, cw in pairs if pfx and cw
            )
            for w in words
        )

    def has_all_name_words_matching_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all words in tool name match at least one (suffix, word) pair in pairs."""
        if not self.name or not pairs:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        return all(
            any(
                w.lower().endswith(sfx.lower()) and cw.lower() in w.lower()
                for sfx, cw in pairs if sfx and cw
            )
            for w in words
        )

    def has_any_name_word_matching_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any word in tool name matches at least one (suffix, word) pair in pairs."""
        if not self.name or not pairs:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        return any(
            any(
                w.lower().endswith(sfx.lower()) and cw.lower() in w.lower()
                for sfx, cw in pairs if sfx and cw
            )
            for w in words
        )

    def has_all_description_words_matching_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all words in description match at least one (prefix, word) pair in pairs."""
        if not self.description or not pairs:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        return all(
            any(
                w.lower().startswith(pfx.lower()) and cw.lower() in w.lower()
                for pfx, cw in pairs if pfx and cw
            )
            for w in words
        )

    def has_any_description_word_matching_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any word in description matches at least one (prefix, word) pair in pairs."""
        if not self.description or not pairs:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        return any(
            any(
                w.lower().startswith(pfx.lower()) and cw.lower() in w.lower()
                for pfx, cw in pairs if pfx and cw
            )
            for w in words
        )

    def has_all_description_words_matching_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all words in description match at least one (suffix, word) pair in pairs."""
        if not self.description or not pairs:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        return all(
            any(
                w.lower().endswith(sfx.lower()) and cw.lower() in w.lower()
                for sfx, cw in pairs if sfx and cw
            )
            for w in words
        )

    def has_any_description_word_matching_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any word in description matches at least one (suffix, word) pair in pairs."""
        if not self.description or not pairs:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        return any(
            any(
                w.lower().endswith(sfx.lower()) and cw.lower() in w.lower()
                for sfx, cw in pairs if sfx and cw
            )
            for w in words
        )

    def has_all_name_words_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all words in tool name have exact length in lengths."""
        if not self.name or not lengths:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_lens = set(lengths)
        return all(len(w) in clean_lens for w in words)

    def has_any_name_word_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any word in tool name has exact length in lengths."""
        if not self.name or not lengths:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_lens = set(lengths)
        return any(len(w) in clean_lens for w in words)

    def has_all_description_words_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all words in tool description have exact length in lengths."""
        if not self.description or not lengths:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_lens = set(lengths)
        return all(len(w) in clean_lens for w in words)

    def has_any_description_word_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any word in tool description has exact length in lengths."""
        if not self.description or not lengths:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_lens = set(lengths)
        return any(len(w) in clean_lens for w in words)

    def has_all_name_words_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool name have vowel count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in w if c in vowels) in clean_counts for w in words)

    def has_any_name_word_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool name has vowel count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in w if c in vowels) in clean_counts for w in words)

    def has_all_description_words_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool description have vowel count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in w if c in vowels) in clean_counts for w in words)

    def has_any_description_word_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool description have vowel count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in w if c in vowels) in clean_counts for w in words)

    def has_all_name_words_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool name have consonant count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in w if c.isalpha() and c not in vowels) in clean_counts for w in words)

    def has_any_name_word_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool name has consonant count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in w if c.isalpha() and c not in vowels) in clean_counts for w in words)

    def has_all_description_words_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool description have consonant count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in w if c.isalpha() and c not in vowels) in clean_counts for w in words)

    def has_any_description_word_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool description has consonant count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in w if c.isalpha() and c not in vowels) in clean_counts for w in words)

    def has_all_name_words_matching_digit_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool name have digit count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if c.isdigit()) in clean_counts for w in words)

    def has_any_name_word_matching_digit_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool name has digit count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if c.isdigit()) in clean_counts for w in words)

    def has_all_description_words_matching_digit_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool description have digit count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if c.isdigit()) in clean_counts for w in words)

    def has_any_description_word_matching_digit_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool description has digit count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if c.isdigit()) in clean_counts for w in words)

    def has_all_name_words_matching_uppercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool name have uppercase letter count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if c.isupper()) in clean_counts for w in words)

    def has_any_name_word_matching_uppercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool name has uppercase letter count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if c.isupper()) in clean_counts for w in words)

    def has_all_description_words_matching_uppercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool description have uppercase letter count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if c.isupper()) in clean_counts for w in words)

    def has_any_description_word_matching_uppercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool description has uppercase letter count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if c.isupper()) in clean_counts for w in words)

    def has_all_name_words_matching_lowercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool name have lowercase letter count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if c.islower()) in clean_counts for w in words)

    def has_any_name_word_matching_lowercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool name has lowercase letter count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if c.islower()) in clean_counts for w in words)

    def has_all_description_words_matching_lowercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool description have lowercase letter count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if c.islower()) in clean_counts for w in words)

    def has_any_description_word_matching_lowercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool description has lowercase letter count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if c.islower()) in clean_counts for w in words)

    def has_all_name_words_matching_alnum_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool name have alphanumeric character count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if c.isalnum()) in clean_counts for w in words)

    def has_any_name_word_matching_alnum_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool name has alphanumeric character count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if c.isalnum()) in clean_counts for w in words)

    def has_all_description_words_matching_alnum_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool description have alphanumeric character count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if c.isalnum()) in clean_counts for w in words)

    def has_any_description_word_matching_alnum_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool description has alphanumeric character count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if c.isalnum()) in clean_counts for w in words)

    def has_all_name_words_matching_alpha_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool name have alphabetic character count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if c.isalpha()) in clean_counts for w in words)

    def has_any_name_word_matching_alpha_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool name has alphabetic character count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if c.isalpha()) in clean_counts for w in words)

    def has_all_description_words_matching_alpha_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool description have alphabetic character count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if c.isalpha()) in clean_counts for w in words)

    def has_any_description_word_matching_alpha_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool description has alphabetic character count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if c.isalpha()) in clean_counts for w in words)

    def has_all_name_words_matching_symbol_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool name have non-alphanumeric symbol count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if not c.isalnum()) in clean_counts for w in words)

    def has_any_name_word_matching_symbol_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool name has non-alphanumeric symbol count in counts."""
        if not self.name or not counts:
            return False
        words = [w for w in self.name.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if not c.isalnum()) in clean_counts for w in words)

    def has_all_description_words_matching_symbol_count_in_list(self, counts: List[int]) -> bool:
        """Check if all words in tool description have non-alphanumeric symbol count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in w if not c.isalnum()) in clean_counts for w in words)

    def has_any_description_word_matching_symbol_count_in_list(self, counts: List[int]) -> bool:
        """Check if any word in tool description has non-alphanumeric symbol count in counts."""
        if not self.description or not counts:
            return False
        words = [w for w in self.description.replace("_", " ").split() if w]
        if not words:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in w if not c.isalnum()) in clean_counts for w in words)
































class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
        self.execution_history: deque = deque(maxlen=1000)
        self._hist_append = self.execution_history.append
        self._schemas_cache: Optional[Dict[str, Dict[str, Any]]] = None

    def register(self, tool: BaseTool):
        self._tools[tool.name] = tool
        self._schemas_cache = None

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def unregister(self, name: str) -> bool:
        if name in self._tools:
            del self._tools[name]
            self._schemas_cache = None
            return True
        return False

    def list_tools(self) -> Dict[str, Dict[str, Any]]:
        if self._schemas_cache is None:
            self._schemas_cache = {name: tool.get_schema() for name, tool in self._tools.items()}
        return dict(self._schemas_cache)

    def execute(self, name: str, **kwargs) -> Dict[str, Any]:
        tool = self._tools.get(name)
        if not tool:
            return {
                "success": False,
                "error": f"Tool '{name}' not found in registry.",
                "duration_ms": 0.0
            }
        perf = time.perf_counter
        hist_append = self._hist_append
        start_time = perf()
        try:
            result = tool.execute(**kwargs) if kwargs else tool.execute()
            duration_ms = (perf() - start_time) * 1000.0
            hist_append({
                "tool": name,
                "input": kwargs,
                "success": result.get("success", True),
                "duration_ms": duration_ms
            })
            result["duration_ms"] = duration_ms
            return result
        except Exception as e:
            duration_ms = (perf() - start_time) * 1000.0
            err_str = str(e)
            hist_append({
                "tool": name,
                "input": kwargs,
                "success": False,
                "error": err_str,
                "duration_ms": duration_ms
            })
            return {
                "success": False,
                "error": err_str,
                "duration_ms": duration_ms
            }


    def has_tool(self, tool_name: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return tool_name in tools

    def has_all_tools(self, tool_names: List[str]) -> bool:
        return all(self.has_tool(name) for name in tool_names)

    def has_matching_tool_name_prefix(self, prefix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(name.lower().startswith(prefix.lower()) for name in tools.keys())


    def has_tools_count_at_least(self, count: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return len(tools) >= count

    def has_any_tool_matching_word(self, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(word.lower() in name.lower() for name in tools.keys())

    def has_all_tools_matching_prefix(self, names: List[str], prefix: str) -> bool:
        return all(self.has_tool(name) and name.lower().startswith(prefix.lower()) for name in names)

    def has_matching_tool_name_suffix(self, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(name.lower().endswith(suffix.lower()) for name in tools.keys())

    def has_exact_tool_description(self, tool_name: str, expected_desc: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool = tools.get(tool_name)
        return bool(tool and getattr(tool, 'description', '') == expected_desc)

    def has_tool_description_matching_word(self, tool_name: str, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool = tools.get(tool_name)
        return bool(tool and getattr(tool, 'description', None) and word.lower() in tool.description.lower())

    def has_tools_count_in_range(self, min_count: int, max_count: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return min_count <= len(tools) <= max_count

    def has_all_tools_matching_word(self, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(word.lower() in name.lower() for name in tools.keys())

    def has_matching_tool_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(name.lower().startswith(prefix.lower()) and name.lower().endswith(suffix.lower()) for name in tools.keys())

    def has_tool_description_prefix(self, tool_name: str, prefix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool = tools.get(tool_name)
        return bool(tool and getattr(tool, 'description', None) and tool.description.lower().startswith(prefix.lower()))

    def has_all_tools_matching_suffix(self, names: List[str], suffix: str) -> bool:
        return all(self.has_tool(name) and name.lower().endswith(suffix.lower()) for name in names)

    def has_any_tool_with_description_word(self, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(getattr(tool, 'description', None) and word.lower() in tool.description.lower() for tool in tools.values())

    def has_tool_description_suffix(self, tool_name: str, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool = tools.get(tool_name)
        return bool(tool and getattr(tool, 'description', None) and tool.description.lower().endswith(suffix.lower()))

    def has_matching_tool_name_word(self, tool_name: str, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return tool_name in tools and word.lower() in tool_name.lower()

    def has_all_tools_matching_prefix_and_suffix(self, names: List[str], prefix: str, suffix: str) -> bool:
        return all(self.has_tool(name) and name.lower().startswith(prefix.lower()) and name.lower().endswith(suffix.lower()) for name in names)

    def has_tools_count_exact(self, count: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return len(tools) == count

    def has_all_tools_with_description(self) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(bool(getattr(t, 'description', None)) for t in tools.values())

    def has_matching_tool_name_prefix_and_suffix(self, tool_name: str, prefix: str, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return tool_name in tools and tool_name.lower().startswith(prefix.lower()) and tool_name.lower().endswith(suffix.lower())

    def has_matching_tool_prefix_and_word(self, prefix: str, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(name.lower().startswith(prefix.lower()) and word.lower() in name.lower() for name in tools.keys())

    def has_all_tools_matching_name_word(self, names: List[str], word: str) -> bool:
        return all(self.has_tool(name) and word.lower() in name.lower() for name in names)

    def has_tool_description_length_at_least(self, tool_name: str, length: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool = tools.get(tool_name)
        desc = getattr(tool, 'description', '') if tool else ''
        return len(desc) >= length

    def has_tools_count_at_most(self, count: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return len(tools) <= count

    def has_tool_description_length_in_range(self, tool_name: str, min_len: int, max_len: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool = tools.get(tool_name)
        desc = getattr(tool, 'description', '') if tool else ''
        return min_len <= len(desc) <= max_len

    def has_matching_tool_description_prefix_and_suffix(self, tool_name: str, prefix: str, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool = tools.get(tool_name)
        desc = (getattr(tool, 'description', '') if tool else '').lower()
        return desc.startswith(prefix.lower()) and desc.endswith(suffix.lower())

    def has_matching_tool_suffix_and_word(self, suffix: str, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(name.lower().endswith(suffix.lower()) and word.lower() in name.lower() for name in tools.keys())

    def has_tool_description_length_exact(self, tool_name: str, length: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool = tools.get(tool_name)
        desc = getattr(tool, 'description', '') if tool else ''
        return len(desc) == length

    def has_all_tools_matching_description_word(self, names: List[str], word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return all(name in tools and bool(getattr(tools[name], 'description', None)) and word.lower() in tools[name].description.lower() for name in names)

    def has_tool_description_length_at_most(self, tool_name: str, length: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool = tools.get(tool_name)
        desc = getattr(tool, 'description', '') if tool else ''
        return len(desc) <= length

    def has_any_tool_matching_name_and_desc_word(self, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        w = word.lower()
        return any(w in name.lower() and bool(getattr(tool, 'description', None)) and w in tool.description.lower() for name, tool in tools.items())

    def has_matching_tool_name_word_in_list(self, tool_name: str, words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return tool_name in tools and any(w.lower() in tool_name.lower() for w in words)

    def has_matching_tool_description_word_in_list(self, tool_name: str, words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool = tools.get(tool_name)
        desc = getattr(tool, 'description', '') if tool else ''
        return bool(desc) and any(w.lower() in desc.lower() for w in words)

    def has_all_tool_names_in_list(self, name_list: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(name in name_list for name in tools.keys())

    def has_all_tools_with_description_length_at_least(self, min_length: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(len(getattr(t, 'description', '')) >= min_length for t in tools.values())

    def has_all_tools_with_description_length_at_most(self, max_length: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(len(getattr(t, 'description', '')) <= max_length for t in tools.values())

    def has_matching_tool_name_in_list(self, allowed_names: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(name in allowed_names for name in tools.keys())

    def has_any_tool_matching_description_prefix(self, prefix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(getattr(t, 'description', '').lower().startswith(prefix.lower()) for t in tools.values())

    def has_any_tool_matching_description_suffix(self, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(getattr(t, 'description', '').lower().endswith(suffix.lower()) for t in tools.values())

    def has_all_tools_with_description_length_in_range(self, min_len: int, max_len: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(min_len <= len(getattr(t, 'description', '')) <= max_len for t in tools.values())

    def has_any_tool_name_matching_word_in_list(self, words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(any(w.lower() in name.lower() for w in words) for name in tools.keys())

    def has_any_tool_matching_description_word_in_list(self, words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(any(w.lower() in getattr(t, 'description', '').lower() for w in words) for t in tools.values())

    def has_all_tools_with_name_length_at_least(self, min_length: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(len(name) >= min_length for name in tools.keys())

    def has_all_tools_with_name_length_at_most(self, max_length: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(len(name) <= max_length for name in tools.keys())

    def has_all_tools_with_name_length_in_range(self, min_len: int, max_len: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(min_len <= len(name) <= max_len for name in tools.keys())

    def has_all_tools_matching_description_word_in_list(self, words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(any(w.lower() in getattr(t, 'description', '').lower() for w in words) for t in tools.values())

    def has_any_tool_matching_name_prefix(self, prefix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(name.lower().startswith(prefix.lower()) for name in tools.keys())

    def has_any_tool_matching_name_suffix(self, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(name.lower().endswith(suffix.lower()) for name in tools.keys())

    def has_exact_tools_name_length(self, tool_name: str, length: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return tool_name in tools and len(tool_name) == length

    def has_any_tool_matching_name_and_description_word(self, name_word: str, desc_word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(name_word.lower() in name.lower() and desc_word.lower() in getattr(t, 'description', '').lower() for name, t in tools.items())

    def has_all_tools_matching_name_words(self, words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return bool(tools) and all(all(w.lower() in name.lower() for w in words) for name in tools.keys())

    def has_any_tool_matching_name_words(self, words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(all(w.lower() in name.lower() for w in words) for name in tools.keys())

    def has_any_tool_matching_description_words(self, words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        return any(all(w.lower() in getattr(t, 'description', '').lower() for w in words) for t in tools.values())

    def has_all_tools_matching_description_words(self, words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(all(w.lower() in getattr(t, 'description', '').lower() for w in words) for t in tool_objs)

    def has_any_tool_matching_name_prefix_in_list(self, prefixes: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(getattr(t, 'name', '').startswith(p) for p in prefixes) for t in tool_objs)

    def has_any_tool_matching_name_suffix_in_list(self, suffixes: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(getattr(t, 'name', '').endswith(s) for s in suffixes) for t in tool_objs)

    def has_all_tools_matching_name_prefix_in_list(self, prefixes: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(any(getattr(t, 'name', '').startswith(p) for p in prefixes) for t in tool_objs)

    def has_all_tools_matching_name_suffix_in_list(self, suffixes: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(any(getattr(t, 'name', '').endswith(s) for s in suffixes) for t in tool_objs)

    def has_any_tool_matching_description_prefix_in_list(self, prefixes: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(getattr(t, 'description', '').lower().startswith(p.lower()) for p in prefixes) for t in tool_objs)

    def has_all_tools_matching_description_prefix_in_list(self, prefixes: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(any(getattr(t, 'description', '').lower().startswith(p.lower()) for p in prefixes) for t in tool_objs)

    def has_any_tool_matching_description_suffix_in_list(self, suffixes: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(getattr(t, 'description', '').lower().endswith(s.lower()) for s in suffixes) for t in tool_objs)

    def has_all_tools_matching_description_suffix_in_list(self, suffixes: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(any(getattr(t, 'description', '').lower().endswith(s.lower()) for s in suffixes) for t in tool_objs)

    def has_all_tools_matching_name_word_in_list(self, words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(any(w.lower() in getattr(t, 'name', '').lower() for w in words) for t in tool_objs)

    def has_all_tools_with_name_and_description_word(self, name_word: str, desc_word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(name_word.lower() in getattr(t, 'name', '').lower() and desc_word.lower() in getattr(t, 'description', '').lower() for t in tool_objs)

    def has_all_tools_matching_name_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(getattr(t, 'name', '').lower().startswith(prefix.lower()) and getattr(t, 'name', '').lower().endswith(suffix.lower()) for t in tool_objs)

    def has_any_tool_matching_name_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(getattr(t, 'name', '').lower().startswith(prefix.lower()) and getattr(t, 'name', '').lower().endswith(suffix.lower()) for t in tool_objs)

    def has_all_tools_matching_name_and_description_words(self, name_words: List[str], desc_words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(all(nw.lower() in getattr(t, 'name', '').lower() for nw in name_words) and all(dw.lower() in getattr(t, 'description', '').lower() for dw in desc_words) for t in tool_objs)

    def has_any_tool_matching_name_and_description_words(self, name_words: List[str], desc_words: List[str]) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(all(nw.lower() in getattr(t, 'name', '').lower() for nw in name_words) and all(dw.lower() in getattr(t, 'description', '').lower() for dw in desc_words) for t in tool_objs)

    def has_all_tools_matching_name_prefix_and_desc_word(self, prefix: str, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(getattr(t, 'name', '').lower().startswith(prefix.lower()) and word.lower() in getattr(t, 'description', '').lower() for t in tool_objs)

    def has_any_tool_matching_name_prefix_and_desc_word(self, prefix: str, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(getattr(t, 'name', '').lower().startswith(prefix.lower()) and word.lower() in getattr(t, 'description', '').lower() for t in tool_objs)

    def has_all_tools_matching_name_suffix_and_desc_word(self, suffix: str, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(getattr(t, 'name', '').lower().endswith(suffix.lower()) and word.lower() in getattr(t, 'description', '').lower() for t in tool_objs)

    def has_any_tool_matching_name_suffix_and_desc_word(self, suffix: str, word: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(getattr(t, 'name', '').lower().endswith(suffix.lower()) and word.lower() in getattr(t, 'description', '').lower() for t in tool_objs)

    def has_all_tools_matching_description_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(getattr(t, 'description', '').lower().startswith(prefix.lower()) and getattr(t, 'description', '').lower().endswith(suffix.lower()) for t in tool_objs)

    def has_any_tool_matching_description_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(getattr(t, 'description', '').lower().startswith(prefix.lower()) and getattr(t, 'description', '').lower().endswith(suffix.lower()) for t in tool_objs)

    def has_all_tools_matching_description_length_in_range(self, min_len: int, max_len: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return bool(tool_objs) and all(min_len <= len(getattr(t, 'description', '')) <= max_len for t in tool_objs)

    def has_any_tool_matching_description_length_in_range(self, min_len: int, max_len: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(min_len <= len(getattr(t, 'description', '')) <= max_len for t in tool_objs)

    def has_all_tools_matching_name_prefix_and_desc_prefix_in_list(self, pairs: List[Any]) -> bool:
        """Check if all tools match at least one (name_prefix, desc_prefix) pair from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not pairs:
            return False
        clean_pairs = [(pfx1.lower(), pfx2.lower()) for pfx1, pfx2 in pairs if pfx1 and pfx2]
        if not clean_pairs:
            return False
        tool_items = tools.items() if isinstance(tools, dict) else [(getattr(t, "name", ""), t) for t in tools]
        return all(any(name.lower().startswith(p1) and getattr(tool, "description", "").lower().startswith(p2) for p1, p2 in clean_pairs) for name, tool in tool_items)

    def has_any_tool_matching_name_prefix_and_desc_prefix_in_list(self, pairs: List[Any]) -> bool:
        """Check if any tool matches at least one (name_prefix, desc_prefix) pair from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not pairs:
            return False
        clean_pairs = [(pfx1.lower(), pfx2.lower()) for pfx1, pfx2 in pairs if pfx1 and pfx2]
        if not clean_pairs:
            return False
        tool_items = tools.items() if isinstance(tools, dict) else [(getattr(t, "name", ""), t) for t in tools]
        return any(any(name.lower().startswith(p1) and getattr(tool, "description", "").lower().startswith(p2) for p1, p2 in clean_pairs) for name, tool in tool_items)

    def has_all_tools_matching_name_suffix_and_desc_suffix_in_list(self, pairs: List[Any]) -> bool:
        """Check if all tools match at least one (name_suffix, desc_suffix) pair from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not pairs:
            return False
        clean_pairs = [(sfx1.lower(), sfx2.lower()) for sfx1, sfx2 in pairs if sfx1 and sfx2]
        if not clean_pairs:
            return False
        tool_items = tools.items() if isinstance(tools, dict) else [(getattr(t, "name", ""), t) for t in tools]
        return all(any(name.lower().endswith(s1) and getattr(tool, "description", "").lower().endswith(s2) for s1, s2 in clean_pairs) for name, tool in tool_items)

    def has_all_tools_matching_name_prefix_and_desc_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all tools match at least one (prefix, desc_word) pair from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not pairs:
            return False
        clean_pairs = [(pfx.lower(), word.lower()) for pfx, word in pairs if pfx and word]
        if not clean_pairs:
            return False
        return all(any(name.lower().startswith(pfx) and word in getattr(tool, "description", "").lower() for pfx, word in clean_pairs) for name, tool in (tools.items() if isinstance(tools, dict) else [(getattr(t, "name", ""), t) for t in tools]))

    def has_any_tool_matching_name_prefix_and_desc_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any tool matches at least one (prefix, desc_word) pair from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not pairs:
            return False
        clean_pairs = [(pfx.lower(), word.lower()) for pfx, word in pairs if pfx and word]
        if not clean_pairs:
            return False
        return any(any(name.lower().startswith(pfx) and word in getattr(tool, "description", "").lower() for pfx, word in clean_pairs) for name, tool in (tools.items() if isinstance(tools, dict) else [(getattr(t, "name", ""), t) for t in tools]))

    def has_all_tools_matching_name_suffix_and_desc_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all tools match at least one (suffix, desc_word) pair from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not pairs:
            return False
        clean_pairs = [(sfx.lower(), word.lower()) for sfx, word in pairs if sfx and word]
        if not clean_pairs:
            return False
        return all(any(name.lower().endswith(sfx) and word in getattr(tool, "description", "").lower() for sfx, word in clean_pairs) for name, tool in (tools.items() if isinstance(tools, dict) else [(getattr(t, "name", ""), t) for t in tools]))

    def has_all_tools_matching_name_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all tools have names ending with any suffix in the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(name.lower().endswith(sfx) for sfx in clean_suffixes) for name in tools.keys())

    def has_any_tool_matching_name_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any tool has a name ending with any suffix in the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return any(any(name.lower().endswith(sfx) for sfx in clean_suffixes) for name in tools.keys())

    def has_all_tools_matching_description_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all tools have descriptions containing at least one word from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(w in getattr(t, "description", "").lower() for w in clean_words) for t in tool_objs)

    def has_all_tools_matching_description_word_in_word_list(self, words: List[str]) -> bool:
        """Check if all tools have descriptions containing at least one word from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(w in getattr(t, "description", "").lower() for w in clean_words) for t in tool_objs)

    def has_any_tool_matching_description_word_in_word_list(self, words: List[str]) -> bool:
        """Check if any tool has a description containing at least one word from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(w in getattr(t, "description", "").lower() for w in clean_words) for t in tool_objs)

    def has_all_tools_matching_name_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all tools have names starting with any prefix in the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(name.lower().startswith(pfx) for pfx in clean_prefixes) for name in tools.keys())

    def has_all_tools_matching_description_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if all tools have descriptions matching at least one prefix and one suffix from the given lists."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(getattr(t, "description", "").lower().startswith(pfx) for pfx in clean_prefixes) and any(getattr(t, "description", "").lower().endswith(sfx) for sfx in clean_suffixes) for t in tool_objs)

    def has_any_tool_matching_description_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if any tool has a description matching at least one prefix and one suffix from the given lists."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(getattr(t, "description", "").lower().startswith(pfx) for pfx in clean_prefixes) and any(getattr(t, "description", "").lower().endswith(sfx) for sfx in clean_suffixes) for t in tool_objs)

    def has_all_tools_with_description_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all tools have description lengths matching any [min_l, max_l] range in the list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not ranges:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(min_l <= len(getattr(t, "description", "")) <= max_l for min_l, max_l in ranges) for t in tool_objs)

    def has_all_tools_matching_name_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if all tools have names matching at least one prefix and one suffix from the given lists."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return all(any(name.lower().startswith(pfx) for pfx in clean_prefixes) and any(name.lower().endswith(sfx) for sfx in clean_suffixes) for name in tools.keys())

    def has_any_tool_matching_name_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if any tool has a name matching at least one prefix and one suffix from the given lists."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return any(any(name.lower().startswith(pfx) for pfx in clean_prefixes) and any(name.lower().endswith(sfx) for sfx in clean_suffixes) for name in tools.keys())

    def has_all_tools_with_name_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all tools have name lengths matching any [min_l, max_l] range in the list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not ranges:
            return False
        return all(any(min_l <= len(name) <= max_l for min_l, max_l in ranges) for name in tools.keys())

    def has_all_tools_matching_name_words_in_list(self, words: List[str]) -> bool:
        """Check if all tools have names containing at least one word from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in name.lower() for w in clean_words) for name in tools.keys())

    def has_any_tool_matching_name_words_in_list(self, words: List[str]) -> bool:
        """Check if any tool has a name containing at least one word from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in name.lower() for w in clean_words) for name in tools.keys())

    def has_all_tools_matching_description_words_in_list(self, words: List[str]) -> bool:
        """Check if all tools have descriptions containing at least one word from the given list."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(w in getattr(tool, "description", "").lower() for w in clean_words) for tool in tool_objs)

    def has_any_tool_matching_name_length_in_range(self, min_len: int, max_len: int) -> bool:
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(min_len <= len(getattr(t, 'name', '')) <= max_len for t in tool_objs)

    def has_all_tools_matching_description_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all tools have a description starting with any prefix in the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(getattr(t, 'description', '').lower().startswith(pfx) for pfx in clean_prefixes) for t in tool_objs)

    def has_any_tool_matching_description_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any tool has a description starting with any prefix in the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(getattr(t, 'description', '').lower().startswith(pfx) for pfx in clean_prefixes) for t in tool_objs)

    def has_all_tools_matching_description_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all tools have a description ending with any suffix in the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(getattr(t, 'description', '').lower().endswith(sfx) for sfx in clean_suffixes) for t in tool_objs)











    def has_any_tool_matching_name_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any tool has a name starting with any prefix in the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(getattr(t, 'name', '').lower().startswith(pfx) for pfx in clean_prefixes) for t in tool_objs)

    def has_any_tool_matching_description_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any tool has a description ending with any suffix in the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(getattr(t, 'description', '').lower().endswith(sfx) for sfx in clean_suffixes) for t in tool_objs)

    def has_all_tools_with_exact_name_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all tools have name length in the specified lengths list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not lengths:
            return False
        clean_lengths = set(lengths)
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(len(getattr(t, 'name', '')) in clean_lengths for t in tool_objs)

    def has_any_tool_with_exact_name_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any tool has name length in the specified lengths list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not lengths:
            return False
        clean_lengths = set(lengths)
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(len(getattr(t, 'name', '')) in clean_lengths for t in tool_objs)

    def has_all_tools_with_exact_description_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all tools have description length in the specified lengths list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not lengths:
            return False
        clean_lengths = set(lengths)
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(len(getattr(t, 'description', '')) in clean_lengths for t in tool_objs)

    def has_any_tool_with_exact_description_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any tool has description length in the specified lengths list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not lengths:
            return False
        clean_lengths = set(lengths)
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(len(getattr(t, 'description', '')) in clean_lengths for t in tool_objs)

    def has_all_tools_matching_name_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all tools have a name containing at least one word from the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(w in getattr(t, 'name', '').lower() for w in clean_words) for t in tool_objs)

    def has_any_tool_matching_name_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any tool has a name containing any word from the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(w in getattr(t, 'name', '').lower() for w in clean_words) for t in tool_objs)

    def has_any_tool_matching_description_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any tool has a description containing any word from the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(w in getattr(t, 'description', '').lower() for w in clean_words) for t in tool_objs)

    def has_all_tools_matching_name_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all tools have name lengths matching any [min_l, max_l] range in the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not ranges:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(min_l <= len(getattr(t, 'name', '')) <= max_l for min_l, max_l in ranges) for t in tool_objs)

    def has_any_tool_matching_name_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any tool has name length matching any [min_l, max_l] range in the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not ranges:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(min_l <= len(getattr(t, 'name', '')) <= max_l for min_l, max_l in ranges) for t in tool_objs)

    def has_all_tools_matching_description_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all tools have description lengths matching any [min_l, max_l] range in the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not ranges:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(min_l <= len(getattr(t, 'description', '')) <= max_l for min_l, max_l in ranges) for t in tool_objs)

    def has_any_tool_matching_description_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any tool has description length matching any [min_l, max_l] range in the list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not ranges:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(min_l <= len(getattr(t, 'description', '')) <= max_l for min_l, max_l in ranges) for t in tool_objs)

    def has_all_tools_matching_name_words_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have name word count present in the counts list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not counts:
            return False
        clean_counts = set(counts)
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(len([w for w in getattr(t, 'name', '').replace("_", " ").split() if w]) in clean_counts for t in tool_objs)

    def has_any_tool_matching_name_words_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has name word count present in the counts list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not counts:
            return False
        clean_counts = set(counts)
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(len([w for w in getattr(t, 'name', '').replace("_", " ").split() if w]) in clean_counts for t in tool_objs)

    def has_all_tools_matching_description_words_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have description word count present in the counts list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not counts:
            return False
        clean_counts = set(counts)
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(len([w for w in getattr(t, 'description', '').replace("_", " ").split() if w]) in clean_counts for t in tool_objs)

    def has_any_tool_matching_description_words_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has description word count present in the counts list."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not counts:
            return False
        clean_counts = set(counts)
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(len([w for w in getattr(t, 'description', '').replace("_", " ").split() if w]) in clean_counts for t in tool_objs)

    def has_all_tools_matching_name_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all tools have name matching at least one (prefix, word) pair in pairs."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not pairs:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(
            any(
                getattr(t, 'name', '').lower().startswith(pfx.lower()) and
                w.lower() in getattr(t, 'name', '').lower()
                for pfx, w in pairs if pfx and w
            )
            for t in tool_objs
        )

    def has_any_tool_matching_name_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any tool has name matching at least one (prefix, word) pair in pairs."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not pairs:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(
            any(
                getattr(t, 'name', '').lower().startswith(pfx.lower()) and
                w.lower() in getattr(t, 'name', '').lower()
                for pfx, w in pairs if pfx and w
            )
            for t in tool_objs
        )

    def has_all_tools_matching_name_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all tools have name matching at least one (suffix, word) pair in pairs."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not pairs:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(
            any(
                getattr(t, 'name', '').lower().endswith(sfx.lower()) and
                w.lower() in getattr(t, 'name', '').lower()
                for sfx, w in pairs if sfx and w
            )
            for t in tool_objs
        )

    def has_any_tool_matching_name_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any tool has name matching at least one (suffix, word) pair in pairs."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not pairs:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(
            any(
                getattr(t, 'name', '').lower().endswith(sfx.lower()) and
                w.lower() in getattr(t, 'name', '').lower()
                for sfx, w in pairs if sfx and w
            )
            for t in tool_objs
        )

    def has_all_tools_matching_description_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all tools have description matching at least one (prefix, word) pair in pairs."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not pairs:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(
            any(
                getattr(t, 'description', '').lower().startswith(pfx.lower()) and
                w.lower() in getattr(t, 'description', '').lower()
                for pfx, w in pairs if pfx and w
            )
            for t in tool_objs
        )

    def has_any_tool_matching_description_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any tool has description matching at least one (prefix, word) pair in pairs."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not pairs:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(
            any(
                getattr(t, 'description', '').lower().startswith(pfx.lower()) and
                w.lower() in getattr(t, 'description', '').lower()
                for pfx, w in pairs if pfx and w
            )
            for t in tool_objs
        )

    def has_all_tools_matching_description_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all tools have description matching at least one (suffix, word) pair in pairs."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not pairs:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(
            any(
                getattr(t, 'description', '').lower().endswith(sfx.lower()) and
                w.lower() in getattr(t, 'description', '').lower()
                for sfx, w in pairs if sfx and w
            )
            for t in tool_objs
        )

    def has_any_tool_matching_description_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any tool has description matching at least one (suffix, word) pair in pairs."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not pairs:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(
            any(
                getattr(t, 'description', '').lower().endswith(sfx.lower()) and
                w.lower() in getattr(t, 'description', '').lower()
                for sfx, w in pairs if sfx and w
            )
            for t in tool_objs
        )

    def has_all_tools_matching_name_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all tools have name length >= at least one threshold in min_lengths."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not min_lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return all(any(len(getattr(t, 'name', '')) >= m for m in min_lengths) for t in tool_objs)

    def has_any_tool_matching_name_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any tool has name length >= any threshold in min_lengths."""
        tools = self.tools if hasattr(self, 'tools') else getattr(self, '_tools', {})
        if not tools or not min_lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(len(getattr(t, 'name', '')) >= m for m in min_lengths) for t in tool_objs)

    def has_all_tools_matching_description_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all tools have description length >= at least one threshold in min_lengths."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not min_lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        return all(any(len(getattr(t, "description", "")) >= m for m in min_lengths) for t in tool_objs)

    def has_any_tool_matching_description_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any tool has description length >= at least one threshold in min_lengths."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not min_lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(len(getattr(t, "description", "")) >= m for m in min_lengths) for t in tool_objs)

    def has_all_tools_matching_name_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all tools have name length <= at least one threshold in max_lengths."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not max_lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        return all(any(len(getattr(t, "name", "")) <= m for m in max_lengths) for t in tool_objs)

    def has_any_tool_matching_name_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any tool has name length <= at least one threshold in max_lengths."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not max_lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(len(getattr(t, "name", "")) <= m for m in max_lengths) for t in tool_objs)

    def has_all_tools_matching_description_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all tools have description length <= at least one threshold in max_lengths."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not max_lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        return all(any(len(getattr(t, "description", "")) <= m for m in max_lengths) for t in tool_objs)

    def has_any_tool_matching_description_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any tool has description length <= at least one threshold in max_lengths."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not max_lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        return any(any(len(getattr(t, "description", "")) <= m for m in max_lengths) for t in tool_objs)

    def has_all_tools_matching_name_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all tools have name length in lengths."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_lens = set(lengths)
        return all(len(getattr(t, "name", "")) in clean_lens for t in tool_objs)

    def has_any_tool_matching_name_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any tool has name length in lengths."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_lens = set(lengths)
        return any(len(getattr(t, "name", "")) in clean_lens for t in tool_objs)

    def has_all_tools_matching_description_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all tools have description length in lengths."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_lens = set(lengths)
        return all(len(getattr(t, "description", "")) in clean_lens for t in tool_objs)

    def has_any_tool_matching_description_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any tool has description length in lengths."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not lengths:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_lens = set(lengths)
        return any(len(getattr(t, "description", "")) in clean_lens for t in tool_objs)

    def has_all_tools_matching_name_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have name vowel count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in getattr(t, "name", "") if c in vowels) in clean_counts for t in tool_objs)

    def has_any_tool_matching_name_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has name vowel count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in getattr(t, "name", "") if c in vowels) in clean_counts for t in tool_objs)

    def has_all_tools_matching_description_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have description vowel count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in getattr(t, "description", "") if c in vowels) in clean_counts for t in tool_objs)

    def has_any_tool_matching_description_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has description vowel count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in getattr(t, "description", "") if c in vowels) in clean_counts for t in tool_objs)

    def has_all_tools_matching_name_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have name consonant count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in getattr(t, "name", "") if c.isalpha() and c not in vowels) in clean_counts for t in tool_objs)

    def has_any_tool_matching_name_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has name consonant count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in getattr(t, "name", "") if c.isalpha() and c not in vowels) in clean_counts for t in tool_objs)

    def has_all_tools_matching_description_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have description consonant count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in getattr(t, "description", "") if c.isalpha() and c not in vowels) in clean_counts for t in tool_objs)

    def has_any_tool_matching_description_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has description consonant count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in getattr(t, "description", "") if c.isalpha() and c not in vowels) in clean_counts for t in tool_objs)

    def has_all_tools_matching_name_digit_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have name digit count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "name", "") if c.isdigit()) in clean_counts for t in tool_objs)

    def has_any_tool_matching_name_digit_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has name digit count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        return any(sum(1 for c in getattr(t, "name", "") if c.isdigit()) in clean_counts for t in tool_objs)

    def has_all_tools_matching_description_digit_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have description digit count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "description", "") if c.isdigit()) in clean_counts for t in tool_objs)

    def has_any_tool_matching_description_digit_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has description digit count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        return any(sum(1 for c in getattr(t, "description", "") if c.isdigit()) in clean_counts for t in tool_objs)

    def has_all_tools_matching_name_uppercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have name uppercase letter count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "name", "") if c.isupper()) in clean_counts for t in tool_objs)

    def has_any_tool_matching_name_uppercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has name uppercase letter count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        return any(sum(1 for c in getattr(t, "name", "") if c.isupper()) in clean_counts for t in tool_objs)

    def has_all_tools_matching_description_uppercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have description uppercase letter count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "description", "") if c.isupper()) in clean_counts for t in tool_objs)

    def has_any_tool_matching_description_uppercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has description uppercase letter count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        return any(sum(1 for c in getattr(t, "description", "") if c.isupper()) in clean_counts for t in tool_objs)

    def has_all_tools_matching_name_lowercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have name lowercase letter count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "name", "") if c.islower()) in clean_counts for t in tool_objs)

    def has_any_tool_matching_name_lowercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has name lowercase letter count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        return any(sum(1 for c in getattr(t, "name", "") if c.islower()) in clean_counts for t in tool_objs)

    def has_all_tools_matching_description_lowercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have description lowercase letter count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "description", "") if c.islower()) in clean_counts for t in tool_objs)

    def has_any_tool_matching_description_lowercase_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has description lowercase letter count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        return any(sum(1 for c in getattr(t, "description", "") if c.islower()) in clean_counts for t in tool_objs)

    def has_all_tools_matching_name_alnum_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have name alphanumeric character count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "name", "") if c.isalnum()) in clean_counts for t in tool_objs)

    def has_any_tool_matching_name_alnum_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has name alphanumeric character count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        return any(sum(1 for c in getattr(t, "name", "") if c.isalnum()) in clean_counts for t in tool_objs)

    def has_all_tools_matching_description_alnum_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have description alphanumeric character count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "description", "") if c.isalnum()) in clean_counts for t in tool_objs)

    def has_any_tool_matching_description_alnum_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has description alphanumeric character count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        return any(sum(1 for c in getattr(t, "description", "") if c.isalnum()) in clean_counts for t in tool_objs)

    def has_all_tools_matching_name_alpha_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have name alphabetic character count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "name", "") if c.isalpha()) in clean_counts for t in tool_objs)

    def has_any_tool_matching_name_alpha_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has name alphabetic character count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        return any(sum(1 for c in getattr(t, "name", "") if c.isalpha()) in clean_counts for t in tool_objs)

    def has_all_tools_matching_description_alpha_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have description alphabetic character count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "description", "") if c.isalpha()) in clean_counts for t in tool_objs)

    def has_any_tool_matching_description_alpha_count_in_list(self, counts: List[int]) -> bool:
        """Check if any tool has description alphabetic character count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        clean_counts = set(counts)
        return any(sum(1 for c in getattr(t, "description", "") if c.isalpha()) in clean_counts for t in tool_objs)

    def has_all_tools_matching_name_symbol_count_in_list(self, counts: List[int]) -> bool:
        """Check if all tools have name non-alphanumeric symbol count in counts."""
        tools = self.tools if hasattr(self, "tools") else getattr(self, "_tools", {})
        if not tools or not counts:
            return False
        tool_objs = list(tools.values()) if isinstance(tools, dict) else list(tools)
        if not tool_objs:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in getattr(t, "name", "") if not c.isalnum()) in clean_counts for t in tool_objs)























REGISTRY = ToolRegistry()
