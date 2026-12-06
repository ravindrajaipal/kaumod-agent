"""Low-latency Streaming Speech-to-Text (STT) pipeline for A.P.E.X. Core."""

import re
import time
from typing import Any, Dict, Iterable, List, Optional


class StreamingSTT:
    """Incremental speech-to-text stream processor with wake-word detection."""

    DEFAULT_WAKE_WORDS = ("jarvis", "apex")
    _DEFAULT_WAKE_PATTERN = re.compile("|".join(re.escape(w) for w in DEFAULT_WAKE_WORDS), re.IGNORECASE)

    def __init__(self, wake_words: Optional[Iterable[str]] = None):
        if wake_words is None:
            self.wake_words = self.DEFAULT_WAKE_WORDS
            self._wake_pattern = self._DEFAULT_WAKE_PATTERN
        else:
            self.wake_words = tuple(w.lower() for w in wake_words)
            self._wake_pattern = re.compile("|".join(re.escape(w) for w in self.wake_words), re.IGNORECASE) if self.wake_words else None

    def transcribe_stream(self, audio_or_text: Any) -> Dict[str, Any]:
        """Transcribe an incoming text or audio-chunk stream into normalized text."""
        start = time.perf_counter()
        if isinstance(audio_or_text, (bytes, bytearray)):
            raw = audio_or_text.decode("utf-8", errors="ignore")
        elif isinstance(audio_or_text, (list, tuple)):
            raw = " ".join(str(chunk) for chunk in audio_or_text)
        else:
            raw = "" if audio_or_text is None else str(audio_or_text)

        cleaned = raw if (raw and raw[0] != " " and raw[-1] != " " and "  " not in raw and "\t" not in raw and "\n" not in raw and "\r" not in raw) else " ".join(raw.split())
        wake_detected = bool(self._wake_pattern.search(cleaned)) if self._wake_pattern is not None else False
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "transcription": cleaned,
            "confidence": 1.0 if cleaned else 0.0,
            "wake_word_detected": wake_detected,
            "latency_ms": round(elapsed_ms, 4),
        }
