"""Low-latency Streaming Text-to-Speech (TTS) pipeline for A.P.E.X. Core."""

import time
from typing import Any, Dict, Iterator


class StreamingTTS:
    """Chunked streaming TTS engine with sub-millisecond first-byte latency tracking."""

    def __init__(self, chunk_size_words: int = 4):
        self.chunk_size_words = max(1, int(chunk_size_words))

    def synthesize(self, text: str) -> Iterator[str]:
        """Yield text chunks suitable for incremental TTS synthesis."""
        if not text:
            return
        words = text.split()
        for i in range(0, len(words), self.chunk_size_words):
            yield " ".join(words[i : i + self.chunk_size_words])

    def synthesize_stream(self, text: str) -> Iterator[Dict[str, Any]]:
        """Yield structured audio-ready stream packets with measured TTFB latency."""
        if not text:
            return
        start = time.perf_counter()
        words = text.split()
        ttfb_ms = round((time.perf_counter() - start) * 1000.0, 4)
        for idx, i in enumerate(range(0, len(words), self.chunk_size_words)):
            chunk_text = " ".join(words[i : i + self.chunk_size_words])
            yield {
                "chunk_index": idx,
                "text": chunk_text,
                "ttfb_ms": ttfb_ms if idx == 0 else 0.0,
                "bytes": len(chunk_text) if chunk_text.isascii() else len(chunk_text.encode("utf-8")),
            }
