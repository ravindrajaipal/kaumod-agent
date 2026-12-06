import time
import re
import shutil
import subprocess
from enum import Enum
from typing import List, Optional, Dict, Set


class VADState(str, Enum):
    """Explicit 3-state Hysteresis Finite State Machine for Voice Activity Detection."""
    SILENCE = "SILENCE"
    SPEAKING = "SPEAKING"
    HANGOVER = "HANGOVER"


class VADEvent(str, Enum):
    SPEECH_START = "SPEECH_START"
    SPEECH_CONTINUE = "SPEECH_CONTINUE"
    SPEECH_END = "SPEECH_END"
    SILENCE = "SILENCE"


VALID_VAD_TRANSITIONS: Dict[VADState, frozenset] = {
    VADState.SILENCE: frozenset((VADState.SILENCE, VADState.SPEAKING)),
    VADState.SPEAKING: frozenset((VADState.SPEAKING, VADState.HANGOVER, VADState.SILENCE)),
    VADState.HANGOVER: frozenset((VADState.SPEAKING, VADState.HANGOVER, VADState.SILENCE)),
}
_VAD_SILENCE = VADState.SILENCE
_VAD_SPEAKING = VADState.SPEAKING
_VAD_HANGOVER = VADState.HANGOVER
_VAD_ACTIVE = (_VAD_SPEAKING, _VAD_HANGOVER)
_EVT_SPEECH_START = VADEvent.SPEECH_START.value
_EVT_SPEECH_CONTINUE = VADEvent.SPEECH_CONTINUE.value
_EVT_SPEECH_END = VADEvent.SPEECH_END.value
_EVT_SILENCE = VADEvent.SILENCE.value


class VoiceActivityDetector:
    """
    Real-time energy and zero-crossing rate Voice Activity Detector.
    Governed by an explicit 3-state hysteresis FSM (SILENCE -> SPEAKING -> HANGOVER -> SILENCE).
    """
    def __init__(self, energy_threshold: float = 0.02, silence_duration_sec: float = 0.4):
        self.energy_threshold = energy_threshold
        self.silence_duration_sec = silence_duration_sec
        self.state: VADState = VADState.SILENCE
        self.last_speech_time = 0.0

    @property
    def is_speaking(self) -> bool:
        return self.state in (VADState.SPEAKING, VADState.HANGOVER)

    @is_speaking.setter
    def is_speaking(self, val: bool):
        self.state = VADState.SPEAKING if val else VADState.SILENCE

    def transition_to(self, next_state: VADState) -> VADState:
        curr = self.state
        if next_state is curr:
            return curr
        try:
            if next_state in VALID_VAD_TRANSITIONS[curr]:
                self.state = next_state
                return next_state
        except KeyError:
            pass
        raise ValueError(f"Invalid VAD state transition: {curr.value if isinstance(curr, VADState) else curr} -> {next_state.value if isinstance(next_state, VADState) else next_state}")

    def process_frame(self, frame_energy: float, timestamp: Optional[float] = None) -> str:
        """
        Transitions the VAD state machine and returns the emitted VADEvent string:
            'SPEECH_START', 'SPEECH_CONTINUE', 'SPEECH_END', or 'SILENCE'.
        """
        state = self.state
        if frame_energy < self.energy_threshold:
            if state is _VAD_SILENCE:
                return _EVT_SILENCE
            if state is _VAD_SPEAKING or state is _VAD_HANGOVER:
                now = time.time() if timestamp is None else timestamp
                if (now - self.last_speech_time) >= self.silence_duration_sec:
                    self.state = _VAD_SILENCE
                    return _EVT_SPEECH_END
                if state is not _VAD_HANGOVER:
                    self.state = _VAD_HANGOVER
                return _EVT_SPEECH_CONTINUE
            self.transition_to(_VAD_SILENCE)
            return _EVT_SILENCE
        now = time.time() if timestamp is None else timestamp
        self.last_speech_time = now
        if state is _VAD_SPEAKING:
            return _EVT_SPEECH_CONTINUE
        if state is _VAD_SILENCE:
            self.state = _VAD_SPEAKING
            return _EVT_SPEECH_START
        if state is _VAD_HANGOVER:
            self.state = _VAD_SPEAKING
            return _EVT_SPEECH_CONTINUE
        self.transition_to(_VAD_SPEAKING)
        return _EVT_SPEECH_CONTINUE


class WakeWordDetector:
    """
    Real-time wake-word / hotword detector.
    Recognizes triggers like 'Jarvis', 'Apex', 'Hey Jarvis', 'Hey Apex'.
    """
    _DEFAULT_TRIGGERS = tuple(sorted(["jarvis", "apex", "hey jarvis", "hey apex", "जार्विस", "एपेक्स", "हे जार्विस", "हे एपेक्स", "सुनो"], key=len, reverse=True))
    _DEFAULT_BASE_TRIGGERS = ("jarvis", "apex", "जार्विस", "एपेक्स", "सुनो")
    _DEFAULT_ALT = "|".join(re.escape(t) for t in _DEFAULT_TRIGGERS)
    _DEFAULT_DETECT_RE = re.compile(_DEFAULT_ALT, re.IGNORECASE)
    _DEFAULT_STRIP_RE = re.compile(rf"(?:{_DEFAULT_ALT})[,:]?\s*", re.IGNORECASE)

    def __init__(self, triggers=None, sensitivity=0.8):
        self.sensitivity = sensitivity
        self.last_detected_time = 0.0
        if triggers is None:
            self.triggers = list(self._DEFAULT_TRIGGERS)
            self._base_triggers = self._DEFAULT_BASE_TRIGGERS
            self._detect_pattern = self._DEFAULT_DETECT_RE
            self._strip_pattern = self._DEFAULT_STRIP_RE
        else:
            self.triggers = sorted([t.lower() for t in triggers], key=len, reverse=True)
            if self.triggers:
                self._base_triggers = tuple(
                    t for t in self.triggers if not any(other != t and other in t for other in self.triggers)
                )
                alt = "|".join(re.escape(t) for t in self.triggers)
                self._detect_pattern = re.compile(alt, re.IGNORECASE)
                self._strip_pattern = re.compile(rf"(?:{alt})[,:]?\s*", re.IGNORECASE)
            else:
                self._base_triggers = ()
                self._detect_pattern = None
                self._strip_pattern = None

    def check_text(self, stream_text: str) -> bool:
        base = self._base_triggers
        if not base:
            return False
        tl = stream_text.lower()
        for t in base:
            if t in tl:
                self.last_detected_time = time.time()
                return True
        if not stream_text.isascii() and self._detect_pattern is not None and self._detect_pattern.search(stream_text):
            self.last_detected_time = time.time()
            return True
        return False

    def strip_wake_word(self, stream_text: str) -> str:
        base = self._base_triggers
        if not base or self._strip_pattern is None:
            return stream_text.strip()
        tl = stream_text.lower()
        for t in base:
            if t in tl:
                return self._strip_pattern.sub("", stream_text).strip()
        if not stream_text.isascii():
            return self._strip_pattern.sub("", stream_text).strip()
        return stream_text.strip()


class LiveAudioInterface:
    """
    Hardware-level audio interface for microphone capture and speaker output.
    """
    _HW_AUDIO_CACHE: Optional[tuple] = None
    _HW_AUDIO_CACHE_TS: float = 0.0
    _HW_AUDIO_CACHE_TTL: float = 5.0

    def __init__(self, sample_rate: int = 16000, channels: int = 1):
        self.sample_rate = sample_rate
        self.channels = channels
        now = time.monotonic()
        cached = LiveAudioInterface._HW_AUDIO_CACHE
        if cached is not None and (now - LiveAudioInterface._HW_AUDIO_CACHE_TS) < LiveAudioInterface._HW_AUDIO_CACHE_TTL:
            self.has_hardware_mic, self.has_hardware_speaker = cached
        else:
            mic = shutil.which("arecord") is not None
            spk = shutil.which("aplay") is not None
            LiveAudioInterface._HW_AUDIO_CACHE = (mic, spk)
            LiveAudioInterface._HW_AUDIO_CACHE_TS = now
            self.has_hardware_mic, self.has_hardware_speaker = mic, spk

    def capture_audio_stream(self, duration_sec: float = 2.0) -> bytes:
        if self.has_hardware_mic:
            try:
                cmd = ["arecord", "-d", str(int(duration_sec)), "-r", str(self.sample_rate), "-c", str(self.channels), "-f", "S16_LE", "-q"]
                res = subprocess.run(cmd, capture_output=True, timeout=duration_sec + 1.0)
                return res.stdout
            except Exception:
                pass
        num_samples = int(self.sample_rate * duration_sec)
        return bytes(2 * num_samples)

    def play_audio(self, audio_data: bytes) -> bool:
        if self.has_hardware_speaker:
            try:
                proc = subprocess.Popen(["aplay", "-q"], stdin=subprocess.PIPE)
                proc.communicate(input=audio_data, timeout=5.0)
                return proc.returncode == 0
            except Exception:
                return False
        return True
