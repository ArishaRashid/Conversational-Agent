"""
Voice session state schema (LangGraph-style).
Central TypedDict for all session state - single source of truth.
"""
import threading
import time
from typing import TypedDict


# Conversation states for turn-taking / interrupt
LISTENING = "listening"
PROCESSING_TOOL = "processing_tool"
RESPONDING_FILLER = "responding_filler"
RESPONDING_FINAL = "responding_final"
INTERRUPTED = "interrupted"


class VoiceSessionState(TypedDict, total=False):
    """State schema for a single voice session. All keys optional for partial updates."""

    # Conversation state (LISTENING, PROCESSING_TOOL, RESPONDING_*, INTERRUPTED)
    conversation_state: str

    # Transcript: final phrases from "recognized" events
    accumulated_transcript: list[str]

    # Current partial from "recognizing" (overwritten each time)
    last_partial: str

    # Floor control: when did we last detect speech? (perf_counter)
    last_speech_at: float

    # User speech start for interrupt: when VAD first crossed threshold (perf_counter)
    user_speech_start_at: float

    # Latest confidence from STT (0.0–1.0)
    latest_confidence: float

    # Sample rate from client
    sample_rate: int

    # Last floor decision (for UI / debugging)
    last_decision: str

    # Last floor trigger: "speech" | "silence"
    last_trigger: str

    # Optional: set when evaluating at silence tier
    silence_ms: float
    tier: int


def create_initial_state(sample_rate: int = 16000) -> VoiceSessionState:
    """Create initial session state."""
    return VoiceSessionState(
        conversation_state=LISTENING,
        accumulated_transcript=[],
        last_partial="",
        last_speech_at=time.perf_counter(),
        user_speech_start_at=0.0,
        latest_confidence=0.8,
        sample_rate=sample_rate,
        last_decision="",
        last_trigger="",
    )


class SessionStateStore:
    """
    Thread-safe state store. Holds VoiceSessionState and provides
    atomic read/update for use by receiver, push_display, floor_monitor.
    """

    def __init__(self, sample_rate: int = 16000):
        self._state: VoiceSessionState = create_initial_state(sample_rate)
        self._lock = threading.RLock()

    def get(self) -> VoiceSessionState:
        with self._lock:
            return dict(self._state)

    def update(self, updates: VoiceSessionState) -> None:
        with self._lock:
            for k, v in updates.items():
                if v is not None and k != "accumulated_transcript":
                    self._state[k] = v
                elif k == "accumulated_transcript" and isinstance(v, list):
                    existing = self._state.get("accumulated_transcript") or []
                    self._state["accumulated_transcript"] = existing + v

    def append_transcript(self, phrase: str) -> None:
        with self._lock:
            existing = self._state.get("accumulated_transcript") or []
            self._state["accumulated_transcript"] = existing + [phrase]

    def clear_transcript(self) -> None:
        """Reset transcript for next turn."""
        with self._lock:
            self._state["accumulated_transcript"] = []
            self._state["last_partial"] = ""

    def set_partial(self, text: str) -> None:
        with self._lock:
            self._state["last_partial"] = text

    def touch_speech(self) -> None:
        with self._lock:
            self._state["last_speech_at"] = time.perf_counter()

    def set_conversation_state(self, state: str) -> None:
        with self._lock:
            self._state["conversation_state"] = state

    def set_user_speech_start(self, at: float) -> None:
        with self._lock:
            self._state["user_speech_start_at"] = at

    def clear_user_speech_start(self) -> None:
        with self._lock:
            self._state["user_speech_start_at"] = 0.0

    def set_confidence(self, conf: float) -> None:
        with self._lock:
            self._state["latest_confidence"] = conf

    def set_sample_rate(self, rate: int) -> None:
        with self._lock:
            self._state["sample_rate"] = rate

    def get_current_text(self) -> str:
        with self._lock:
            parts = list(self._state.get("accumulated_transcript") or [])
            partial = (self._state.get("last_partial") or "").strip()
            if partial:
                parts.append(partial)
            return " ".join(parts).strip()

    def get_latest_speech(self) -> str:
        """Most recent user speech (partial or last phrase) for interrupt checks."""
        with self._lock:
            partial = (self._state.get("last_partial") or "").strip()
            if partial:
                return partial
            parts = list(self._state.get("accumulated_transcript") or [])
            return parts[-1] if parts else ""

    def get_for_floor(self) -> tuple[str, float, str, float]:
        """Return (current_text, silence_ms, evt_type, confidence) for floor evaluation."""
        with self._lock:
            parts = list(self._state.get("accumulated_transcript") or [])
            partial = (self._state.get("last_partial") or "").strip()
            if partial:
                parts.append(partial)
            text = " ".join(parts).strip()
            silence_sec = time.perf_counter() - (self._state.get("last_speech_at") or 0)
            silence_ms = silence_sec * 1000
            evt_type = "recognizing" if partial else "recognized"
            conf = self._state.get("latest_confidence") or 0.8
            return text, silence_ms, evt_type, conf
