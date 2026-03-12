"""
LangGraph voice session graph.
Uses VoiceSessionState; floor evaluation nodes return decisions.
"""
from langgraph.graph import END, START, StateGraph

from floor import evaluate_on_speech, evaluate_pause
from floor.params import collect_params
from voice.state import VoiceSessionState


def _collect_params_from_state(
    state: VoiceSessionState,
    silence_ms: float,
):
    """Build DecisionParams from state. Uses silence_ms from state if set."""
    s_ms = state.get("silence_ms")
    if s_ms is not None:
        silence_ms = float(s_ms)
    text = _get_current_text(state)
    conf = state.get("latest_confidence") or 0.8
    partial = (state.get("last_partial") or "").strip()
    return collect_params(
        silence_ms=silence_ms,
        text=text,
        confidence=conf,
        evt_type="recognizing" if partial else "recognized",
    )


def _get_current_text(state: VoiceSessionState) -> str:
    """Full text: accumulated + last_partial."""
    parts = list(state.get("accumulated_transcript") or [])
    partial = (state.get("last_partial") or "").strip()
    if partial:
        parts.append(partial)
    return " ".join(parts).strip()


def on_speech_node(state: VoiceSessionState) -> dict:
    """
    Node: evaluate floor on recognition event (speech trigger).
    silence_ms is 0 (just received speech).
    """
    params = _collect_params_from_state(state, silence_ms=0.0)
    decision = evaluate_on_speech(params)
    return {
        "last_decision": decision,
        "last_trigger": "speech",
    }


def on_silence_node(state: VoiceSessionState) -> dict:
    """
    Node: evaluate floor at silence tier.
    Expects state to have silence_ms and tier (set by caller before invoke).
    """
    silence_ms = state.get("silence_ms") or 0.0
    params = _collect_params_from_state(state, silence_ms)
    decision = evaluate_pause(params)
    return {
        "last_decision": decision,
        "last_trigger": "silence",
    }


def build_voice_graph():
    """
    Build LangGraph for voice floor decisions.
    - on_speech: invoke with current state for speech-triggered evaluation
    - on_silence: invoke with state + silence_ms, tier for silence-triggered evaluation
    """
    builder = StateGraph(VoiceSessionState)

    builder.add_node("on_speech", on_speech_node)
    builder.add_node("on_silence", on_silence_node)
    builder.add_edge(START, "on_speech")
    builder.add_edge("on_speech", END)

    graph = builder.compile()
    return graph


# Compiled graph instance for reuse
_voice_graph = None


def get_voice_graph():
    """Singleton graph instance."""
    global _voice_graph
    if _voice_graph is None:
        _voice_graph = build_voice_graph()
    return _voice_graph


def evaluate_on_speech_via_graph(state: VoiceSessionState) -> dict:
    """Invoke graph for speech evaluation. Returns state update with last_decision, last_trigger."""
    graph = get_voice_graph()
    # Use a subgraph/invoke path - we need to route to on_speech with state
    # The compiled graph goes START -> on_speech -> END
    result = graph.invoke(state)
    return {"last_decision": result.get("last_decision", ""), "last_trigger": "speech"}


def evaluate_on_silence_via_graph(state: VoiceSessionState, silence_ms: float, tier: int) -> dict:
    """Evaluate floor at silence tier. Returns state update."""
    state_with_silence = {**state, "silence_ms": silence_ms, "tier": tier}
    # Our compiled graph only has on_speech; call on_silence_node directly
    return on_silence_node(state_with_silence)
