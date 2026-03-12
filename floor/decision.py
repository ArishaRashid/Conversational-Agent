"""
Floor-control decision engine.
Uses DecisionParams to decide: FINALIZE (end turn), WAIT (keep buffering), or CONTINUE (expect more).
"""
from floor.params import DecisionParams

# Min silence (ms) for FINALIZE when text complete; lower = faster response
_FINALIZE_MS = 500  # Overridden by patch below

# Decision outcomes
FINALIZE = "FINALIZE"  # End session, send to LLM
WAIT = "WAIT"         # Keep buffering, re-evaluate as silence grows
CONTINUE = "CONTINUE"  # User likely still speaking, don't end


def _is_incomplete(params: DecisionParams) -> bool:
    """True if text suggests the phrase is mid-thought (connector or incomplete word)."""
    return params.ends_with_connector or params.ends_with_incomplete_word


def evaluate_on_speech(params: DecisionParams) -> str:
    """
    Decision based on text/confidence only (no silence).
    Use when recognition event arrives - linguistic completeness signals intent.
    - Incomplete (connector or partial word) → CONTINUE (expect more)
    - Complete + high confidence → WAIT (phrase done, silence will confirm)
    - Complete + low confidence or single token → CONTINUE (uncertain)
    """
    incomplete = _is_incomplete(params)
    if incomplete:
        return CONTINUE
    if params.token_count >= 2 and params.confidence > 0.5:
        return WAIT
    return CONTINUE


def _get_finalize_ms() -> int:
    """Configurable min silence for FINALIZE. Default 500ms for faster response."""
    try:
        from config import FLOOR_FINALIZE_SILENCE_MS
        return int(FLOOR_FINALIZE_SILENCE_MS)
    except Exception:
        return 500


def evaluate_pause(params: DecisionParams) -> str:
    """
    Decision logic by silence tier. FINALIZE threshold configurable via FLOOR_FINALIZE_SILENCE_MS (default 500).
    - silence < 300ms → CONTINUE
    - 300–finalize_ms → if incomplete → CONTINUE else WAIT
    - finalize_ms–900ms → if complete and confidence > 0.5 → FINALIZE else WAIT
    - ≥900ms → if token_count ≥ 2 → FINALIZE else CONTINUE
    """
    s = params.silence_ms
    finalize_ms = _get_finalize_ms()
    incomplete = _is_incomplete(params)
    complete = not incomplete

    if s < 300:
        return CONTINUE

    if 300 <= s < finalize_ms:
        return CONTINUE if incomplete else WAIT

    if finalize_ms <= s < 900:
        if complete and params.confidence > 0.5:
            return FINALIZE
        return WAIT

    # s >= 900
    if params.token_count >= 2:
        return FINALIZE
    return CONTINUE
