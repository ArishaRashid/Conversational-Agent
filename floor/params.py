"""
Parameter extraction for floor-control decision engine.
No decision logic here - just the inputs needed for evaluation.
"""
import re
import time
from dataclasses import dataclass
from typing import Optional

# Words that often indicate mid-thought (phrase continues)
CONNECTORS = frozenset({
    "to", "a", "the", "and", "or", "but", "of", "for",
    "in", "on", "at", "with", "by", "from", "as", "is",
    "are", "was", "were", "will", "would", "can", "could",
    "have", "has", "had", "do", "does", "did", "be",
})

# Vowels for "incomplete word" heuristics (no vowel = likely partial)
VOWELS = frozenset("aeiouAEIOU")


def token_count(text: str) -> int:
    """Number of tokens (words) in text."""
    if not text or not text.strip():
        return 0
    return len(text.strip().split())


def ends_with_connector(text: str) -> bool:
    """True if last token is a connector (phrase likely continues)."""
    if not text or not text.strip():
        return False
    tokens = text.strip().split()
    if not tokens:
        return False
    last = tokens[-1].lower().rstrip(".,!?;:")
    return last in CONNECTORS


def ends_with_incomplete_word(text: str) -> bool:
    """
    True if last token looks unfinished (partial/mid-word).
    Heuristics: last token length <= 2, or no vowel, or trailing hyphen.
    """
    if not text or not text.strip():
        return False
    tokens = text.strip().split()
    if not tokens:
        return False
    last = tokens[-1]

    # Very short token
    if len(last) <= 2:
        return True

    # No vowel (likely fragment: "th", "fl", "wr")
    if not any(c in VOWELS for c in last):
        return True

    # Trailing hyphen (mid-word: "half-")
    if last.endswith("-"):
        return True

    return False


def extract_confidence(evt_type: str, result=None) -> float:
    """
    Get confidence from Azure result, or use heuristic fallback.
    Returns 0.0-1.0.
    """
    if result is not None:
        c = _extract_confidence_from_result(result)
        if c is not None:
            return max(0.0, min(1.0, float(c)))
    # Fallback: recognizing = partial (lower), recognized = final (higher)
    return 0.6 if evt_type == "recognizing" else 0.9


def _extract_confidence_from_result(result) -> Optional[float]:
    """Try to get confidence from Azure result. Returns None if unavailable."""
    try:
        # Some formats expose via properties or json
        if hasattr(result, "properties") and result.properties:
            # PropertyId might have confidence
            for k, v in result.properties.items():
                if "confidence" in str(k).lower() or "confidence" in str(v).lower():
                    try:
                        return float(v)
                    except (ValueError, TypeError):
                        pass
        if hasattr(result, "json") and result.json:
            import json as _json
            d = _json.loads(result.json) if isinstance(result.json, str) else result.json
            # Nested: NBest[0].Confidence or similar
            nbest = d.get("NBest") or d.get("nBest")
            if nbest and len(nbest) > 0:
                c = nbest[0].get("Confidence") or nbest[0].get("confidence")
                if c is not None:
                    return float(c)
    except Exception:
        pass
    return None


@dataclass
class DecisionParams:
    """All parameters available at a decision point."""

    silence_ms: float
    text: str
    token_count: int
    ends_with_connector: bool
    ends_with_incomplete_word: bool
    confidence: float
    evt_type: str  # "recognizing" | "recognized"

    def __repr__(self):
        return (
            f"DecisionParams(silence_ms={self.silence_ms:.0f}, tokens={self.token_count}, "
            f"connector={self.ends_with_connector}, incomplete={self.ends_with_incomplete_word}, "
            f"conf={self.confidence:.2f}, text={repr(self.text[:40])}...)"
        )


def collect_params(
    silence_ms: float,
    text: str,
    confidence: float,
    evt_type: str,
) -> DecisionParams:
    """Build DecisionParams from raw inputs."""
    text = (text or "").strip()
    return DecisionParams(
        silence_ms=silence_ms,
        text=text,
        token_count=token_count(text),
        ends_with_connector=ends_with_connector(text),
        ends_with_incomplete_word=ends_with_incomplete_word(text),
        confidence=confidence,
        evt_type=evt_type,
    )
