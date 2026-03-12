"""Information pool: match user queries to pre-defined Q&A entries instead of calling backend."""
import json
import logging
from pathlib import Path
from typing import Optional

from orchestration.llm_client import _call_llm

logger = logging.getLogger(__name__)

_POOL_PATH = Path(__file__).resolve().parent.parent / "data" / "information_pool.json"
_entries_cache: list[dict] | None = None


def _load_entries() -> list[dict]:
    """Load Q&A entries from information_pool.json."""
    global _entries_cache
    if _entries_cache is not None:
        return _entries_cache
    try:
        with open(_POOL_PATH, encoding="utf-8") as f:
            data = json.load(f)
        _entries_cache = data.get("entries", [])
        return _entries_cache
    except Exception as e:
        logger.warning(f"Could not load information pool: {e}")
        _entries_cache = []
        return []


def lookup_information_pool(user_query: str, *, history: Optional[list[dict]] = None) -> Optional[str]:
    """
    Match user query to the closest entry in information_pool.json.
    Returns the answer if a good match is found, else None.
    """
    entries = _load_entries()
    if not entries:
        return None

    # Build context for LLM - ask for index to get exact answer from our data
    pairs = "\n".join(
        f"{i+1}. {e.get('query', '')}"
        for i, e in enumerate(entries)
    )

    system = """You have a list of questions. The user asked something. Reply with ONLY the number (1 to N) of the question that best matches what they asked.
Consider: sales, UAE, Lebanon, brands, market, comparison, index, August 2025, previous year, top 5, etc.
If the user's question clearly matches one (exact or paraphrased), output ONLY that number.
If NO question matches well, output exactly: 0"""

    user_msg = f"Questions:\n{pairs}\n\nUser asked: \"{user_query[:200]}\"\n\nMatching number (or 0):"
    out = _call_llm(
        system,
        user_msg,
        max_tokens=5,
        temperature=0.0,
        use_filler_model=True,
        history=history,
    )
    if not out:
        return None
    try:
        idx = int(out.strip().split()[0])
        if 1 <= idx <= len(entries):
            answer = entries[idx - 1].get("answer", "")
            if answer:
                logger.info(f"[INFO_POOL] Matched query to entry {idx}")
                return answer
    except (ValueError, IndexError):
        pass
    return None
