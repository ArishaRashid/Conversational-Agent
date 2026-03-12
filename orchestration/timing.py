"""
Timing checkpoints for pipeline analysis.
Store in response_state["_timing"] and log summary at turn end.
"""
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _ensure_timing(state: Optional[dict]) -> dict:
    """Get or create timing dict in state."""
    if state is None:
        return {}
    if "_timing" not in state:
        state["_timing"] = {"_start": time.perf_counter(), "phases": {}}
    return state["_timing"]


def checkpoint(state: Optional[dict], phase: str) -> None:
    """Record elapsed since last checkpoint (or start) for this phase."""
    t = _ensure_timing(state)
    now = time.perf_counter()
    prev = t.get("_last", t["_start"])
    elapsed_ms = (now - prev) * 1000
    t["phases"][phase] = round(elapsed_ms, 1)
    t["_last"] = now


def start(state: Optional[dict], reset: bool = False) -> None:
    """Mark turn start. If reset=False and state already has _timing (from speculative), preserve it."""
    if state is None:
        return
    now = time.perf_counter()
    if reset or "_timing" not in state:
        state["_timing"] = {"_start": now, "_last": now, "phases": {}}
    else:
        state["_timing"]["_last"] = now


def merge(state: Optional[dict], source: Optional[dict]) -> None:
    """Merge timing from source (e.g. speculative) into state."""
    if state is None or source is None:
        return
    src_t = source.get("_timing", {})
    if not src_t:
        return
    t = _ensure_timing(state)
    t["phases"].update(src_t.get("phases", {}))


def log_summary(state: Optional[dict], path: str = "") -> None:
    """Log timing summary. path: e.g. 'fast_path', 'direct_path', 'tool_path'."""
    if state is None:
        return
    t = state.get("_timing", {})
    phases = t.get("phases", {})
    if not phases:
        return
    total_ms = (time.perf_counter() - t.get("_start", time.perf_counter())) * 1000
    parts = [f"{k}={v}ms" for k, v in sorted(phases.items())]
    logger.info(f"[TIMING] {path or 'turn'} total={total_ms:.0f}ms | " + " | ".join(parts))
