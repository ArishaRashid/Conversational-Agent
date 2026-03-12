"""
Progressive response: context-aware filler + optional conversational mid-wait + final.
Natural dialogue while tool runs.
"""
import asyncio
import json
import logging
import time
from concurrent.futures import Executor
from typing import Optional

from speech import get_tts_audio
from orchestration.llm_client import (
    classify_requires_tool,
    classify_and_related,
    generate_filler,
    generate_final_response,
    generate_mid_wait_response,
    generate_direct_response,
    normalize_transcript,
    resolve_backend_query,
    is_obvious_chat,
)
from config import FILLER_INSTANT_MS, BOT_API_URL
from orchestration.tools import run_tool_stream
from orchestration.timing import checkpoint, start as timing_start, log_summary as timing_log
from voice import PROCESSING_TOOL, RESPONDING_FILLER, RESPONDING_FINAL

logger = logging.getLogger(__name__)


async def _send(ws, obj: dict) -> bool:
    if ws.closed:
        return False
    try:
        await ws.send_str(json.dumps(obj))
        return True
    except Exception:
        return False


# TTS: 16kHz, 16-bit mono PCM = 32000 bytes/sec
TTS_BYTES_PER_SEC = 32000

# Minimum gap (sec) between mid-wait phrases — avoid rapid back-to-back speaking
MID_WAIT_MIN_GAP_SEC = 20.0


def _tts_duration_sec(tts_bytes: bytes) -> float:
    """Playback duration in seconds for PCM 16kHz 16-bit mono."""
    return len(tts_bytes) / TTS_BYTES_PER_SEC


async def _send_tts(ws, loop, executor, text: str, *, interrupt_check=None) -> tuple[bool, float]:
    """Send TTS, return (success, playback_duration_sec). Skips send if interrupt_check() is True."""
    if not text or ws.closed:
        return False, 0.0
    try:
        tts = await loop.run_in_executor(executor, get_tts_audio, text)
        if tts and (not interrupt_check or not interrupt_check()):
            await ws.send_bytes(tts)
            return True, _tts_duration_sec(tts)
    except Exception as e:
        logger.exception(f"TTS error: {e}")
    return False, 0.0


def _append_turn(response_state: dict, user_text: str, assistant_text: str, max_turns: int = 5) -> None:
    """Append a completed turn to conversation history; trim to max_turns exchanges."""
    hist = response_state.get("conversation_history") or []
    hist = list(hist) + [
        {"role": "user", "content": (user_text or "")[:300]},
        {"role": "assistant", "content": (assistant_text or "")[:400]},
    ]
    # Keep last max_turns exchanges (2*max_turns messages)
    if len(hist) > 2 * max_turns:
        hist = hist[-2 * max_turns :]
    response_state["conversation_history"] = hist


async def _wait_until_playback_ends(playback_ends_at: float) -> None:
    """Wait until playback would have finished (playback_ends_at = time.monotonic() + duration)."""
    remaining = playback_ends_at - time.monotonic()
    if remaining > 0.05:
        await asyncio.sleep(remaining)


async def handle_user_turn_async(
    user_text: str,
    ws,
    loop: asyncio.AbstractEventLoop,
    executor: Executor,
    *,
    pre_started_tool_result: Optional[str] = None,
    filler_already_sent: bool = False,
    filler_playback_ends_at: float = 0.0,
    confidence: float = 0.8,
    recent_phrases: Optional[list[str]] = None,
    interrupt_event: Optional[asyncio.Event] = None,
    response_state: Optional[dict] = None,
) -> None:
    """
    Tool path: filler (or skip if already sent at 600ms) + final.
    pre_started_tool_result: from speculative run at 300ms tier.
    filler_already_sent: filler was sent at 600ms (WAIT phase).
    """
    if not user_text or not user_text.strip():
        return

    def _check_interrupt() -> bool:
        return bool(interrupt_event and interrupt_event.is_set())

    def _set_responding(phase: str, ends_at: float) -> None:
        if response_state:
            response_state["conversation_state"] = phase
            response_state["filler_playback_ends_at"] = ends_at

    if _check_interrupt():
        return
    raw_text = user_text.strip()
    if not raw_text:
        return

    async def _send_status(phase: str, assistant: str = ""):
        await _send(ws, {"assistant": assistant, "status": "processing", "phase": phase})

    avoid = [p for p in (recent_phrases or []) if p and len(p.strip()) > 3]
    history = (response_state or {}).get("conversation_history") or []
    timing_start(response_state)

    # Fast path: we have tool result from speculative run (started at 300ms)
    if pre_started_tool_result is not None:
        # Parallel: normalize + classify_and_related (to check if history already has the answer)
        use_backend_prompt = bool(BOT_API_URL)
        normalize_fut = loop.run_in_executor(executor, lambda: normalize_transcript(raw_text))
        classify_fut = (
            loop.run_in_executor(
                executor,
                lambda: classify_and_related(raw_text, history, use_backend_prompt=use_backend_prompt),
            )
            if history else None
        )
        norm = await normalize_fut
        checkpoint(response_state, "normalize")
        user_text = (norm or "").strip() or raw_text
        requires_tool, use_history = await classify_fut if classify_fut else (True, False)
        if classify_fut:
            checkpoint(response_state, "classify")
        ctx_history = history if use_history else None
        if use_history:
            logger.info(f"[HISTORY] Using {len(history)} turns — query related to previous")
        # If history already has the answer, use direct response — don't use tool result
        if use_history and not requires_tool:
            await _send_status("direct")
            try:
                response_text = await loop.run_in_executor(
                    executor,
                    lambda h=ctx_history: generate_direct_response(user_text, history=h),
                )
                checkpoint(response_state, "direct_llm")
                if response_text and not ws.closed and not _check_interrupt():
                    await _send(ws, {"assistant": response_text, "status": "speaking", "phase": "direct"})
                    ok, dur = await _send_tts(ws, loop, executor, response_text, interrupt_check=_check_interrupt)
                    checkpoint(response_state, "direct_tts")
                    _set_responding(RESPONDING_FINAL, time.monotonic() + dur)
                    logger.info(f"[TTS] From history: \"{response_text[:50]}...\"")
                    if response_state is not None and response_text:
                        _append_turn(response_state, user_text, response_text)
            except Exception as e:
                logger.exception(f"Response error: {e}")
            timing_log(response_state, "fast_path_from_history")
            return
        if not filler_already_sent and not ws.closed and not history:
            filler_text = await loop.run_in_executor(
                executor,
                lambda a=avoid[:3]: generate_filler(user_text, confidence=confidence, avoid_phrases=a),
            )
            checkpoint(response_state, "filler_llm")
            if filler_text:
                if _check_interrupt():
                    return
                await _send(ws, {"assistant": filler_text, "status": "speaking", "phase": "filler"})
                _, dur = await _send_tts(ws, loop, executor, filler_text, interrupt_check=_check_interrupt)
                checkpoint(response_state, "filler_tts")
                _set_responding(RESPONDING_FILLER, time.monotonic() + dur)
                if dur > 0:
                    await asyncio.sleep(dur)
        if _check_interrupt():
            return
        if filler_already_sent and filler_playback_ends_at > 0:
            await _wait_until_playback_ends(filler_playback_ends_at)
        if not ws.closed:
            await _send_status("finalizing")
            final_text = await loop.run_in_executor(
                executor,
                lambda a=avoid[:5], h=ctx_history: generate_final_response(
                    user_text, pre_started_tool_result, avoid_phrases=a, filler_already_sent=True, history=h
                ),
            )
            checkpoint(response_state, "final_llm")
            if final_text and not _check_interrupt():
                await _send(ws, {"assistant": final_text, "status": "speaking", "phase": "final"})
                ok, dur = await _send_tts(ws, loop, executor, final_text, interrupt_check=_check_interrupt)
                checkpoint(response_state, "final_tts")
                _set_responding(RESPONDING_FINAL, time.monotonic() + dur)
                logger.info(f"[TTS FINAL] \"{final_text[:50]}...\"")
                if response_state is not None and final_text:
                    _append_turn(response_state, user_text, final_text)
        timing_log(response_state, "fast_path")
        return

    if _check_interrupt():
        return
    # Engagement already sent for chat (speculative) — append to history, done
    if filler_already_sent and response_state and response_state.get("requires_tool") is False:
        last_filler = (response_state or {}).get("last_filler")
        if last_filler and response_state is not None:
            _append_turn(response_state, raw_text, last_filler)
        timing_log(response_state, "engagement_already_sent")
        return
    # Fast path: obvious greetings/chattiness — skip classify+normalize, 1 LLM call
    if not history and is_obvious_chat(raw_text):
        await _send_status("direct")
        try:
            response_text = await loop.run_in_executor(
                executor,
                lambda: generate_direct_response(raw_text, history=None),
            )
            checkpoint(response_state, "direct_llm")
            if response_text and not ws.closed and not _check_interrupt():
                await _send(ws, {"assistant": response_text, "status": "speaking", "phase": "direct"})
                ok, dur = await _send_tts(ws, loop, executor, response_text, interrupt_check=_check_interrupt)
                checkpoint(response_state, "direct_tts")
                _set_responding(RESPONDING_FINAL, time.monotonic() + dur)
                logger.info(f"[TTS] \"{response_text[:50]}...\"")
                if response_state is not None and response_text:
                    _append_turn(response_state, raw_text, response_text)
        except Exception as e:
            logger.exception(f"Response error: {e}")
        timing_log(response_state, "obvious_chat")
        return
    await _send_status("classifying")
    # Run classify+related (one call when history), filler, normalize in parallel
    use_backend_prompt = bool(BOT_API_URL)
    if history:
        classify_fut = loop.run_in_executor(
            executor,
            lambda: classify_and_related(raw_text, history, use_backend_prompt=use_backend_prompt),
        )
    else:
        classify_fut = loop.run_in_executor(
            executor,
            lambda: (classify_requires_tool(raw_text, use_backend_prompt=use_backend_prompt), False),
        )
    filler_fut = loop.run_in_executor(
        executor,
        lambda a=avoid[:3]: generate_filler(raw_text, confidence=confidence, avoid_phrases=a),
    )
    normalize_fut = loop.run_in_executor(executor, normalize_transcript, raw_text)
    requires_tool, use_history = await classify_fut
    checkpoint(response_state, "classify")
    ctx_history = history if use_history else None
    if use_history:
        logger.info(f"[HISTORY] Using {len(history)} turns — query related to previous")
    filler_text = None
    if requires_tool and not filler_already_sent:
        try:
            filler_text = await asyncio.wait_for(
                filler_fut, timeout=FILLER_INSTANT_MS / 1000.0 if FILLER_INSTANT_MS > 0 else 5.0
            )
        except Exception:
            logger.warning(f"Filler timeout: {FILLER_INSTANT_MS}ms")
            filler_text = None
    normalized = await normalize_fut
    checkpoint(response_state, "normalize")
    if filler_text is not None:
        checkpoint(response_state, "filler_llm")
    user_text = (normalized or "").strip() or raw_text
    backend_query = user_text
    # Standalone query for backend only — history used to resolve referents, not sent as the question
    if requires_tool and history:
        backend_query = await loop.run_in_executor(
            executor,
            lambda: resolve_backend_query(user_text, history),
        )
        if backend_query and backend_query != user_text:
            logger.info(f"[RESOLVE] Backend query: \"{backend_query[:80]}...\" (from user_text: \"{user_text[:50]}...\")")
        checkpoint(response_state, "resolve_query")

    if requires_tool:
        playback_ends_at = 0.0
        if not filler_already_sent:
            await _send_status("tool_and_filler")
            if filler_text and not ws.closed and not _check_interrupt():
                await _send(ws, {"assistant": filler_text, "status": "speaking", "phase": "filler"})
                ok, dur = await _send_tts(ws, loop, executor, filler_text, interrupt_check=_check_interrupt)
                checkpoint(response_state, "filler_tts")
                if ok and dur > 0:
                    playback_ends_at = time.monotonic() + dur
                    _set_responding(RESPONDING_FILLER, playback_ends_at)
                logger.info(f"[TTS FILLER] \"{filler_text[:50]}...\"")
                avoid = avoid + [filler_text]

        tool_result = None
        _set_responding(PROCESSING_TOOL, time.monotonic() + 9999)
        next_mid_wait_fut = None  # Pre-generate next phrase while current plays
        mid_wait_count = 0
        async for partial_info, is_final in run_tool_stream(
            backend_query or user_text,
            timing_state=response_state,
            history=(response_state or {}).get("conversation_history"),
        ):
            if _check_interrupt() or ws.closed:
                break
            if is_final:
                tool_result = partial_info
                break
            if not ws.closed and not _check_interrupt():
                if playback_ends_at > 0:
                    await _wait_until_playback_ends(playback_ends_at)
                    # Enforce minimum gap only between mid-wait phrases (not before first)
                    if mid_wait_count >= 1:
                        gap_remaining = (playback_ends_at + MID_WAIT_MIN_GAP_SEC) - time.monotonic()
                        if gap_remaining > 0.05:
                            await asyncio.sleep(gap_remaining)
                conv_text = await (
                    next_mid_wait_fut
                    if next_mid_wait_fut
                    else loop.run_in_executor(
                        executor,
                        lambda a=avoid[:5]: generate_mid_wait_response(user_text, avoid_phrases=a),
                    )
                )
                mid_wait_count += 1
                checkpoint(response_state, f"mid_wait_{mid_wait_count}_llm")
                if conv_text and not _check_interrupt():
                    await _send(ws, {"assistant": conv_text, "status": "speaking", "phase": "partial"})
                    ok, dur = await _send_tts(ws, loop, executor, conv_text, interrupt_check=_check_interrupt)
                    checkpoint(response_state, f"mid_wait_{mid_wait_count}_tts")
                    if ok and dur > 0:
                        playback_ends_at = time.monotonic() + dur
                        _set_responding(RESPONDING_FINAL, playback_ends_at)
                    if conv_text not in avoid:
                        avoid = avoid + [conv_text]
                    next_mid_wait_fut = loop.run_in_executor(
                        executor,
                        lambda a=avoid[:5]: generate_mid_wait_response(user_text, avoid_phrases=a),
                    )

        if _check_interrupt():
            return
        if tool_result and not ws.closed:
            if playback_ends_at > 0:
                await _wait_until_playback_ends(playback_ends_at)
            await _send_status("finalizing")
            final_text = await loop.run_in_executor(
                executor,
                lambda a=avoid[:5], h=ctx_history: generate_final_response(
                    user_text, tool_result, avoid_phrases=a, filler_already_sent=True, history=h
                ),
            )
            checkpoint(response_state, "final_llm")
            if final_text and not _check_interrupt():
                await _send(ws, {"assistant": final_text, "status": "speaking", "phase": "final"})
                ok, dur = await _send_tts(ws, loop, executor, final_text, interrupt_check=_check_interrupt)
                checkpoint(response_state, "final_tts")
                _set_responding(RESPONDING_FINAL, time.monotonic() + dur)
                logger.info(f"[TTS FINAL] \"{final_text[:50]}...\"")
                if response_state is not None and final_text:
                    _append_turn(response_state, user_text, final_text)
        timing_log(response_state, "tool_path")

    else:
        await _send_status("direct")
        try:
            response_text = await loop.run_in_executor(
                executor,
                lambda h=ctx_history: generate_direct_response(user_text, history=h),
            )
            checkpoint(response_state, "direct_llm")
            if response_text and not ws.closed and not _check_interrupt():
                await _send(ws, {"assistant": response_text, "status": "speaking", "phase": "direct"})
                ok, dur = await _send_tts(ws, loop, executor, response_text, interrupt_check=_check_interrupt)
                checkpoint(response_state, "direct_tts")
                _set_responding(RESPONDING_FINAL, time.monotonic() + dur)
                logger.info(f"[TTS] \"{response_text[:50]}...\"")
                if response_state is not None and response_text:
                    _append_turn(response_state, user_text, response_text)
        except Exception as e:
            logger.exception(f"Response error: {e}")
        timing_log(response_state, "direct_path")
