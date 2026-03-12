"""WebSocket: continuous STT, silence detection, floor params, LLM/TTS on session end."""
import asyncio
import json
import logging
import threading
import time
import uuid
from io import BytesIO
from queue import Queue, Empty

from aiohttp import web
import azure.cognitiveservices.speech as speechsdk

from config import (
    BROWSER_SAMPLE_RATE,
    AZURE_SAMPLE_RATE,
    AZURE_BITS,
    AZURE_CHANNELS,
    INTERRUPT_CHECK_INTERVAL_MS,
    INTERRUPT_SPEECH_MS,
    INTERRUPT_MIN_CONFIDENCE,
    executor,
)
from speech import run_continuous_recognition
from speech.audio import pcm_to_azure_format, audio_level_db
from orchestration import handle_user_turn_async
from orchestration.llm_client import generate_filler, classify_requires_tool, classify_interrupt_intent, is_acknowledgment, is_continue_phrase
from orchestration.timing import checkpoint as timing_checkpoint, start as timing_start
from orchestration.tools import run_tool_stream, _quick_tool_likely
from speech import get_tts_audio
from config import FILLER_INSTANT_MS, FLOOR_POLL_INTERVAL_SEC
from floor import collect_params, evaluate_pause, FINALIZE
from voice import (
    SessionStateStore,
    LISTENING,
    PROCESSING_TOOL,
    RESPONDING_FILLER,
    RESPONDING_FINAL,
    evaluate_on_speech_via_graph,
    evaluate_on_silence_via_graph,
)

logger = logging.getLogger(__name__)


async def handle_websocket(request: web.Request) -> web.WebSocketResponse:
    """Continuous STT for transcription; batch loop for silence; LLM+TTS on session end."""
    ws = web.WebSocketResponse()
    await ws.prepare(request)

    stream_format = speechsdk.audio.AudioStreamFormat(
        samples_per_second=AZURE_SAMPLE_RATE,
        bits_per_sample=AZURE_BITS,
        channels=AZURE_CHANNELS,
    )
    push_stream = speechsdk.audio.PushAudioInputStream(stream_format)
    recognition_queue = Queue()
    recognition_stop = threading.Event()
    recognition_thread = threading.Thread(
        target=run_continuous_recognition,
        args=(push_stream, recognition_queue, recognition_stop),
        daemon=True,
    )
    recognition_thread.start()

    # LangGraph-style centralized state (thread-safe)
    state_store = SessionStateStore(sample_rate=BROWSER_SAMPLE_RATE)

    # Speculative: start processing at 300ms/600ms (CONTINUE/WAIT), not at FINALIZE
    speculative = {
        "tool_task": None,
        "tool_request_id": None,
        "tool_stale": False,  # True after interrupt → discard tool result
        "filler_future": None,
        "filler_sent": False,
        "filler_playback_ends_at": 0.0,
        "conversation_state": LISTENING,
        "requires_tool": None,
        "started_text": None,
        "last_filler": None,
        "interrupt_event": asyncio.Event(),
        "last_answered_query": None,
        "conversation_history": [],  # [{"role":"user","content":"..."},{"role":"assistant","content":"..."}]
    }

    audio_buffer = BytesIO()
    buffer_lock = asyncio.Lock()
    SILENT_THRESHOLD_DB = -40  # -40 dB filters room noise; -45 was too sensitive

    def _text_overlap(a: str, b: str) -> bool:
        """True if a and b share significant overlap (same utterance, STT variation)."""
        if not a or not b:
            return False
        a_w, b_w = set(a.split()), set(b.split())
        overlap = len(a_w & b_w) / max(len(a_w), len(b_w), 1)
        return overlap >= 0.6

    NOISE_FILLERS = frozenset({"um", "uh", "ah", "eh", "oh", "mm", "hmm", "er", "ummm", "uhh"})
    NOISE_LIKE = frozenset({"ugh", "grr", "argh", "blah", "meh"})
    # Hesitation words that SHOULD trigger interrupt (user wants to take the floor)
    HESITATION_INTERRUPT = frozenset({"um", "umm", "ummm", "uh", "uhh", "ah", "eh", "oh", "mm", "hmm", "er"})

    def _is_hesitation_interrupt(text: str) -> bool:
        """True if text is a hesitation word that should trigger interrupt."""
        t = text.strip().lower().rstrip(".,!?;:")
        if not t:
            return False
        words = t.split()
        return len(words) <= 2 and all(w in HESITATION_INTERRUPT for w in words)

    def _looks_like_proper_word(w: str) -> bool:
        """True if word looks like real speech, not noise (repeated chars, gibberish)."""
        if len(w) < 2:
            return False
        wl = w.lower().rstrip(".,!?;:")
        if len(set(wl)) < 2 and len(wl) > 2:
            return False
        if wl in NOISE_FILLERS or wl in NOISE_LIKE:
            return False
        if not any(c in "aeiou" for c in wl):
            return False
        return True

    def _is_clear_speech(text: str, confidence: float, min_words: int = 1) -> bool:
        """Interrupt only on proper words: high confidence + real speech, not loud noise."""
        if confidence < INTERRUPT_MIN_CONFIDENCE:
            return False
        words = [w.strip() for w in text.strip().split() if w.strip()]
        if not words:
            return False
        proper = [w for w in words if _looks_like_proper_word(w)]
        if len(proper) < min_words:
            return False
        return True
    shutdown = asyncio.Event()
    loop = asyncio.get_event_loop()
    sample_rate = BROWSER_SAMPLE_RATE

    async def receiver():
        nonlocal sample_rate
        first = True
        try:
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT:
                    try:
                        info = json.loads(msg.data)
                        if "sampleRate" in info:
                            sample_rate = int(info["sampleRate"])
                            state_store.set_sample_rate(sample_rate)
                            logger.info(f"[WS] Client sample rate: {sample_rate} Hz")
                        if info.get("resetHistory") or info.get("action") == "resetHistory":
                            speculative["conversation_history"] = []
                            speculative["last_answered_query"] = None
                            logger.info("[WS] Conversation history reset")
                    except Exception:
                        pass
                elif msg.type == web.WSMsgType.BINARY:
                    if first:
                        logger.info("[WS] First audio chunk - streaming started (continuous STT)")
                        first = False
                    try:
                        level_db = audio_level_db(bytes(msg.data))
                        if level_db >= SILENT_THRESHOLD_DB:
                            state_store.touch_speech()
                            now = time.perf_counter()
                            if state_store.get().get("user_speech_start_at", 0) <= 0:
                                state_store.set_user_speech_start(now)
                        else:
                            state_store.clear_user_speech_start()
                    except Exception:
                        pass
                    pcm_16k = pcm_to_azure_format(msg.data, sample_rate)
                    push_stream.write(pcm_16k)
                    async with buffer_lock:
                        audio_buffer.write(pcm_16k)
                elif msg.type in (web.WSMsgType.CLOSE, web.WSMsgType.CLOSED):
                    break
        except Exception as e:
            logger.exception(f"[WS] Receive error: {e}")
        shutdown.set()

    async def push_display():
        while not shutdown.is_set() and not ws.closed:
            try:
                item = recognition_queue.get_nowait()
            except Empty:
                await asyncio.sleep(0.05)
                continue
            evt_type, text, confidence = item[0], item[1], item[2] if len(item) >= 3 else 0.9
            if not text:
                continue
            state_store.set_confidence(confidence)
            # Send transcript to client immediately for real-time display
            if evt_type == "recognized":
                state_store.touch_speech()
                state_store.append_transcript(text)
                state_store.set_partial("")
            else:
                state_store.set_partial(text)
            full = state_store.get_current_text()
            if full and not ws.closed:
                try:
                    await ws.send_str(json.dumps({"display": " ".join(full.split()[-15:])}))
                except Exception:
                    pass
            if evt_type == "recognized":
                logger.info(f"[STT] \"{text}\" (conf={confidence:.2f})")
                # Interrupt on recognition: user spoke while bot speaks — stop TTS immediately
                conv_state = speculative.get("conversation_state", LISTENING)
                responding_to = (speculative.get("responding_to_text") or "").strip().lower()
                new_text = text.strip().lower()
                is_same_utterance = responding_to and new_text and (new_text in responding_to or responding_to in new_text or _text_overlap(responding_to, new_text))
                if conv_state in (PROCESSING_TOOL, RESPONDING_FILLER, RESPONDING_FINAL) and text.strip() and not is_same_utterance and (_is_clear_speech(text, confidence, min_words=2) or _is_hesitation_interrupt(text)):
                    if is_continue_phrase(text) or _is_hesitation_interrupt(text) or not is_acknowledgment(text):
                        await trigger_interrupt()
                    else:
                        logger.info(f"[INTERRUPT] Skip — acknowledgment: \"{text[:30]}...\"")
                # Pre-bake filler as soon as we hear tool-likely text (don't wait for 300ms)
                full_so_far = state_store.get_current_text()
                if full_so_far and len(full_so_far.split()) >= 4 and speculative["filler_future"] is None:
                    if _quick_tool_likely(full_so_far):
                        conf = state_store.get().get("latest_confidence", 0.8)
                        speculative["filler_future"] = loop.run_in_executor(
                            executor,
                            lambda t=full_so_far, c=conf: generate_filler(t, confidence=c),
                        )
                        logger.info("[SPEC] Pre-baked filler on recognized")
            else:
                # Also interrupt on "recognizing" (partial) — 2+ proper words, clear speech or hesitation while bot speaks (avoids bg noise)
                if len(text.strip().split()) >= 2 and (_is_clear_speech(text, confidence, min_words=2) or _is_hesitation_interrupt(text)):
                    conv_state = speculative.get("conversation_state", LISTENING)
                    responding_to = (speculative.get("responding_to_text") or "").strip().lower()
                    new_text = text.strip().lower()
                    is_same_utterance = responding_to and new_text and (new_text in responding_to or responding_to in new_text or _text_overlap(responding_to, new_text))
                    if conv_state in (PROCESSING_TOOL, RESPONDING_FILLER, RESPONDING_FINAL) and not is_same_utterance:
                        if is_continue_phrase(text) or _is_hesitation_interrupt(text) or not is_acknowledgment(text):
                            await trigger_interrupt()
                        else:
                            logger.info(f"[INTERRUPT] Skip — acknowledgment (partial): \"{text[:30]}...\"")
                # Pre-bake filler on recognizing too (partial) — head start before 300ms
                full_so_far = state_store.get_current_text()
                if full_so_far and len(full_so_far.split()) >= 4 and speculative["filler_future"] is None:
                    if _quick_tool_likely(full_so_far):
                        conf = state_store.get().get("latest_confidence", 0.8)
                        speculative["filler_future"] = loop.run_in_executor(
                            executor,
                            lambda t=full_so_far, c=conf: generate_filler(t, confidence=c),
                        )
                        logger.info("[SPEC] Pre-baked filler on recognizing (partial)")
            full = state_store.get_current_text()
            words = full.split()
            display = " ".join(words[-15:])
            if not ws.closed:
                try:
                    payload = {"display": display}
                    if display:
                        state_snapshot = state_store.get()
                        update = evaluate_on_speech_via_graph(state_snapshot)
                        state_store.update(update)
                        params = collect_params(
                            silence_ms=0,
                            text=full,
                            confidence=confidence,
                            evt_type=evt_type,
                        )
                        decision = update.get("last_decision", "")
                        payload["floor"] = {
                            "decision": decision,
                            "trigger": "speech",
                            "silence_ms": 0,
                            "tier": None,
                            "tokens": params.token_count,
                            "connector": params.ends_with_connector,
                            "incomplete": params.ends_with_incomplete_word,
                            "confidence": round(params.confidence, 2),
                        }
                    await ws.send_str(json.dumps(payload))
                except Exception:
                    break

    async def floor_monitor():
        """Evaluate at silence tiers. Start processing at 300ms/600ms (not at FINALIZE)."""
        last_logged_silence = -1
        while not shutdown.is_set() and not ws.closed:
            await asyncio.sleep(FLOOR_POLL_INTERVAL_SEC)
            current_text, silence_ms, evt_type, confidence = state_store.get_for_floor()

            if silence_ms < 50 or not current_text:
                continue

            tier = None
            if 250 < silence_ms < 350:
                tier = 300
            elif 450 < silence_ms < 550:
                tier = 500
            elif 550 < silence_ms < 650:
                tier = 600
            elif silence_ms >= 850 and last_logged_silence < 900:
                tier = 900

            if tier is not None and tier != last_logged_silence:
                last_logged_silence = tier
                state_snapshot = state_store.get()
                update = evaluate_on_silence_via_graph(state_snapshot, silence_ms, tier)
                state_store.update(update)
                decision = update.get("last_decision", "")
                params = collect_params(
                    silence_ms=silence_ms,
                    text=current_text,
                    confidence=confidence,
                    evt_type=evt_type,
                )
                logger.info(f"[FLOOR] params @ {tier}ms: {params} -> {decision}")
                if not ws.closed:
                    try:
                        await ws.send_str(json.dumps({
                            "floor": {
                                "decision": decision,
                                "trigger": "silence",
                                "silence_ms": round(params.silence_ms),
                                "tier": tier,
                                "tokens": params.token_count,
                                "connector": params.ends_with_connector,
                                "incomplete": params.ends_with_incomplete_word,
                                "confidence": round(params.confidence, 2),
                            },
                        }))
                    except Exception:
                        pass

                # 300ms (CONTINUE/WAIT): Start engagement + classify in parallel (tool-likely only)
                if tier == 300 and speculative["tool_task"] is None and speculative["filler_future"] is None and _quick_tool_likely(current_text) and len(current_text.split()) >= 2:
                    timing_start(speculative, reset=True)
                    speculative["started_text"] = current_text
                    speculative["filler_future"] = loop.run_in_executor(
                        executor,
                        lambda t=current_text, c=confidence: generate_filler(t, confidence=c),
                    )
                    classify_fut = loop.run_in_executor(executor, classify_requires_tool, current_text)
                    requires_tool = await classify_fut
                    timing_checkpoint(speculative, "spec_classify")
                    speculative["requires_tool"] = requires_tool
                    if requires_tool:
                        q = speculative.get("backend_query") or current_text
                        speculative["tool_request_id"] = str(uuid.uuid4())
                        speculative["tool_stale"] = False
                        speculative["tool_task"] = asyncio.create_task(
                            _collect_tool_result(run_tool_stream(q, timing_state=speculative, history=speculative.get("conversation_history")))
                        )
                    logger.info("[SPEC] Started engagement+classify at 300ms (parallel)")

                # 500ms/600ms: Start engagement+classify for ANY 4+ words (not just tool-likely)
                if tier in (500, 600) and speculative["tool_task"] is None and speculative["filler_future"] is None and len(current_text.split()) >= 4:
                    timing_start(speculative, reset=True)
                    speculative["started_text"] = current_text
                    speculative["filler_future"] = loop.run_in_executor(
                        executor,
                        lambda t=current_text, c=confidence: generate_filler(t, confidence=c),
                    )
                    classify_fut = loop.run_in_executor(executor, classify_requires_tool, current_text)
                    requires_tool = await classify_fut
                    timing_checkpoint(speculative, "spec_classify")
                    speculative["requires_tool"] = requires_tool
                    if requires_tool:
                        q = speculative.get("backend_query") or current_text
                        speculative["tool_request_id"] = str(uuid.uuid4())
                        speculative["tool_stale"] = False
                        speculative["tool_task"] = asyncio.create_task(
                            _collect_tool_result(run_tool_stream(q, timing_state=speculative, history=speculative.get("conversation_history")))
                        )
                    logger.info(f"[SPEC] Started engagement+classify at {tier}ms (parallel)")

                # 300ms, 500ms, or 600ms: Send engagement as soon as it's ready (tool=filler, chat=response)
                if tier in (300, 500, 600) and speculative["filler_future"] and not speculative["filler_sent"] and not ws.closed and not speculative["interrupt_event"].is_set():
                    timeout = 0.45 if tier == 300 else (FILLER_INSTANT_MS / 1000.0 if FILLER_INSTANT_MS > 0 else 1.0)
                    try:
                        filler_text = await asyncio.wait_for(speculative["filler_future"], timeout=timeout)
                    except asyncio.TimeoutError:
                        filler_text = None
                    if filler_text:
                        timing_checkpoint(speculative, "spec_filler_llm")
                    if filler_text and not speculative["interrupt_event"].is_set():
                        try:
                            phase = "filler" if speculative.get("requires_tool") else "engagement"
                            await ws.send_str(json.dumps({"assistant": filler_text, "status": "speaking", "phase": phase}))
                            tts = await loop.run_in_executor(executor, get_tts_audio, filler_text)
                            if tts and not speculative["interrupt_event"].is_set():
                                timing_checkpoint(speculative, "spec_filler_tts")
                                await ws.send_bytes(tts)
                                speculative["filler_sent"] = True
                                speculative["last_filler"] = filler_text
                                speculative["conversation_state"] = RESPONDING_FILLER
                                dur = len(tts) / 32000
                                speculative["filler_playback_ends_at"] = time.monotonic() + dur
                                logger.info(f"[SPEC] Engagement sent at {tier}ms: \"{filler_text[:40]}...\"")
                        except Exception:
                            pass
                if tier in (500, 600) and speculative["filler_future"] and not speculative["filler_sent"] and not ws.closed and not speculative["interrupt_event"].is_set():
                    timeout = FILLER_INSTANT_MS / 1000.0 if FILLER_INSTANT_MS > 0 else 1.0
                    try:
                        filler_text = await asyncio.wait_for(speculative["filler_future"], timeout=timeout)
                    except (asyncio.TimeoutError, Exception):
                        filler_text = None
                    if filler_text:
                        timing_checkpoint(speculative, "spec_filler_llm")
                    if filler_text and not speculative["interrupt_event"].is_set():
                        try:
                            phase = "filler" if speculative.get("requires_tool") else "engagement"
                            await ws.send_str(json.dumps({"assistant": filler_text, "status": "speaking", "phase": phase}))
                            tts = await loop.run_in_executor(executor, get_tts_audio, filler_text)
                            if tts and not speculative["interrupt_event"].is_set():
                                timing_checkpoint(speculative, "spec_filler_tts")
                                await ws.send_bytes(tts)
                                speculative["filler_sent"] = True
                                speculative["last_filler"] = filler_text
                                speculative["conversation_state"] = RESPONDING_FILLER
                                dur = len(tts) / 32000
                                speculative["filler_playback_ends_at"] = time.monotonic() + dur
                                logger.info(f"[SPEC] Engagement sent at 600ms (WAIT): \"{filler_text[:40]}...\"")
                        except Exception:
                            pass

                if decision == FINALIZE:
                    logger.info("[FLOOR] FINALIZE - processing turn (cycle continues)")
                    if not ws.closed:
                        full_sentence = state_store.get_current_text()
                        # Immediately flip UI from "listening" to "processing" (preserve filler text if already sent)
                        if full_sentence:
                            try:
                                last_asst = speculative.get("last_filler") or ""
                                payload = {"status": "processing", "phase": "starting", "assistant": last_asst}
                                await ws.send_str(json.dumps(payload))
                            except Exception:
                                pass
                        if full_sentence and is_acknowledgment(full_sentence) and not speculative.get("interrupted_responding_to"):
                            last_q = speculative.get("last_answered_query")
                            if last_q:
                                logger.info(f"[RESUME] User said \"{full_sentence[:30]}\" — re-deliver previous: \"{last_q[:40]}...\"")
                                if not ws.closed:
                                    try:
                                        await ws.send_str(json.dumps({"interrupt": False, "status": "speaking", "phase": "resuming", "assistant": ""}))
                                    except Exception:
                                        pass
                                full_sentence = last_q
                            else:
                                if not ws.closed:
                                    try:
                                        await ws.send_str(json.dumps({"status": "listening", "phase": "listening", "assistant": ""}))
                                    except Exception:
                                        pass
                                state_store.clear_transcript()
                                last_logged_silence = -1
                                _reset_speculative_for_next_turn(speculative)
                                continue
                        original = speculative.get("interrupted_responding_to")
                        if original and full_sentence:
                            intent, refined = await loop.run_in_executor(
                                executor,
                                lambda: classify_interrupt_intent(original, full_sentence),
                            )
                            speculative["interrupted_responding_to"] = None
                            logger.info(f"[INTERRUPT] Classified as {intent!r} (original={original[:40]!r}..., full={full_sentence[:50]!r}...)")
                            if intent == "leave_it":
                                logger.info("[INTERRUPT] LEAVE_IT — terminate and forget")
                                if not ws.closed:
                                    try:
                                        await ws.send_str(json.dumps({"status": "listening", "phase": "listening", "assistant": ""}))
                                    except Exception:
                                        pass
                                state_store.clear_transcript()
                                last_logged_silence = -1
                                _reset_speculative_for_next_turn(speculative)
                                continue
                            if intent == "continue":
                                if refined:
                                    logger.info(f"[INTERRUPT] CONTINUE — process new words only: \"{refined[:50]}\"")
                                    full_sentence = refined.strip()
                                else:
                                    logger.info("[INTERRUPT] CONTINUE — no new words, go to listening")
                                    state_store.clear_transcript()
                                    last_logged_silence = -1
                                    _reset_speculative_for_next_turn(speculative)
                                    speculative["interrupted_responding_to"] = None
                                    continue
                            elif intent == "correction" and refined:
                                full_sentence = refined
                                logger.info(f"[INTERRUPT] CORRECTION — retry with: \"{refined[:50]}...\"")
                                if not ws.closed:
                                    try:
                                        await ws.send_str(json.dumps({"interrupt": False, "status": "speaking", "phase": "resuming", "assistant": ""}))
                                    except Exception:
                                        pass
                            elif intent == "new_turn" and refined:
                                new_question = refined.strip()
                                logger.info(f"[INTERRUPT] NEW_TURN — respond only to new words: \"{new_question[:50]}\"")
                                full_sentence = new_question
                            else:
                                logger.info("[INTERRUPT] NEW_TURN — process as new")
                        if full_sentence:
                            # Speculative tool was started with raw partial text; with history, backend must get resolved query only
                            if speculative.get("conversation_history"):
                                speculative["tool_stale"] = True
                                logger.info("[RESOLVE] Invalidating speculative tool — will run with history-resolved query")
                            try:
                                speculative["interrupt_event"].clear()
                                speculative["responding_to_text"] = full_sentence
                                speculative["last_answered_query"] = full_sentence
                                state = state_store.get()
                                recent = [speculative["last_filler"]] if speculative.get("last_filler") else []
                                await handle_user_turn_async(
                                    full_sentence, ws, loop, executor,
                                    pre_started_tool_result=await _get_speculative_tool_result(speculative),
                                    filler_already_sent=speculative["filler_sent"],
                                    filler_playback_ends_at=speculative.get("filler_playback_ends_at", 0.0),
                                    confidence=state.get("latest_confidence", 0.8),
                                    recent_phrases=recent,
                                    interrupt_event=speculative["interrupt_event"],
                                    response_state=speculative,
                                )
                                if speculative["interrupt_event"].is_set():
                                    speculative["conversation_state"] = LISTENING
                                    last_logged_silence = -1
                                    speculative["interrupted_responding_to"] = speculative.get("responding_to_text")
                                    _reset_speculative_for_next_turn(speculative)
                                    continue
                            except asyncio.CancelledError:
                                raise
                            except Exception as e:
                                logger.exception(f"Response error: {e}")
                        speculative["interrupted_responding_to"] = None
                        state_store.clear_transcript()
                        last_logged_silence = -1
                        _reset_speculative_for_next_turn(speculative)

    def _reset_speculative_for_next_turn(spec):
        """Reset speculative state so next utterance can be processed."""
        spec["tool_task"] = None
        spec["tool_request_id"] = None
        spec["tool_stale"] = False
        spec["filler_future"] = None
        spec["filler_sent"] = False
        spec["requires_tool"] = None
        spec["started_text"] = None
        spec["last_filler"] = None
        spec["responding_to_text"] = None
        # interrupted_responding_to is NOT cleared here — used on next FINALIZE for classify

    async def trigger_interrupt():
        """Hard cut: stop TTS, cancel tool, reclaim floor."""
        speculative["tool_stale"] = True  # Discard any tool result from this turn
        if speculative.get("interrupt_event"):
            speculative["interrupt_event"].set()
        if not ws.closed:
            try:
                payload = {"interrupt": True, "assistant": "", "status": "listening", "phase": "listening"}
                transcript = state_store.get_current_text()
                if transcript:
                    payload["display"] = transcript
                msg = json.dumps(payload)
                await ws.send_str(msg)
                await asyncio.sleep(0)
                await ws.send_str(msg)
            except Exception:
                pass
        if speculative.get("tool_task"):
            speculative["tool_task"].cancel()
            speculative["tool_task"] = None
        speculative["conversation_state"] = LISTENING
        speculative["filler_playback_ends_at"] = 0.0
        state_store.set_conversation_state(LISTENING)
        state_store.clear_user_speech_start()
        # Keep transcript — interrupting speech will append; next FINALIZE processes correction
        logger.info("[INTERRUPT] User reclaimed floor")

    async def interrupt_monitor():
        """While bot speaks, detect user speech -> interrupt instantly when STT has clear words."""
        check_interval = INTERRUPT_CHECK_INTERVAL_MS / 1000.0
        while not shutdown.is_set() and not ws.closed:
            await asyncio.sleep(check_interval)
            state = speculative.get("conversation_state", LISTENING)
            if state not in (PROCESSING_TOOL, RESPONDING_FILLER, RESPONDING_FINAL):
                continue
            # During TTS playback, only monitor if still playing
            if state in (RESPONDING_FILLER, RESPONDING_FINAL):
                ends_at = speculative.get("filler_playback_ends_at", 0) or 0
                if time.perf_counter() >= ends_at:
                    continue
            started = state_store.get().get("user_speech_start_at", 0) or 0
            if started <= 0:
                continue
            latest = (state_store.get_latest_speech() or "").strip()
            # Only interrupt on recognized words (STT), never on background noise / VAD alone
            if not latest:
                continue
            confidence = state_store.get().get("latest_confidence", 0.8)
            if not _is_clear_speech(latest, confidence, min_words=2) and not _is_hesitation_interrupt(latest):
                continue
            if is_continue_phrase(latest) or _is_hesitation_interrupt(latest):
                await trigger_interrupt()
                continue
            if is_acknowledgment(latest):
                logger.info(f"[INTERRUPT] Skip (monitor) — acknowledgment: \"{latest[:30]}\"")
                continue
            await trigger_interrupt()

    async def _collect_tool_result(stream):
        result = None
        async for part, is_final in stream:
            if is_final:
                result = part
                break
        return result

    async def _get_speculative_tool_result(spec):
        if spec["tool_task"] is None or spec.get("tool_stale"):
            return None
        req_id = spec.get("tool_request_id")
        try:
            result = await spec["tool_task"]
            if spec.get("tool_stale") or spec.get("tool_request_id") != req_id:
                return None
            return result
        except asyncio.CancelledError:
            return None
        except Exception:
            return None

    display_task = asyncio.create_task(push_display())
    interrupt_task = asyncio.create_task(interrupt_monitor())
    floor_task = asyncio.create_task(floor_monitor())
    recv_task = asyncio.create_task(receiver())

    try:
        logger.info("[WS] Client connected - continuous STT + floor decision engine")
        await recv_task
    finally:
        shutdown.set()
        interrupt_task.cancel()
        try:
            await interrupt_task
        except asyncio.CancelledError:
            pass
        push_stream.close()
        recognition_stop.set()
        recognition_thread.join(timeout=3.0)
        await display_task
        await floor_task

        # User disconnected without FINALIZE (e.g. clicked stop) - respond if we have transcript
        full_sentence = state_store.get_current_text()
        if full_sentence and not ws.closed:
            logger.info(f"[SESSION END] Full sentence: \"{full_sentence}\"")
            try:
                tool_result = await _get_speculative_tool_result(speculative)
                state = state_store.get()
                recent = [speculative["last_filler"]] if speculative.get("last_filler") else []
                await handle_user_turn_async(
                    full_sentence, ws, loop, executor,
                    pre_started_tool_result=tool_result,
                    filler_already_sent=speculative["filler_sent"],
                    filler_playback_ends_at=speculative.get("filler_playback_ends_at", 0.0),
                    confidence=state.get("latest_confidence", 0.8),
                    recent_phrases=recent,
                )
            except Exception as e:
                logger.exception(f"Response error: {e}")
        elif not full_sentence:
            logger.info("[SESSION END] No speech captured")
        logger.info("[WS] Client disconnected")

    return ws
