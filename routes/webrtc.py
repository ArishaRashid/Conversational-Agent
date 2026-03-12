"""WebRTC SDP handling (optional)."""
import asyncio
import logging
from io import BytesIO

import numpy as np
from scipy import signal
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from av import AudioFrame

from config import AZURE_SAMPLE_RATE, BATCH_POOL_SIZE, executor
from speech import get_tts_audio, resample_audio
from llm import get_response_for_audio

logger = logging.getLogger(__name__)


class TTSAudioTrack:
    """Custom track that feeds TTS audio to the WebRTC peer."""

    def __init__(self):
        self.kind = "audio"
        self._queue = asyncio.Queue()
        self._closed = False

    def push_audio(self, pcm_bytes: bytes):
        """Push PCM 16kHz mono bytes - resampled to 48kHz for WebRTC."""
        if self._closed or not pcm_bytes:
            return
        arr = np.frombuffer(pcm_bytes, dtype=np.int16)
        arr = arr.astype(np.float32) / 32768.0
        num_samples = int(len(arr) * 48000 / 16000)
        arr = signal.resample(arr, num_samples)
        arr = np.clip(arr * 32767, -32768, 32767).astype(np.int16)
        chunk_size = 960
        for i in range(0, len(arr), chunk_size):
            chunk = arr[i : i + chunk_size]
            if len(chunk) < chunk_size:
                chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
            frame = AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = 48000
            try:
                self._queue.put_nowait(frame)
            except asyncio.QueueFull:
                pass

    def close(self):
        self._closed = True
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            pass


class TTSStreamTrack(MediaStreamTrack):
    """WebRTC track that outputs TTS or silence."""

    kind = "audio"

    def __init__(self, tracker: TTSAudioTrack):
        super().__init__()
        self._tracker = tracker
        self._pts = 0
        self._silence = np.zeros(960, dtype=np.int16)

    async def recv(self):
        try:
            frame = await asyncio.wait_for(self._tracker._queue.get(), timeout=0.02)
        except asyncio.TimeoutError:
            frame = AudioFrame.from_ndarray(
                self._silence.reshape(1, -1), format="s16", layout="mono"
            )
        if frame is None:
            raise MediaStreamError("Track ended")
        frame.pts = self._pts
        self._pts += 960
        frame.sample_rate = 48000
        return frame


async def handle_connect(request: web.Request) -> web.Response:
    """Handle SDP offer from browser and return SDP answer (WebRTC)."""
    if request.method != "POST":
        return web.Response(status=405)

    body = await request.read()
    sdp = body.decode("utf-8") if isinstance(body, bytes) else str(body)

    pc = RTCPeerConnection()
    tts_track = TTSAudioTrack()

    @pc.on("track")
    async def on_track(track):
        if track.kind != "audio":
            return
        logger.info("Received audio track, starting processing")
        batch_seq = 0
        buffer = BytesIO()
        min_buffer_ms = 1000
        first_frame_logged = False

        batch_queue = asyncio.Queue()
        result_queue = asyncio.Queue()
        next_seq_to_play = 0
        pending_results = {}
        shutdown = asyncio.Event()

        async def batch_worker(worker_id: int):
            loop = asyncio.get_event_loop()
            while not shutdown.is_set():
                try:
                    item = await asyncio.wait_for(batch_queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if item is None:
                    batch_queue.task_done()
                    return
                seq, data = item
                try:
                    response_text = await loop.run_in_executor(
                        executor, get_response_for_audio, data
                    )
                    if response_text:
                        tts_bytes = await loop.run_in_executor(
                            executor, get_tts_audio, response_text
                        )
                    else:
                        tts_bytes = None
                    await result_queue.put((seq, tts_bytes))
                except Exception as e:
                    logger.exception(f"Worker batch #{seq} error: {e}")
                    await result_queue.put((seq, None))
                finally:
                    batch_queue.task_done()

        SENTINEL = object()

        async def result_consumer():
            nonlocal next_seq_to_play
            while True:
                item = await result_queue.get()
                if item is SENTINEL:
                    result_queue.task_done()
                    break
                seq, tts_bytes = item
                pending_results[seq] = tts_bytes
                while next_seq_to_play in pending_results:
                    tts = pending_results.pop(next_seq_to_play)
                    if tts:
                        tts_track.push_audio(tts)
                    next_seq_to_play += 1
                result_queue.task_done()

        async def process_audio():
            nonlocal batch_seq, first_frame_logged
            workers = [asyncio.create_task(batch_worker(i)) for i in range(BATCH_POOL_SIZE)]
            consumer = asyncio.create_task(result_consumer())
            try:
                while True:
                    try:
                        frame = await track.recv()
                    except MediaStreamError:
                        data = buffer.getvalue()
                        if len(data) >= 1000:
                            batch_seq += 1
                            await batch_queue.put((batch_seq, data))
                        break
                    if frame is None:
                        data = buffer.getvalue()
                        if len(data) >= 1000:
                            batch_seq += 1
                            await batch_queue.put((batch_seq, data))
                        break
                    if not first_frame_logged:
                        first_frame_logged = True
                    pcm = resample_audio(frame)
                    buffer.write(pcm)
                    buffer_size = buffer.tell()
                    threshold = int(AZURE_SAMPLE_RATE * 2 * (min_buffer_ms / 1000))
                    if buffer_size >= threshold:
                        data = buffer.getvalue()
                        buffer.truncate(0)
                        buffer.seek(0)
                        batch_seq += 1
                        await batch_queue.put((batch_seq, data))
            finally:
                shutdown.set()
                await batch_queue.join()
                for _ in range(BATCH_POOL_SIZE):
                    await batch_queue.put(None)
                await asyncio.gather(*workers)
                await result_queue.put(SENTINEL)
                await consumer

        asyncio.create_task(process_audio())

    try:
        pc.addTrack(TTSStreamTrack(tts_track))

        offer = RTCSessionDescription(sdp=sdp, type="offer")
        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return web.Response(
            body=pc.localDescription.sdp,
            content_type="application/sdp",
            status=201,
        )
    except Exception as e:
        logger.exception(f"SDP negotiation failed: {e}")
        return web.json_response({"error": str(e)}, status=500)
