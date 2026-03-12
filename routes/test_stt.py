"""POST /test-stt: transcribe raw PCM and return JSON."""
import logging
from aiohttp import web

from config import AZURE_SAMPLE_RATE
from speech import transcribe_stream
from speech.audio import audio_level_db

logger = logging.getLogger(__name__)


async def handle_test_stt(request: web.Request) -> web.Response:
    """POST /test-stt with binary body (raw PCM 16kHz 16bit mono)."""
    if request.method != "POST":
        return web.json_response({"error": "POST only"}, status=405)
    try:
        body = await request.read()
        if len(body) < 500:
            return web.json_response({
                "ok": False,
                "error": "Need at least 500 bytes of audio",
                "received": len(body),
            })
        level_db = audio_level_db(body)
        transcript = transcribe_stream(body)
        return web.json_response({
            "ok": True,
            "transcript": transcript,
            "debug": {
                "bytes": len(body),
                "duration_sec": len(body) / (AZURE_SAMPLE_RATE * 2),
                "level_db": round(level_db, 1),
            },
        })
    except Exception as e:
        logger.exception("Test STT error")
        return web.json_response({"ok": False, "error": str(e)}, status=500)
