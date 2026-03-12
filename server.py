"""
Voice streaming server: Azure STT + TTS via WebSocket.
Entry point - run: python server.py
"""
import logging

from aiohttp import web

import config
from routes import create_app


class FlushHandler(logging.StreamHandler):
    """Handler that flushes after each log for real-time output."""

    def emit(self, record):
        super().emit(record)
        self.flush()


logging.basicConfig(level=logging.INFO, handlers=[FlushHandler()])

if __name__ == "__main__":
    if not config.SPEECH_KEY or not config.SPEECH_REGION:
        raise SystemExit("Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION in env file")

    app = create_app()
    web.run_app(app, host="0.0.0.0", port=config.PORT)
