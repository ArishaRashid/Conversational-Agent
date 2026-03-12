"""HTTP and WebSocket route handlers."""
import os

from aiohttp import web

from routes.websocket import handle_websocket
from routes.test_stt import handle_test_stt

# Uncomment to enable WebRTC: from routes.webrtc import handle_connect


def create_app() -> web.Application:
    app = web.Application()
    app.router.add_post("/test-stt", handle_test_stt)
    app.router.add_get("/ws", handle_websocket)
    # app.router.add_post("/connect", handle_connect)  # WebRTC
    static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
    app.router.add_get("/", lambda r: web.FileResponse(os.path.join(static_dir, "ws-voice.html")))
    app.router.add_static("/static", static_dir)
    return app
