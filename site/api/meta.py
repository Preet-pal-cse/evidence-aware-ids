"""GET /api/meta: model, policy, guard and rule catalogue for the web app."""
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import engine, http_util  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            http_util.send_json(self, 200, engine.get_engine().describe(), cache="public, max-age=3600")
        except Exception as exc:  # noqa: BLE001
            http_util.error(self, 500, f"meta failed: {type(exc).__name__}")

    def log_message(self, *args):
        pass
