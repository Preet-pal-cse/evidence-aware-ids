"""Local development server for the Vercel site: static files from site/ plus /api/* handlers.

Usage:  python scripts/dev_web.py [port]      then open http://localhost:8700/app
Mirrors Vercel's routing closely enough to test the API and front end before deploying.
"""
import importlib.util
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

SITE = Path(__file__).resolve().parent.parent / "site"
sys.path.insert(0, str(SITE / "api"))


class Dev(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(SITE), **kw)

    def _api(self, method: str):
        name = urlparse(self.path).path.rstrip("/").split("/")[-1]
        file = SITE / "api" / f"{name}.py"
        if not file.exists() or name.startswith("_"):
            self.send_error(404, "no such endpoint")
            return
        spec = importlib.util.spec_from_file_location(f"api_{name}", file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for attr, val in vars(mod.handler).items():      # carry over helper methods (e.g. _run)
            if callable(val) and not attr.startswith("__") and not attr.startswith("do_"):
                setattr(self, attr, val.__get__(self))
        fn = getattr(mod.handler, f"do_{method}", None)
        if fn is None:
            self.send_error(405)
            return
        fn(self)

    def do_GET(self):
        if self.path.startswith("/api/"):
            return self._api("GET")
        path = urlparse(self.path).path
        if path in ("/app", "/report"):               # cleanUrls
            self.path = path + "/"
        return super().do_GET()

    def do_POST(self):
        if self.path.startswith("/api/"):
            return self._api("POST")
        self.send_error(405)

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("api %s\n" % (args[0],))


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8700
    print(f"Serving {SITE} on http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Dev).serve_forever()
