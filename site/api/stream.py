"""GET /api/stream?n=25&fault=off|mild|moderate|severe&burst=0|1&seed=123

Samples flows from the held-out UNSW-NB15 pool, optionally injects sensor faults, and returns each flow
scored by the evidence checker, applicability guard, Random Forest and decision policy.
"""
import sys
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import engine, http_util  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            q = http_util.query(self)
            n = http_util.to_int(q.get("n"), 25, 1, 150)
            seed = http_util.to_int(q.get("seed"), int(time.time()) % 1_000_000, 0, 2**31 - 1)
            fault = q.get("fault", "off")
            burst = q.get("burst") == "1"
            eng = engine.get_engine()
            t0 = time.perf_counter()
            df = eng.sample_pool(n, np.random.default_rng(seed), burst=burst)
            df, injected = eng.corrupt(df, fault, seed)
            flows = eng.score(df, injected=injected)
            http_util.send_json(self, 200, {"flows": flows, "ms": round((time.perf_counter() - t0) * 1000, 1)})
        except Exception as exc:  # noqa: BLE001
            http_util.error(self, 500, f"stream failed: {type(exc).__name__}")

    def log_message(self, *args):
        pass
