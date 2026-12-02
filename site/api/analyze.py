"""Batch analysis.

GET  /api/analyze?sample=500&fault=moderate     analyse a random sample of held-out UNSW-NB15 flows
POST /api/analyze?fault=off&max_rows=1000       analyse an uploaded CSV (UNSW-NB15, CICIDS2017 or canonical)
"""
import sys
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import engine, http_util  # noqa: E402

MAX_ROWS = 1500


class handler(BaseHTTPRequestHandler):
    def _run(self, df, schema, absent, truncated, fault, seed, use_guard):
        eng = engine.get_engine()
        t0 = time.perf_counter()
        df, injected = eng.corrupt(df, fault, seed)
        flows = eng.score(df, absent=absent, use_guard=use_guard, injected=injected)
        http_util.send_json(self, 200, {
            "schema": schema, "truncated": truncated, "absent": absent,
            "summary": eng.summarize(flows), "flows": flows,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        })

    def do_GET(self):
        try:
            q = http_util.query(self)
            n = http_util.to_int(q.get("sample"), 500, 50, MAX_ROWS)
            seed = http_util.to_int(q.get("seed"), int(time.time()) % 1_000_000, 0, 2**31 - 1)
            eng = engine.get_engine()
            df = eng.sample_pool(n, np.random.default_rng(seed))
            self._run(df, "unsw_nb15 (held-out test sample)", eng.absent, False, q.get("fault", "off"), seed,
                      q.get("guard", "1") != "0")
        except Exception as exc:  # noqa: BLE001
            http_util.error(self, 500, f"analysis failed: {type(exc).__name__}")

    def do_POST(self):
        try:
            q = http_util.query(self)
            body, ok = http_util.read_body(self)
            if not ok:
                return http_util.error(self, 413, "File too large for the online demo (limit about 4 MB).")
            if not body.strip():
                return http_util.error(self, 400, "Empty upload.")
            max_rows = http_util.to_int(q.get("max_rows"), 1000, 20, MAX_ROWS)
            seed = http_util.to_int(q.get("seed"), int(time.time()) % 1_000_000, 0, 2**31 - 1)
            try:
                df, schema, absent, truncated = engine.frame_from_upload(body.decode("utf-8-sig", "replace"), max_rows)
            except ValueError as exc:
                return http_util.error(self, 422, str(exc))
            except Exception:  # noqa: BLE001
                return http_util.error(self, 422, "Could not read this file as a CSV of network flows.")
            self._run(df, schema, absent, truncated, q.get("fault", "off"), seed, q.get("guard", "1") != "0")
        except Exception as exc:  # noqa: BLE001
            http_util.error(self, 500, f"analysis failed: {type(exc).__name__}")

    def log_message(self, *args):
        pass
