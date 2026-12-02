"""POST /api/explain  {"raw": {<canonical features>}}

Re-scores one flow with full explanations: evidence findings, guard result, decision rationale and the
tree-path feature contributions behind the attack probability.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import engine, http_util  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body, ok = http_util.read_body(self)
            if not ok:
                return http_util.error(self, 413, "Request too large.")
            payload = json.loads(body or b"{}")
            raw = payload.get("raw")
            if not isinstance(raw, dict):
                return http_util.error(self, 400, "Expected {\"raw\": {...}}.")
            eng = engine.get_engine()
            row = {f: raw.get(f) for f in eng.canon}
            row["flow_id"] = str(payload.get("id", "FLOW"))[:40]
            for key in ("label", "attack_category"):
                if key in payload:
                    row[key] = payload[key]
            df = pd.DataFrame([row])
            rec = eng.score(df, explain=True)[0]
            http_util.send_json(self, 200, rec)
        except json.JSONDecodeError:
            http_util.error(self, 400, "Invalid JSON.")
        except Exception as exc:  # noqa: BLE001
            http_util.error(self, 500, f"explain failed: {type(exc).__name__}")

    def log_message(self, *args):
        pass
