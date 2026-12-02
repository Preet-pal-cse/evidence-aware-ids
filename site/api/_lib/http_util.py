"""Small helpers shared by the Vercel Python handlers."""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple
from urllib.parse import parse_qs, urlparse

MAX_BODY = 4_000_000  # Vercel request bodies are limited to ~4.5 MB


def query(handler) -> Dict[str, str]:
    q = parse_qs(urlparse(handler.path).query)
    return {k: v[0] for k, v in q.items()}


def read_body(handler) -> Tuple[bytes, bool]:
    length = int(handler.headers.get("Content-Length") or 0)
    if length > MAX_BODY:
        return b"", False
    return handler.rfile.read(length), True


def send_json(handler, status: int, payload: Any, cache: str = "no-store") -> None:
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", cache)
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    handler.wfile.write(body)


def error(handler, status: int, message: str) -> None:
    send_json(handler, status, {"error": message})


def to_int(value: str | None, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(float(value))))
    except (TypeError, ValueError):
        return default
