"""Persistence and alert delivery for real-time monitoring.

* Every live decision is appended to a per-session CSV (``<log_dir>/session_<timestamp>.csv``), so a
  session survives a restart of the dashboard.
* Alerts at or above ``min_tier`` are appended as JSON lines to ``alerts_jsonl`` — a format SIEM
  collectors (Splunk, Elastic, Wazuh, Sentinel) ingest directly.
* Optionally, each alert is POSTed as JSON to ``webhook_url`` (e.g. a Slack/Teams incoming webhook or
  a SOAR endpoint) on a background thread, so slow endpoints never stall the pipeline.
"""

from __future__ import annotations

import csv
import json
import math
import queue
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from . import get_logger
from .policy import TIER_NUMBERS

logger = get_logger("alerting")

SESSION_COLUMNS = ["time_utc", "flow_id", "tier", "severity", "attack_prob", "reliability", "src_ip", "dst_ip",
                   "protocol", "service", "dst_port", "issues", "critical", "out_of_domain", "auto_action",
                   "ground_truth", "injected_fault", "action", "rationale"]


class AlertSink:
    def __init__(self, log_dir: Path, alerts_jsonl: Path, webhook_url: str = "", min_tier: int = 1,
                 source: str = "live") -> None:
        self.log_dir = Path(log_dir)
        self.alerts_jsonl = Path(alerts_jsonl)
        self.webhook_url = (webhook_url or "").strip()
        self.min_tier = int(min_tier)
        self.source = source
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.session_csv = self.log_dir / f"session_{source}_{stamp}.csv"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.alerts_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.rows_written = 0
        self.alerts_written = 0
        self.webhook_failures = 0
        self._queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=1000)
        self._worker: Optional[threading.Thread] = None
        if self.webhook_url:
            self._worker = threading.Thread(target=self._post_loop, daemon=True)
            self._worker.start()

    @staticmethod
    def _row(rec: Dict[str, Any]) -> Dict[str, Any]:
        ts = datetime.fromtimestamp(float(rec.get("ts", 0)), tz=timezone.utc).isoformat(timespec="milliseconds")
        row = {k: rec.get(k, "") for k in SESSION_COLUMNS if k != "time_utc"}
        for k, v in row.items():  # NaN/Inf are not valid JSON; SIEM parsers reject them
            if isinstance(v, float) and not math.isfinite(v):
                row[k] = None
        row["time_utc"] = ts
        return row

    def write(self, records: Iterable[Dict[str, Any]]) -> None:
        records = list(records)
        if not records:
            return
        rows = [self._row(r) for r in records]
        new_file = not self.session_csv.exists()
        with self.session_csv.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=SESSION_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerows(rows)
        self.rows_written += len(rows)

        alerts = [r for r, rec in zip(rows, records) if TIER_NUMBERS.get(rec.get("tier"), 9) <= self.min_tier]
        if alerts:
            with self.alerts_jsonl.open("a", encoding="utf-8") as fh:
                for a in alerts:
                    event = {"event_type": "ids_alert", "source": self.source, **a}
                    fh.write(json.dumps(event, default=str) + "\n")
                    if self._worker is not None:
                        try:
                            self._queue.put_nowait(event)
                        except queue.Full:
                            self.webhook_failures += 1
            self.alerts_written += len(alerts)

    def _post_loop(self) -> None:
        while True:
            event = self._queue.get()
            if event is None:
                return
            try:
                req = urllib.request.Request(self.webhook_url, data=json.dumps(event, default=str).encode("utf-8"),
                                             headers={"Content-Type": "application/json"}, method="POST")
                urllib.request.urlopen(req, timeout=5).close()
            except Exception as exc:
                self.webhook_failures += 1
                logger.warning("Webhook delivery failed: %s", exc)

    def close(self) -> None:
        if self._worker is not None:
            self._queue.put(None)
            self._worker = None
