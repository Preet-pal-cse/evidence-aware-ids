"""CSV & JSON audit trail for automated decisions and analyst overrides."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import pandas as pd

from . import get_logger
from .policy import PolicyDecision

logger = get_logger("audit_logger")

AUDIT_COLUMNS = [
    "audit_id", "timestamp_utc", "event_type", "model_name", "stream_condition", "flow_id", "tier",
    "severity_score", "attack_probability", "reliability_score", "reliability_tier", "has_critical_issue",
    "auto_action_allowed", "requires_analyst_review", "recommended_action", "issue_codes", "top_features",
    "analyst_verdict", "analyst_notes", "rationale",
]
ANALYST_VERDICTS = ("CONFIRMED_ATTACK", "DISMISSED_BENIGN", "ESCALATED", "PENDING_REVIEW")


class AuditLogger:
    def __init__(self, csv_path: Union[str, Path], json_path: Union[str, Path]) -> None:
        self.csv_path = Path(csv_path)
        self.json_path = Path(json_path)

    @staticmethod
    def _record(dec: PolicyDecision, model_name: str, stream_condition: str, event_type: str,
                verdict: str = "", notes: str = "") -> Dict[str, Any]:
        return {
            "audit_id": uuid.uuid4().hex[:12].upper(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event_type": event_type,
            "model_name": model_name,
            "stream_condition": stream_condition,
            "flow_id": dec.flow_id,
            "tier": dec.tier,
            "severity_score": dec.severity_score,
            "attack_probability": round(dec.attack_probability, 6),
            "reliability_score": round(dec.reliability_score, 6),
            "reliability_tier": dec.reliability_tier,
            "has_critical_issue": dec.has_critical_issue,
            "auto_action_allowed": dec.auto_action_allowed,
            "requires_analyst_review": dec.requires_analyst_review,
            "recommended_action": dec.recommended_action,
            "issue_codes": ";".join(dec.issue_codes),
            "top_features": ";".join(dec.top_features),
            "analyst_verdict": verdict,
            "analyst_notes": notes,
            "rationale": dec.rationale,
        }

    def build_records(self, decisions: Iterable[PolicyDecision], model_name: str,
                      stream_condition: str) -> List[Dict[str, Any]]:
        return [self._record(d, model_name, stream_condition, "AUTOMATED_DECISION") for d in decisions]

    def export(self, records: List[Dict[str, Any]], append: bool = False) -> Tuple[Path, Path]:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        new_df = pd.DataFrame(records, columns=AUDIT_COLUMNS)

        if append and self.csv_path.exists():
            combined = pd.concat([self.load_csv(), new_df], ignore_index=True)
        else:
            combined = new_df
        combined.to_csv(self.csv_path, index=False)

        existing: List[Dict[str, Any]] = []
        if append and self.json_path.exists():
            try:
                existing = json.loads(self.json_path.read_text(encoding="utf-8"))
                if not isinstance(existing, list):
                    existing = []
            except json.JSONDecodeError:
                existing = []
        self.json_path.write_text(json.dumps(existing + records, indent=2, default=str), encoding="utf-8")
        logger.info("Audit log: wrote %d record(s) (append=%s) -> %s", len(records), append, self.csv_path)
        return self.csv_path, self.json_path

    def log_single_override(self, decision: PolicyDecision, model_name: str, verdict: str,
                            notes: Optional[str] = "", stream_condition: str = "clean") -> Tuple[Path, Path]:
        if verdict not in ANALYST_VERDICTS:
            raise ValueError(f"Unknown analyst verdict '{verdict}'. Expected one of {ANALYST_VERDICTS}.")
        rec = self._record(decision, model_name, stream_condition, "ANALYST_OVERRIDE", verdict, (notes or "").strip())
        return self.export([rec], append=True)

    def load_csv(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            return pd.DataFrame(columns=AUDIT_COLUMNS)
        try:
            return pd.read_csv(self.csv_path, dtype={"analyst_notes": str, "issue_codes": str, "top_features": str,
                                                     "analyst_verdict": str}, keep_default_na=False)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return pd.DataFrame(columns=AUDIT_COLUMNS)
