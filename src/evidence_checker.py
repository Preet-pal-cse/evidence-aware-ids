"""Pre-imputation evidence reliability engine.

Evaluates *raw* canonical telemetry before any imputation/scaling and produces a bounded
``reliability_score`` in [0, 1] together with the list of rule violations that caused
each penalty. Four rule families are applied:

* **Completeness** – missing critical/optional fields, non-finite values, missingness rate.
* **Range**        – negative counters, invalid ports/TTLs, physically implausible ceilings.
* **Physics**      – byte/packet conservation, rate conservation, mean packet size.
* **Protocol**     – Layer-4 semantics (TCP flags on UDP/ICMP, ICMP ports, service mismatch).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config_loader import EvidenceCheckerConfig
from .schema_mapper import CANONICAL_CATEGORICAL, CANONICAL_NUMERIC

KNOWN_PROTOCOLS = {"TCP", "UDP", "ICMP", "OTHER"}
FLAG_FEATURES = ("syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count")
TCP_ONLY_SERVICES = {"http", "https", "ftp", "ftp-data", "ssh", "smtp", "pop3", "imap", "telnet",
                     "irc", "smb", "rdp"}
UDP_ONLY_SERVICES = {"ntp", "snmp", "dhcp", "radius"}
NEUTRAL_SERVICES = {"-", "", "none", "unknown", "icmp", "nan"}

RULE_DESCRIPTIONS: Dict[str, str] = {
    "COMP_MISSING_CRITICAL": "A critical telemetry field required for trustworthy scoring is missing.",
    "COMP_MISSING_OPTIONAL": "An optional telemetry field is missing.",
    "COMP_NON_FINITE_INF": "A numeric field holds Inf/-Inf (sensor overflow or divide-by-zero).",
    "COMP_ELEVATED_MISSINGNESS": "The share of missing fields in this flow exceeds the warning threshold.",
    "COMP_SEVERE_MISSINGNESS": "The share of missing fields in this flow exceeds the critical threshold.",
    "RANGE_NEGATIVE_VALUE": "A counter or duration that must be non-negative is negative.",
    "RANGE_INVALID_PORT": "A port number lies outside the valid 0-65535 range.",
    "RANGE_INVALID_TTL": "A TTL value lies outside the valid 0-255 range.",
    "RANGE_DURATION_EXCEEDS_MAX": "Flow duration exceeds the configured maximum.",
    "RANGE_RATE_EXCEEDS_CEILING": "Byte or packet rate exceeds the physical link ceiling.",
    "RANGE_MEAN_PKT_SIZE_INVALID": "Mean packet size is outside the valid IP packet size range.",
    "PHYS_BYTES_WITHOUT_PACKETS": "Bytes were reported in a direction with zero packets.",
    "PHYS_PACKETS_WITHOUT_BYTES": "Packets were reported in a direction with zero bytes.",
    "PHYS_BYTE_RATE_CONSERVATION_FAIL": "Reported byte rate is inconsistent with bytes / duration.",
    "PHYS_PACKET_RATE_CONSERVATION_FAIL": "Reported packet rate is inconsistent with packets / duration.",
    "PHYS_MEAN_PKT_SIZE_MISMATCH": "Reported mean packet size is inconsistent with bytes / packets.",
    "PROTO_UNKNOWN_PROTOCOL": "The transport protocol is not recognised.",
    "PROTO_TCP_FLAGS_ON_NON_TCP": "TCP control flags were reported on a non-TCP flow.",
    "PROTO_ICMP_WITH_L4_PORTS": "An ICMP flow carries Layer-4 port numbers.",
    "PROTO_SERVICE_MISMATCH": "The application service is incompatible with the transport protocol.",
    "PROTO_FLAGS_EXCEED_PACKETS": "A TCP flag count exceeds the total number of packets.",
    "MODEL_OUT_OF_DOMAIN": "The flow lies outside the traffic distribution the model was trained on "
                           "(model applicability guard).",
}


@dataclass(frozen=True)
class EvidenceIssue:
    rule_id: str
    category: str          # completeness | range | physics | protocol
    severity: str          # warning | critical
    penalty: float
    message: str
    affected_features: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["affected_features"] = list(self.affected_features)
        return d


@dataclass
class EvidenceAssessment:
    row_index: int
    flow_id: str
    reliability_score: float
    reliability_tier: str  # HIGH | MODERATE | LOW
    missing_rate: float
    has_critical_issue: bool
    is_reliable: bool
    issues: List[EvidenceIssue] = field(default_factory=list)

    @property
    def issue_codes(self) -> List[str]:
        return [i.rule_id for i in self.issues]

    @property
    def total_penalty(self) -> float:
        return float(sum(i.penalty for i in self.issues))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "row_index": self.row_index,
            "flow_id": self.flow_id,
            "reliability_score": self.reliability_score,
            "reliability_tier": self.reliability_tier,
            "missing_rate": self.missing_rate,
            "has_critical_issue": self.has_critical_issue,
            "is_reliable": self.is_reliable,
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass
class EvidenceSummary:
    total_flows: int
    mean_reliability: float
    median_reliability: float
    min_reliability: float
    reliable_rate: float
    critical_rate: float
    flows_with_issues: int
    tier_counts: Dict[str, int]
    rule_counts: Dict[str, int]
    category_counts: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, str) and v.strip().lower() in ("", "nan", "none", "null"):
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _as_float(v: Any) -> Optional[float]:
    if _is_missing(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class EvidenceChecker:
    """Scores the trustworthiness of raw flow telemetry prior to imputation."""

    def __init__(self, config: EvidenceCheckerConfig) -> None:
        self.cfg = config
        self.t = config.thresholds
        self.p = config.penalties
        self.numeric_features: Tuple[str, ...] = tuple(config.numeric_features) or tuple(CANONICAL_NUMERIC)
        self.categorical_features: Tuple[str, ...] = tuple(config.categorical_features) or tuple(CANONICAL_CATEGORICAL)
        self.all_features: Tuple[str, ...] = self.numeric_features + self.categorical_features
        self.critical: frozenset = frozenset(config.critical_features)

    # ------------------------------------------------------------------ public API
    def assess_row(
        self,
        row: Mapping[str, Any],
        row_index: int = 0,
        absent_schema_features: Optional[Iterable[str]] = None,
    ) -> EvidenceAssessment:
        if isinstance(row, pd.Series):
            row = row.to_dict()
        absent = frozenset(absent_schema_features or ())
        observed = [f for f in self.all_features if f not in absent]
        issues: List[EvidenceIssue] = []

        num: Dict[str, Optional[float]] = {}
        for f in self.numeric_features:
            if f in absent:
                num[f] = None
                continue
            val = _as_float(row.get(f))
            num[f] = val if (val is not None and math.isfinite(val)) else None

        self._check_completeness(row, observed, absent, issues)
        self._check_ranges(num, issues)
        self._check_physics(num, issues)
        self._check_protocol(row, num, absent, issues)

        missing = sum(1 for f in observed if _is_missing(row.get(f)))
        missing_rate = missing / len(observed) if observed else 0.0
        score = float(np.clip(1.0 - sum(i.penalty for i in issues), 0.0, 1.0))
        score = round(score, 6)
        has_critical = any(i.severity == "critical" for i in issues)

        if score >= self.t.high_reliability and not has_critical:
            tier = "HIGH"
        elif score >= self.t.low_reliability:
            tier = "MODERATE"
        else:
            tier = "LOW"

        fid = row.get("flow_id")
        flow_id = str(fid) if not _is_missing(fid) else f"FLOW-{row_index:06d}"
        return EvidenceAssessment(
            row_index=int(row_index),
            flow_id=flow_id,
            reliability_score=score,
            reliability_tier=tier,
            missing_rate=round(missing_rate, 6),
            has_critical_issue=has_critical,
            is_reliable=(tier == "HIGH"),
            issues=issues,
        )

    def assess_batch(
        self,
        df: pd.DataFrame,
        absent_schema_features: Optional[Iterable[str]] = None,
    ) -> Tuple[List[EvidenceAssessment], EvidenceSummary]:
        absent = list(absent_schema_features or ())
        records = df.to_dict("records") if len(df) else []
        assessments = [self.assess_row(r, row_index=i, absent_schema_features=absent) for i, r in enumerate(records)]
        return assessments, self.summarize(assessments)

    @staticmethod
    def summarize(assessments: Sequence[EvidenceAssessment]) -> EvidenceSummary:
        n = len(assessments)
        if n == 0:
            return EvidenceSummary(0, 1.0, 1.0, 1.0, 1.0, 0.0, 0, {"HIGH": 0, "MODERATE": 0, "LOW": 0}, {}, {})
        scores = np.array([a.reliability_score for a in assessments], dtype=float)
        tiers = Counter(a.reliability_tier for a in assessments)
        rules: Counter = Counter()
        cats: Counter = Counter()
        for a in assessments:
            for iss in a.issues:
                rules[iss.rule_id] += 1
                cats[iss.category] += 1
        return EvidenceSummary(
            total_flows=n,
            mean_reliability=float(scores.mean()),
            median_reliability=float(np.median(scores)),
            min_reliability=float(scores.min()),
            reliable_rate=float(np.mean([a.is_reliable for a in assessments])),
            critical_rate=float(np.mean([a.has_critical_issue for a in assessments])),
            flows_with_issues=int(sum(1 for a in assessments if a.issues)),
            tier_counts={t: int(tiers.get(t, 0)) for t in ("HIGH", "MODERATE", "LOW")},
            rule_counts=dict(rules.most_common()),
            category_counts=dict(cats.most_common()),
        )

    # ------------------------------------------------------------------ rule families
    def _check_completeness(self, row: Mapping[str, Any], observed: List[str], absent: frozenset,
                            issues: List[EvidenceIssue]) -> None:
        missing_crit = [f for f in observed if f in self.critical and _is_missing(row.get(f))]
        missing_opt = [f for f in observed if f not in self.critical and _is_missing(row.get(f))]
        non_finite = []
        for f in self.numeric_features:
            if f in absent:
                continue
            v = _as_float(row.get(f))
            if v is not None and not math.isfinite(v):
                non_finite.append(f)

        if missing_crit:
            issues.append(EvidenceIssue(
                "COMP_MISSING_CRITICAL", "completeness", "warning",
                round(self.p.missing_critical_feature * len(missing_crit), 6),
                f"Missing critical field(s): {', '.join(missing_crit)}.", tuple(missing_crit)))
        if missing_opt:
            issues.append(EvidenceIssue(
                "COMP_MISSING_OPTIONAL", "completeness", "warning",
                round(min(self.p.missing_optional_feature * len(missing_opt), 0.25), 6),
                f"Missing optional field(s): {', '.join(missing_opt)}.", tuple(missing_opt)))
        if non_finite:
            issues.append(EvidenceIssue(
                "COMP_NON_FINITE_INF", "completeness", "warning",
                round(self.p.non_finite_value * len(non_finite), 6),
                f"Non-finite (Inf) value(s) in: {', '.join(non_finite)}.", tuple(non_finite)))

        n_obs = len(observed)
        if n_obs:
            rate = (len(missing_crit) + len(missing_opt) + len(non_finite)) / n_obs
            if rate >= self.t.missing_critical_rate:
                issues.append(EvidenceIssue(
                    "COMP_SEVERE_MISSINGNESS", "completeness", "critical", self.p.high_missing_rate,
                    f"{rate:.0%} of observable fields are missing or non-finite "
                    f"(critical threshold {self.t.missing_critical_rate:.0%}).",
                    tuple(missing_crit + missing_opt + non_finite)))
            elif rate >= self.t.missing_warn_rate:
                issues.append(EvidenceIssue(
                    "COMP_ELEVATED_MISSINGNESS", "completeness", "warning", round(self.p.high_missing_rate / 2, 6),
                    f"{rate:.0%} of observable fields are missing or non-finite "
                    f"(warning threshold {self.t.missing_warn_rate:.0%}).",
                    tuple(missing_crit + missing_opt + non_finite)))

    def _check_ranges(self, num: Dict[str, Optional[float]], issues: List[EvidenceIssue]) -> None:
        nonneg = ("duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets", "bytes_per_sec",
                  "packets_per_sec", "mean_packet_size") + FLAG_FEATURES
        negatives = [f for f in nonneg if num.get(f) is not None and num[f] < 0]
        if negatives:
            crit = any(f in self.critical for f in negatives)
            issues.append(EvidenceIssue(
                "RANGE_NEGATIVE_VALUE", "range", "critical" if crit else "warning",
                self.p.out_of_range_critical if crit else self.p.out_of_range_minor,
                f"Negative value(s) in non-negative field(s): "
                + ", ".join(f"{f}={num[f]:g}" for f in negatives) + ".", tuple(negatives)))

        bad_ports = [f for f in ("src_port", "dst_port") if num.get(f) is not None and not 0 <= num[f] <= 65535]
        if bad_ports:
            issues.append(EvidenceIssue(
                "RANGE_INVALID_PORT", "range", "warning", self.p.out_of_range_minor,
                "Port(s) outside 0-65535: " + ", ".join(f"{f}={num[f]:g}" for f in bad_ports) + ".",
                tuple(bad_ports)))

        bad_ttl = [f for f in ("src_ttl", "dst_ttl") if num.get(f) is not None and not 0 <= num[f] <= 255]
        if bad_ttl:
            issues.append(EvidenceIssue(
                "RANGE_INVALID_TTL", "range", "warning", self.p.out_of_range_minor,
                "TTL(s) outside 0-255: " + ", ".join(f"{f}={num[f]:g}" for f in bad_ttl) + ".", tuple(bad_ttl)))

        dur = num.get("duration")
        if dur is not None and dur > self.t.max_duration_sec:
            issues.append(EvidenceIssue(
                "RANGE_DURATION_EXCEEDS_MAX", "range", "warning", self.p.out_of_range_minor,
                f"Duration {dur:,.0f}s exceeds maximum {self.t.max_duration_sec:,.0f}s.", ("duration",)))

        over = []
        bps, pps = num.get("bytes_per_sec"), num.get("packets_per_sec")
        if bps is not None and bps > self.t.max_bytes_per_sec:
            over.append("bytes_per_sec")
        if pps is not None and pps > self.t.max_packets_per_sec:
            over.append("packets_per_sec")
        if over:
            issues.append(EvidenceIssue(
                "RANGE_RATE_EXCEEDS_CEILING", "range", "critical", self.p.out_of_range_critical,
                "Rate(s) exceed physical link ceiling: " + ", ".join(f"{f}={num[f]:.3g}" for f in over) + ".",
                tuple(over)))

        mps = num.get("mean_packet_size")
        tot_p = self._sum(num, "src_packets", "dst_packets")
        if mps is not None and mps >= 0 and tot_p and tot_p > 0 and not (
                self.t.min_ip_packet_bytes <= mps <= self.t.max_ip_packet_bytes):
            issues.append(EvidenceIssue(
                "RANGE_MEAN_PKT_SIZE_INVALID", "range", "warning", self.p.out_of_range_minor,
                f"Mean packet size {mps:g}B outside [{self.t.min_ip_packet_bytes:g}, "
                f"{self.t.max_ip_packet_bytes:g}]B.", ("mean_packet_size",)))

    def _check_physics(self, num: Dict[str, Optional[float]], issues: List[EvidenceIssue]) -> None:
        bytes_no_pkts, pkts_no_bytes = [], []
        for d in ("src", "dst"):
            b, p = num.get(f"{d}_bytes"), num.get(f"{d}_packets")
            if b is None or p is None:
                continue
            if b > 0 and p == 0:
                bytes_no_pkts.append(d)
            if p > 0 and b == 0:
                pkts_no_bytes.append(d)
        if bytes_no_pkts:
            feats = tuple(f for d in bytes_no_pkts for f in (f"{d}_bytes", f"{d}_packets"))
            issues.append(EvidenceIssue(
                "PHYS_BYTES_WITHOUT_PACKETS", "physics", "critical", self.p.physics_violation,
                f"Bytes reported with zero packets in direction(s): {', '.join(bytes_no_pkts)}.", feats))
        if pkts_no_bytes:
            feats = tuple(f for d in pkts_no_bytes for f in (f"{d}_bytes", f"{d}_packets"))
            issues.append(EvidenceIssue(
                "PHYS_PACKETS_WITHOUT_BYTES", "physics", "critical", self.p.physics_violation,
                f"Packets reported with zero bytes in direction(s): {', '.join(pkts_no_bytes)}.", feats))

        dur = num.get("duration")
        tot_b = self._sum(num, "src_bytes", "dst_bytes")
        tot_p = self._sum(num, "src_packets", "dst_packets")
        tol = self.t.rate_ratio_tolerance
        if dur is not None and dur > 1e-6:
            for rule, total, rate_key, label in (
                ("PHYS_BYTE_RATE_CONSERVATION_FAIL", tot_b, "bytes_per_sec", "bytes"),
                ("PHYS_PACKET_RATE_CONSERVATION_FAIL", tot_p, "packets_per_sec", "packets"),
            ):
                obs = num.get(rate_key)
                if total is None or obs is None or obs < 0 or total < 0:
                    continue
                expected = total / dur
                if expected == 0 and obs == 0:
                    continue
                lo, hi = min(expected, obs), max(expected, obs)
                ratio = math.inf if lo == 0 else hi / lo
                if ratio > tol:
                    issues.append(EvidenceIssue(
                        rule, "physics", "warning", self.p.physics_violation,
                        f"Reported {rate_key}={obs:,.2f} vs. expected {label}/duration={expected:,.2f} "
                        f"(ratio {ratio:,.1f}x > {tol:g}x).", (rate_key, "duration")))

        mps = num.get("mean_packet_size")
        if mps is not None and mps >= 0 and tot_b is not None and tot_p and tot_p > 0:
            expected = tot_b / tot_p
            allowed = max(self.t.mean_pkt_rel_tolerance * expected, self.t.mean_pkt_abs_tolerance)
            if abs(mps - expected) > allowed:
                issues.append(EvidenceIssue(
                    "PHYS_MEAN_PKT_SIZE_MISMATCH", "physics", "warning", self.p.physics_violation,
                    f"Reported mean_packet_size={mps:,.1f}B vs. expected bytes/packets={expected:,.1f}B.",
                    ("mean_packet_size",)))

    def _check_protocol(self, row: Mapping[str, Any], num: Dict[str, Optional[float]], absent: frozenset,
                        issues: List[EvidenceIssue]) -> None:
        if "protocol" in absent or _is_missing(row.get("protocol")):
            return
        proto = str(row.get("protocol")).strip().upper()
        if proto not in KNOWN_PROTOCOLS:
            issues.append(EvidenceIssue(
                "PROTO_UNKNOWN_PROTOCOL", "protocol", "warning", self.p.unknown_protocol,
                f"Unrecognised protocol '{row.get('protocol')}'.", ("protocol",)))
            return

        flags = {f: num.get(f) for f in FLAG_FEATURES}
        if proto in ("UDP", "ICMP"):
            raised = [f for f, v in flags.items() if v is not None and v > 0]
            if raised:
                issues.append(EvidenceIssue(
                    "PROTO_TCP_FLAGS_ON_NON_TCP", "protocol", "critical", self.p.protocol_break,
                    f"{proto} flow reports TCP flags: " + ", ".join(f"{f}={flags[f]:g}" for f in raised) + ".",
                    ("protocol",) + tuple(raised)))

        if proto == "ICMP":
            ports = [f for f in ("src_port", "dst_port") if num.get(f) is not None and num[f] > 0]
            if ports:
                issues.append(EvidenceIssue(
                    "PROTO_ICMP_WITH_L4_PORTS", "protocol", "critical", self.p.protocol_break,
                    "ICMP flow carries L4 port(s): " + ", ".join(f"{f}={num[f]:g}" for f in ports) + ".",
                    ("protocol",) + tuple(ports)))

        service_raw = row.get("service")
        if "service" not in absent and not _is_missing(service_raw):
            svc = str(service_raw).strip().lower()
            mismatch = (
                (proto == "ICMP" and svc not in NEUTRAL_SERVICES)
                or (proto == "UDP" and svc in TCP_ONLY_SERVICES)
                or (proto == "TCP" and svc in UDP_ONLY_SERVICES)
            )
            if mismatch:
                issues.append(EvidenceIssue(
                    "PROTO_SERVICE_MISMATCH", "protocol", "warning", self.p.out_of_range_minor,
                    f"Service '{svc}' is incompatible with protocol {proto}.", ("protocol", "service")))

        tot_p = self._sum(num, "src_packets", "dst_packets")
        if tot_p is not None:
            exceed = [f for f, v in flags.items() if v is not None and v > tot_p]
            if exceed:
                issues.append(EvidenceIssue(
                    "PROTO_FLAGS_EXCEED_PACKETS", "protocol", "critical", self.p.protocol_break,
                    "Flag count(s) exceed total packets "
                    f"({tot_p:g}): " + ", ".join(f"{f}={flags[f]:g}" for f in exceed) + ".", tuple(exceed)))

    @staticmethod
    def _sum(num: Dict[str, Optional[float]], a: str, b: str) -> Optional[float]:
        va, vb = num.get(a), num.get(b)
        if va is None or vb is None:
            return None
        return va + vb
