"""Schema mapping (UNSW-NB15, CICIDS2017, canonical) and synthetic flow generation.

All downstream components operate on a single *canonical* flow schema. This module
detects the schema of an incoming CSV, renames/derives fields into that schema, and
records which canonical features the source schema simply does not provide
(``absent_schema_features``) so the EvidenceChecker does not penalise rows for
structurally unavailable telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from . import get_logger

logger = get_logger("schema_mapper")

CANONICAL_NUMERIC: List[str] = [
    "duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets",
    "bytes_per_sec", "packets_per_sec", "src_ttl", "dst_ttl", "src_port", "dst_port",
    "syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count", "mean_packet_size",
]
CANONICAL_CATEGORICAL: List[str] = ["protocol", "service", "state"]
CANONICAL_FEATURES: List[str] = CANONICAL_NUMERIC + CANONICAL_CATEGORICAL
METADATA_COLUMNS: List[str] = ["flow_id", "src_ip", "dst_ip"]
TARGET_COLUMNS: List[str] = ["label", "attack_category"]

PORT_SERVICE_MAP: Dict[int, str] = {
    20: "ftp-data", 21: "ftp", 22: "ssh", 23: "telnet", 25: "smtp", 53: "dns", 67: "dhcp",
    80: "http", 110: "pop3", 123: "ntp", 143: "imap", 161: "snmp", 443: "https", 445: "smb",
    1812: "radius", 3389: "rdp", 8080: "http", 8443: "https",
}
IANA_PROTOCOLS: Dict[int, str] = {1: "ICMP", 6: "TCP", 17: "UDP"}


@dataclass
class MappedDataset:
    """Result of mapping an arbitrary flow CSV into the canonical schema."""

    dataframe: pd.DataFrame
    detected_schema: str
    absent_schema_features: List[str] = field(default_factory=list)
    source_columns: List[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return int(len(self.dataframe))

    @property
    def has_labels(self) -> bool:
        return "label" in self.dataframe.columns and self.dataframe["label"].notna().any()


# --------------------------------------------------------------------------------------
# Synthetic data generation
# --------------------------------------------------------------------------------------

_CATEGORY_MIX = {
    "Normal": 0.60,
    "DoS": 0.12,
    "Reconnaissance": 0.10,
    "BruteForce": 0.07,
    "Exploits": 0.06,
    "Exfiltration": 0.05,
}

_NORMAL_TCP_SERVICES = [("https", 443, 0.45), ("http", 80, 0.25), ("ssh", 22, 0.10), ("smtp", 25, 0.08),
                        ("ftp", 21, 0.05), ("imap", 143, 0.04), ("rdp", 3389, 0.03)]
_NORMAL_UDP_SERVICES = [("dns", 53, 0.70), ("ntp", 123, 0.18), ("snmp", 161, 0.07), ("dhcp", 67, 0.05)]


def _choice_weighted(rng: np.random.Generator, items: list) -> tuple:
    weights = np.array([w for *_, w in items], dtype=float)
    idx = rng.choice(len(items), p=weights / weights.sum())
    return items[idx]


def _rand_ip(rng: np.random.Generator, internal: bool) -> str:
    if internal:
        return f"10.{rng.integers(0, 32)}.{rng.integers(0, 256)}.{rng.integers(1, 255)}"
    first = int(rng.choice([23, 45, 62, 81, 103, 141, 172, 185, 203, 212]))
    return f"{first}.{rng.integers(0, 256)}.{rng.integers(0, 256)}.{rng.integers(1, 255)}"


def _tcp_flags(rng: np.random.Generator, total_pkts: int, pattern: str) -> Dict[str, float]:
    if pattern == "syn_flood":
        syn = total_pkts
        ack = int(rng.integers(0, max(1, total_pkts // 20) + 1))
        rst = int(rng.integers(0, max(1, total_pkts // 10) + 1))
        fin = 0
    elif pattern == "scan":
        syn = min(total_pkts, int(rng.integers(1, 3)))
        ack = int(rng.integers(0, 2))
        rst = min(total_pkts, int(rng.integers(0, 2)))
        fin = 0
    else:  # normal session
        syn = min(total_pkts, 2)
        ack = max(0, total_pkts - 1)
        fin = min(total_pkts, int(rng.integers(0, 3)))
        rst = min(total_pkts, int(rng.random() < 0.08))
    return {
        "syn_flag_count": float(min(syn, total_pkts)),
        "ack_flag_count": float(min(ack, total_pkts)),
        "rst_flag_count": float(min(rst, total_pkts)),
        "fin_flag_count": float(min(fin, total_pkts)),
    }


def _build_flow(
    rng: np.random.Generator,
    category: str,
    protocol: str,
    service: str,
    dst_port: int,
    duration: float,
    src_pkts: int,
    dst_pkts: int,
    src_pkt_size: float,
    dst_pkt_size: float,
    state: str,
    flag_pattern: str,
    src_ttl: int,
    dst_ttl: int,
    attacker_external: bool,
) -> Dict[str, object]:
    src_pkts = max(1, int(src_pkts))
    dst_pkts = max(0, int(dst_pkts))
    src_bytes = float(round(src_pkts * max(40.0, src_pkt_size)))
    dst_bytes = float(round(dst_pkts * max(40.0, dst_pkt_size))) if dst_pkts > 0 else 0.0
    duration = float(max(duration, 1e-4))
    total_pkts = src_pkts + dst_pkts
    total_bytes = src_bytes + dst_bytes

    if protocol == "TCP":
        flags = _tcp_flags(rng, total_pkts, flag_pattern)
        src_port = float(rng.integers(1024, 65536))
    elif protocol == "UDP":
        flags = {k: 0.0 for k in ("syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count")}
        src_port = float(rng.integers(1024, 65536))
    else:  # ICMP
        flags = {k: 0.0 for k in ("syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count")}
        src_port = 0.0
        dst_port = 0

    row: Dict[str, object] = {
        "src_ip": _rand_ip(rng, internal=not attacker_external),
        "dst_ip": _rand_ip(rng, internal=True),
        "duration": round(duration, 6),
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "src_packets": float(src_pkts),
        "dst_packets": float(dst_pkts),
        "bytes_per_sec": round(total_bytes / duration, 4),
        "packets_per_sec": round(total_pkts / duration, 4),
        "src_ttl": float(src_ttl),
        "dst_ttl": float(dst_ttl),
        "src_port": src_port,
        "dst_port": float(dst_port),
        **flags,
        "mean_packet_size": round(total_bytes / total_pkts, 4),
        "protocol": protocol,
        "service": service,
        "state": state,
        "label": 0 if category == "Normal" else 1,
        "attack_category": category,
    }
    return row


def _generate_normal(rng: np.random.Generator) -> Dict[str, object]:
    r = rng.random()
    if rng.random() < 0.25:  # inbound traffic from legitimate external hosts
        ttl_src = int(rng.choice([52, 54, 115, 116, 240, 245]))
    else:
        ttl_src = int(rng.choice([64, 128])) - int(rng.integers(0, 12))
    ttl_dst = int(rng.choice([64, 128, 255])) - int(rng.integers(0, 12))
    if r < 0.70:
        service, port, _ = _choice_weighted(rng, _NORMAL_TCP_SERVICES)
        heavy = rng.random() < 0.10  # bulk downloads/backups look "attack-like"
        duration = float(rng.lognormal(mean=1.2 if not heavy else 3.0, sigma=1.0))
        sp = int(rng.integers(4, 40)) if not heavy else int(rng.integers(200, 3000))
        dp = int(sp * rng.uniform(0.8, 1.6))
        return _build_flow(rng, "Normal", "TCP", service, port, duration, sp, dp,
                           rng.uniform(60, 400), rng.uniform(200, 1400),
                           str(rng.choice(["FIN", "CON", "FIN", "FIN"])), "normal",
                           ttl_src, ttl_dst, attacker_external=False)
    if r < 0.95:
        service, port, _ = _choice_weighted(rng, _NORMAL_UDP_SERVICES)
        duration = float(rng.lognormal(mean=-2.5, sigma=1.0))
        sp = int(rng.integers(1, 4))
        dp = int(rng.integers(1, 4))
        return _build_flow(rng, "Normal", "UDP", service, port, duration, sp, dp,
                           rng.uniform(50, 120), rng.uniform(60, 480), "CON", "none",
                           ttl_src, ttl_dst, attacker_external=False)
    duration = float(rng.lognormal(mean=-1.0, sigma=0.6))
    n = int(rng.integers(1, 6))
    return _build_flow(rng, "Normal", "ICMP", "-", 0, duration, n, n, 84, 84, "ECO", "none",
                       ttl_src, ttl_dst, attacker_external=False)


def _generate_attack(rng: np.random.Generator, category: str) -> Dict[str, object]:
    stealthy = rng.random() < 0.15  # low-and-slow variants overlap with benign traffic
    if rng.random() < 0.35:  # compromised internal hosts / spoofed TTLs
        ext_ttl = int(rng.choice([64, 128])) - int(rng.integers(0, 12))
    else:
        ext_ttl = int(rng.choice([52, 54, 115, 116, 240, 245]))
    dst_ttl = int(rng.choice([64, 128])) - int(rng.integers(0, 4))

    if category == "DoS":
        if rng.random() < 0.7:
            sp = int(rng.integers(300, 6000)) if not stealthy else int(rng.integers(10, 60))
            dp = int(sp * rng.uniform(0.0, 0.15))
            return _build_flow(rng, category, "TCP", str(rng.choice(["http", "https"])),
                               int(rng.choice([80, 443])), rng.uniform(0.2, 4.0), sp, dp,
                               rng.uniform(40, 66), rng.uniform(40, 60), str(rng.choice(["INT", "REQ"])),
                               "syn_flood", ext_ttl, dst_ttl, attacker_external=True)
        sp = int(rng.integers(500, 8000)) if not stealthy else int(rng.integers(5, 40))
        return _build_flow(rng, category, "UDP", str(rng.choice(["dns", "ntp"])), int(rng.choice([53, 123])),
                           rng.uniform(0.3, 5.0), sp, int(rng.integers(0, 3)),
                           rng.uniform(400, 1400), rng.uniform(60, 200), "INT", "none",
                           ext_ttl, dst_ttl, attacker_external=True)

    if category == "Reconnaissance":
        if rng.random() < 0.8:
            port = int(rng.integers(1, 65536))
            service = PORT_SERVICE_MAP.get(port, "-")
            if service in ("dns", "ntp", "snmp", "dhcp", "radius"):
                service = "-"
            return _build_flow(rng, category, "TCP", service, port, rng.uniform(1e-4, 0.05),
                               int(rng.integers(1, 3)), int(rng.integers(0, 2)), 44, 40,
                               str(rng.choice(["REQ", "RST", "INT"])), "scan",
                               ext_ttl, dst_ttl, attacker_external=True)
        return _build_flow(rng, category, "ICMP", "-", 0, rng.uniform(1e-4, 0.02), 1,
                           int(rng.integers(0, 2)), 64, 64, "ECO", "none",
                           ext_ttl, dst_ttl, attacker_external=True)

    if category == "BruteForce":
        service, port = [("ssh", 22), ("ftp", 21), ("telnet", 23), ("rdp", 3389)][int(rng.integers(0, 4))]
        sp = int(rng.integers(8, 30)) if not stealthy else int(rng.integers(4, 40))
        return _build_flow(rng, category, "TCP", service, port, rng.uniform(0.5, 6.0) * (4 if stealthy else 1),
                           sp, int(sp * rng.uniform(0.8, 1.2)), rng.uniform(70, 140), rng.uniform(60, 120),
                           str(rng.choice(["FIN", "RST", "RST"])), "normal",
                           ext_ttl, dst_ttl, attacker_external=True)

    if category == "Exploits":
        service, port = [("http", 80), ("https", 443), ("smb", 445), ("ftp", 21)][int(rng.integers(0, 4))]
        sp = int(rng.integers(6, 60))
        src_size = rng.uniform(600, 1460) if not stealthy else rng.uniform(60, 400)
        return _build_flow(rng, category, "TCP", service, port, rng.uniform(0.05, 3.0) * (3 if stealthy else 1),
                           sp, int(sp * rng.uniform(0.3, 0.9 if not stealthy else 1.5)), src_size, rng.uniform(40, 300 if not stealthy else 1400),
                           str(rng.choice(["FIN", "RST", "CON"])), "normal",
                           ext_ttl, dst_ttl, attacker_external=True)

    # Exfiltration: long-lived, upload-heavy, often over https or DNS tunnelling
    if rng.random() < 0.7:
        sp = int(rng.integers(400, 5000))
        return _build_flow(rng, category, "TCP", "https", 443, rng.uniform(60, 1800),
                           sp, int(sp * rng.uniform(0.2, 0.5)), rng.uniform(1000, 1460), rng.uniform(52, 90),
                           "FIN", "normal", int(rng.choice([63, 127])), dst_ttl, attacker_external=False)
    sp = int(rng.integers(40, 400))
    return _build_flow(rng, category, "UDP", "dns", 53, rng.uniform(10, 600), sp, int(sp * rng.uniform(0.8, 1.0)),
                       rng.uniform(220, 480), rng.uniform(80, 160), "CON", "none",
                       int(rng.choice([63, 127])), dst_ttl, attacker_external=False)


def generate_synthetic_flows(
    n_samples: int = 2500,
    random_seed: int = 42,
    save_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Generate physically consistent, labelled canonical network flows."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    rng = np.random.default_rng(random_seed)
    categories = list(_CATEGORY_MIX.keys())
    probs = np.array(list(_CATEGORY_MIX.values()))
    drawn = rng.choice(categories, size=n_samples, p=probs / probs.sum())

    rows = []
    for i, cat in enumerate(drawn):
        cat = str(cat)
        if cat == "Normal":
            if rng.random() < 0.012:  # authorised scanners / load tests: attack-like but benign
                row = _generate_attack(rng, str(rng.choice(["Reconnaissance", "DoS", "BruteForce"])))
            else:
                row = _generate_normal(rng)
        elif rng.random() < 0.03:  # attacks blending into ordinary sessions
            row = _generate_normal(rng)
        else:
            row = _generate_attack(rng, cat)
        row["label"] = 0 if cat == "Normal" else 1
        row["attack_category"] = cat
        row["flow_id"] = f"FLOW-{i:06d}"
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df[METADATA_COLUMNS + CANONICAL_FEATURES + TARGET_COLUMNS]

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        logger.info("Generated %d synthetic flows -> %s", n_samples, out)
    return df


# --------------------------------------------------------------------------------------
# Schema detection & mapping
# --------------------------------------------------------------------------------------

def _norm(col: str) -> str:
    return " ".join(str(col).strip().lower().replace("_", " ").split())


def detect_schema(df: pd.DataFrame) -> str:
    cols = {_norm(c) for c in df.columns}
    canonical_hits = sum(1 for f in CANONICAL_FEATURES if _norm(f) in cols)
    if canonical_hits >= int(0.8 * len(CANONICAL_FEATURES)):
        return "canonical"
    if {"dur", "sbytes", "dbytes", "spkts", "dpkts", "proto"}.issubset(cols):
        return "unsw_nb15"
    if {"flow duration", "total fwd packets", "total backward packets"}.issubset(cols):
        return "cicids2017"
    if canonical_hits > 0:
        return "canonical_partial"
    return "unknown"


def _num(series: Optional[pd.Series], index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(np.nan, index=index, dtype=float)
    return pd.to_numeric(series, errors="coerce").astype(float)


def _protocol_from_text(val: object) -> object:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if s == "" or s.lower() in ("nan", "none"):
        return np.nan
    if s.isdigit():
        return IANA_PROTOCOLS.get(int(s), "OTHER")
    up = s.upper()
    return up if up in ("TCP", "UDP", "ICMP") else "OTHER"


def _service_from_port(port: pd.Series) -> pd.Series:
    return port.map(lambda p: PORT_SERVICE_MAP.get(int(p), "-") if pd.notna(p) and np.isfinite(p) else "-")


def _map_unsw(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str]]:
    c = {_norm(col): col for col in df.columns}
    g = lambda key: df[c[key]] if key in c else None  # noqa: E731
    idx = df.index
    out = pd.DataFrame(index=idx)
    out["duration"] = _num(g("dur"), idx)
    out["src_bytes"] = _num(g("sbytes"), idx)
    out["dst_bytes"] = _num(g("dbytes"), idx)
    out["src_packets"] = _num(g("spkts"), idx)
    out["dst_packets"] = _num(g("dpkts"), idx)
    tot_b = out["src_bytes"] + out["dst_bytes"]
    tot_p = out["src_packets"] + out["dst_packets"]
    # Derive both rates from totals with one consistent definition (UNSW's own `rate`
    # column uses a different packet-count convention). Zero-duration flows (single-packet
    # captures) have a physically undefined rate; record 0 instead of a spurious "missing".
    dur = out["duration"].where(out["duration"] > 0)
    zero_dur = out["duration"] == 0
    out["bytes_per_sec"] = (tot_b / dur).mask(zero_dur, 0.0)
    out["packets_per_sec"] = (tot_p / dur).mask(zero_dur, 0.0)
    out["src_ttl"] = _num(g("sttl"), idx)
    out["dst_ttl"] = _num(g("dttl"), idx)
    out["src_port"] = _num(g("sport"), idx)
    out["dst_port"] = _num(g("dsport"), idx)
    for f in ("syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count"):
        out[f] = np.nan
    if "smean" in c and "dmean" in c:
        sm, dm = _num(g("smean"), idx), _num(g("dmean"), idx)
        out["mean_packet_size"] = (sm * out["src_packets"] + dm * out["dst_packets"]) / tot_p.where(tot_p > 0)
    else:
        out["mean_packet_size"] = tot_b / tot_p.where(tot_p > 0)
    out["protocol"] = g("proto").map(_protocol_from_text) if "proto" in c else np.nan
    out["service"] = g("service").astype(str).str.strip().str.lower() if "service" in c else "-"
    out["state"] = g("state").astype(str).str.strip().str.upper() if "state" in c else np.nan
    if "label" in c:
        out["label"] = _num(g("label"), idx)
    if "attack cat" in c:
        cat = g("attack cat").astype(str).str.strip()
        out["attack_category"] = cat.where(~cat.isin(["", "nan", "None"]), "Normal")
    elif "label" in out:
        out["attack_category"] = np.where(out["label"] == 1, "Attack", "Normal")
    if "srcip" in c:
        out["src_ip"] = g("srcip").astype(str)
    if "dstip" in c:
        out["dst_ip"] = g("dstip").astype(str)
    absent = ["syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count"]
    if "sport" not in c:
        absent.append("src_port")
    if "dsport" not in c:
        absent.append("dst_port")
    if "state" not in c:
        absent.append("state")
    return out, absent


def _map_cic(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str]]:
    c = {_norm(col): col for col in df.columns}
    g = lambda key: df[c[key]] if key in c else None  # noqa: E731
    idx = df.index
    out = pd.DataFrame(index=idx)
    out["duration"] = _num(g("flow duration"), idx) / 1e6  # microseconds -> seconds
    out["src_packets"] = _num(g("total fwd packets"), idx)
    out["dst_packets"] = _num(g("total backward packets"), idx)
    fwd_payload = _num(g("total length of fwd packets"), idx)
    bwd_payload = _num(g("total length of bwd packets"), idx)
    fwd_hdr = _num(g("fwd header length"), idx).fillna(0.0) if "fwd header length" in c else 0.0
    bwd_hdr = _num(g("bwd header length"), idx).fillna(0.0) if "bwd header length" in c else 0.0
    out["src_bytes"] = (fwd_payload + fwd_hdr).clip(lower=0)
    out["dst_bytes"] = (bwd_payload + bwd_hdr).clip(lower=0)
    tot_b = out["src_bytes"] + out["dst_bytes"]
    tot_p = out["src_packets"] + out["dst_packets"]
    dur = out["duration"].where(out["duration"] > 0)
    src_rate = _num(g("flow bytes/s"), idx)
    out["bytes_per_sec"] = np.where(np.isinf(src_rate), np.inf, tot_b / dur)
    pps = _num(g("flow packets/s"), idx)
    out["packets_per_sec"] = np.where(np.isinf(pps), np.inf, tot_p / dur)
    out["src_ttl"] = np.nan
    out["dst_ttl"] = np.nan
    out["src_port"] = _num(g("source port"), idx)
    out["dst_port"] = _num(g("destination port"), idx)
    out["syn_flag_count"] = _num(g("syn flag count"), idx)
    out["ack_flag_count"] = _num(g("ack flag count"), idx)
    out["rst_flag_count"] = _num(g("rst flag count"), idx)
    out["fin_flag_count"] = _num(g("fin flag count"), idx)
    out["mean_packet_size"] = tot_b / tot_p.where(tot_p > 0)
    out["protocol"] = g("protocol").map(_protocol_from_text) if "protocol" in c else np.nan
    out["service"] = _service_from_port(out["dst_port"])
    out["state"] = np.nan
    if "label" in c:
        lab = g("label").astype(str).str.strip()
        out["label"] = (lab.str.upper() != "BENIGN").astype(int)
        out["attack_category"] = lab.where(lab.str.upper() != "BENIGN", "Normal")
    if "source ip" in c:
        out["src_ip"] = g("source ip").astype(str)
    if "destination ip" in c:
        out["dst_ip"] = g("destination ip").astype(str)
    absent = ["src_ttl", "dst_ttl", "state"]
    for key, feat in (("source port", "src_port"), ("protocol", "protocol"), ("syn flag count", "syn_flag_count"),
                      ("ack flag count", "ack_flag_count"), ("rst flag count", "rst_flag_count"),
                      ("fin flag count", "fin_flag_count")):
        if key not in c:
            absent.append(feat)
    return out, absent


def _map_canonical(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str]]:
    c = {_norm(col): col for col in df.columns}
    out = pd.DataFrame(index=df.index)
    absent: List[str] = []
    for feat in CANONICAL_FEATURES + METADATA_COLUMNS + TARGET_COLUMNS:
        key = _norm(feat)
        if key in c:
            out[feat] = df[c[key]]
        elif feat in CANONICAL_FEATURES:
            out[feat] = np.nan
            absent.append(feat)
    for feat in CANONICAL_NUMERIC:
        out[feat] = pd.to_numeric(out[feat], errors="coerce").astype(float)
    if "protocol" in out:
        out["protocol"] = out["protocol"].map(_protocol_from_text)
    if "service" in out:
        out["service"] = out["service"].map(lambda v: str(v).strip().lower() if pd.notna(v) else np.nan)
    if "state" in out:
        out["state"] = out["state"].map(lambda v: str(v).strip().upper() if pd.notna(v) else np.nan)
    if "label" in out:
        out["label"] = pd.to_numeric(out["label"], errors="coerce")
    return out, absent


def map_to_canonical(df: pd.DataFrame) -> MappedDataset:
    """Map an input DataFrame to the canonical flow schema."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("map_to_canonical expects a pandas DataFrame.")
    schema = detect_schema(df)
    if schema == "unknown":
        raise ValueError(
            "Unrecognised flow schema. Provide canonical columns, a UNSW-NB15 CSV, or a CICIDS2017 CSV."
        )
    work = df.reset_index(drop=True)
    if schema == "unsw_nb15":
        out, absent = _map_unsw(work)
    elif schema == "cicids2017":
        out, absent = _map_cic(work)
    else:
        out, absent = _map_canonical(work)

    if "flow_id" not in out.columns or out["flow_id"].isna().all():
        out["flow_id"] = [f"FLOW-{i:06d}" for i in range(len(out))]
    else:
        out["flow_id"] = out["flow_id"].astype(str)
    for meta in ("src_ip", "dst_ip"):
        if meta not in out.columns:
            out[meta] = "n/a"

    if "label" in out.columns:
        lab = pd.to_numeric(out["label"], errors="coerce")
        out["label"] = lab.where(lab.isna(), (lab > 0).astype(float))
        if lab.notna().all():
            out["label"] = out["label"].astype(int)
    if "label" in out.columns and "attack_category" not in out.columns:
        out["attack_category"] = np.where(out["label"] == 1, "Attack", "Normal")

    # Categorical columns as plain object dtype for sklearn compatibility
    for cat in CANONICAL_CATEGORICAL:
        out[cat] = out[cat].astype(object).where(out[cat].notna(), np.nan)

    ordered = METADATA_COLUMNS + CANONICAL_FEATURES + [c for c in TARGET_COLUMNS if c in out.columns]
    out = out[ordered]
    absent = sorted(set(absent))
    logger.debug("Mapped %d rows from schema '%s'; absent=%s", len(out), schema, absent)
    return MappedDataset(dataframe=out, detected_schema=schema, absent_schema_features=absent,
                         source_columns=[str(c) for c in df.columns])
