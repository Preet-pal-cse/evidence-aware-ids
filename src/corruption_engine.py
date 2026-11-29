"""Controlled, reproducible telemetry degradation for robustness benchmarking.

Simulates the failure modes real sensors exhibit — dropped fields, overflowed counters,
out-of-range values, Layer-4 protocol inconsistencies and broken flow physics — so the
pipeline can be benchmarked on *clean* versus *degraded* streams with ground truth about
which rows were tampered with.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import get_logger
from .config_loader import CorruptionConfig, CorruptionProfile

logger = get_logger("corruption_engine")

CORRUPTION_TYPES = ("missingness", "out_of_range", "protocol_break", "physics_violation")
_MISSING_CANDIDATES = ("duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets", "bytes_per_sec",
                       "packets_per_sec", "src_ttl", "dst_ttl", "mean_packet_size", "protocol", "service")
_FLAGS = ("syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count")


@dataclass
class CorruptionResult:
    degraded_df: pd.DataFrame
    corrupted_mask: np.ndarray
    corruption_types: List[List[str]]
    profile_name: str
    profile: CorruptionProfile
    type_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def n_corrupted(self) -> int:
        return int(self.corrupted_mask.sum())

    @property
    def corruption_rate(self) -> float:
        return float(self.corrupted_mask.mean()) if len(self.corrupted_mask) else 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "profile_name": self.profile_name,
            "profile": asdict(self.profile),
            "n_rows": int(len(self.corrupted_mask)),
            "n_corrupted": self.n_corrupted,
            "corruption_rate": round(self.corruption_rate, 6),
            "type_counts": dict(self.type_counts),
        }


class CorruptionEngine:
    def __init__(self, config: CorruptionConfig, random_seed: int = 42) -> None:
        self.cfg = config
        self.random_seed = int(random_seed)
        self._absent: frozenset = frozenset()

    def _ok(self, df: pd.DataFrame, *cols: str) -> bool:
        return all(c in df.columns and c not in self._absent for c in cols)

    def get_profile(self, name: Optional[str] = None) -> Tuple[str, CorruptionProfile]:
        key = name or self.cfg.default_profile
        if key not in self.cfg.profiles:
            raise ValueError(f"Unknown corruption profile '{key}'. Available: {sorted(self.cfg.profiles)}")
        return key, self.cfg.profiles[key]

    def corrupt(self, df: pd.DataFrame, profile_name: Optional[str] = None,
                absent_features: Optional[List[str]] = None) -> CorruptionResult:
        """Degrade a copy of ``df``. Fields listed in ``absent_features`` (not provided by the
        source schema) are never touched: corrupting telemetry a sensor does not emit is
        not a meaningful fault."""
        self._absent = frozenset(absent_features or ())
        name, prof = self.get_profile(profile_name)
        rng = np.random.default_rng(self.random_seed)
        out = df.copy(deep=True).reset_index(drop=True)
        n = len(out)
        mask = np.zeros(n, dtype=bool)
        types: List[List[str]] = [[] for _ in range(n)]
        if n == 0:
            return CorruptionResult(out, mask, types, name, prof, {})

        for col in out.columns:
            if col in _MISSING_CANDIDATES or col in _FLAGS or col in ("src_port", "dst_port", "src_ttl", "dst_ttl"):
                if pd.api.types.is_numeric_dtype(out[col]):
                    out[col] = out[col].astype(float)
                else:
                    out[col] = out[col].astype(object)

        weights = np.array([prof.missingness_rate, prof.out_of_range_rate,
                            prof.protocol_break_rate, prof.physics_violation_rate], dtype=float)
        if weights.sum() <= 0:
            weights = np.ones(4)
        weights = weights / weights.sum()

        selected = np.flatnonzero(rng.random(n) < prof.row_corruption_rate)
        for idx in selected:
            k = 1 + int(rng.random() < 0.25)  # occasionally compound two failure modes
            chosen = rng.choice(len(CORRUPTION_TYPES), size=k, replace=False, p=weights)
            for c in chosen:
                ctype = CORRUPTION_TYPES[int(c)]
                applied = getattr(self, f"_apply_{ctype}")(out, int(idx), rng)
                if applied:
                    types[idx].append(ctype)
            if types[idx]:
                mask[idx] = True

        counts = Counter(t for row in types for t in row)
        logger.debug("Corrupted %d/%d rows with profile '%s' (%s).", int(mask.sum()), n, name, dict(counts))
        return CorruptionResult(out, mask, types, name, prof, dict(counts))

    # ------------------------------------------------------------------ corruption operators
    @staticmethod
    def _get(df: pd.DataFrame, i: int, col: str) -> float:
        try:
            v = float(df.at[i, col])
        except (KeyError, TypeError, ValueError):
            return float("nan")
        return v

    def _apply_missingness(self, df: pd.DataFrame, i: int, rng: np.random.Generator) -> bool:
        cols = [c for c in _MISSING_CANDIDATES if self._ok(df, c)]
        if not cols:
            return False
        k = int(rng.integers(1, min(6, len(cols)) + 1))
        picked = list(rng.choice(cols, size=k, replace=False))
        for col in picked:
            if col in ("bytes_per_sec", "packets_per_sec") and rng.random() < 0.5:
                df.at[i, col] = np.inf  # divide-by-zero style sensor artefact
            else:
                df.at[i, col] = np.nan
        return True

    def _apply_out_of_range(self, df: pd.DataFrame, i: int, rng: np.random.Generator) -> bool:
        ops = [op for op, col in ((0, "duration"), (1, "dst_port"), (2, "src_ttl"), (3, "bytes_per_sec"),
                                  (4, "src_bytes")) if self._ok(df, col)]
        if not ops:
            return False
        op = int(rng.choice(ops))
        if op == 0:
            d = self._get(df, i, "duration")
            df.at[i, "duration"] = -abs(d if np.isfinite(d) else 1.0) - rng.uniform(0.1, 5.0)
        elif op == 1:
            df.at[i, "dst_port"] = float(rng.integers(65536, 200000))
        elif op == 2:
            df.at[i, "src_ttl"] = float(rng.integers(256, 1024))
        elif op == 3:
            df.at[i, "bytes_per_sec"] = float(rng.uniform(2e10, 9e11))
        else:
            df.at[i, "src_bytes"] = -float(rng.integers(1, 10_000))
        return True

    def _apply_protocol_break(self, df: pd.DataFrame, i: int, rng: np.random.Generator) -> bool:
        if not self._ok(df, "protocol"):
            return False
        proto = str(df.at[i, "protocol"]).upper()
        flags_ok = self._ok(df, "syn_flag_count")
        ports_ok = self._ok(df, "src_port", "dst_port")
        service_ok = self._ok(df, "service")
        if proto == "TCP":
            options = []
            if flags_ok:
                options.append("to_udp_with_flags")
            if ports_ok:
                options.append("to_icmp_with_ports")
            if service_ok:
                options.append("to_udp_tcp_service")
            if not options:
                return False
            choice = str(rng.choice(options))
            if choice == "to_udp_with_flags":
                df.at[i, "protocol"] = "UDP"
                if not any(self._get(df, i, f) > 0 for f in _FLAGS if f in df):
                    df.at[i, "syn_flag_count"] = 1.0
            elif choice == "to_icmp_with_ports":
                df.at[i, "protocol"] = "ICMP"
                df.at[i, "src_port"] = float(rng.integers(1024, 65536))
                df.at[i, "dst_port"] = float(rng.choice([80, 443, 22]))
            else:
                df.at[i, "protocol"] = "UDP"
                df.at[i, "service"] = str(rng.choice(["http", "ssh", "ftp", "smtp"]))
        elif proto == "UDP":
            if flags_ok:
                df.at[i, "syn_flag_count"] = float(rng.integers(1, 4))
            elif service_ok:
                df.at[i, "service"] = str(rng.choice(["http", "ssh", "ftp", "smtp"]))
            else:
                return False
        elif proto == "ICMP":
            if not ports_ok:
                return False
            df.at[i, "src_port"] = float(rng.integers(1024, 65536))
            df.at[i, "dst_port"] = float(rng.choice([80, 443, 22]))
        else:
            df.at[i, "protocol"] = "XTP"
        return True

    def _apply_physics_violation(self, df: pd.DataFrame, i: int, rng: np.random.Generator) -> bool:
        op = int(rng.integers(0, 4))
        if op == 0:
            df.at[i, "src_packets"] = 0.0
            if not (self._get(df, i, "src_bytes") > 0):
                df.at[i, "src_bytes"] = float(rng.integers(100, 5000))
        elif op == 1:
            if self._get(df, i, "dst_packets") > 0:
                df.at[i, "dst_bytes"] = 0.0
            else:
                df.at[i, "dst_packets"] = float(rng.integers(1, 20))
                df.at[i, "dst_bytes"] = 0.0
        elif op == 2:
            bps = self._get(df, i, "bytes_per_sec")
            base = bps if np.isfinite(bps) and bps > 0 else 1000.0
            df.at[i, "bytes_per_sec"] = base * float(rng.choice([rng.uniform(15, 80), rng.uniform(0.005, 0.05)]))
        else:
            mps = self._get(df, i, "mean_packet_size")
            base = mps if np.isfinite(mps) and mps > 0 else 200.0
            df.at[i, "mean_packet_size"] = min(base * float(rng.uniform(3.0, 8.0)) + 64.0, 9000.0)
        return True
