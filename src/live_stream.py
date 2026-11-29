"""Real-time flow streaming: replayed UNSW-NB15 traffic and live packet capture.

Two interchangeable sources feed one streaming pipeline:

* :class:`ReplaySource`  – streams held-out UNSW-NB15 test flows at a configurable rate,
  optionally injecting sensor faults and on-demand attack bursts (demo / evaluation).
* :class:`CaptureSource` – sniffs a real network interface (Npcap/libpcap via scapy),
  assembles packets into bidirectional flows and emits each flow when it completes.

:class:`LiveSession` pulls new flows from the active source on every tick, runs them through
the EvidenceChecker → model → DecisionPolicyEngine and keeps a rolling window of decisions.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import get_logger
from .config_loader import CorruptionConfig
from .corruption_engine import CorruptionEngine
from .evidence_checker import EvidenceChecker
from .model import IDSModelBundle
from .policy import DecisionPolicyEngine
from .schema_mapper import CANONICAL_FEATURES

logger = get_logger("live_stream")

# Service names aligned with the UNSW-NB15 vocabulary the model was trained on.
LIVE_PORT_SERVICE: Dict[int, str] = {
    20: "ftp-data", 21: "ftp", 22: "ssh", 25: "smtp", 53: "dns", 67: "dhcp", 68: "dhcp", 80: "http",
    110: "pop3", 161: "snmp", 194: "irc", 443: "ssl", 1812: "radius", 6667: "irc", 8080: "http",
}


# ======================================================================================
# Replay source
# ======================================================================================
class ReplaySource:
    """Streams canonical flows from a held-out dataset in a shuffled, endless loop."""

    kind = "replay"

    def __init__(
        self,
        flows: pd.DataFrame,
        absent_features: List[str],
        corruption_cfg: CorruptionConfig,
        seed: int = 42,
    ) -> None:
        self.flows = flows.reset_index(drop=True)
        self.absent = list(absent_features)
        self.engine_cfg = corruption_cfg
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.order = self.rng.permutation(len(self.flows))
        self.pos = 0
        self.batch_no = 0
        self.emitted = 0
        self.fault_profile: Optional[str] = None
        self.burst_until = 0.0
        labels = self.flows["label"] if "label" in self.flows else pd.Series(0, index=self.flows.index)
        self.attack_idx = np.flatnonzero(labels.to_numpy() == 1)

    def trigger_attack_burst(self, seconds: float = 10.0) -> None:
        self.burst_until = time.time() + seconds

    @property
    def burst_active(self) -> bool:
        return time.time() < self.burst_until

    def _take(self, n: int) -> np.ndarray:
        if self.burst_active and len(self.attack_idx):
            n_attack = int(round(n * 0.8))
            attacks = self.rng.choice(self.attack_idx, size=n_attack, replace=True)
            rest = self._take_sequential(n - n_attack)
            return np.concatenate([attacks, rest])
        return self._take_sequential(n)

    def _take_sequential(self, n: int) -> np.ndarray:
        out = []
        while n > 0:
            if self.pos >= len(self.order):
                self.order = self.rng.permutation(len(self.flows))
                self.pos = 0
            k = min(n, len(self.order) - self.pos)
            out.append(self.order[self.pos:self.pos + k])
            self.pos += k
            n -= k
        return np.concatenate(out) if out else np.array([], dtype=int)

    def next_batch(self, n: int) -> Tuple[pd.DataFrame, np.ndarray, List[List[str]]]:
        if n <= 0:
            return self.flows.iloc[0:0], np.zeros(0, dtype=bool), []
        batch = self.flows.iloc[self._take(n)].reset_index(drop=True)
        batch["flow_id"] = [f"RPL-{self.emitted + i + 1:07d}" for i in range(len(batch))]
        self.emitted += len(batch)
        self.batch_no += 1
        if self.fault_profile:
            engine = CorruptionEngine(self.engine_cfg, random_seed=self.seed + self.batch_no)
            res = engine.corrupt(batch, profile_name=self.fault_profile, absent_features=self.absent)
            return res.degraded_df, res.corrupted_mask, res.corruption_types
        return batch, np.zeros(len(batch), dtype=bool), [[] for _ in range(len(batch))]


# ======================================================================================
# Live packet capture
# ======================================================================================
@dataclass
class _FlowState:
    key: Tuple
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    first_ts: float
    last_ts: float
    src_bytes: int = 0
    dst_bytes: int = 0
    src_packets: int = 0
    dst_packets: int = 0
    src_ttl: Optional[int] = None
    dst_ttl: Optional[int] = None
    syn: int = 0
    ack: int = 0
    rst: int = 0
    fin: int = 0
    closed_at: Optional[float] = None


class FlowAggregator:
    """Thread-safe bidirectional flow assembler (5-tuple keyed).

    A flow is emitted when it has been idle for ``idle_timeout`` seconds, has been active
    for ``active_timeout`` seconds, or ``close_grace`` seconds after a TCP FIN/RST.
    """

    def __init__(self, idle_timeout: float = 3.0, active_timeout: float = 15.0, close_grace: float = 1.0,
                 max_flows: int = 50_000) -> None:
        self.idle_timeout = idle_timeout
        self.active_timeout = active_timeout
        self.close_grace = close_grace
        self.max_flows = max_flows
        self._flows: Dict[Tuple, _FlowState] = {}
        self._done: Deque[Dict[str, Any]] = deque(maxlen=20_000)
        self._lock = threading.Lock()
        self._counter = 0
        self.packets_seen = 0

    def add_packet(self, pkt: Any) -> None:
        try:
            parsed = self._parse(pkt)
        except Exception:  # malformed packet – never crash the sniffer thread
            return
        if parsed is None:
            return
        src, dst, sport, dport, proto, length, ttl, flags, ts = parsed
        a, b = (src, sport), (dst, dport)
        key = (proto,) + (a + b if a <= b else b + a)
        with self._lock:
            self.packets_seen += 1
            st = self._flows.get(key)
            if st is None:
                if len(self._flows) >= self.max_flows:
                    return
                st = _FlowState(key, src, dst, sport, dport, proto, ts, ts)
                self._flows[key] = st
            forward = (src == st.src_ip and sport == st.src_port)
            st.last_ts = ts
            if forward:
                st.src_bytes += length
                st.src_packets += 1
                if st.src_ttl is None:
                    st.src_ttl = ttl
            else:
                st.dst_bytes += length
                st.dst_packets += 1
                if st.dst_ttl is None:
                    st.dst_ttl = ttl
            if flags:
                st.syn += "S" in flags
                st.ack += "A" in flags
                st.rst += "R" in flags
                st.fin += "F" in flags
                if ("F" in flags or "R" in flags) and st.closed_at is None:
                    st.closed_at = ts

    @staticmethod
    def _parse(pkt: Any) -> Optional[Tuple]:
        from scapy.layers.inet import ICMP, IP, TCP, UDP
        from scapy.layers.inet6 import IPv6

        if pkt.haslayer(IP):
            ip = pkt[IP]
            # Header length fields are None on packets that were never serialised; fall back to the
            # built length so the parser does not depend on how the packet object was produced.
            length = int(ip.len) if ip.len is not None else len(ip)
            src, dst, ttl = ip.src, ip.dst, int(ip.ttl)
        elif pkt.haslayer(IPv6):
            ip = pkt[IPv6]
            length = int(ip.plen) + 40 if ip.plen is not None else len(ip)
            src, dst, ttl = ip.src, ip.dst, int(ip.hlim)
        else:
            return None
        flags = ""
        if pkt.haslayer(TCP):
            t = pkt[TCP]
            proto, sport, dport, flags = "TCP", int(t.sport), int(t.dport), str(t.flags)
        elif pkt.haslayer(UDP):
            u = pkt[UDP]
            proto, sport, dport = "UDP", int(u.sport), int(u.dport)
        elif pkt.haslayer(ICMP) or getattr(ip, "nh", None) == 58:
            proto, sport, dport = "ICMP", 0, 0
        else:
            proto, sport, dport = "OTHER", 0, 0
        return src, dst, sport, dport, proto, length, ttl, flags, float(pkt.time)

    def flush(self, now: Optional[float] = None, force: bool = False) -> None:
        now = time.time() if now is None else now
        with self._lock:
            done_keys = [
                k for k, s in self._flows.items()
                if force
                or now - s.last_ts >= self.idle_timeout
                or now - s.first_ts >= self.active_timeout
                or (s.closed_at is not None and now - s.closed_at >= self.close_grace)
            ]
            for k in done_keys:
                self._done.append(self._to_row(self._flows.pop(k)))

    def drain(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = list(self._done)
            self._done.clear()
        return rows

    @property
    def active_flows(self) -> int:
        with self._lock:
            return len(self._flows)

    def _to_row(self, s: _FlowState) -> Dict[str, Any]:
        self._counter += 1
        dur = max(0.0, s.last_ts - s.first_ts)
        tot_b, tot_p = s.src_bytes + s.dst_bytes, s.src_packets + s.dst_packets
        server_port = min(s.src_port, s.dst_port) if s.protocol in ("TCP", "UDP") else 0
        if s.protocol == "TCP":
            if s.rst:
                state = "RST"
            elif s.fin:
                state = "FIN"
            elif s.dst_packets == 0:
                state = "REQ" if s.syn else "INT"
            else:
                state = "CON"
        else:
            state = "CON" if s.dst_packets > 0 else "INT"
        return {
            "flow_id": f"LIVE-{self._counter:06d}",
            "src_ip": s.src_ip,
            "dst_ip": s.dst_ip,
            "duration": round(dur, 6),
            "src_bytes": float(s.src_bytes),
            "dst_bytes": float(s.dst_bytes),
            "src_packets": float(s.src_packets),
            "dst_packets": float(s.dst_packets),
            "bytes_per_sec": tot_b / dur if dur > 0 else 0.0,
            "packets_per_sec": tot_p / dur if dur > 0 else 0.0,
            "src_ttl": float(s.src_ttl or 0),
            "dst_ttl": float(s.dst_ttl or 0),
            "src_port": float(s.src_port),
            "dst_port": float(s.dst_port),
            "syn_flag_count": float(s.syn),
            "ack_flag_count": float(s.ack),
            "rst_flag_count": float(s.rst),
            "fin_flag_count": float(s.fin),
            "mean_packet_size": tot_b / tot_p if tot_p else 0.0,
            "protocol": s.protocol,
            "service": LIVE_PORT_SERVICE.get(server_port, "-"),
            "state": state,
        }


def list_interfaces() -> List[Dict[str, str]]:
    """Return capture-capable interfaces as [{'name', 'label'}]; empty if capture is unavailable."""
    try:
        from scapy.all import conf
    except Exception:
        return []
    out = []
    default = getattr(conf.iface, "name", None)
    for iface in conf.ifaces.values():
        ip = getattr(iface, "ip", "") or ""
        desc = getattr(iface, "description", "") or iface.name
        if "loopback" in desc.lower():
            continue
        label = f"{desc}" + (f" ({ip})" if ip else "") + ("  ★ default" if iface.name == default else "")
        out.append({"name": iface.name, "label": label, "default": iface.name == default, "ip": ip})
    out.sort(key=lambda d: (not d["default"], not d["ip"], d["label"]))
    return out


def capture_available() -> Tuple[bool, str]:
    try:
        from scapy.all import conf
    except Exception:
        return False, "Python package 'scapy' is not installed (pip install scapy)."
    if not getattr(conf, "use_pcap", False):
        return False, "No packet-capture driver found. Install Npcap from https://npcap.com (WinPcap-compatible mode)."
    return True, "ready"


class CaptureSource:
    """Live packet capture on a network interface via scapy's AsyncSniffer."""

    kind = "capture"

    def __init__(self, iface: Optional[str] = None, bpf_filter: str = "ip or ip6",
                 idle_timeout: float = 3.0, active_timeout: float = 15.0) -> None:
        self.iface = iface
        self.bpf_filter = bpf_filter
        self.aggregator = FlowAggregator(idle_timeout=idle_timeout, active_timeout=active_timeout)
        self._sniffer = None
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None

    def start(self) -> bool:
        ok, reason = capture_available()
        if not ok:
            self.error = reason
            return False
        from scapy.all import AsyncSniffer

        try:
            self._sniffer = AsyncSniffer(iface=self.iface, filter=self.bpf_filter, store=False,
                                         prn=self.aggregator.add_packet)
            self._sniffer.start()
            self.started_at = time.time()
            return True
        except Exception as exc:  # permission / driver errors
            self.error = f"{type(exc).__name__}: {exc}"
            self._sniffer = None
            return False

    def stop(self) -> None:
        if self._sniffer is not None:
            try:
                self._sniffer.stop()
            except Exception:
                pass
            self._sniffer = None
        self.aggregator.flush(force=True)

    @property
    def running(self) -> bool:
        return self._sniffer is not None and getattr(self._sniffer, "running", False)

    def next_batch(self) -> pd.DataFrame:
        self.aggregator.flush()
        rows = self.aggregator.drain()
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["flow_id"] + CANONICAL_FEATURES)


# ======================================================================================
# Streaming pipeline
# ======================================================================================
@dataclass
class LiveSession:
    bundle: IDSModelBundle
    checker: EvidenceChecker
    policy: DecisionPolicyEngine
    source: Any
    absent_features: List[str] = field(default_factory=list)
    rate: float = 20.0                       # flows per second (replay only)
    window: int = 5000                       # decisions kept in memory
    max_per_tick: int = 400
    guard: Any = None                        # optional DomainGuard (model applicability)
    sink: Any = None                         # optional AlertSink (persistence + alert delivery)

    def __post_init__(self) -> None:
        self.records: Deque[Dict[str, Any]] = deque(maxlen=self.window)
        self.started = time.time()
        self.last_tick = self.started
        self._carry = 0.0
        self.total = 0
        self.tier_totals: Dict[str, int] = {}
        self.running = True

    @property
    def is_capture(self) -> bool:
        return getattr(self.source, "kind", "") == "capture"

    def tick(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        now = time.time() if now is None else now
        elapsed = max(0.0, now - self.last_tick)
        self.last_tick = now
        self._elapsed = min(elapsed, 5.0)
        if not self.running:
            return []

        if self.is_capture:
            df = self.source.next_batch()
            mask, types = np.zeros(len(df), dtype=bool), [[] for _ in range(len(df))]
            absent: List[str] = []
        else:
            want = self.rate * elapsed + self._carry
            n = int(want)
            self._carry = want - n
            n = min(n, self.max_per_tick)
            df, mask, types = self.source.next_batch(n)
            absent = self.absent_features
        if len(df) == 0:
            return []
        return self._process(df.reset_index(drop=True), mask, types, absent, now)

    def _process(self, df: pd.DataFrame, mask: np.ndarray, types: List[List[str]], absent: List[str],
                 now: float) -> List[Dict[str, Any]]:
        assessments, _ = self.checker.assess_batch(df, absent_schema_features=absent)
        ood = (self.guard.apply(self.bundle, df, assessments, self.checker.t.high_reliability,
                                self.checker.t.low_reliability)
               if self.guard is not None else np.zeros(len(df), dtype=bool))
        probs = self.bundle.predict_attack_proba(df)
        decisions = self.policy.decide_batch(probs, assessments)
        n = len(df)
        # Spread arrival times across the tick so per-second charts stay smooth.
        span = getattr(self, "_elapsed", 0.0)
        stamps = [now + float(o) for o in np.linspace(-span, 0.0, n, endpoint=False)[::-1]] if n else []
        new = []
        for i, (dec, ev) in enumerate(zip(decisions, assessments)):
            row = df.iloc[i]
            label = row.get("label")
            rec = {
                "ts": stamps[i],
                "time": datetime.fromtimestamp(stamps[i], tz=timezone.utc).astimezone().strftime("%H:%M:%S"),
                "flow_id": dec.flow_id,
                "src_ip": str(row.get("src_ip", "n/a")),
                "dst_ip": str(row.get("dst_ip", "n/a")),
                "protocol": "—" if pd.isna(row.get("protocol")) else str(row.get("protocol")),
                "service": "—" if pd.isna(row.get("service")) else str(row.get("service")),
                "dst_port": row.get("dst_port"),
                "attack_prob": float(dec.attack_probability),
                "reliability": float(dec.reliability_score),
                "tier": dec.tier,
                "severity": dec.severity_score,
                "issues": ", ".join(ev.issue_codes),
                "n_issues": len(ev.issues),
                "critical": ev.has_critical_issue,
                "out_of_domain": bool(ood[i]),
                "auto_action": dec.auto_action_allowed,
                "ground_truth": ("Attack" if int(label) == 1 else "Benign") if label is not None and not pd.isna(label) else "—",
                "injected_fault": ", ".join(types[i]) if i < len(types) else "",
                "action": dec.recommended_action,
                "rationale": dec.rationale,
                "decision": dec,
            }
            new.append(rec)
            self.tier_totals[dec.tier] = self.tier_totals.get(dec.tier, 0) + 1
        self.total += n
        self.records.extend(new)
        if self.sink is not None:
            try:
                self.sink.write(new)
            except Exception as exc:  # disk problems must not stop monitoring
                logger.warning("Alert sink write failed: %s", exc)
        return new

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.records))

    def stop(self) -> None:
        self.running = False
        if self.is_capture:
            self.source.stop()
        if self.sink is not None:
            self.sink.close()
