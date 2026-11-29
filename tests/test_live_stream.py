"""Tests for real-time flow assembly, replay streaming and the live session pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.evidence_checker import EvidenceChecker
from src.live_stream import FlowAggregator, LiveSession, ReplaySource
from src.model import train_models
from src.policy import ALL_TIERS, DecisionPolicyEngine
from src.preprocess import FlowPreprocessor
from src.schema_mapper import generate_synthetic_flows, map_to_canonical

try:
    from scapy.layers.inet import IP, TCP, UDP
    HAVE_SCAPY = True
except Exception:  # pragma: no cover
    HAVE_SCAPY = False


def _pkt(layer, t):
    p = layer
    p.time = t
    return p


@unittest.skipUnless(HAVE_SCAPY, "scapy not installed")
class TestFlowAggregator(unittest.TestCase):
    def test_tcp_handshake_and_close_builds_one_consistent_flow(self) -> None:
        agg = FlowAggregator(idle_timeout=3, active_timeout=30, close_grace=1)
        c, s = "10.0.0.5", "93.184.216.34"
        agg.add_packet(_pkt(IP(src=c, dst=s, ttl=128) / TCP(sport=50000, dport=443, flags="S"), 100.0))
        agg.add_packet(_pkt(IP(src=s, dst=c, ttl=56) / TCP(sport=443, dport=50000, flags="SA"), 100.1))
        agg.add_packet(_pkt(IP(src=c, dst=s, ttl=128) / TCP(sport=50000, dport=443, flags="A") / (b"x" * 200), 100.2))
        agg.add_packet(_pkt(IP(src=s, dst=c, ttl=56) / TCP(sport=443, dport=50000, flags="FA"), 100.5))
        agg.flush(now=100.6)
        self.assertEqual(agg.drain(), [])  # still inside the FIN grace period
        agg.flush(now=101.6)
        rows = agg.drain()
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["protocol"], r["service"], r["state"]), ("TCP", "ssl", "FIN"))
        self.assertEqual((r["src_packets"], r["dst_packets"]), (2.0, 2.0))
        self.assertEqual((r["src_ttl"], r["dst_ttl"]), (128.0, 56.0))
        self.assertEqual(r["syn_flag_count"], 2.0)
        self.assertAlmostEqual(r["duration"], 0.5, places=6)
        self.assertAlmostEqual(r["mean_packet_size"], (r["src_bytes"] + r["dst_bytes"]) / 4)

    def test_captured_flow_passes_evidence_checks(self) -> None:
        cfg = load_config(PROJECT_ROOT / "config" / "settings.yaml")
        agg = FlowAggregator(idle_timeout=1)
        agg.add_packet(_pkt(IP(src="10.0.0.5", dst="8.8.8.8", ttl=64) / UDP(sport=53000, dport=53) / (b"q" * 30), 10.0))
        agg.add_packet(_pkt(IP(src="8.8.8.8", dst="10.0.0.5", ttl=117) / UDP(sport=53, dport=53000) / (b"a" * 90), 10.02))
        agg.flush(now=20.0)
        row = agg.drain()[0]
        self.assertEqual((row["protocol"], row["service"], row["state"]), ("UDP", "dns", "CON"))
        res = EvidenceChecker(cfg.evidence_checker).assess_row(row)
        self.assertEqual(res.issues, [])
        self.assertAlmostEqual(res.reliability_score, 1.0)

    def test_malformed_packet_is_ignored(self) -> None:
        agg = FlowAggregator()
        agg.add_packet(object())
        self.assertEqual(agg.packets_seen, 0)


class TestReplayAndSession(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config(PROJECT_ROOT / "config" / "settings.yaml")
        mapped = map_to_canonical(generate_synthetic_flows(600, random_seed=7))
        cls.df = mapped.dataframe
        cls.absent = mapped.absent_schema_features
        prep = FlowPreprocessor(cls.cfg.data, cls.cfg.preprocessing)
        cls.bundle = train_models(cls.df, cls.df["label"].astype(int).to_numpy(), prep,
                                  cls.cfg.models, 7)["random_forest"]

    def _session(self, src: ReplaySource, rate: float = 50.0) -> LiveSession:
        return LiveSession(self.bundle, EvidenceChecker(self.cfg.evidence_checker),
                           DecisionPolicyEngine(self.cfg.policy), src, absent_features=self.absent, rate=rate)

    def test_rate_controls_flow_count_and_ids_are_unique(self) -> None:
        src = ReplaySource(self.df, self.absent, self.cfg.corruption, seed=1)
        sess = self._session(src, rate=40.0)
        t0 = sess.last_tick
        sess.tick(now=t0 + 1.0)
        sess.tick(now=t0 + 2.5)
        self.assertEqual(sess.total, 100)
        frame = sess.frame()
        self.assertTrue(frame["flow_id"].is_unique)
        self.assertTrue(set(frame["tier"]).issubset(set(ALL_TIERS)))
        self.assertEqual(sum(sess.tier_totals.values()), 100)

    def test_injected_faults_are_flagged(self) -> None:
        src = ReplaySource(self.df, self.absent, self.cfg.corruption, seed=2)
        src.fault_profile = "severe"
        sess = self._session(src, rate=200.0)
        sess.tick(now=sess.last_tick + 1.0)
        frame = sess.frame()
        faulty = frame[frame["injected_fault"] != ""]
        self.assertGreater(len(faulty), 0)
        self.assertTrue((faulty["n_issues"] > 0).all())

    def test_attack_burst_raises_attack_share(self) -> None:
        src = ReplaySource(self.df, self.absent, self.cfg.corruption, seed=3)
        src.trigger_attack_burst(60)
        batch, _, _ = src.next_batch(100)
        self.assertGreaterEqual(float(np.mean(batch["label"] == 1)), 0.75)

    def test_paused_session_processes_nothing(self) -> None:
        sess = self._session(ReplaySource(self.df, self.absent, self.cfg.corruption))
        sess.running = False
        self.assertEqual(sess.tick(now=sess.last_tick + 5), [])
        self.assertEqual(sess.total, 0)


if __name__ == "__main__":
    unittest.main()
