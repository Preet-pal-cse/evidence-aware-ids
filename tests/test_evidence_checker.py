"""Pytest & unittest suite for pre-imputation EvidenceChecker rules and edge cases."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.evidence_checker import EvidenceChecker


def _valid_tcp_flow() -> dict:
    return {
        "flow_id": "FLOW-TEST-001",
        "duration": 2.0,
        "src_bytes": 1200.0,
        "dst_bytes": 2400.0,
        "src_packets": 10.0,
        "dst_packets": 10.0,
        "bytes_per_sec": 1800.0,
        "packets_per_sec": 10.0,
        "src_ttl": 64.0,
        "dst_ttl": 64.0,
        "src_port": 51234.0,
        "dst_port": 443.0,
        "syn_flag_count": 1.0,
        "ack_flag_count": 18.0,
        "rst_flag_count": 0.0,
        "fin_flag_count": 2.0,
        "mean_packet_size": 180.0,
        "protocol": "TCP",
        "service": "https",
        "state": "FIN",
    }


class TestEvidenceChecker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cfg = load_config(PROJECT_ROOT / "config" / "settings.yaml")
        cls.checker = EvidenceChecker(cfg.evidence_checker)

    def test_pristine_tcp_flow_passes_with_perfect_score(self) -> None:
        res = self.checker.assess_row(_valid_tcp_flow())
        self.assertAlmostEqual(res.reliability_score, 1.0)
        self.assertEqual(res.reliability_tier, "HIGH")
        self.assertTrue(res.is_reliable)
        self.assertFalse(res.has_critical_issue)
        self.assertEqual(len(res.issues), 0)

    def test_missing_critical_feature_and_non_finite_inf(self) -> None:
        row = _valid_tcp_flow()
        row["duration"] = np.nan
        row["bytes_per_sec"] = math.inf
        res = self.checker.assess_row(row)
        rule_ids = {iss.rule_id for iss in res.issues}
        self.assertIn("COMP_MISSING_CRITICAL", rule_ids)
        self.assertIn("COMP_NON_FINITE_INF", rule_ids)
        self.assertLess(res.reliability_score, 0.80)
        self.assertFalse(res.is_reliable)

    def test_severe_missingness_triggers_low_reliability(self) -> None:
        row = _valid_tcp_flow()
        for col in ("duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets", "src_ttl", "dst_ttl"):
            row[col] = np.nan
        res = self.checker.assess_row(row)
        rule_ids = {iss.rule_id for iss in res.issues}
        self.assertIn("COMP_SEVERE_MISSINGNESS", rule_ids)
        self.assertEqual(res.reliability_tier, "LOW")
        self.assertTrue(res.has_critical_issue)

    def test_out_of_range_negative_port_and_ttl(self) -> None:
        row = _valid_tcp_flow()
        row["duration"] = -1.5
        row["dst_port"] = 70000.0
        row["src_ttl"] = 300.0
        res = self.checker.assess_row(row)
        rule_ids = {iss.rule_id for iss in res.issues}
        self.assertIn("RANGE_NEGATIVE_VALUE", rule_ids)
        self.assertIn("RANGE_INVALID_PORT", rule_ids)
        self.assertIn("RANGE_INVALID_TTL", rule_ids)
        self.assertTrue(res.has_critical_issue)
        self.assertEqual(res.reliability_tier, "LOW")

    def test_physics_bytes_without_packets_and_packets_without_bytes(self) -> None:
        row = _valid_tcp_flow()
        row["src_packets"] = 0.0
        row["src_bytes"] = 1500.0
        row["dst_packets"] = 5.0
        row["dst_bytes"] = 0.0
        res = self.checker.assess_row(row)
        rule_ids = {iss.rule_id for iss in res.issues}
        self.assertIn("PHYS_BYTES_WITHOUT_PACKETS", rule_ids)
        self.assertIn("PHYS_PACKETS_WITHOUT_BYTES", rule_ids)
        self.assertTrue(res.has_critical_issue)

    def test_physics_rate_and_mean_packet_size_mismatch(self) -> None:
        row = _valid_tcp_flow()
        row["bytes_per_sec"] = 500000.0  # true rate is 1800.0
        row["mean_packet_size"] = 900.0  # true mean is 180.0
        res = self.checker.assess_row(row)
        rule_ids = {iss.rule_id for iss in res.issues}
        self.assertIn("PHYS_BYTE_RATE_CONSERVATION_FAIL", rule_ids)
        self.assertIn("PHYS_MEAN_PKT_SIZE_MISMATCH", rule_ids)

    def test_protocol_break_tcp_flags_on_udp(self) -> None:
        row = _valid_tcp_flow()
        row["protocol"] = "UDP"
        row["service"] = "dns"
        row["dst_port"] = 53.0
        # syn_flag_count / ack_flag_count / fin_flag_count remain > 0
        res = self.checker.assess_row(row)
        rule_ids = {iss.rule_id for iss in res.issues}
        self.assertIn("PROTO_TCP_FLAGS_ON_NON_TCP", rule_ids)
        self.assertTrue(res.has_critical_issue)
        self.assertFalse(res.is_reliable)

    def test_protocol_break_icmp_with_ports_and_tcp_service(self) -> None:
        row = _valid_tcp_flow()
        row["protocol"] = "ICMP"
        row["syn_flag_count"] = 0.0
        row["ack_flag_count"] = 0.0
        row["rst_flag_count"] = 0.0
        row["fin_flag_count"] = 0.0
        row["src_port"] = 43210.0
        row["dst_port"] = 443.0
        row["service"] = "https"
        res = self.checker.assess_row(row)
        rule_ids = {iss.rule_id for iss in res.issues}
        self.assertIn("PROTO_ICMP_WITH_L4_PORTS", rule_ids)
        self.assertIn("PROTO_SERVICE_MISMATCH", rule_ids)
        self.assertTrue(res.has_critical_issue)

    def test_protocol_flags_exceed_total_packets(self) -> None:
        row = _valid_tcp_flow()
        row["syn_flag_count"] = 50.0  # total_packets is 20
        res = self.checker.assess_row(row)
        rule_ids = {iss.rule_id for iss in res.issues}
        self.assertIn("PROTO_FLAGS_EXCEED_PACKETS", rule_ids)

    def test_absent_schema_features_do_not_penalize_row(self) -> None:
        row = _valid_tcp_flow()
        for flag in ("syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count"):
            row[flag] = np.nan
        res = self.checker.assess_row(
            row,
            absent_schema_features=["syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count"],
        )
        self.assertAlmostEqual(res.reliability_score, 1.0)
        self.assertTrue(res.is_reliable)

    def test_empty_dataframe_batch_assessment(self) -> None:
        empty_df = pd.DataFrame(columns=list(_valid_tcp_flow().keys()))
        assessments, summary = self.checker.assess_batch(empty_df)
        self.assertEqual(assessments, [])
        self.assertEqual(summary.total_flows, 0)
        self.assertAlmostEqual(summary.mean_reliability, 1.0)


if __name__ == "__main__":
    unittest.main()
