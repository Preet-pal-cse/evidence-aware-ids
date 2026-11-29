"""Headless real-time monitor: stream flows through the evidence-aware pipeline and print alerts.

Examples:
    python live_monitor.py                                  # replay UNSW-NB15 test flows at 25 flows/s
    python live_monitor.py --rate 100 --faults moderate     # faster, with injected sensor faults
    python live_monitor.py --source capture                 # sniff this machine's default interface
    python live_monitor.py --source capture --list-ifaces   # show capture interfaces
Stop with Ctrl+C; a session summary is printed on exit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import setup_logging
from src.config_loader import load_config
from src.domain_guard import DomainGuard
from src.evidence_checker import EvidenceChecker
from src.live_stream import CaptureSource, LiveSession, ReplaySource, list_interfaces
from src.alerting import AlertSink
from src.model import IDSModelBundle, policy_config_for
from src.policy import ALL_TIERS, TIER_1, TIER_2, DecisionPolicyEngine
from src.schema_mapper import generate_synthetic_flows, map_to_canonical

TIER_TAG = {ALL_TIERS[0]: "T1 ESCALATE", ALL_TIERS[1]: "T2 TRIAGE  ", ALL_TIERS[2]: "T3 MONITOR ", ALL_TIERS[3]: "T4 CLOSE   "}


def main() -> int:
    ap = argparse.ArgumentParser(description="Real-time evidence-aware intrusion monitoring.")
    ap.add_argument("--source", choices=["replay", "capture"], default="replay")
    ap.add_argument("--model", default=None, help="random_forest (default) or logistic_regression")
    ap.add_argument("--rate", type=float, default=25.0, help="Replay rate in flows per second.")
    ap.add_argument("--faults", default="off", help="Replay sensor-fault profile: off, mild, moderate, severe.")
    ap.add_argument("--iface", default=None, help="Capture interface name (default: system default).")
    ap.add_argument("--filter", default="ip or ip6", help="BPF capture filter.")
    ap.add_argument("--no-guard", action="store_true", help="Disable the model applicability guard.")
    ap.add_argument("--all", action="store_true", help="Print every flow, not only Tier 1-2 alerts.")
    ap.add_argument("--duration", type=float, default=0, help="Stop after N seconds (0 = until Ctrl+C).")
    ap.add_argument("--max-age", type=float, default=8.0, help="Score long capture flows after N seconds.")
    ap.add_argument("--no-save", action="store_true", help="Do not write session CSV / alerts JSONL.")
    ap.add_argument("--list-ifaces", action="store_true")
    args = ap.parse_args()

    if args.list_ifaces:
        for i in list_interfaces():
            print(f"{i['name']}\n    {i['label']}")
        return 0

    setup_logging("WARNING")
    cfg = load_config(PROJECT_ROOT / "config" / "settings.yaml")
    model_name = args.model or cfg.models.primary_model
    bundle = IDSModelBundle.load(cfg.paths.models_dir / f"{model_name}.joblib")
    guard = None if args.no_guard else DomainGuard.load(cfg.paths.models_dir, model_name)

    if args.source == "replay":
        raw = (pd.read_csv(cfg.paths.test_data, low_memory=False) if cfg.paths.has_official_split
               else generate_synthetic_flows(cfg.data.sample_size, cfg.project.random_seed))
        mapped = map_to_canonical(raw)
        src = ReplaySource(mapped.dataframe, mapped.absent_schema_features, cfg.corruption)
        src.fault_profile = None if args.faults == "off" else args.faults
        absent = mapped.absent_schema_features
    else:
        src = CaptureSource(iface=args.iface, bpf_filter=args.filter, active_timeout=args.max_age)
        if not src.start():
            print(f"Capture failed: {src.error}", file=sys.stderr)
            return 1
        absent = []

    sink = None if args.no_save else AlertSink(cfg.alerts.log_dir, cfg.alerts.alerts_jsonl, cfg.alerts.webhook_url,
                                               cfg.alerts.min_tier, source=args.source)
    sess = LiveSession(bundle, EvidenceChecker(cfg.evidence_checker),
                       DecisionPolicyEngine(policy_config_for(bundle, cfg.policy)), src,
                       absent_features=absent, rate=args.rate, guard=guard, sink=sink,
                       max_per_tick=max(400, int(args.rate * 3)))
    print(f"Monitoring ({args.source}, model={model_name}, guard={'on' if guard else 'off'}). Ctrl+C to stop.\n")
    print(f"{'time':8}  {'decision':11}  {'sev':>3}  {'p(att)':>6}  {'rel':>4}  {'flow':12}  {'proto/svc':14}  findings")
    start = time.time()
    try:
        while not args.duration or time.time() - start < args.duration:
            time.sleep(1.0)
            for r in sess.tick():
                if args.all or r["tier"] in (TIER_1, TIER_2):
                    extra = f"  [truth: {r['ground_truth']}]" if r["ground_truth"] != "—" else ""
                    print(f"{r['time']:8}  {TIER_TAG[r['tier']]}  {r['severity']:>3.0f}  {r['attack_prob']:>6.2f}  "
                          f"{r['reliability']:>4.2f}  {r['flow_id']:12}  {r['protocol'] + '/' + r['service']:14}  "
                          f"{r['issues'] or '-'}{extra}")
    except KeyboardInterrupt:
        pass
    finally:
        sess.stop()
    if sink is not None:
        print(f"\nSession saved to {sink.session_csv} ({sink.alerts_written} alerts -> {sink.alerts_jsonl})")
    print("\nSession summary:", sess.total, "flows |",
          ", ".join(f"{TIER_TAG[t].strip()}: {sess.tier_totals.get(t, 0)}" for t in ALL_TIERS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
