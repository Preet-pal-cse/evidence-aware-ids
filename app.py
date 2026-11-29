"""Evidence-Aware IDS — Security Operations Console.

Streamlit dashboard pairing ML intrusion scoring with pre-imputation evidence
assurance and a four-tier analyst decision policy.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import __version__, setup_logging
from src.audit_logger import ANALYST_VERDICTS, AuditLogger
from src.config_loader import AppConfig, load_config
from src.corruption_engine import CorruptionEngine
from src.domain_guard import DomainGuard
from src.evaluate import compute_metrics, evaluate_condition
from src.evidence_checker import RULE_DESCRIPTIONS, EvidenceChecker
from src.live_stream import CaptureSource, LiveSession, ReplaySource, capture_available, list_interfaces
from src.explainability import compute_global_feature_importance, explain_batch
from src.alerting import AlertSink
from src.model import IDSModelBundle, policy_config_for, train_models
from src.policy import ALL_TIERS, TIER_1, TIER_2, TIER_3, TIER_4, DecisionPolicyEngine
from src.preprocess import FlowPreprocessor, split_dataset
from src.schema_mapper import generate_synthetic_flows, map_to_canonical

ASSETS = PROJECT_ROOT / "assets"

# ----------------------------------------------------------------------------------------
# Design tokens
# ----------------------------------------------------------------------------------------
TEXT = "#E6EAF2"
MUTED = "#8B97AD"
SURFACE = "#111A2E"
BORDER = "#22304A"
GRID = "#1A2540"
ACCENT = "#3E7BFA"
GOLD = "#C9A227"

TIER_META: Dict[str, Dict[str, str]] = {
    TIER_1: {"short": "Tier 1", "name": "Auto-escalate", "color": "#E5484D", "badge": "red",
             "icon": ":material/crisis_alert:"},
    TIER_2: {"short": "Tier 2", "name": "Manual triage", "color": "#F2994A", "badge": "orange",
             "icon": ":material/person_search:"},
    TIER_3: {"short": "Tier 3", "name": "Monitor & enrich", "color": "#E2C044", "badge": "yellow",
             "icon": ":material/visibility:"},
    TIER_4: {"short": "Tier 4", "name": "Benign close", "color": "#30A46C", "badge": "green",
             "icon": ":material/verified:"},
}
CATEGORY_COLORS = {"completeness": "#3E7BFA", "range": "#A78BFA", "physics": "#F2994A", "protocol": "#E5484D",
                   "model": "#2DD4BF"}
MODEL_LABELS = {"random_forest": "Random Forest", "hist_gradient_boosting": "Gradient Boosting",
                "logistic_regression": "Logistic Regression"}
SOURCE_REFERENCE = "Reference stream"
SOURCE_UPLOAD = "Upload CSV"


def tier_label(tier: str) -> str:
    m = TIER_META[tier]
    return f"{m['short']} · {m['name']}"


TIER_LABEL_COLORS = {tier_label(t): TIER_META[t]["color"] for t in ALL_TIERS}

CSS = f"""
<style>
.block-container {{ padding-top: 1.6rem; max-width: 1480px; }}
.ids-hero {{
  position: relative; overflow: hidden;
  border: 1px solid {BORDER}; border-radius: 14px;
  padding: 26px 30px 22px 30px; margin-bottom: 6px;
  background:
    radial-gradient(1200px 300px at 85% -60%, rgba(62,123,250,0.22), transparent 60%),
    linear-gradient(135deg, #0F1A33 0%, #0B1224 60%, #0A1020 100%);
}}
.ids-hero:before {{
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
  background: linear-gradient(180deg, {ACCENT}, {GOLD});
}}
.ids-overline {{ font-size: 0.72rem; letter-spacing: 0.22em; font-weight: 600; color: {GOLD};
  text-transform: uppercase; margin-bottom: 6px; }}
.ids-title {{ font-size: 1.85rem; font-weight: 700; color: {TEXT}; line-height: 1.2; margin: 0 0 6px 0; }}
.ids-sub {{ color: {MUTED}; font-size: 0.95rem; max-width: 820px; margin: 0; }}
.ids-chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }}
.ids-chip {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.78rem; color: {TEXT};
  background: rgba(255,255,255,0.04); border: 1px solid {BORDER}; border-radius: 999px; padding: 4px 12px; }}
.ids-chip b {{ color: {MUTED}; font-weight: 500; }}
.ids-dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 10px 0 4px 0; }}
.kpi {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 16px 18px 14px 18px;
  position: relative; overflow: hidden; }}
.kpi:after {{ content: ""; position: absolute; left: 0; right: 0; top: 0; height: 3px; background: var(--accent); }}
.kpi-label {{ font-size: 0.74rem; letter-spacing: 0.08em; text-transform: uppercase; color: {MUTED}; font-weight: 600; }}
.kpi-value {{ font-size: 1.9rem; font-weight: 600; color: {TEXT}; margin-top: 4px; font-variant-numeric: tabular-nums; }}
.kpi-sub {{ font-size: 0.8rem; color: {MUTED}; margin-top: 2px; }}
.finding {{ display: flex; gap: 12px; padding: 10px 0; border-bottom: 1px solid {GRID}; }}
.finding:last-child {{ border-bottom: none; }}
.finding-num {{ flex: 0 0 26px; height: 26px; border-radius: 50%; background: rgba(62,123,250,0.14);
  color: #8AB4FF; font-size: 0.78rem; font-weight: 700; display: flex; align-items: center; justify-content: center; }}
.finding-text {{ color: {TEXT}; font-size: 0.92rem; line-height: 1.45; }}
.finding-text b {{ color: #FFFFFF; }}
.matrix {{ width: 100%; border-collapse: separate; border-spacing: 6px; }}
.matrix th {{ color: {MUTED}; font-size: 0.76rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
  padding: 6px; text-align: center; }}
.matrix td {{ border-radius: 10px; padding: 14px 10px; text-align: center; font-weight: 600; font-size: 0.9rem; }}
.matrix td small {{ display: block; font-weight: 400; font-size: 0.74rem; opacity: 0.85; margin-top: 2px; }}
.matrix td.rowhead {{ background: transparent; color: {MUTED}; text-align: right; font-size: 0.8rem; font-weight: 600; }}
.ids-footer {{ color: {MUTED}; font-size: 0.78rem; text-align: center; padding: 18px 0 6px 0;
  border-top: 1px solid {GRID}; margin-top: 28px; }}
</style>
"""


# ----------------------------------------------------------------------------------------
# Cached resources & computation
# ----------------------------------------------------------------------------------------
@st.cache_resource
def get_config() -> AppConfig:
    setup_logging(level="INFO")
    return load_config(PROJECT_ROOT / "config" / "settings.yaml")


def _load_sample(cfg: AppConfig) -> pd.DataFrame:
    if cfg.paths.sample_data.exists():
        return pd.read_csv(cfg.paths.sample_data)
    return generate_synthetic_flows(cfg.data.sample_size, cfg.project.random_seed, cfg.paths.sample_data)


@st.cache_resource(show_spinner="Loading detection models…")
def load_bundles() -> Dict[str, IDSModelBundle]:
    cfg = get_config()
    bundles: Dict[str, IDSModelBundle] = {}
    for name in cfg.models.train:
        path = cfg.paths.models_dir / f"{name}.joblib"
        if path.exists():
            try:
                bundles[name] = IDSModelBundle.load(path)
            except Exception:  # incompatible pickle -> retrain below
                bundles = {}
                break
    if len(bundles) == len(cfg.models.train):
        return bundles

    if cfg.paths.has_official_split:
        mapped = map_to_canonical(pd.read_csv(cfg.paths.train_data, low_memory=False))
        train_df = mapped.dataframe[mapped.dataframe[cfg.data.target_column].notna()].reset_index(drop=True)
        y_train = train_df[cfg.data.target_column].astype(int).to_numpy()
    else:
        mapped = map_to_canonical(_load_sample(cfg))
        split = split_dataset(mapped.dataframe, cfg.data, random_seed=cfg.project.random_seed)
        train_df, y_train = split.train_df, split.y_train
    prep = FlowPreprocessor(cfg.data, cfg.preprocessing)
    bundles = train_models(train_df, y_train, prep, cfg.models, cfg.project.random_seed, policy_config=cfg.policy)
    for bundle in bundles.values():
        bundle.save(cfg.paths.models_dir)
    return bundles


@st.cache_data(show_spinner="Loading reference telemetry…")
def reference_stream() -> pd.DataFrame:
    """Raw held-out test partition (never seen during training): the official UNSW-NB15
    testing set when available, otherwise a stratified split of the synthetic sample."""
    cfg = get_config()
    if cfg.paths.has_official_split:
        return pd.read_csv(cfg.paths.test_data, low_memory=False)
    mapped = map_to_canonical(_load_sample(cfg))
    split = split_dataset(mapped.dataframe, cfg.data, random_seed=cfg.project.random_seed)
    return split.test_df


def reference_name() -> str:
    return "UNSW-NB15 test set" if get_config().paths.has_official_split else "Synthetic reference (held-out)"


@st.cache_data(show_spinner=False, max_entries=24)
def run_analysis(model_name: str, upload: Optional[bytes], max_rows: int, simulate: bool, profile: str) -> Dict[str, Any]:
    cfg = get_config()
    bundle = load_bundles()[model_name]

    if upload is not None:
        raw_df = pd.read_csv(io.BytesIO(upload), low_memory=False).head(max_rows)
        source = "Uploaded CSV"
    else:
        ref = reference_stream()
        raw_df = ref.sample(n=min(max_rows, len(ref)), random_state=cfg.project.random_seed)
        source = reference_name()

    mapped = map_to_canonical(raw_df)
    clean_df = mapped.dataframe.reset_index(drop=True)
    engine = CorruptionEngine(cfg.corruption, random_seed=cfg.project.random_seed)
    corr = (engine.corrupt(clean_df, profile_name=profile, absent_features=mapped.absent_schema_features)
            if simulate else None)
    active_df = corr.degraded_df if corr is not None else clean_df

    checker = EvidenceChecker(cfg.evidence_checker)
    policy = DecisionPolicyEngine(policy_config_for(bundle, cfg.policy))
    assessments, ev_summary = checker.assess_batch(active_df, absent_schema_features=mapped.absent_schema_features)
    guard = load_guard(model_name)
    if guard is not None:
        guard.apply(bundle, active_df, assessments, checker.t.high_reliability, checker.t.low_reliability)
        ev_summary = EvidenceChecker.summarize(assessments)
    probs = bundle.predict_attack_proba(active_df)
    explanations = explain_batch(bundle, active_df, probabilities=probs, top_k=cfg.policy.explainability_top_k)
    decisions = policy.decide_batch(probs, assessments, explanations=explanations)

    has_labels = "label" in clean_df.columns and clean_df["label"].notna().all()
    rows = []
    for i, (dec, ev) in enumerate(zip(decisions, assessments)):
        meta = active_df.iloc[i]
        rows.append({
            "row_index": i,
            "flow_id": dec.flow_id,
            "tier": dec.tier,
            "decision": tier_label(dec.tier),
            "severity": dec.severity_score,
            "attack_prob": round(dec.attack_probability, 4),
            "reliability": round(dec.reliability_score, 4),
            "issues": len(ev.issues),
            "critical": ev.has_critical_issue,
            "protocol": "—" if pd.isna(meta.get("protocol")) else str(meta.get("protocol")),
            "service": "—" if pd.isna(meta.get("service")) else str(meta.get("service")),
            "src_ip": str(meta.get("src_ip", "n/a")),
            "dst_ip": str(meta.get("dst_ip", "n/a")),
            "ground_truth": (("Attack" if int(clean_df.at[i, "label"]) == 1 else "Benign") if has_labels else "—"),
            "category": str(clean_df.at[i, "attack_category"]) if "attack_category" in clean_df else "—",
            "corrupted": bool(corr.corrupted_mask[i]) if corr is not None else False,
            "corruption": ", ".join(corr.corruption_types[i]) if corr is not None else "",
            "action": dec.recommended_action,
        })
    results = pd.DataFrame(rows).sort_values(["severity", "attack_prob"], ascending=False).reset_index(drop=True)

    return {
        "source": source,
        "schema": mapped.detected_schema,
        "absent": mapped.absent_schema_features,
        "clean_df": clean_df,
        "active_df": active_df,
        "corruption": corr,
        "assessments": assessments,
        "ev_summary": ev_summary,
        "probs": probs,
        "explanations": explanations,
        "decisions": decisions,
        "results": results,
        "has_labels": bool(has_labels),
        "generated": datetime.now(timezone.utc).strftime("%d %b %Y · %H:%M UTC"),
    }


@st.cache_data(show_spinner=False, max_entries=24)
def run_assurance(model_name: str, upload: Optional[bytes], max_rows: int, profile: str) -> Optional[Dict[str, Any]]:
    """Benchmark the same flows on a clean vs degraded stream (requires labels)."""
    cfg = get_config()
    bundle = load_bundles()[model_name]
    res = run_analysis(model_name, upload, max_rows, True, profile)
    clean_df = res["clean_df"]
    if not res["has_labels"] or clean_df["label"].nunique() < 2:
        return None
    y = clean_df["label"].astype(int).to_numpy()
    checker = EvidenceChecker(cfg.evidence_checker)
    policy = DecisionPolicyEngine(policy_config_for(bundle, cfg.policy))
    guard = load_guard(model_name)
    corr = res["corruption"]
    c_eval, c_probs, _, _ = evaluate_condition(bundle, clean_df, y, checker, policy, "clean",
                                               absent_schema_features=res["absent"], compute_explanations=False,
                                               domain_guard=guard)
    d_eval, d_probs, _, _ = evaluate_condition(bundle, corr.degraded_df, y, checker, policy, f"degraded:{profile}",
                                               corruption_result=corr, absent_schema_features=res["absent"],
                                               compute_explanations=False, domain_guard=guard)
    return {"clean": c_eval, "degraded": d_eval, "y": y, "clean_probs": c_probs, "deg_probs": d_probs,
            "importance": compute_global_feature_importance(bundle)}


# ----------------------------------------------------------------------------------------
# Presentation helpers
# ----------------------------------------------------------------------------------------
def style_fig(fig: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", color=MUTED, size=12),
        margin=dict(l=8, r=8, t=12, b=8),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(color=TEXT, family="IBM Plex Sans")),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None,
                    font=dict(color=TEXT, size=11), bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(color=MUTED))
    return fig


def show_chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False, "displaylogo": False})


def chip(label: str, value: str, dot: Optional[str] = None) -> str:
    d = f'<span class="ids-dot" style="background:{dot}"></span>' if dot else ""
    return f'<span class="ids-chip">{d}<b>{html.escape(label)}</b> {html.escape(value)}</span>'


def render_hero(model_label: str, stream: str, res: Dict[str, Any]) -> None:
    stream_dot = "#F2994A" if res["corruption"] is not None else "#30A46C"
    chips = "".join([
        chip("Model", model_label, ACCENT),
        chip("Stream", stream, stream_dot),
        chip("Source", res["source"]),
        chip("Schema", res["schema"].replace("_", " ").upper()),
        chip("Generated", res["generated"]),
    ])
    st.html(f"""
    <div class="ids-hero">
      <div class="ids-overline">Security Operations Console · Version {__version__}</div>
      <div class="ids-title">Evidence-Aware Network Intrusion Detection</div>
      <p class="ids-sub">Machine-learning threat scoring fused with pre-imputation telemetry assurance and a
      four-tier analyst decision policy — so automated actions are only taken on evidence that can be trusted.</p>
      <div class="ids-chips">{chips}</div>
    </div>
    """)


def render_kpis(items: List[Dict[str, str]]) -> None:
    cards = "".join(
        f'<div class="kpi" style="--accent:{i["accent"]}"><div class="kpi-label">{html.escape(i["label"])}</div>'
        f'<div class="kpi-value">{html.escape(i["value"])}</div><div class="kpi-sub">{html.escape(i["sub"])}</div></div>'
        for i in items
    )
    st.html(f'<div class="kpi-grid">{cards}</div>')


def render_findings(findings: List[str]) -> None:
    rows = "".join(
        f'<div class="finding"><div class="finding-num">{n}</div><div class="finding-text">{f}</div></div>'
        for n, f in enumerate(findings, start=1)
    )
    st.html(f"<div>{rows}</div>")


def pct(x: float) -> str:
    return f"{x:.1%}"


# ----------------------------------------------------------------------------------------
# Live monitoring
# ----------------------------------------------------------------------------------------
MODE_BATCH = "Batch analysis"
MODE_LIVE = "Live monitoring"
LIVE_REPLAY = "UNSW-NB15 replay"
LIVE_CAPTURE = "Live capture"


@st.cache_resource(show_spinner="Calibrating model applicability guard…")
def load_guard(model_name: str) -> Optional[DomainGuard]:
    cfg = get_config()
    guard = DomainGuard.load(cfg.paths.models_dir, model_name)
    if guard is not None:
        return guard
    bundle = load_bundles()[model_name]
    raw = pd.read_csv(cfg.paths.train_data, low_memory=False) if cfg.paths.has_official_split else _load_sample(cfg)
    guard = DomainGuard.fit(bundle, map_to_canonical(raw).dataframe, random_seed=cfg.project.random_seed)
    guard.save(cfg.paths.models_dir)
    return guard


@st.cache_resource(show_spinner="Preparing replay stream…")
def replay_pool() -> Tuple[pd.DataFrame, List[str]]:
    mapped = map_to_canonical(reference_stream())
    df = mapped.dataframe
    if "label" in df:
        df = df[df["label"].notna()].reset_index(drop=True)
    return df, mapped.absent_schema_features


@st.cache_data(ttl=60, show_spinner=False)
def capture_interfaces() -> List[Dict[str, Any]]:
    return list_interfaces()


def _live_reset() -> None:
    sess = st.session_state.get("live_session")
    if sess is not None:
        sess.stop()
    st.session_state["live_session"] = None
    st.session_state["live_running"] = False


def _build_live_session(cfg: AppConfig, bundles: Dict[str, IDSModelBundle], model_name: str, source: str,
                        rate: int, iface: Optional[str], bpf: str, guard_on: bool, persist: bool = True,
                        max_age: float = 8.0) -> Optional[LiveSession]:
    bundle = bundles[model_name]
    checker = EvidenceChecker(cfg.evidence_checker)
    policy = DecisionPolicyEngine(policy_config_for(bundle, cfg.policy))
    guard = load_guard(model_name) if guard_on else None
    if source == LIVE_REPLAY:
        pool, absent = replay_pool()
        src: Any = ReplaySource(pool, absent, cfg.corruption, seed=int(time.time()) % 100_000)
    else:
        src = CaptureSource(iface=iface, bpf_filter=bpf or "ip or ip6", active_timeout=float(max_age))
        if not src.start():
            st.session_state["live_error"] = src.error or "Unable to start packet capture."
            return None
        absent = []
    sink = (AlertSink(cfg.alerts.log_dir, cfg.alerts.alerts_jsonl, cfg.alerts.webhook_url, cfg.alerts.min_tier,
                      source="capture" if source == LIVE_CAPTURE else "replay") if persist else None)
    return LiveSession(bundle, checker, policy, src, absent_features=absent, rate=float(rate), guard=guard,
                       sink=sink, max_per_tick=max(400, int(rate) * 3))


def render_live(cfg: AppConfig, bundles: Dict[str, IDSModelBundle]) -> None:
    ss = st.session_state
    ss.setdefault("live_session", None)
    ss.setdefault("live_running", False)
    profiles_ = list(cfg.corruption.profiles.keys())
    model_keys = list(bundles.keys())
    labels: Dict[Any, str] = {}

    with st.sidebar:
        st.subheader("Live monitoring", icon=":material/sensors:")
        model_name = st.selectbox(
            "Detection model", options=model_keys, key="live_model", on_change=_live_reset,
            index=model_keys.index(cfg.models.primary_model) if cfg.models.primary_model in model_keys else 0,
            format_func=lambda m: MODEL_LABELS.get(m, m),
        )
        source = st.segmented_control("Traffic source", [LIVE_REPLAY, LIVE_CAPTURE], default=LIVE_REPLAY,
                                      required=True, key="live_source", on_change=_live_reset, width="stretch")
        iface, bpf, rate, fault, max_age = None, "ip or ip6", 25, "off", 8
        if source == LIVE_REPLAY:
            rate = st.slider("Stream rate (flows / second)", 5, 500, 25, 5, key="live_rate")
            fault = st.segmented_control("Sensor faults", ["off"] + profiles_, default="off", required=True,
                                         format_func=str.capitalize, key="live_fault", width="stretch",
                                         help="Injects faults into the streamed telemetry in real time.")
        else:
            ok, reason = capture_available()
            if not ok:
                st.error(reason, icon=":material/error:")
            ifaces = capture_interfaces()
            labels = {i["name"]: i["label"] for i in ifaces}
            iface = st.selectbox("Network interface", options=list(labels) or [None], key="live_iface",
                                 format_func=lambda n: labels.get(n, "No interface found"), on_change=_live_reset)
            bpf = st.text_input("Capture filter (BPF)", value="ip or ip6", key="live_bpf", on_change=_live_reset)
            max_age = st.slider("Score long flows after (seconds)", 2, 30, 8, 1, key="live_max_age",
                                on_change=_live_reset,
                                help="Long-running connections are scored at this age instead of waiting for them to end.")
            st.caption(f"A flow is scored when idle for 3 s, after {max_age} s active, or 1 s after TCP FIN/RST.")
        guard_on = st.toggle("Model applicability guard", value=True, key="live_guard",
                             help="Routes flows unlike the training data to analysts instead of acting automatically.")
        persist = st.toggle("Save session and alerts to disk", value=True, key="live_persist", on_change=_live_reset,
                            help="Writes every decision to reports/live/ and Tier 1 alerts to reports/alerts.jsonl"
                                 + (" and the configured webhook." if cfg.alerts.webhook_url else "."))

        b1, b2 = st.columns(2)
        running = bool(ss.live_running)
        if b1.button("Pause" if running else "Start", type="primary", width="stretch",
                     icon=":material/pause:" if running else ":material/play_arrow:", key="live_toggle"):
            ss.pop("live_error", None)
            if running:
                ss.live_running = False
                sess = ss.live_session
                if sess is not None and sess.is_capture:
                    sess.stop()
                    ss.live_session = None
            else:
                if ss.live_session is None:
                    ss.live_session = _build_live_session(cfg, bundles, model_name, source, rate, iface, bpf,
                                                          guard_on, persist, max_age)
                if ss.live_session is not None:
                    ss.live_session.running = True
                    ss.live_session.last_tick = time.time()
                    ss.live_running = True
            st.rerun()
        if b2.button("Reset", width="stretch", icon=":material/restart_alt:", key="live_reset"):
            _live_reset()
            st.rerun()
        if source == LIVE_REPLAY:
            if st.button("Inject attack burst (10 s)", icon=":material/bolt:", width="stretch", key="live_burst",
                         disabled=ss.live_session is None):
                ss.live_session.source.trigger_attack_burst(10.0)

    sess: Optional[LiveSession] = ss.live_session
    if sess is not None:
        sess.rate = float(rate)
        sess.guard = load_guard(model_name) if guard_on else None
        if not sess.is_capture:
            sess.source.fault_profile = None if fault == "off" else fault

    status = "Running" if ss.live_running else ("Paused" if sess is not None else "Idle")
    status_dot = {"Running": "#30A46C", "Paused": "#F2994A", "Idle": MUTED}[status]
    if source == LIVE_REPLAY:
        src_text = f"{LIVE_REPLAY} · {rate} flows/s" + (f" · faults: {fault}" if fault != "off" else "")
    else:
        src_text = f"{LIVE_CAPTURE} · {labels.get(iface, 'default interface')}"
    chips = "".join([chip("Status", status, status_dot), chip("Model", MODEL_LABELS.get(model_name, model_name), ACCENT),
                     chip("Source", src_text), chip("Applicability guard", "On" if guard_on else "Off")])
    st.html(f"""
    <div class="ids-hero">
      <div class="ids-overline">Security Operations Console · Live monitoring</div>
      <div class="ids-title">Real-time network flow monitoring</div>
      <p class="ids-sub">Every flow is checked for evidence integrity, scored by the model and assigned a response tier
      the moment it completes — automated action is only taken when both the telemetry and the model can be trusted.</p>
      <div class="ids-chips">{chips}</div>
    </div>
    """)

    if ss.get("live_error"):
        st.error(ss["live_error"], title="Packet capture could not start", icon=":material/error:")

    if sess is None:
        with st.container(border=True):
            st.markdown("**Press Start in the sidebar to begin monitoring.**")
            st.markdown(
                f"- **{LIVE_REPLAY}** streams flows from the held-out UNSW-NB15 test set in real time. You can inject "
                "sensor faults and attack bursts while it runs, and every verdict is checked against ground truth.\n"
                f"- **{LIVE_CAPTURE}** sniffs this computer's network interface, assembles packets into flows and "
                "scores each completed flow. Because the model was trained on the UNSW-NB15 lab network, the "
                "applicability guard routes unfamiliar traffic to analysts rather than acting on it automatically."
            )
        return

    @st.fragment(run_every=1.5 if ss.live_running else None)
    def live_panel() -> None:
        if ss.live_running and ss.live_session is not None:
            ss.live_session.tick()
        if ss.live_session is not None:
            render_live_panel(ss.live_session)

    live_panel()


def render_live_panel(sess: LiveSession) -> None:
    df = sess.frame()
    now = time.time()
    is_capture = sess.is_capture
    if df.empty:
        if is_capture:
            agg = sess.source.aggregator
            st.info(f"Capturing… {agg.packets_seen:,} packets seen, {agg.active_flows:,} flows in progress. "
                    "Flows appear here as they complete.", icon=":material/hourglass_top:")
        else:
            st.info("Waiting for the first flows…", icon=":material/hourglass_top:")
        return

    last60 = df[df["ts"] >= now - 60]
    last10 = df[df["ts"] >= now - 10]
    t = sess.tier_totals
    kpis = [
        {"label": "Flows processed", "value": f"{sess.total:,}",
         "sub": f"{len(last10) / 10:.1f} flows/s (last 10 s)", "accent": ACCENT},
        {"label": "Auto-escalated", "value": f"{t.get(TIER_1, 0):,}", "sub": "Tier 1 alerts",
         "accent": TIER_META[TIER_1]["color"]},
        {"label": "Analyst queue", "value": f"{t.get(TIER_2, 0) + t.get(TIER_3, 0):,}",
         "sub": f"Tier 2: {t.get(TIER_2, 0):,} · Tier 3: {t.get(TIER_3, 0):,}", "accent": TIER_META[TIER_2]["color"]},
        {"label": "Evidence reliability", "value": pct(last60["reliability"].mean()) if len(last60) else "—",
         "sub": "mean, last 60 s", "accent": GOLD},
    ]
    if is_capture:
        agg = sess.source.aggregator
        ood = float(df["out_of_domain"].mean()) if "out_of_domain" in df else 0.0
        kpis.append({"label": "Packets captured", "value": f"{agg.packets_seen:,}",
                     "sub": f"{agg.active_flows:,} flows open · {ood:.0%} out of domain", "accent": "#2DD4BF"})
    else:
        gt = df[df["ground_truth"] != "—"]
        agree = float(((gt["attack_prob"] >= 0.5) == (gt["ground_truth"] == "Attack")).mean()) if len(gt) else 0.0
        kpis.append({"label": "Agreement with ground truth", "value": pct(agree),
                     "sub": f"{int((df['injected_fault'] != '').sum()):,} faulty flows injected", "accent": "#2DD4BF"})
    render_kpis(kpis)

    if not is_capture and sess.source.burst_active:
        st.badge("Attack burst in progress", icon=":material/bolt:", color="red")

    c1, c2 = st.columns([2.2, 1], gap="large")
    with c1:
        st.markdown("**Flows per second by decision tier** · last 2 minutes")
        win = df[df["ts"] >= now - 120]
        secs = np.floor(win["ts"].to_numpy()).astype(np.int64)
        end = int(np.floor(now))
        grid = np.arange(end - 119, end + 1)
        x = [datetime.fromtimestamp(int(s)) for s in grid]
        fig = go.Figure()
        tiers_arr = win["tier"].to_numpy()
        for tier in reversed(ALL_TIERS):
            sel = secs[tiers_arr == tier]
            y = np.bincount(np.clip(sel - grid[0], 0, len(grid) - 1), minlength=len(grid)) if len(sel) else np.zeros(len(grid))
            fig.add_bar(x=x, y=y, name=tier_label(tier), marker_color=TIER_META[tier]["color"], marker_line_width=0,
                        hovertemplate="%{y} flows<extra>" + tier_label(tier) + "</extra>")
        fig.update_layout(barmode="stack", bargap=0.15)
        fig.update_yaxes(title="Flows")
        show_chart(style_fig(fig, height=300), "live_timeline")
    with c2:
        st.markdown("**Session tier mix**")
        vals = [t.get(x, 0) for x in ALL_TIERS]
        fig = go.Figure(go.Pie(labels=[tier_label(x) for x in ALL_TIERS], values=vals, hole=0.6, sort=False,
                               marker=dict(colors=[TIER_META[x]["color"] for x in ALL_TIERS],
                                           line=dict(color="#0A1020", width=2)),
                               textinfo="percent", textfont=dict(color="#0A1020", size=11),
                               hovertemplate="%{label}<br>%{value} flows<extra></extra>"))
        show_chart(style_fig(fig, height=300, legend=False), "live_mix")

    view = st.segmented_control("Feed", ["Alerts (Tier 1–2)", "All flows"], default="Alerts (Tier 1–2)",
                                required=True, key="live_feed")
    feed = df if view == "All flows" else df[df["tier"].isin([TIER_1, TIER_2])]
    feed = feed.sort_values("ts", ascending=False).head(150).copy()
    feed["decision_label"] = feed["tier"].map(tier_label)
    feed["route"] = feed["src_ip"].astype(str) + " → " + feed["dst_ip"].astype(str)
    feed["proto_svc"] = feed["protocol"].astype(str) + " / " + feed["service"].astype(str)
    has_ips = bool((feed["src_ip"].astype(str) != "n/a").any())
    cols = ["time", "decision_label", "severity", "flow_id"] + (["route"] if has_ips else []) +         ["proto_svc", "attack_prob", "reliability", "issues"]
    cols += (["out_of_domain"] if is_capture else ["ground_truth", "injected_fault"])
    st.dataframe(
        feed[cols], hide_index=True, height=420, alt="Live decision feed",
        column_config={
            "time": st.column_config.TextColumn("Time", width="small"),
            "decision_label": "Decision",
            "severity": st.column_config.ProgressColumn("Severity", min_value=0, max_value=100, format="%.0f", width="small"),
            "flow_id": st.column_config.TextColumn("Flow ID", width="small"),
            "route": st.column_config.TextColumn("Source → destination", width="medium"),
            "proto_svc": st.column_config.TextColumn("Proto / service", width="small"),
            "attack_prob": st.column_config.ProgressColumn("Attack prob.", min_value=0.0, max_value=1.0, format="percent", width="small"),
            "reliability": st.column_config.ProgressColumn("Reliability", min_value=0.0, max_value=1.0, format="percent", width="small"),
            "issues": st.column_config.TextColumn("Evidence findings", width="medium"),
            "out_of_domain": st.column_config.CheckboxColumn("Out of domain", width="small"),
            "ground_truth": st.column_config.TextColumn("Ground truth", width="small"),
            "injected_fault": st.column_config.TextColumn("Injected fault", width="small"),
        },
    )
    a1, a2, a3 = st.columns([2, 1, 1], vertical_alignment="center")
    saved = (f" · saved to {sess.sink.session_csv.relative_to(PROJECT_ROOT)} "
             f"({sess.sink.alerts_written:,} alerts sent)" if sess.sink is not None else "")
    a1.caption(f"Showing the latest {len(feed):,} {'flows' if view == 'All flows' else 'alerts'} · "
               f"session window holds {len(df):,} flows{saved}.")
    export = df.drop(columns=["decision"], errors="ignore")
    a2.download_button("Download session", data=export.to_csv(index=False).encode("utf-8"),
                       file_name="live_session.csv", mime="text/csv", icon=":material/download:", width="stretch",
                       key="live_download")
    if a3.button("Log alerts to audit", icon=":material/playlist_add_check:", width="stretch", key="live_audit"):
        cfg = get_config()
        alerts = [r["decision"] for r in sess.records if r["tier"] in (TIER_1, TIER_2)]
        audit = AuditLogger(cfg.paths.audit_csv, cfg.paths.audit_json)
        audit.export(audit.build_records(alerts, sess.bundle.model_name,
                                         "live:capture" if is_capture else "live:replay"), append=True)
        st.toast(f"{len(alerts):,} live alerts appended to the audit trail.", icon=":material/task_alt:")


# ----------------------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Evidence-Aware IDS · Security Operations Console",
    page_icon=":material/shield_lock:",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.html(CSS)
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")

cfg = get_config()
bundles = load_bundles()
profiles = list(cfg.corruption.profiles.keys())

with st.sidebar:
    app_mode = st.segmented_control("Mode", [MODE_BATCH, MODE_LIVE], default=MODE_BATCH, required=True,
                                    key="app_mode", width="stretch")
if app_mode == MODE_LIVE:
    render_live(cfg, bundles)
    st.stop()
if st.session_state.get("live_session") is not None:
    _live_reset()

with st.sidebar:
    with st.form("analysis_config", border=False):
        st.subheader("Analysis configuration", icon=":material/tune:")
        model_keys = list(bundles.keys())
        model_name = st.selectbox(
            "Detection model", options=model_keys,
            index=model_keys.index(cfg.models.primary_model) if cfg.models.primary_model in model_keys else 0,
            format_func=lambda m: MODEL_LABELS.get(m, m),
        )
        source = st.segmented_control(
            "Telemetry source", options=[SOURCE_REFERENCE, SOURCE_UPLOAD], default=SOURCE_REFERENCE,
            required=True, width="stretch",
        )
        uploaded = st.file_uploader(
            "Flow CSV", type=["csv"],
            help="Canonical schema, UNSW-NB15 or CICIDS2017. Used when the source is set to Upload CSV.",
        )
        max_rows = st.slider("Flows to analyse", 50, 2000, 500, 50,
                             help="Flows are sampled from the held-out reference stream or the uploaded file.")
        simulate = st.toggle("Simulate sensor degradation", value=True,
                             help="Injects controlled missingness, range, physics and protocol faults.")
        profile = st.segmented_control("Degradation profile", options=profiles, default=cfg.corruption.default_profile,
                                       format_func=str.capitalize, required=True, width="stretch")
        st.form_submit_button("Run analysis", type="primary", icon=":material/play_arrow:", width="stretch")

    meta = bundles[model_name].metadata
    with st.container(border=True):
        st.caption(":material/memory: **Model provenance**")
        trained = str(meta.get("trained_at_utc", ""))[:16].replace("T", " ")
        st.caption(
            f"{MODEL_LABELS.get(model_name, model_name)} · trained {trained} UTC  \n"
            f"Trained on {meta.get('training_dataset', 'synthetic sample')}  \n"
            f"{meta.get('n_train_samples', 0):,} training flows · {meta.get('n_features_transformed', '—')} features  \n"
            f"scikit-learn {meta.get('sklearn_version', '—')}"
        )

upload_bytes: Optional[bytes] = None
if source == SOURCE_UPLOAD:
    if uploaded is None:
        st.sidebar.warning("No file uploaded — showing the reference stream.", icon=":material/upload_file:")
    else:
        upload_bytes = uploaded.getvalue()

try:
    with st.spinner("Scoring flows and assessing evidence…"):
        res = run_analysis(model_name, upload_bytes, int(max_rows), bool(simulate), profile)
except ValueError as exc:
    st.error(str(exc), title="Unable to analyse the uploaded file", icon=":material/error:")
    st.stop()
except Exception as exc:  # pragma: no cover - defensive UI guard
    st.error(f"{type(exc).__name__}: {exc}", title="Analysis failed", icon=":material/error:")
    st.stop()

results: pd.DataFrame = res["results"]
decisions = res["decisions"]
assessments = res["assessments"]
explanations = res["explanations"]
ev_summary = res["ev_summary"]
stream_label = f"degraded:{profile}" if simulate else "clean"
stream_text = f"Degraded · {profile}" if simulate else "Clean"
n = len(results)
tier_counts = results["tier"].value_counts().to_dict()
t1, t2, t3, t4 = (int(tier_counts.get(t, 0)) for t in ALL_TIERS)

render_hero(MODEL_LABELS.get(model_name, model_name), stream_text, res)
render_kpis([
    {"label": "Flows analysed", "value": f"{n:,}", "sub": f"{ev_summary.flows_with_issues:,} with evidence defects",
     "accent": ACCENT},
    {"label": "Auto-escalated", "value": f"{t1:,}", "sub": f"{t1 / max(n, 1):.1%} · Tier 1", "accent": TIER_META[TIER_1]["color"]},
    {"label": "Analyst review", "value": f"{t2 + t3:,}", "sub": f"Tier 2: {t2:,} · Tier 3: {t3:,}",
     "accent": TIER_META[TIER_2]["color"]},
    {"label": "Auto-closed benign", "value": f"{t4:,}", "sub": f"{t4 / max(n, 1):.1%} · Tier 4", "accent": TIER_META[TIER_4]["color"]},
    {"label": "Mean evidence reliability", "value": pct(ev_summary.mean_reliability),
     "sub": f"{ev_summary.critical_rate:.1%} flows with critical issues", "accent": GOLD},
])

tabs = st.tabs([
    ":material/dashboard: Executive overview",
    ":material/format_list_bulleted: Triage queue",
    ":material/troubleshoot: Flow investigation",
    ":material/fact_check: Model assurance",
    ":material/history_edu: Audit trail",
    ":material/menu_book: Methodology",
])

# ---------------------------------------------------------------- Executive overview
with tabs[0]:
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.subheader("Executive summary", icon=":material/summarize:")
        findings = [
            f"<b>{n:,}</b> network flows were scored by the <b>{MODEL_LABELS.get(model_name)}</b> model on the "
            f"<b>{stream_text.lower()}</b> stream.",
            f"<b>{t1:,}</b> flows met the bar for automated escalation (high attack probability on trustworthy "
            f"telemetry); <b>{t2 + t3:,}</b> were routed to analysts and <b>{t4:,}</b> were closed as benign.",
            f"The evidence checker found defects in <b>{ev_summary.flows_with_issues:,}</b> flows "
            f"({ev_summary.flows_with_issues / max(n, 1):.1%}); mean reliability is "
            f"<b>{ev_summary.mean_reliability:.1%}</b>.",
        ]
        corr = res["corruption"]
        if corr is not None and corr.n_corrupted:
            flagged = sum(1 for i, a in enumerate(assessments) if corr.corrupted_mask[i] and a.issues)
            blocked = sum(1 for i, d in enumerate(decisions) if corr.corrupted_mask[i] and not d.auto_action_allowed)
            findings.append(
                f"Of <b>{corr.n_corrupted:,}</b> deliberately degraded flows, <b>{flagged / corr.n_corrupted:.1%}</b> were "
                f"detected before inference and automated action was withheld on <b>{blocked / corr.n_corrupted:.1%}</b>."
            )
        top_rules = list(ev_summary.rule_counts.items())[:2]
        if top_rules:
            findings.append("Most frequent evidence defects: " + "; ".join(
                f"<b>{html.escape(r)}</b> ({c:,})" for r, c in top_rules) + ".")
        with st.container(border=True):
            render_findings(findings)

    with right:
        st.subheader("Decision tier mix", icon=":material/donut_large:")
        mix = pd.DataFrame({"tier": [tier_label(t) for t in ALL_TIERS], "flows": [t1, t2, t3, t4]})
        fig = go.Figure(go.Pie(
            labels=mix["tier"], values=mix["flows"], hole=0.62, sort=False, direction="clockwise",
            marker=dict(colors=[TIER_META[t]["color"] for t in ALL_TIERS], line=dict(color="#0A1020", width=3)),
            textinfo="percent", textfont=dict(color="#0A1020", size=12),
            hovertemplate="%{label}<br>%{value} flows (%{percent})<extra></extra>",
        ))
        fig.add_annotation(text=f"<b style='font-size:26px;color:{TEXT}'>{n:,}</b><br>flows", showarrow=False,
                           font=dict(color=MUTED, size=12))
        fig = style_fig(fig, height=300)
        fig.update_layout(legend=dict(orientation="v", y=0.5, yanchor="middle", x=1.0, xanchor="left"))
        show_chart(fig, "tier_donut")

    st.subheader("Decision space", icon=":material/scatter_plot:")
    st.caption("Each point is a flow. Dashed lines mark the policy thresholds for attack probability and evidence reliability.")
    sc = results.copy()
    fig = px.scatter(
        sc, x="attack_prob", y="reliability", color="decision",
        color_discrete_map=TIER_LABEL_COLORS, category_orders={"decision": [tier_label(t) for t in ALL_TIERS]},
        hover_data={"flow_id": True, "protocol": True, "issues": True, "severity": True,
                    "attack_prob": ":.2f", "reliability": ":.2f", "decision": False},
        labels={"attack_prob": "Attack probability", "reliability": "Evidence reliability"},
    )
    fig.update_traces(marker=dict(size=8, opacity=0.85, line=dict(width=0.6, color="#0A1020")))
    pc = policy_config_for(bundles[model_name], cfg.policy)
    for x in (pc.prob_low, pc.prob_high):
        fig.add_vline(x=x, line=dict(color=MUTED, width=1, dash="dash"), opacity=0.6)
    for y in (pc.reliability_low, pc.reliability_high):
        fig.add_hline(y=y, line=dict(color=MUTED, width=1, dash="dash"), opacity=0.6)
    fig.update_xaxes(range=[-0.02, 1.02])
    fig.update_yaxes(range=[-0.02, 1.05])
    show_chart(style_fig(fig, height=420), "decision_space")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Evidence defects by rule", icon=":material/rule:")
        rule_df = pd.DataFrame(
            [{"rule": r, "flows": c} for r, c in ev_summary.rule_counts.items()]
        )
        if rule_df.empty:
            st.success("No evidence defects detected in this stream.", icon=":material/check_circle:")
        else:
            rule_cat = {}
            for a in assessments:
                for iss in a.issues:
                    rule_cat[iss.rule_id] = iss.category
            rule_df["family"] = rule_df["rule"].map(rule_cat)
            rule_df = rule_df.head(12).iloc[::-1]
            fig = px.bar(rule_df, x="flows", y="rule", color="family", orientation="h",
                         color_discrete_map=CATEGORY_COLORS, labels={"flows": "Flows", "rule": ""})
            fig.update_traces(marker_line_width=0)
            show_chart(style_fig(fig, height=380), "rules_bar")
    with c2:
        st.subheader("Reliability distribution", icon=":material/bar_chart:")
        hist = results.copy()
        if res["corruption"] is not None:
            hist["Ground truth"] = np.where(hist["corrupted"], "Degraded flow", "Untouched flow")
            fig = px.histogram(hist, x="reliability", color="Ground truth", range_x=[-0.02, 1.07],
                               color_discrete_map={"Degraded flow": "#F2994A", "Untouched flow": ACCENT},
                               barmode="stack", labels={"reliability": "Evidence reliability"})
        else:
            fig = px.histogram(hist, x="reliability", range_x=[-0.02, 1.07],
                               color_discrete_sequence=[ACCENT], labels={"reliability": "Evidence reliability"})
        fig.update_traces(marker_line_width=0, xbins=dict(start=0.0, end=1.05, size=0.05))
        fig.update_yaxes(title="Flows")
        show_chart(style_fig(fig, height=380), "rel_hist")

# ---------------------------------------------------------------- Triage queue
@st.fragment
def triage_queue() -> None:
    st.subheader("Prioritised triage queue", icon=":material/format_list_bulleted:")
    st.caption("Flows ordered by severity score. Severity bands are tier-locked: Tier 1 ≥ 85, Tier 2 60–85, "
               "Tier 3 25–60, Tier 4 < 20.")
    sel_tiers = st.pills("Decision tiers", options=list(ALL_TIERS), selection_mode="multi",
                         default=list(ALL_TIERS), format_func=tier_label, key="queue_tiers")
    f2, f3 = st.columns([2, 1], vertical_alignment="bottom")
    with f2:
        query = st.text_input("Search", placeholder="Flow ID, IP or service", key="queue_search")
    with f3:
        only_defects = st.toggle("Evidence defects only", key="queue_defects")

    view = results[results["tier"].isin(sel_tiers or [])]
    if query:
        q = query.strip().lower()
        view = view[view[["flow_id", "src_ip", "dst_ip", "service", "protocol"]]
                    .apply(lambda s: s.astype(str).str.lower().str.contains(q, regex=False)).any(axis=1)]
    if only_defects:
        view = view[view["issues"] > 0]

    cols = ["severity", "flow_id", "decision", "attack_prob", "reliability", "issues", "critical",
            "protocol", "service", "src_ip", "dst_ip", "ground_truth", "action"]
    st.dataframe(
        view[cols],
        hide_index=True,
        height=520,
        alt="Prioritised triage queue of scored network flows",
        column_config={
            "severity": st.column_config.ProgressColumn("Severity", min_value=0, max_value=100, format="%.0f",
                                                        width="small"),
            "flow_id": st.column_config.TextColumn("Flow ID", width="medium"),
            "decision": st.column_config.TextColumn("Decision"),
            "attack_prob": st.column_config.ProgressColumn("Attack prob.", min_value=0.0, max_value=1.0,
                                                           format="percent", width="small"),
            "reliability": st.column_config.ProgressColumn("Reliability", min_value=0.0, max_value=1.0,
                                                           format="percent", width="small"),
            "issues": st.column_config.NumberColumn("Defects", format="%d", width="small"),
            "critical": st.column_config.CheckboxColumn("Critical", width="small"),
            "protocol": st.column_config.TextColumn("Proto", width="small"),
            "service": st.column_config.TextColumn("Service", width="small"),
            "src_ip": st.column_config.TextColumn("Source IP"),
            "dst_ip": st.column_config.TextColumn("Destination IP"),
            "ground_truth": st.column_config.TextColumn("Ground truth", width="small"),
            "action": st.column_config.TextColumn("Recommended action", width="large"),
        },
    )
    b1, b2 = st.columns([3, 1], vertical_alignment="center")
    b1.caption(f"Showing {len(view):,} of {n:,} flows.")
    b2.download_button("Download queue (CSV)", data=view[cols].to_csv(index=False).encode("utf-8"),
                       file_name="triage_queue.csv", mime="text/csv", icon=":material/download:", width="stretch")



with tabs[1]:
    triage_queue()

# ---------------------------------------------------------------- Flow investigation
@st.fragment
def flow_investigation() -> None:
    st.subheader("Flow investigation", icon=":material/troubleshoot:")
    options = results["flow_id"].tolist()
    lookup = results.set_index("flow_id")
    chosen = st.selectbox(
        "Select a flow", options=options, key="investigate_flow",
        format_func=lambda f: f"{f}  ·  {lookup.at[f, 'decision']}  ·  severity {lookup.at[f, 'severity']:.0f}",
    )
    row_idx = int(lookup.at[chosen, "row_index"])
    dec, ev, exp = decisions[row_idx], assessments[row_idx], explanations[row_idx]
    meta_t = TIER_META[dec.tier]

    h1, h2 = st.columns([3, 2], vertical_alignment="center")
    with h1:
        st.badge(tier_label(dec.tier), icon=meta_t["icon"], color=meta_t["badge"])
        flow_row = lookup.loc[chosen]
        st.caption(f"{flow_row['src_ip']} → {flow_row['dst_ip']} · {flow_row['protocol']} / {flow_row['service']}"
                   + (f" · ground truth: **{flow_row['ground_truth']}** ({flow_row['category']})"
                      if res["has_labels"] else ""))
    with h2:
        if flow_row["corrupted"]:
            st.caption(f":material/science: Injected degradation (ground truth): *{flow_row['corruption']}*")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Attack probability", pct(dec.attack_probability), border=True)
    m2.metric("Evidence reliability", pct(dec.reliability_score), border=True)
    m3.metric("Severity score", f"{dec.severity_score:.0f} / 100", border=True)
    m4.metric("Evidence defects", f"{len(ev.issues)}", border=True)

    alert = {TIER_1: st.error, TIER_2: st.warning, TIER_3: st.info, TIER_4: st.success}[dec.tier]
    alert(dec.rationale, title=f"Recommended action: {dec.recommended_action}", icon=meta_t["icon"])

    lc, rc = st.columns(2, gap="large")
    with lc:
        st.markdown("**Evidence assessment**")
        if not ev.issues:
            st.success("Telemetry passed every completeness, range, physics and protocol check.",
                       icon=":material/verified:")
        else:
            wf = go.Figure(go.Waterfall(
                orientation="v",
                measure=["absolute"] + ["relative"] * len(ev.issues) + ["total"],
                x=["Baseline"] + [i.rule_id.replace("_", " ").title()[:28] for i in ev.issues] + ["Reliability"],
                y=[1.0] + [-i.penalty for i in ev.issues] + [0],
                text=["1.00"] + [f"−{i.penalty:.2f}" for i in ev.issues] + [f"{ev.reliability_score:.2f}"],
                textposition="outside",
                connector=dict(line=dict(color=BORDER)),
                decreasing=dict(marker=dict(color="#E5484D")),
                increasing=dict(marker=dict(color="#30A46C")),
                totals=dict(marker=dict(color=ACCENT)),
                hoverinfo="skip",
            ))
            wf.update_yaxes(range=[0, 1.15], title="Reliability")
            wf.update_xaxes(tickangle=-25)
            show_chart(style_fig(wf, height=300, legend=False), "waterfall")
            issue_df = pd.DataFrame([{
                "Rule": i.rule_id, "Family": i.category.title(), "Severity": i.severity.title(),
                "Penalty": i.penalty, "Finding": i.message,
            } for i in ev.issues])
            st.dataframe(issue_df, hide_index=True, alt="Evidence rule violations for the selected flow",
                         column_config={"Penalty": st.column_config.NumberColumn(format="%.2f", width="small"),
                                        "Finding": st.column_config.TextColumn(width="large")})
    with rc:
        st.markdown("**Model reasoning** · top contributing features")
        fc = pd.DataFrame([f.to_dict() for f in exp.top_features])
        if fc.empty:
            st.caption("No attribution available for this model.")
        else:
            fc["Direction"] = fc["direction"].map({"increases_attack_risk": "Raises attack risk",
                                                    "supports_benign": "Supports benign", "neutral": "Neutral"})
            fc["label"] = fc["feature"] + "  =  " + fc["raw_value"].astype(str)
            fig = px.bar(fc.iloc[::-1], x="contribution", y="label", orientation="h", color="Direction",
                         color_discrete_map={"Raises attack risk": "#E5484D", "Supports benign": ACCENT,
                                             "Neutral": MUTED},
                         labels={"contribution": "Contribution" + (" (Δ probability)" if exp.method.startswith("tree")
                                                                   else " (log-odds)"), "label": ""})
            fig.update_traces(marker_line_width=0)
            show_chart(style_fig(fig, height=300), "contrib")
            st.caption("Method: " + ("tree-path decomposition (change in attack probability at each split)"
                                     if exp.method.startswith("tree") else "linear log-odds attribution"))

    with st.expander("Raw telemetry for this flow", icon=":material/data_object:"):
        affected = {f for i in ev.issues for f in i.affected_features}
        raw = res["active_df"].iloc[row_idx]
        tele = pd.DataFrame([{
            "Feature": f,
            "Value": ("missing" if pd.isna(raw.get(f)) else str(raw.get(f))),
            "Flagged": f in affected,
            "Schema": "absent in source" if f in res["absent"] else "observed",
        } for f in cfg.data.canonical_features])
        st.dataframe(tele, hide_index=True, alt="Raw canonical telemetry for the selected flow",
                     column_config={"Flagged": st.column_config.CheckboxColumn()})

    st.markdown("**Analyst disposition**")
    with st.form("analyst_form", border=True):
        a1, a2 = st.columns([1, 2])
        with a1:
            verdict = st.selectbox("Verdict", list(ANALYST_VERDICTS),
                                   format_func=lambda v: v.replace("_", " ").capitalize())
        with a2:
            notes = st.text_input("Notes", placeholder="Context, evidence references, ticket number…")
        if st.form_submit_button("Record disposition", icon=":material/save:", type="primary"):
            audit = AuditLogger(cfg.paths.audit_csv, cfg.paths.audit_json)
            audit.log_single_override(dec, model_name, verdict, notes, stream_label)
            st.toast(f"Disposition for {dec.flow_id} recorded in the audit trail.", icon=":material/task_alt:")



with tabs[2]:
    flow_investigation()

# ---------------------------------------------------------------- Model assurance
with tabs[3]:
    st.subheader("Model assurance · clean vs. degraded telemetry", icon=":material/fact_check:")
    st.caption("The same flows are scored twice — once on pristine telemetry and once after controlled sensor "
               f"degradation (profile: {profile}) — to quantify robustness and the protective effect of the evidence layer.")
    with st.spinner("Benchmarking…"):
        bench = run_assurance(model_name, upload_bytes, int(max_rows), profile)
    if bench is None:
        st.info("Model assurance requires a labelled dataset containing both benign and attack flows.",
                icon=":material/label_off:")
    else:
        ce, de = bench["clean"], bench["degraded"]
        cm, dm = ce.overall_metrics, de.overall_metrics
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("F1 · clean", f"{cm.f1:.3f}", border=True)
        k2.metric("F1 · degraded", f"{dm.f1:.3f}", delta=f"{dm.f1 - cm.f1:+.3f}", border=True)
        k3.metric("Degraded flows detected", pct(de.corruption_detection_rate or 0.0), border=True,
                  help="Share of injected-fault flows the evidence checker flagged before inference.")
        k4.metric("Unsafe auto-actions withheld", pct(de.auto_action_blocked_on_corrupted_rate or 0.0), border=True,
                  help="Share of degraded flows on which the policy refused automated escalation/closure.")
        k5.metric("Attacks auto-closed", pct(de.false_assurance_rate or 0.0), border=True,
                  help="False-assurance rate: attack flows closed as benign (Tier 4) on the degraded stream.")

        g1, g2 = st.columns([1.3, 1], gap="large")
        with g1:
            st.markdown("**Detection performance**")
            keys = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
                    ("fpr", "False-positive rate"), ("roc_auc", "ROC-AUC")]
            perf = pd.DataFrame(
                [{"Metric": lab, "Stream": "Clean", "Score": getattr(cm, k) or 0.0} for k, lab in keys]
                + [{"Metric": lab, "Stream": f"Degraded ({profile})", "Score": getattr(dm, k) or 0.0} for k, lab in keys]
            )
            fig = px.bar(perf, x="Metric", y="Score", color="Stream", barmode="group", text_auto=".3f",
                         color_discrete_sequence=[ACCENT, "#F2994A"])
            fig.update_traces(marker_line_width=0, textfont=dict(size=10, color=TEXT), textposition="outside",
                              cliponaxis=False)
            fig.update_yaxes(range=[0, 1.12], title=None)
            fig.update_xaxes(title=None)
            show_chart(style_fig(fig, height=360), "perf_bar")
        with g2:
            st.markdown("**Global feature importance**")
            imp = bench["importance"].head(10).iloc[::-1]
            fig = px.bar(imp, x="importance", y="feature", orientation="h",
                         labels={"importance": "Relative importance", "feature": ""},
                         color_discrete_sequence=[ACCENT])
            fig.update_traces(marker_line_width=0)
            show_chart(style_fig(fig, height=360, legend=False), "imp_bar")

        cm1, cm2, ct = st.columns([1, 1, 1.4], gap="large")
        for col, title, m, key in ((cm1, "Confusion matrix · clean", cm, "cm_clean"),
                                   (cm2, f"Confusion matrix · degraded", dm, "cm_deg")):
            with col:
                st.markdown(f"**{title}**")
                z = [[m.tn, m.fp], [m.fn, m.tp]]
                fig = go.Figure(go.Heatmap(
                    z=z, x=["Pred. benign", "Pred. attack"], y=["Actual benign", "Actual attack"],
                    text=[[f"{v:,}" for v in r] for r in z], texttemplate="%{text}",
                    textfont=dict(size=16, color=TEXT), showscale=False,
                    colorscale=[[0, "#111A2E"], [1, "#2F6FEB"]], hoverinfo="skip", xgap=4, ygap=4,
                ))
                fig.update_yaxes(autorange="reversed", showgrid=False)
                fig.update_xaxes(showgrid=False)
                show_chart(style_fig(fig, height=260, legend=False), key)
        with ct:
            st.markdown("**Policy safety indicators**")
            safety = pd.DataFrame([
                {"Indicator": "Benign flows auto-escalated", "Clean": ce.unsafe_escalation_rate,
                 "Degraded": de.unsafe_escalation_rate},
                {"Indicator": "Attacks auto-closed", "Clean": ce.false_assurance_rate, "Degraded": de.false_assurance_rate},
                {"Indicator": "Mean evidence reliability", "Clean": ce.evidence_summary.mean_reliability,
                 "Degraded": de.evidence_summary.mean_reliability},
                {"Indicator": "Flows with critical defects", "Clean": ce.evidence_summary.critical_rate,
                 "Degraded": de.evidence_summary.critical_rate},
                {"Indicator": "Tier 1 share", "Clean": ce.tier_percentages[TIER_1] / 100,
                 "Degraded": de.tier_percentages[TIER_1] / 100},
                {"Indicator": "Analyst review share (T2+T3)",
                 "Clean": (ce.tier_percentages[TIER_2] + ce.tier_percentages[TIER_3]) / 100,
                 "Degraded": (de.tier_percentages[TIER_2] + de.tier_percentages[TIER_3]) / 100},
            ])
            st.dataframe(safety, hide_index=True, alt="Policy safety indicators, clean versus degraded",
                         column_config={"Clean": st.column_config.NumberColumn(format="percent"),
                                        "Degraded": st.column_config.NumberColumn(format="percent")})

        if de.class_wise:
            st.markdown("**Per-category behaviour on the degraded stream**")
            cw = pd.DataFrame(de.class_wise).rename(columns={
                "category": "Category", "n_flows": "Flows", "correct_rate": "Correctly classified",
                "mean_attack_probability": "Mean attack prob.", "mean_reliability": "Mean reliability",
                "auto_escalated": "Auto-escalated", "auto_closed": "Auto-closed"})
            st.dataframe(cw, hide_index=True, alt="Per-category detection behaviour on the degraded stream",
                         column_config={
                             "Correctly classified": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                     format="percent"),
                             "Mean attack prob.": st.column_config.NumberColumn(format="%.2f"),
                             "Mean reliability": st.column_config.NumberColumn(format="%.2f"),
                         })

# ---------------------------------------------------------------- Audit trail
with tabs[4]:
    st.subheader("Audit trail", icon=":material/history_edu:")
    st.caption("Every automated decision and analyst disposition is recorded with model, stream condition, "
               "evidence codes and rationale for after-action review.")
    audit = AuditLogger(cfg.paths.audit_csv, cfg.paths.audit_json)
    a1, a2, a3 = st.columns([1.4, 1, 1], vertical_alignment="center")
    with a1:
        if st.button("Record current decisions", icon=":material/playlist_add_check:", type="primary", width="stretch"):
            recs = audit.build_records(decisions, model_name, stream_label)
            audit.export(recs, append=True)
            st.toast(f"{len(recs):,} automated decisions appended to the audit trail.", icon=":material/task_alt:")
    audit_df = audit.load_csv()
    with a2:
        st.download_button("Download CSV", data=audit_df.to_csv(index=False).encode("utf-8"), file_name="audit_log.csv",
                           mime="text/csv", icon=":material/download:", width="stretch", disabled=audit_df.empty)
    with a3:
        json_bytes = (cfg.paths.audit_json.read_bytes() if cfg.paths.audit_json.exists() else b"[]")
        st.download_button("Download JSON", data=json_bytes, file_name="audit_log.json", mime="application/json",
                           icon=":material/data_object:", width="stretch", disabled=audit_df.empty)

    if audit_df.empty:
        st.caption("The audit trail is empty. Record decisions or analyst dispositions to populate it.")
    else:
        overrides = int((audit_df.get("event_type", pd.Series(dtype=str)) == "ANALYST_OVERRIDE").sum())
        st.caption(f"{len(audit_df):,} records · {overrides:,} analyst dispositions")
        show = audit_df.iloc[::-1].reset_index(drop=True)
        st.dataframe(
            show[[c for c in ["timestamp_utc", "event_type", "flow_id", "tier", "severity_score", "attack_probability",
                              "reliability_score", "analyst_verdict", "analyst_notes", "model_name",
                              "stream_condition", "issue_codes", "audit_id"] if c in show.columns]],
            hide_index=True, height=440, alt="Audit trail records",
            column_config={
                "timestamp_utc": "Timestamp (UTC)", "event_type": "Event", "flow_id": "Flow ID", "tier": "Tier",
                "severity_score": st.column_config.NumberColumn("Severity", format="%.0f"),
                "attack_probability": st.column_config.NumberColumn("Attack prob.", format="%.2f"),
                "reliability_score": st.column_config.NumberColumn("Reliability", format="%.2f"),
                "analyst_verdict": "Verdict", "analyst_notes": "Notes", "model_name": "Model",
                "stream_condition": "Stream", "issue_codes": "Evidence codes", "audit_id": "Audit ID",
            },
        )

# ---------------------------------------------------------------- Methodology
with tabs[5]:
    st.subheader("How decisions are made", icon=":material/menu_book:")
    pc = policy_config_for(bundles[model_name], cfg.policy)

    def cell(tier: str, note: str = "") -> str:
        m = TIER_META[tier]
        return (f'<td style="background:{m["color"]}22;border:1px solid {m["color"]}66;color:{m["color"]}">'
                f'{m["short"]}<small style="color:{TEXT}">{m["name"]}{note}</small></td>')

    st.html(f"""
    <table class="matrix">
      <tr><th></th><th>Reliability ≥ {pc.reliability_high:.2f}<br/>no critical defect</th>
          <th>{pc.reliability_low:.2f} – {pc.reliability_high:.2f}</th><th>&lt; {pc.reliability_low:.2f}<br/>or critical defect</th></tr>
      <tr><td class="rowhead">Attack probability ≥ {pc.prob_high:.2f}</td>{cell(TIER_1)}{cell(TIER_2)}{cell(TIER_2)}</tr>
      <tr><td class="rowhead">{pc.prob_low:.2f} – {pc.prob_high:.2f}</td>{cell(TIER_2)}{cell(TIER_3)}{cell(TIER_3)}</tr>
      <tr><td class="rowhead">&lt; {pc.prob_low:.2f}</td>{cell(TIER_4)}{cell(TIER_4)}{cell(TIER_3)}</tr>
    </table>
    """)
    st.caption("A critical evidence defect always blocks automated escalation (Tier 1) and automated closure (Tier 4): "
               "the system never acts automatically on telemetry it cannot trust.")
    learned = bundles[model_name].learned_thresholds
    if learned:
        st.caption(
            f"Attack-probability thresholds for **{MODEL_LABELS.get(model_name, model_name)}** were learned from "
            f"{learned.get('source', 'out-of-fold training predictions')} so that at most "
            f"{learned['max_benign_auto_escalation']:.1%} of benign flows are auto-escalated and at most "
            f"{learned['max_attack_auto_close']:.1%} of attacks are auto-closed (achieved on training: "
            f"{learned['benign_auto_escalation_oof']:.2%} and {learned['attack_auto_close_oof']:.2%})."
        )

    p1, p2 = st.columns([1.3, 1], gap="large")
    with p1:
        st.markdown("**Processing pipeline**")
        st.markdown(
            "1. **Schema mapping** — UNSW-NB15, CICIDS2017 or canonical CSVs are normalised to 19 canonical flow features; "
            "fields a schema cannot provide are marked *absent* rather than *missing*.\n"
            "2. **Evidence assessment** — raw telemetry is checked *before* imputation for completeness, value ranges, "
            "flow physics and Layer-4 protocol semantics, yielding a reliability score in [0, 1].\n"
            "3. **Threat scoring** — a Random Forest or Logistic Regression model, trained on a leakage-free split, "
            "estimates attack probability.\n"
            "4. **Attribution** — per-flow feature contributions explain each score.\n"
            "5. **Decision policy** — probability and reliability are combined into one of four operational tiers with a "
            "tier-locked severity score.\n"
            "6. **Audit** — every decision and analyst disposition is written to a CSV/JSON audit trail."
        )
    with p2:
        st.markdown("**Active thresholds**")
        th = cfg.evidence_checker.thresholds
        st.dataframe(pd.DataFrame([
            {"Parameter": "High attack probability", "Value": f"≥ {pc.prob_high:.2f}"},
            {"Parameter": "Low attack probability", "Value": f"< {pc.prob_low:.2f}"},
            {"Parameter": "High reliability", "Value": f"≥ {pc.reliability_high:.2f}"},
            {"Parameter": "Low reliability", "Value": f"< {pc.reliability_low:.2f}"},
            {"Parameter": "Missingness warning / critical", "Value": f"{th.missing_warn_rate:.0%} / {th.missing_critical_rate:.0%}"},
            {"Parameter": "Rate conservation tolerance", "Value": f"{th.rate_ratio_tolerance:g}×"},
            {"Parameter": "Byte-rate ceiling", "Value": f"{th.max_bytes_per_sec * 8 / 1e9:,.0f} Gbps"},
        ]), hide_index=True, alt="Active policy and evidence thresholds")
    st.space("small")
    st.markdown("**Evidence rule catalogue**")
    fam = {"COMP": "Completeness", "RANGE": "Range", "PHYS": "Physics", "PROTO": "Protocol",
           "MODEL": "Model applicability"}
    st.dataframe(pd.DataFrame([
        {"Rule": r, "Family": fam.get(r.split("_")[0], "—"), "Checks that…": d}
        for r, d in RULE_DESCRIPTIONS.items()
    ]), hide_index=True, height=738, alt="Evidence rule catalogue",
        column_config={"Rule": st.column_config.TextColumn(width="medium"),
                       "Family": st.column_config.TextColumn(width="small"),
                       "Checks that…": st.column_config.TextColumn(width="large")})

st.html(
    f'<div class="ids-footer">Evidence-Aware Network Intrusion Detection · v{__version__} · '
    f'Research prototype for decision support — automated tiers are recommendations subject to analyst oversight.</div>'
)
