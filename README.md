# Evidence-Aware Network Security: ML-Based Intrusion Detection with Evidence Reliability Assessment

A production-grade, modular Python 3.12+ intrusion detection system (IDS) prototype that pairs supervised ML threat scoring with **pre-imputation telemetry reliability verification**, **network physics & Layer-4 protocol validation**, **local per-flow explainability**, and a **4-tier SOC analyst decision matrix**.

## Core Innovation: Why Pre-Imputation Evidence Assessment?

Standard ML IDS pipelines blindly run median imputation and scaling before inference. When network sensors drop fields, truncate timestamps, report `Inf`/`NaN` rates, or emit physically impossible/spoofed telemetry (e.g., UDP flows carrying TCP SYN flags, or bytes > 0 with 0 packets), standard models still output high-confidence predictions—causing **silent false positives** or **dangerous blind auto-dismissals**.

This system evaluates raw canonical telemetry **before** imputation via `EvidenceChecker`, computing a bounded `reliability_score` in `[0.0, 1.0]` and combining it with ML `attack_probability` inside `DecisionPolicyEngine`:

| Tier | Condition | Operational SOC Action |
| :--- | :--- | :--- |
| **Tier 1 (`TIER_1_AUTO_ESCALATE`)** | High Attack Prob ($\ge 0.75$) + High Reliability ($\ge 0.80$, no critical issues) | Immediate SOC Escalation & Containment |
| **Tier 2 (`TIER_2_MANUAL_TRIAGE`)** | High Attack Prob with Degraded/Critical Evidence, **OR** Ambiguous Prob ($[0.35, 0.75)$) with High Reliability | Priority Analyst Triage & Telemetry Verification |
| **Tier 3 (`TIER_3_MONITOR_ENRICH`)** | Ambiguous Prob with Degraded Evidence, **OR** Low Prob ($< 0.35$) with Unreliable Evidence ($< 0.55$) | Watchlist & Enrich Secondary Logs (Never Auto-Dismiss) |
| **Tier 4 (`TIER_4_BENIGN_CLOSE`)** | Low Attack Prob ($< 0.35$) + Acceptable Reliability ($\ge 0.55$, no critical issues) | Auto-Close as Trusted Benign |

## Project Structure

```text
evidence_aware_ids/
├── config/settings.yaml         # Thresholds, canonical features, corruption profiles, model params
├── data/
│   ├── raw/                     # Drop zone for UNSW-NB15 / CICIDS2017 CSVs
│   └── sample/                  # Auto-generated synthetic canonical flows
├── models/                      # Saved .joblib model bundles & metadata JSON
├── reports/                     # Benchmark JSON, PNG charts, pipeline logs, audit CSV/JSON
├── src/
│   ├── config_loader.py         # Typed YAML configuration parser & validator
│   ├── schema_mapper.py         # UNSW-NB15, CICIDS2017 & canonical mapper + synthetic generator
│   ├── preprocess.py            # Leakage-aware splitting, imputation, encoding, scaling
│   ├── model.py                 # Random Forest & Logistic Regression training/inference
│   ├── explainability.py        # Global feature importance & local per-flow attributions
│   ├── evidence_checker.py      # Pre-imputation completeness, range, physics & protocol engine
│   ├── corruption_engine.py     # Controlled synthetic degradation (mild / moderate / severe)
│   ├── policy.py                # 4-tier SOC decision matrix & severity scoring
│   ├── evaluate.py              # Clean vs. Degraded benchmarking + FPR & class-wise metrics
│   └── audit_logger.py          # CSV & JSON analyst triage audit trail exporter
├── tests/
│   ├── test_evidence_checker.py
│   └── test_policy.py
├── app.py                       # Multi-tab interactive Streamlit SOC analyst dashboard
├── main.py                      # End-to-end CLI training & evaluation pipeline
└── requirements.txt
```

## Quickstart

1. **Install dependencies** (Python 3.12+ recommended):
   ```bash
   pip install -r requirements.txt
   ```
   A ready virtual environment already exists one folder up at `../.venv-1` with every dependency installed.
2. **Launch the Security Operations Console** (double-click `run_dashboard.bat` on Windows, or):
   ```bash
   streamlit run app.py
   ```
   Then open http://localhost:8501. The first load takes ~30 s while scikit-learn and the UNSW-NB15 test set load; subsequent interactions are fast.
3. **Run end-to-end training & clean-vs-degraded benchmarking**:
   ```bash
   python main.py --corruption-profile moderate
   ```
   Optional flags: `--data data/raw/your_dataset.csv`, `--skip-plots`, `--regenerate-sample`, `--log-level DEBUG`.
   Outputs: `models/*.joblib`, `reports/evaluation_report.json`, five PNG charts and `reports/audit_log.{csv,json}`.
4. **Run unit tests**:
   ```bash
   pytest -v
   ```

## Dashboard tour

| Tab | Purpose |
| :--- | :--- |
| **Executive overview** | KPI cards, written executive summary, tier mix, decision-space plot with policy thresholds, evidence-defect breakdown |
| **Triage queue** | Severity-ranked queue with tier filters, search and CSV export |
| **Flow investigation** | Per-flow verdict, reliability waterfall, rule violations, feature attributions, raw telemetry and analyst disposition form |
| **Model assurance** | Clean vs. degraded metrics, confusion matrices, policy safety indicators and per-category behaviour |
| **Audit trail** | Recorded decisions and analyst dispositions with CSV/JSON download |
| **Methodology** | Decision matrix, processing pipeline, active thresholds and the full evidence rule catalogue |

## Real-time monitoring

Select **Live monitoring** in the dashboard's sidebar (or run `live_monitor.py` in a terminal). Each flow is
evidence-checked, scored and tiered the moment it completes.

| Source | What it does |
| :--- | :--- |
| **UNSW-NB15 replay** | Streams the held-out test set at 5–200 flows/s. Sensor faults can be switched on and attack bursts injected while it runs; every verdict is compared with ground truth. |
| **Live capture** | Sniffs a real network interface (Npcap + scapy), assembles packets into bidirectional flows (emitted after 3 s idle, 15 s active, or 1 s after TCP FIN/RST) and scores them. |

```bash
python live_monitor.py                               # replay at 25 flows/s, prints Tier 1-2 alerts
python live_monitor.py --rate 100 --faults moderate  # faster, with injected sensor faults
python live_monitor.py --source capture --all        # live capture on the default interface
```

**Model applicability guard.** The model was trained on the 2015 UNSW-NB15 lab network. Its strongest signals,
such as TTL values (31 = benign, 254 = attack in that lab), do not carry over to other networks, so ordinary modern
traffic can look like an attack to it. The guard measures each flow's distance to the training data in the model's
feature space. When a flow lies beyond the 99th percentile of genuine in-domain traffic, the guard raises a critical
`MODEL_OUT_OF_DOMAIN` finding, so the policy routes the flow to an analyst instead of acting on it automatically.
On the UNSW-NB15 test set, 97% of flows are in-domain. On this laptop's live traffic, about 90% are out-of-domain,
which is exactly the case where automated action would be unsafe. Trustworthy automated verdicts on a new network
require retraining on labelled traffic from that network.

## Dataset: UNSW-NB15

The models are trained and evaluated on the official UNSW-NB15 partitions
(175,341 training flows / 82,332 testing flows; Moustafa & Slay, MilCIS 2015).
Recreate the data files with:

```bash
python scripts/prepare_unsw.py   # downloads, decodes and writes data/raw/unsw_nb15_{train,test}.csv
python main.py                   # trains on the training partition, evaluates on the testing partition
```

The script uses the feature-coded mirror at github.com/InitRoot/UNSW_NB15 and decodes its integer-coded
`proto`/`service`/`state` columns back to their original values. That mirror omits the `attack_cat`
column, so results are reported as benign vs. attack rather than per attack family.
UNSW-NB15 does not provide ports or TCP flag counts in its partitions; these are treated as
*absent from the schema*, so they are neither penalised by the evidence checker nor corrupted by the simulator.
To fall back to the synthetic sample, run `python main.py --synthetic`.

## Benchmark — UNSW-NB15 official test set (82,332 flows, moderate degradation)

| Model | F1 clean | F1 degraded | ROC-AUC clean | Degraded flows detected | Benign flows auto-escalated (clean) | Attacks auto-closed (clean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.925 | 0.892 | 0.982 | 99.9% | 1.8% | 1.8% |
| Logistic Regression | 0.846 | 0.823 | 0.942 | 99.9% | 2.0% | 1.7% |

Random Forest's false-positive rate at a 0.5 threshold is 11.4% on the official test set, a known effect
of the distribution shift between the UNSW-NB15 partitions. The four-tier policy limits *automated* escalation
of benign traffic to 1.8% by routing uncertain flows to analysts instead.
