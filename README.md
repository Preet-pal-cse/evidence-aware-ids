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
├── config/settings.yaml         # Thresholds, features, models, policy targets, alerting, corruption profiles
├── data/raw/                    # UNSW-NB15 partitions (created by scripts/prepare_unsw.py)
├── models/                      # Model bundles, metadata (incl. learned thresholds) and applicability guards
├── reports/                     # Benchmark JSON + charts, audit trail, live session logs, alerts.jsonl
├── scripts/prepare_unsw.py      # Downloads and verifies the official UNSW-NB15 partitions
├── src/
│   ├── config_loader.py         # Typed YAML configuration parser & validator
│   ├── schema_mapper.py         # UNSW-NB15, CICIDS2017 & canonical mapper + synthetic generator
│   ├── preprocess.py            # Leakage-aware imputation, log scaling, encoding; excludes lab-artefact features
│   ├── model.py                 # RF / gradient boosting / LR training + out-of-fold threshold learning
│   ├── explainability.py        # Tree-path, linear and model-agnostic occlusion attributions
│   ├── evidence_checker.py      # Pre-imputation completeness, range, physics & protocol engine
│   ├── domain_guard.py          # Model applicability (out-of-distribution) guard
│   ├── corruption_engine.py     # Controlled, schema-aware degradation (mild / moderate / severe)
│   ├── policy.py                # 4-tier SOC decision matrix & severity scoring
│   ├── evaluate.py              # Clean vs. degraded benchmarking, per-category and policy-safety metrics
│   ├── live_stream.py           # Real-time replay and packet-capture flow streaming
│   ├── alerting.py              # Live session persistence, SIEM-ready alert JSONL, optional webhook
│   └── audit_logger.py          # CSV & JSON analyst triage audit trail
├── tests/                       # 38 tests: evidence rules, policy, thresholds, streaming, alerting, dashboard UI
├── app.py                       # Streamlit console: batch analysis + live monitoring
├── live_monitor.py              # Headless real-time monitor (terminal)
├── main.py                      # End-to-end training & evaluation pipeline
└── run_dashboard.bat            # One-click dashboard launcher (Windows)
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
python scripts/prepare_unsw.py   # downloads, verifies and writes data/raw/unsw_nb15_{train,test}.csv
python main.py                   # trains on the training partition, evaluates on the testing partition
```

The script downloads the original-format partitions (including `attack_cat`, with all 10 categories) from
github.com/ushukkla/nospammers. It identifies the partitions by row count, because the mirror swaps the file names,
and checks the columns and category names. It falls back to the feature-coded mirror at
github.com/InitRoot/UNSW_NB15 (decoded, but without `attack_cat`) if the primary source is unavailable.
UNSW-NB15 does not provide ports or TCP flag counts in its partitions; these are treated as
*absent from the schema*, so they are neither penalised by the evidence checker nor corrupted by the simulator.
To fall back to the synthetic sample, run `python main.py --synthetic`.

## Model design choices

* **No lab shortcuts.** TTL values in UNSW-NB15 identify the lab topology (benign ≈ 31, attacks ≈ 254) rather than
  attacker behaviour. They are excluded from the models (`data.model_excluded_features`) and kept only for evidence
  checks. Cost on the official test set: −0.4 F1 points for Random Forest.
* **Three models.** Random Forest (primary), Histogram Gradient Boosting, and Logistic Regression as a linear baseline.
* **Learned decision thresholds.** For each model, `prob_high` / `prob_low` are learned from 3-fold out-of-fold
  training predictions so that at most 1% of benign flows are auto-escalated and at most 1% of attacks are
  auto-closed (`policy.max_benign_auto_escalation`, `policy.max_attack_auto_close`). The final model is then fitted on
  all training data.
* **Explanations for every model.** Tree-path decomposition (Random Forest), log-odds (Logistic Regression) and
  occlusion (gradient boosting).

## Benchmark — UNSW-NB15 official test set (82,332 flows)

| Model | F1 | ROC-AUC | Benign auto-escalated | Attacks auto-closed | F1 (moderate degradation) | Unsafe auto-actions withheld on corrupted flows |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.921** | **0.980** | **1.50%** | **0.86%** | 0.893 | 93.3% |
| Gradient Boosting | 0.918 | 0.980 | 2.04% | 1.01% | 0.884 | 92.5% |
| Logistic Regression | 0.805 | 0.900 | 0.61% | 1.25% | 0.758 | 92.4% |

The evidence checker flags 99.9% of injected sensor faults. Random Forest detection by attack category: Analysis 100%,
Worms 100%, Generic 99.7%, Backdoor 99.5%, Reconnaissance 99.0%, DoS 98.1%, Exploits 97.2%, Shellcode 75.4%,
Fuzzers 65.8%. Benign traffic is correctly classified 87.4% of the time.

The policy targets (≤1% each) are met on training data. On the test set, benign auto-escalation is 1.5%, because the
official UNSW-NB15 test partition is distributed differently from the training partition.

## Known limitations

* **Single, dated dataset.** Trained and evaluated on UNSW-NB15 (2015) only; there is no cross-dataset validation.
* **Live capture is a pipeline demonstration, not a validated detector.** On networks other than the UNSW lab, most
  traffic is out-of-domain, so the guard routes it to analysts. Trustworthy automated verdicts need retraining on
  labelled traffic from the target network.
* **Hard categories.** Fuzzers and Shellcode resemble benign traffic at the flow level (66% and 75% detection).
* **Simulated faults.** Sensor faults are synthetic. The checker's 99.9% detection applies to these fault types;
  real failures may differ. Plausible-looking falsified data that breaks no rule can still pass the checker, although
  the applicability guard catches statistically unusual flows.
* **Scale.** The evidence checker processes about 5,000 flows/s on one CPU core; live replay is tested up to
  300 flows/s. That suits a lab or small network, not a large enterprise backbone.
* **Advisory only.** The system recommends actions and writes alerts (CSV, JSONL, optional webhook). It does not
  block traffic, and it has no user authentication: run it on a trusted machine.
