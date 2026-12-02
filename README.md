<div align="center">

# Evidence-Aware Network Intrusion Detection

**Machine-learning intrusion detection that checks whether its input data and its own model can be trusted before it recommends an automated response.**

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UNSW--NB15-1E3A6B)
![Tests](https://img.shields.io/badge/tests-44%20passing-23855A)
![License](https://img.shields.io/badge/license-MIT-blue)

**[Live project site](https://evidence-aware-ids.vercel.app)** · [Key results](#key-results) · [How it works](#how-it-works) · [Getting started](#getting-started) · [Real-time monitoring](#real-time-monitoring) · [Documentation](#documentation) · [Limitations](#limitations) · [License](#license)

![Security Operations Console](docs/images/dashboard_overview.png)

</div>

## Overview

Conventional ML intrusion detection systems trust their input completely. When network sensors drop fields, overflow counters or report physically impossible values, the pipeline silently imputes the gaps and the model still returns a confident verdict. The result is false alarms, and real attacks closed as harmless. A second, quieter failure is **model applicability**: a detector trained on one network can be confidently wrong on another.

This project adds two trust checks in front of every decision:

1. **Evidence checker.** 21 completeness, range, flow-physics and protocol rules validate each flow's *raw* telemetry before imputation and produce a reliability score in [0, 1], with every defect explained.
2. **Model applicability guard.** An out-of-distribution check detects flows that are unlike anything the model was trained on.

A four-tier decision policy then combines attack probability, evidence reliability and applicability. **Automated escalation or closure happens only when both the evidence and the model can be trusted.** Everything else goes to an analyst.

## Key results

Measured on the official **UNSW-NB15 test partition (82,332 flows)**, which is never used for training, threshold learning or calibration.

| Model | F1 | ROC-AUC | Benign flows auto-escalated | Attacks auto-closed | F1 with 34.8% of flows corrupted | Automated action withheld on corrupted flows |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** (primary) | **0.921** | **0.980** | **1.50%** | **0.86%** | 0.893 | 93.3% |
| Gradient Boosting | 0.918 | 0.980 | 2.04% | 1.01% | 0.884 | 92.5% |
| Logistic Regression (baseline) | 0.805 | 0.900 | 0.61% | 1.25% | 0.758 | 92.4% |

- The evidence checker flags **99.9%** of deliberately corrupted flows before the model sees them.
- Detection by attack category (Random Forest): Analysis 100%, Worms 100%, Generic 99.7%, Backdoor 99.5%, Reconnaissance 99.0%, DoS 98.1%, Exploits 97.2%, Shellcode 75.4%, Fuzzers 65.8%.
- At a plain 0.5 threshold Random Forest misjudges 12.6% of benign flows. The policy routes the uncertain ones to analysts, so only **1.50%** are escalated automatically.

## How it works

```mermaid
flowchart LR
    A[Flow source<br/>CSV · replay · live capture] --> B[Schema mapping<br/>19 canonical features]
    B --> C[Evidence checker<br/>21 rules on raw values]
    C --> D[Applicability guard<br/>out-of-distribution check]
    D --> E[Detection model<br/>Random Forest]
    E --> F[Decision policy<br/>4 response tiers]
    F --> G[Console · alerts · audit trail]
    style C fill:#2F6FEB,color:#fff,stroke:#2F6FEB
    style D fill:#2F6FEB,color:#fff,stroke:#2F6FEB
```

### Evidence checker

| Rule family | Rules | Examples |
| :--- | :---: | :--- |
| Completeness | 5 | Missing critical fields, `Inf` values, overall missingness |
| Range | 6 | Negative counters, invalid ports and TTLs, rates above a 100 Gbps link |
| Physics | 5 | Bytes without packets, rates inconsistent with totals ÷ duration, mean packet size mismatch |
| Protocol | 5 | TCP flags on UDP/ICMP, ICMP with ports, service incompatible with protocol |

Reliability = 1 − sum of rule penalties, bounded to [0, 1]. Features a dataset never provides are marked *absent* and never penalised.

### Decision policy

| Attack probability | Reliability ≥ 0.80, no critical finding | 0.55 – 0.80 | < 0.55 or critical finding |
| :--- | :---: | :---: | :---: |
| **High** (≥ `prob_high`) | 🔴 Tier 1 · Auto-escalate | 🟠 Tier 2 · Manual triage | 🟠 Tier 2 · Manual triage |
| **Ambiguous** | 🟠 Tier 2 · Manual triage | 🟡 Tier 3 · Monitor & enrich | 🟡 Tier 3 · Monitor & enrich |
| **Low** (< `prob_low`) | 🟢 Tier 4 · Benign close | 🟢 Tier 4 · Benign close | 🟡 Tier 3 · Monitor & enrich |

Only Tiers 1 and 4 are automated. Any critical finding, including `MODEL_OUT_OF_DOMAIN`, blocks both.

### Design choices

- **No lab shortcuts.** In UNSW-NB15 the packet TTL nearly identifies the label (benign ≈ 31, attacks ≈ 254) because of the lab topology. TTL is withheld from the models and used only for evidence checks, at a cost of 0.4 F1 points.
- **Learned thresholds.** For each model, `prob_high` and `prob_low` are learned from 3-fold out-of-fold training predictions so that at most 1% of benign flows are auto-escalated and at most 1% of attacks are auto-closed. For Random Forest: `prob_high = 0.750`, `prob_low = 0.302`.
- **Applicability guard.** Mean distance to the 5 nearest training flows in the model's feature space, with an alarm at the 99th percentile of held-out training flows. 97.4% of UNSW-NB15 test flows are in-domain; only 8.1% of ordinary laptop traffic is.
- **Explainable verdicts.** Tree-path decomposition (Random Forest), log-odds contributions (Logistic Regression) and occlusion (Gradient Boosting).
- **Leakage-free evaluation.** Preprocessing, thresholds and the guard are fitted on training data only.

## Getting started

**Requirements:** Python 3.12 or later. Live packet capture also needs [Npcap](https://npcap.com) on Windows or libpcap on Linux/macOS.

```bash
git clone <repository-url>
cd evidence_aware_ids

python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/prepare_unsw.py   # download and verify the official UNSW-NB15 partitions (~50 MB)
python main.py                   # train, learn thresholds, evaluate, write reports (~5 minutes)
streamlit run app.py             # open the console at http://localhost:8501
```

On Windows you can also double-click `run_dashboard.bat`. The first load takes about 30 seconds while the models and test data load.

To try the project without downloading the dataset, run `python main.py --synthetic`, which uses a generated sample.

### Console views

| View | Purpose |
| :--- | :--- |
| Executive overview | Key figures, written summary, tier mix, decision-space chart, evidence-defect breakdown |
| Triage queue | Flows ranked by severity, with tier filters, search and CSV export |
| Flow investigation | Verdict and rationale, reliability waterfall, rule findings, feature contributions, analyst disposition |
| Model assurance | Clean vs. degraded metrics, confusion matrices, policy-safety indicators, per-category behaviour |
| Audit trail | Every automated decision and analyst disposition, as CSV or JSON |
| Methodology | Decision matrix, learned thresholds, pipeline and the full rule catalogue |
| Live monitoring | Real-time key figures, per-second tier timeline and alert feed |

<p align="center">
  <img src="docs/images/flow_investigation.png" width="49%" alt="Flow investigation view">
  <img src="docs/images/model_assurance.png" width="49%" alt="Model assurance view">
</p>

## Real-time monitoring

Switch the console's **Mode** to **Live monitoring**, or run the monitor in a terminal.

| Source | Behaviour |
| :--- | :--- |
| **UNSW-NB15 replay** | Streams the held-out test set at 5–500 flows/s. Sensor faults and attack bursts can be injected while it runs, and every verdict is compared with ground truth. |
| **Live capture** | Reads packets from a network interface (scapy), assembles bidirectional flows and scores each when it has been idle for 3 s, reaches a configurable age (default 8 s), or 1 s after a TCP FIN/RST. |

```bash
python live_monitor.py                               # replay at 25 flows/s, print Tier 1–2 alerts
python live_monitor.py --rate 100 --faults moderate  # faster, with injected sensor faults
python live_monitor.py --source capture              # live capture on the default interface
python live_monitor.py --source capture --list-ifaces
```

Every live decision is appended to `reports/live/session_*.csv`, and Tier 1 alerts are written to `reports/alerts.jsonl` as JSON lines that SIEM tools can ingest. Set `alerts.webhook_url` in the configuration to post each alert to a webhook (for example Slack, Teams or a SOAR endpoint).

![Live monitoring](docs/images/live_monitoring.png)

## Web console (Vercel)

A browser version of the console is deployed at **[evidence-aware-ids.vercel.app/app](https://evidence-aware-ids.vercel.app/app)**. It offers a live flow monitor with fault injection and attack bursts, CSV upload and analysis (UNSW-NB15, CICIDS2017 or canonical format), per-flow investigation with feature contributions, and the full rule catalogue.

Vercel cannot run Streamlit or scikit-learn, so the web app has its own backend and front end, while reusing the project's real logic:

| Part | Implementation |
| :--- | :--- |
| **Model** | The trained 200-tree Random Forest, exported to flat arrays and evaluated in plain numpy (`site/api/_lib/engine.py`). Verdicts match the scikit-learn model: probabilities within 10⁻⁶ and no decision flips, enforced by `tests/test_web_engine.py`. |
| **Pipeline** | The project's own `EvidenceChecker`, `DecisionPolicyEngine` and `CorruptionEngine` (copied into `site/src/`), plus a numpy applicability guard. |
| **API** | Python serverless functions: `/api/stream`, `/api/analyze`, `/api/explain`, `/api/meta`. |
| **Front end** | A single-page app in `site/app/` (vanilla JavaScript and Chart.js). |

```bash
python scripts/export_web.py          # after main.py: export model, guard and replay pool into site/
python scripts/dev_web.py 8700        # run the site and API locally at http://localhost:8700/app
cd site && vercel deploy --prod       # deploy (requires the Vercel CLI and login)
```

Differences from the local Streamlit console: the web console uses the Random Forest only, replays a pool of 8,000 held-out test flows rather than capturing packets, and limits uploads to about 4 MB (first 1,000 rows). Live packet capture and the other two models remain in the local console.

## Configuration

All behaviour is set in [`config/settings.yaml`](config/settings.yaml):

| Section | Controls |
| :--- | :--- |
| `paths` | Dataset, model, report and audit locations |
| `data` | Canonical features and features withheld from the models |
| `models` | Models to train and their hyper-parameters |
| `evidence_checker` | Rule thresholds, critical features and penalties |
| `policy` | Reliability thresholds and the error budgets used to learn probability thresholds |
| `alerts` | Live session logs, alert file, webhook and minimum alert tier |
| `corruption` | Fault-injection profiles (`mild`, `moderate`, `severe`) |

## Project structure

```text
evidence_aware_ids/
├── app.py                    # Streamlit console: batch analysis and live monitoring
├── main.py                   # Training, threshold learning and clean-vs-degraded evaluation
├── live_monitor.py           # Real-time monitor for the terminal
├── run_dashboard.bat         # One-click launcher (Windows)
├── config/settings.yaml      # All thresholds, features, models, policy and alert settings
├── scripts/prepare_unsw.py   # Downloads and verifies the UNSW-NB15 partitions
├── src/
│   ├── schema_mapper.py      # UNSW-NB15, CICIDS2017 and canonical schema mapping
│   ├── evidence_checker.py   # Pre-imputation evidence rules and reliability score
│   ├── domain_guard.py       # Model applicability (out-of-distribution) guard
│   ├── preprocess.py         # Leakage-free imputation, log scaling and encoding
│   ├── model.py              # Model training and out-of-fold threshold learning
│   ├── policy.py             # Four-tier decision policy and severity score
│   ├── explainability.py     # Global importance and per-flow attributions
│   ├── corruption_engine.py  # Controlled telemetry degradation
│   ├── evaluate.py           # Benchmarking, per-category and policy-safety metrics
│   ├── live_stream.py        # Dataset replay and live packet capture
│   ├── alerting.py           # Session logs, JSON-lines alerts and webhook
│   └── audit_logger.py       # Audit trail of decisions and analyst dispositions
├── tests/                    # 44 automated tests
└── docs/                     # Project report, presentation build script and screenshots
```

Generated artefacts (`data/raw/`, `models/*.joblib`, `reports/`) are not committed; `scripts/prepare_unsw.py` and `main.py` recreate them.

## Testing

```bash
pytest
```

The suite has 44 tests covering every evidence-rule family, all four policy tiers, packet-to-flow assembly and replay streaming, threshold learning, model explanations, alert files, and the console itself, which runs headlessly through Streamlit's test harness. The dashboard tests run only after `main.py` has trained the models.

## Documentation

- **Project report:** [`docs/project_report.html`](docs/project_report.html). Download it and open it in a browser; print it to PDF if needed.
- **Presentation:** [`Evidence_Aware_IDS_Presentation.pptx`](Evidence_Aware_IDS_Presentation.pptx), 19 slides with speaker notes, built by [`docs/build_presentation.js`](docs/build_presentation.js).

## Limitations

- **One dataset from 2015.** Trained and evaluated on UNSW-NB15 only; there is no cross-dataset validation yet.
- **Live capture demonstrates the pipeline; it is not a validated detector.** On networks other than the UNSW lab, most traffic is out-of-domain and is routed to analysts. Reliable automated verdicts on a new network require retraining with labelled traffic from that network.
- **Hard attack categories.** Fuzzers (65.8%) and Shellcode (75.4%) resemble ordinary traffic at the flow level.
- **Distribution shift.** The 1% benign-escalation target is met on training data; on the official test set it is 1.50%.
- **Synthetic faults.** The 99.9% fault-detection rate applies to the simulated fault types. Real failures may differ, and plausible falsified data that breaks no rule can pass unless it is also statistically unusual.
- **Scale.** About 5,000 flows/s per CPU core for evidence checking; replay tested at about 330 flows/s. Suitable for a lab or small network.
- **Advisory only.** The system recommends actions and raises alerts. It does not block traffic and has no user authentication, so run it on a trusted machine.

## Roadmap

- Validate on CICIDS2017, CSE-CIC-IDS2018 and labelled traffic from a target network
- Local baseline learning so the guard and models adapt to a new network
- Payload and sequence features for Fuzzers and Shellcode
- Parallel evidence checking, SIEM and firewall integration
- Single sign-on and role-based access for analyst teams

## Dataset and citation

This project uses the UNSW-NB15 dataset. Please cite the original authors when using it:

> N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)," *Military Communications and Information Systems Conference (MilCIS)*, IEEE, 2015.

> N. Moustafa and J. Slay, "The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set," *Information Security Journal: A Global Perspective*, 2016.

Dataset home page: [research.unsw.edu.au/projects/unsw-nb15-dataset](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

## License

Released under the [MIT License](LICENSE). The UNSW-NB15 dataset is not included in this repository and remains subject to its authors' terms.
