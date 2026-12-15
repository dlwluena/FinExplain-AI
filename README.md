<div align="center">

![FinExplain AI — Explainable credit risk analytics](docs/cover.svg)

**How much does a longer loan term change a credit score?**

Explore a scenario, trace each feature’s contribution and check how the model performs on historical data.

[![Quality](https://github.com/dlwluena/FinExplain-AI/actions/workflows/quality.yml/badge.svg)](https://github.com/dlwluena/FinExplain-AI/actions/workflows/quality.yml)
![Python](https://img.shields.io/badge/Python-3.13-16324F?style=flat-square)
![FastAPI](https://img.shields.io/badge/API-FastAPI-087769?style=flat-square)
![SHAP](https://img.shields.io/badge/Explanations-SHAP-C65D2E?style=flat-square)
![Local](https://img.shields.io/badge/Local_RAG-MiniLM_+_Qwen-16324F?style=flat-square)

[**Open live demo**](https://dlwluena.github.io/FinExplain-AI/) · [**Download offline studio**](https://github.com/dlwluena/FinExplain-AI/raw/refs/heads/main/docs/index.html) · [**Sample PDF**](docs/sample-report.pdf)

[Data Info](#data-info) · [Walkthrough](#walkthrough) · [Results](#results) · [Run locally](#run-locally) · [Architecture](#architecture) · [API](#api)

</div>

![Animated tour of the scenario studio, comparison view and dark theme](docs/demo.gif)

## Business problem

A single score hides how sensitive a prediction is to loan terms. FinExplain AI lets an analyst pin a reference case, vary one input and see which features explain the change. A one-page PDF records the comparison and the model’s limitations.

**Try it without setup.** Download [index.html](https://github.com/dlwluena/FinExplain-AI/raw/refs/heads/main/docs/index.html) and open it in your browser. Scores, SHAP effects, the sensitivity curve for all 69 terms and PDF export run on your device. The local Python edition adds retrieval and Qwen.

[Light theme](docs/studio.png) · [Dark theme](docs/night.png) · [Comparison](docs/compare.png) · [Streamlit waterfall](docs/dashboard.png)

## Data Info

The [UCI German Credit dataset](https://doi.org/10.24432/C5NC77) contains 1,000 historical records. Each record has one of two credit risk labels.

| UCI class | Meaning | Records | Share | Model target |
|:--|:--|--:|--:|--:|
| **Class 1** | Good credit risk | 700 | 70% | 0 |
| **Class 2** | Bad credit risk | 300 | 30% | 1 |

FinExplain AI recodes the original labels as 0 and 1 for training. The dashboard keeps the original UCI class names.

> **How to read the score**<br>
> A score of **46%** means the model assigns **46% to Class 2** and **54% to Class 1** for that scenario. The 30% in the table describes the entire dataset. The score does not establish the probability of missing a payment or determine loan approval.

## Walkthrough

1. Start with **3,500 DM**, **24 months**, one existing credit, checking code A12 and savings code A61. The model estimates **46.0%** for Class 2.
2. Select **Pin for comparison**. Move duration to **72 months** and leave the other inputs unchanged. The estimate rises to **82.3%**.
3. Read the waterfall. Duration now contributes about **+1.82 log-odds**. The model responds to a different set of inputs. The comparison cannot establish a causal effect.
4. Select **Download PDF** to save both scenarios. In the local studio, open **Ask the guide** first to include the latest generated answer for the current inputs. Check the answer against the displayed evidence.

[View the 72-month scenario →](docs/comparison.png)

| Data profile | Model audit |
|:--:|:--:|
| [![Record counts and label shares](docs/data.png)](docs/data.png) | [![Validation scores, SHAP ranking and age diagnostics](docs/audit.png)](docs/audit.png) |
| Explore counts and Class 2 shares across five inputs | Compare models and inspect subgroup errors |

## Results

### Key findings

The fixed logistic regression scored **0.7793 ROC AUC** and **0.1648 Brier** on 200 held-out rows. The scenario tool uses this model for its additive log-odds explanation.

The comparison below uses out-of-fold predictions from the other **800 records**. Each model uses the same five stratified folds. Preprocessing is fitted independently inside each fold.

| Model | ROC AUC ↑ | Brier ↓ |
|:--|--:|--:|
| Logistic regression | 0.7393 | 0.1775 |
| Random forest | **0.7587** | 0.1742 |
| XGBoost | 0.7539 | **0.1736** |

**A finding worth investigating.** Checking account status has the largest mean absolute grouped SHAP value on the holdout. For the 79 people under 30, the average score was 35.1% while 43.0% carried the Class 2 label. For the 121 older records, those values were 27.8% and 21.5%. Age is excluded from training. Small groups, proxy features and historical bias limit conclusions about fairness.

[Downloadable audit data](docs/report.json) · [Evaluation code](finexplain/report.py) · [Model and feature pipeline](finexplain/model.py)

## Run locally

Use Python 3.13. On Apple Silicon, install the OpenMP runtime with `brew install libomp` if missing. The initial setup downloads the UCI archive and MiniLM weights. For generated answers, start [Ollama](https://ollama.com/) and run `ollama pull qwen2.5:0.5b`. Retrieval works without generation.

```bash
git clone https://github.com/dlwluena/FinExplain-AI.git
cd FinExplain-AI
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash setup.sh
bash run.sh
```

Open [Scenario studio](http://127.0.0.1:8000), [Streamlit](http://127.0.0.1:8501) or [FastAPI docs](http://127.0.0.1:8000/docs). Use Ctrl+C to stop the local services. On subsequent runs, start with `bash run.sh`.

<details>
<summary><strong>Docker · CPU image</strong></summary>

```bash
docker build -t finexplain:2.0.0 .
docker run --rm -p 127.0.0.1:8501:8501 finexplain:2.0.0
```

This command publishes the Streamlit dashboard. The portable studio also works directly from the downloaded HTML file. The internal API looks for Ollama at `http://host.docker.internal:11434`. Set `OLLAMA_URL` to a reachable local service if your container runtime uses a different hostname. A loopback-only host service may be unreachable from Docker. Use the native setup for the simplest local generation path.

</details>

## Architecture

```mermaid
flowchart LR
    UI[Streamlit] --> API[FastAPI]
    Studio[Scenario studio] --> API
    X --> Snapshot[Linear SHAP snapshot]
    Snapshot --> Browser[Offline studio]
    Browser --> PDF[PDF report]
    Studio --> PDF
    UCI[UCI German Credit] --> Prep[Training split]
    Prep --> LR[Logistic regression]
    Prep --> CV[Five-fold comparison]
    API --> LR
    API --> CV
    LR --> X[Grouped SHAP]
    X --> Context[Computed scenario]
    Notes[Curated notes] --> Search[MiniLM + FAISS]
    API --> Search
    Search --> Context
    Context --> Q[Local Qwen]
```

**Browser model.** The [exporter](finexplain/export.py) stores the SHAP baseline, numeric endpoint effects and account lookup tables. Linear interpolation is exact for this standardized logistic model. A different model family would need a different export strategy. Run `.venv/bin/python -m finexplain.export` to rebuild the standalone file after changes.

**Prediction.** The loader verifies the archive’s SHA-256 checksum and extracts five of 20 inputs. Amount, duration and existing credits are standardized. Checking and savings categories use one-hot encoding. Add grouped SHAP values to the baseline and apply the sigmoid to recover the score.

**Retrieval.** FAISS searches short English project notes using normalized MiniLM embeddings. Up to two passages above a similarity cutoff of 0.22 accompany the question. A supplied scenario adds server-computed effects. Qwen can make mistakes. Check the displayed evidence. The corpus includes summaries from the [UCI dataset](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) and a [historical CFPB example](https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms/).

## API

| Method | Endpoint | Output |
|---|---|---|
| POST | `/explain` | Class 2 estimate, baseline and five SHAP contributions |
| POST | `/ask` | Answer, evidence, source links and generation status |
| GET | `/metrics` | Holdout ROC AUC, Brier and split sizes |
| GET | `/report` | Model ID, data profile, benchmarks and age diagnostics |

```bash
curl http://127.0.0.1:8000/explain -H 'Content-Type: application/json' \
  -d '{"amount":3500,"months":24,"credits":1,"checking":"A12","savings":"A61"}'
```

<details>
<summary><strong>Reproducibility and delivery</strong></summary>

The reference run uses seed 42 and [Apple Silicon package versions](requirements-lock.txt). The API trains in memory and reports a fingerprint of the model coefficients, numeric scaling, feature order, version and dataset checksum.

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m finexplain.report
```

The [quality workflow](.github/workflows/quality.yml) builds a CPU image, tests the API and publishes the audit as a workflow artifact. Version tags beginning with v also package the image for download. No cloud inference service is required.

</details>

---

**Data credit** · Hans Hofmann, [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project selects five features, recodes the target and publishes aggregate analysis. DM denotes Deutsche Mark.
