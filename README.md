# FinExplain AI

I built FinExplain AI to see how individual loan details affect a credit risk model’s predictions. It uses the German Credit dataset and SHAP to show which inputs move the estimate and by how much.

In the example below, changing only the loan term from **24 to 72 months** moves the model’s estimate for the “bad credit” label from **46.0% to 82.3%**. Checking account status has the largest effect at 24 months. At 72 months, duration takes its place.

[Try the demo](https://dlwluena.github.io/FinExplain-AI/) · [View the sample report](docs/sample-report.pdf)

![The 24-month and 72-month loans compared side by side](docs/compare.png)

## Data Info

The [UCI German Credit dataset](https://doi.org/10.24432/C5NC77) contains 1,000 historical records. Each record has one of two credit risk labels.

| UCI class | Meaning | Records | Share | Model target |
|:--|:--|--:|--:|--:|
| **Class 1** | Good credit risk | 700 | 70% | 0 |
| **Class 2** | Bad credit risk | 300 | 30% | 1 |

The dashboard shows the estimated probability of Class 2 for one set of inputs. The 30% above is the share of Class 2 records in the full dataset. Neither figure tells us whether a particular borrower will miss a payment.

## Reproduce the comparison

Open the demo with its default inputs and select **Pin for comparison**. Increase the duration to 72 months. The other inputs stay fixed at 3,500 Deutsche Mark, one existing credit, a checking balance between 0 and 200 DM (excluding 200), and savings below 100 DM.

In **Compare loans**, the contribution from duration reaches +1.82 log-odds. This describes how the model responds to a longer term. It cannot tell us what would happen if a borrower actually extended a loan.

Select **Download PDF** to save both scenarios. The local edition can include a generated explanation from **Ask the guide**.

<details>
<summary>Screenshots and short demo</summary>

![Walkthrough of the two scenarios and theme switch](docs/demo.gif)

[Light theme](docs/studio.png) · [Dark theme](docs/night.png) · [Data profile](docs/data.png) · [Model audit](docs/audit.png) · [SHAP waterfall](docs/dashboard.png)

</details>

## Model results

Logistic regression scored **0.7793 ROC AUC** and **0.1648 Brier** on 200 held-out rows. The scenario tool uses this model for its additive log-odds explanation.

The comparison below uses out-of-fold predictions from the other **800 records**. Each model uses the same five stratified folds. Preprocessing is fitted independently inside each fold.

| Model | ROC AUC ↑ | Brier ↓ |
|:--|--:|--:|
| Logistic regression | 0.7393 | 0.1775 |
| Random forest | **0.7587** | 0.1742 |
| XGBoost | 0.7539 | **0.1736** |

Checking account status has the largest mean absolute grouped SHAP value on the holdout. For the 79 people under 30, the average score was 35.1% while 43.0% carried the Class 2 label. For the 121 older records, those values were 27.8% and 21.5%. Age is excluded from training. Small groups, proxy features and historical bias limit conclusions about fairness.

[Downloadable audit data](docs/report.json) · [Evaluation code](finexplain/report.py) · [Model and feature pipeline](finexplain/model.py)

## Run locally

For offline use, [download the demo](https://github.com/dlwluena/FinExplain-AI/raw/refs/heads/main/docs/index.html) and open it in your browser. Predictions and PDF export run on your device. The Python setup below adds the API, Streamlit dashboard and local Qwen integration.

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
