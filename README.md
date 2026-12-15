# <img src="docs/mark.svg" width="30" height="30" alt=""> FinExplain AI

Compare two loan scenarios and see which inputs account for the difference in their credit risk estimates. The model uses five features from the UCI German Credit dataset.

**[Live demo](https://dlwluena.github.io/FinExplain-AI/)**　·　[Sample report](docs/sample-report.pdf)　·　[Local setup](#run-locally)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/night.png">
  <img src="docs/studio.png" alt="A 24-month loan with a 46% Class 2 estimate, the term sensitivity curve and five SHAP contributions.">
</picture>

Open **Help & Guide** ( **?** on mobile) to replay the introduction. In **Risk Calculator**, choose a sample or edit any field to create a custom scenario. The three examples illustrate relative model scores. Select an **i** button for a definition.

## What changes with a longer term?

In the [demo](https://dlwluena.github.io/FinExplain-AI/), select **Pin for comparison** and move the term from 24 to 72 months. Keep the loan amount at 3,500 DM and leave the other inputs unchanged.

| | 24 months | 72 months |
|:--|--:|--:|
| Class 2 estimate | 46.0% | 82.3% |
| Largest SHAP contribution | Checking account | Duration |

The estimate rises by **36.3 percentage points**. This describes how the model responds to the change. It cannot tell us whether extending a particular loan would cause a missed payment.

[View the comparison](docs/compare.png) · [Explore the data profile](docs/data.png)

## Data Info

The [UCI German Credit dataset](https://doi.org/10.24432/C5NC77) contains 1,000 historical records. Each record has one of two credit risk labels.

| UCI class | Meaning | Records | Share | Model target |
|:--|:--|--:|--:|--:|
| **Class 1** | Good credit risk | 700 | 70% | 0 |
| **Class 2** | Bad credit risk | 300 | 30% | 1 |

The dashboard shows the estimated probability of Class 2 for one set of inputs. The 30% above is the share of Class 2 records in the full dataset. Neither figure tells us whether a particular borrower will miss a payment.

## Model results

Logistic regression scored **0.7793 ROC AUC** and **0.1648 Brier** on 200 held-out rows. The scenario tool uses this model for its additive log-odds explanation.

The comparison below uses out-of-fold predictions from the other **800 records**. Each model uses the same five stratified folds. Preprocessing is fitted independently inside each fold.

| Model | ROC AUC ↑ | Brier ↓ |
|:--|--:|--:|
| Logistic regression | 0.7393 | 0.1775 |
| Random forest | **0.7587** | 0.1742 |
| XGBoost | 0.7539 | **0.1736** |

Across the 200 test records, checking account status had the largest average absolute SHAP contribution.

<details>
<summary>How estimates varied by age group</summary>

Age is excluded from training. The audit compares the average estimate with the observed Class 2 share in each group.

| Age | Records | Mean estimate | Class 2 share |
|:--|--:|--:|--:|
| Under 30 | 79 | 35.1% | 43.0% |
| 30 and over | 121 | 27.8% | 21.5% |

The model underestimated the Class 2 share in the younger group and overestimated it in the older group. Small samples, proxy features and historical bias limit conclusions about fairness.

[View the audit](docs/audit.png)

</details>


[Downloadable audit data](docs/report.json) · [Evaluation code](finexplain/report.py) · [Model and feature pipeline](finexplain/model.py)

## AI Assistant

[View the guide](docs/guide.png)

Try “Why is my score high?” or “What about 72 months?” The live demo matches your question to project notes and calculates the answer in your browser. It works without an account or an API key.

**Explain with Qwen** is optional. The first use downloads [Qwen 2.5 0.5B](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct) and the browser runtime from Hugging Face and jsDelivr (roughly 530 MB). Generation runs on the visitor’s device. The source notes and calculated answer remain available if the model cannot load. Generated text may contain errors.

<details>
<summary>Lightweight FastAPI deployment</summary>

The [Render blueprint](render.yaml) requests a free Python web service. Use a workspace without a payment method to prevent overage charges. This edition serves the same interface with keyword retrieval, scoring and audit endpoints. Questions and sample inputs go to the service when you submit the form on that host. The GitHub Pages version keeps the same operations in the browser. Use fictional data.

```bash
python3 -m venv .cloud-env
.cloud-env/bin/python -m pip install -r requirements-cloud.txt
.cloud-env/bin/python -m uvicorn finexplain.cloud:app
```

The full Python edition below uses MiniLM, FAISS and Ollama for local questions.

</details>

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

Open [Risk Calculator](http://127.0.0.1:8000), [Streamlit](http://127.0.0.1:8501) or [FastAPI docs](http://127.0.0.1:8000/docs). Use Ctrl+C to stop the local services. On subsequent runs, start with `bash run.sh`.

<details>
<summary><strong>Docker · CPU image</strong></summary>

```bash
docker build -t finexplain:2.0.0 .
docker run --rm -p 127.0.0.1:8501:8501 finexplain:2.0.0
```

This command publishes the Streamlit dashboard. The portable studio also works directly from the downloaded HTML file. The internal API looks for Ollama at `http://host.docker.internal:11434`. Set `OLLAMA_URL` to a reachable local service if your container runtime uses a different hostname. A loopback-only host service may be unreachable from Docker. Use the native setup for the simplest local generation path.

</details>

## Technical notes

The Python pipeline uses scikit-learn for preprocessing and prediction, SHAP for feature contributions and FastAPI for local requests. The [Streamlit dashboard](docs/dashboard.png) includes a waterfall chart.

<details>
<summary>Architecture, browser scoring and local retrieval</summary>

```mermaid
flowchart LR
    UI[Streamlit] --> API[FastAPI]
    Studio[Risk Calculator] --> API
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

</details>

<details>
<summary>API endpoints and example request</summary>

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

</details>

<details>
<summary>Reproducibility and delivery</summary>

The reference run uses seed 42 and [Apple Silicon package versions](requirements-lock.txt). The API trains in memory and reports a fingerprint of the model coefficients, numeric scaling, feature order, version and dataset checksum.

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m finexplain.report
```

The [quality workflow](.github/workflows/quality.yml) builds a CPU image, tests the API and publishes the audit as a workflow artifact. Version tags beginning with v also package the image for download. No cloud inference service is required.

</details>

---

**Data credit** · Hans Hofmann, [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project selects five features, recodes the target and publishes aggregate analysis. DM denotes Deutsche Mark.
