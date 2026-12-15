# FinExplain AI

Explore how five loan and account features change a historical credit classification. The Streamlit dashboard calls a local FastAPI service. The project guide retrieves short, curated notes and uses Ollama to summarize them. No API key is required.

## Run locally

Tested with Python 3.13 on Apple Silicon. Install Ollama and start the Ollama app first. Initial setup requires internet access.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash setup.sh
ollama pull qwen2.5:0.5b
bash run.sh
```

Open the [dashboard](http://127.0.0.1:8501) or [interactive API docs](http://127.0.0.1:8000/docs). Press Ctrl+C in the terminal to stop the dashboard and API. Subsequent runs only need `bash run.sh` and a running Ollama app for generation.

## Try the API

```bash
curl http://127.0.0.1:8000/metrics
curl http://127.0.0.1:8000/explain -H 'Content-Type: application/json' \
  -d '{"amount":3500,"months":24,"credits":1,"checking":"A12","savings":"A61"}'
curl http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"What does a positive SHAP value mean?"}'
```

See [account codes](finexplain/labels.py) for categorical inputs. Run `.venv/bin/python -m pytest -q` after setup to check validation, score reconstruction and retrieval without Ollama.

## Model card

[Hans Hofmann, Statlog (German Credit Data), UCI Machine Learning Repository](https://doi.org/10.24432/C5NC77) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The loader checks the original archive checksum, selects five of 20 features from german.data and maps class 2 to 1.

- A stratified split with seed 42 assigns 800 rows to training and 200 to evaluation. Numeric duration, amount and existing credit count are standardized. Checking and savings codes are one-hot encoded. All preprocessing is fitted on training rows only.
- Logistic regression trains once per API process. SHAP LinearExplainer uses training examples as background. Contributions from each account’s indicators are summed. Applying the sigmoid to the baseline plus all five contributions reconstructs the score.
- The historical label is not a verified default outcome. No approval threshold or cost-based decision is implemented. A single holdout cannot establish generalization, calibration or fairness. Proxy bias may persist. Never use this demo to make lending decisions.

## Local retrieval

The first question loads all-MiniLM-L6-v2 on CPU. FAISS searches normalized vectors for the two nearest passages in [the project notes](finexplain/rag.py). A heuristic similarity cutoff filters weak matches. Qwen receives the question and the retrieved text only. Check its answer against the displayed excerpts. Generation can be inaccurate and the notes are limited to this project. If Ollama is offline, the excerpts remain available.

## Reference run

With the Apple Silicon environment recorded in `requirements-lock.txt`, the 200-row test set yielded ROC AUC **0.7793** and Brier score **0.1648**. The five tests passed. To reproduce the exact package versions on the same platform, install from the lock file in place of requirements.txt.
