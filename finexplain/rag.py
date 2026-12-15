import os
from functools import lru_cache
from pathlib import Path

import httpx

from .model import explain

UCI = "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data"
CFPB = "https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms/"
NOTES = {
    "UCI · Cost matrix": "The German Credit benchmark assigns five cost units to a missed bad credit and one to a good credit misclassified as bad. This demo estimates a score and does not apply a decision rule.",
    "CFPB · Historical example (2022)": "In its 2022 circular 03, the US CFPB discussed specific reasons for adverse credit actions when using complex algorithms. A feature attribution alone does not document the full decision process. This historical example is not current legal guidance.",
    "Model · Comparison": "Random forest, XGBoost and logistic regression use identical training folds. Logistic regression powers the scenario tool for transparent additive explanations. Cross-validation metrics are separate from holdout metrics.",
    "Model · Scenarios": "Changing duration or account categories shows how a fixed model responds to different inputs. A hypothetical change is not evidence of a real-world outcome.",
    "UCI · Labels": "German Credit contains 1,000 historical records. Class 1 means good credit and class 2 means bad credit. The score estimates class 2, not a verified probability of future default.",
    "UCI · Inputs": "Loan duration is in months and credit amount is in Deutsche Mark (DM). Existing credits count loans at this bank. Checking and savings are account categories. Missing savings information shares a code with no account.",
    "Model · SHAP": "Positive SHAP values raise the score and negative values lower it. Contributions are in log-odds, not percentage points. Add them to the baseline and apply the logistic function to recover the score. They describe associations, not causes.",
    "Model · Evaluation": "A logistic regression uses five features. ROC AUC measures ranking. Brier score measures mean squared probability error, where lower is better. Both use a stratified holdout of 200 records.",
    "Model · Limitations": "Historical data may contain bias. Excluding demographic fields cannot eliminate proxies. This demonstration has no lending threshold and must not be used for real credit decisions.",
}


@lru_cache(maxsize=1)
def index():
    import faiss
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(
        str(Path(__file__).resolve().parents[1] / ".cache/encoder"),
        device="cpu",
        local_files_only=True,
    )
    vectors = encoder.encode(list(NOTES.values()), normalize_embeddings=True)
    db = faiss.IndexFlatIP(vectors.shape[1])
    db.add(vectors)
    return encoder, db


def answer(question, case=None):
    encoder, db = index()
    scores, ids = db.search(encoder.encode([question], normalize_embeddings=True), 2)
    if scores[0, 0] < 0.22:
        return {
            "answer": "No matching project notes found.",
            "sources": {},
            "generated": False,
        }
    sources = {
        list(NOTES)[i]: list(NOTES.values())[i]
        for i, score in zip(ids[0], scores[0])
        if score >= 0.22
    }
    if case:
        result = explain(case)
        ranked = sorted(result["contributions"].items(), key=lambda pair: -abs(pair[1]))
        sources = {
            "Scenario · Computed": f"Class 2 (bad credit) estimate {result['score']:.1%}. SHAP log-odds from largest absolute effect: "
            + ", ".join(f"{k} {v:+.3f}" for k, v in ranked),
            **sources,
        }
    prompt = (
        "Answer in one short English sentence using only these notes. "
        "If unsupported, say 'Unknown'.\n"
        + "\n".join(sources.values())
        + "\nQuestion: "
        + question
    )
    try:
        res = httpx.post(
            os.getenv("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/generate",
            timeout=60,
            trust_env=False,
            json=dict(
                model="qwen2.5:0.5b",
                prompt=prompt,
                stream=False,
                options=dict(temperature=0, num_predict=100, num_ctx=1024),
            ),
        )
        message = res.raise_for_status().json()["response"].strip()
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        import logging

        logging.getLogger(__name__).warning(
            "Local generation failed: %s", type(exc).__name__
        )
        return {
            "answer": "Local generation unavailable. See retrieved notes.",
            "sources": sources,
            "generated": False,
        }
    return {"answer": message, "sources": sources, "generated": True}
