from functools import lru_cache
from pathlib import Path

import httpx

NOTES = {
    "UCI · Labels": "German Credit contains 1,000 historical records. Class 1 means good credit and class 2 means bad credit. The score estimates class 2, not a verified probability of future default.",
    "UCI · Inputs": "Loan duration is in months and credit amount is in Deutsche Mark (DM). Existing credits count loans at this bank. Checking and savings are account categories. Missing savings information shares a code with no account.",
    "Model · SHAP": "Positive SHAP values raise the score and negative values lower it. Contributions are in log-odds, not percentage points. Add them to the baseline and apply the logistic function to recover the score. They describe associations, not causes.",
    "Model · Evaluation": "A logistic regression uses five features. ROC AUC measures ranking. Brier score measures mean squared probability error, where lower is better. Both use a stratified holdout of 200 records.",
    "Model · Limitations": "Historical data may contain bias. Excluding demographic fields cannot eliminate proxies. This demonstration has no lending threshold and must not be used for real credit decisions.",
}


@lru_cache(maxsize=1)
def index():
    from sentence_transformers import SentenceTransformer
    import faiss

    encoder = SentenceTransformer(str(Path(__file__).resolve().parents[1] / ".cache/encoder"),
                                  device="cpu", local_files_only=True)
    vectors = encoder.encode(list(NOTES.values()), normalize_embeddings=True)
    db = faiss.IndexFlatIP(vectors.shape[1])
    db.add(vectors)
    return encoder, db


def answer(question):
    encoder, db = index()
    scores, ids = db.search(encoder.encode([question], normalize_embeddings=True), 2)
    if scores[0, 0] < .22:
        return {"answer": "No matching project notes found.", "sources": {}, "generated": False}
    sources = {list(NOTES)[i]: list(NOTES.values())[i] for i in ids[0]}
    prompt = ("Answer in one short English sentence using only these notes. "
              "If unsupported, say 'Unknown'.\n" + "\n".join(sources.values())
              + "\nQuestion: " + question)
    try:
        res = httpx.post("http://127.0.0.1:11434/api/generate", timeout=60,
                         json=dict(model="qwen2.5:0.5b", prompt=prompt, stream=False,
                                   options=dict(temperature=0, num_predict=100, num_ctx=1024)))
        message = res.raise_for_status().json()["response"].strip()
    except (httpx.HTTPError, KeyError, ValueError):
        return {"answer": "Local generation unavailable. See retrieved notes.",
                "sources": sources, "generated": False}
    return {"answer": message, "sources": sources, "generated": True}
