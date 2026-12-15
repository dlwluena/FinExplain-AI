import os
from functools import lru_cache
from pathlib import Path

import httpx

from .model import explain
from .notes import NOTES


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
