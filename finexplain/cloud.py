"""Small, CPU-only FastAPI service for the exported browser model."""

from math import exp
from pathlib import Path
import json
import re

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .notes import NOTES
from .schema import Scenario

HTML = (Path(__file__).resolve().parents[1] / "docs/index.html").read_text()
DATA = json.loads(HTML.split("const data=", 1)[1].split(",local=false,", 1)[0])
app = FastAPI(title="FinExplain AI", version=DATA["report"]["version"])


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return HTML.replace("const hosted=false;", "const hosted=true;")


@app.get("/metrics")
def metrics():
    return DATA["report"]["holdout"]


@app.get("/report")
def report():
    return DATA["report"]


@app.post("/explain")
def explain(case: Scenario):
    effects = {}
    for name, value in case.model_dump().items():
        lookup = DATA["effects"][name]
        if isinstance(value, int):
            lo, hi = map(int, lookup)
            start, end = lookup[str(lo)], lookup[str(hi)]
            effects[name] = start + (end - start) * (value - lo) / (hi - lo)
        else:
            effects[name] = lookup[value]
    baseline = DATA["base"]
    return {
        "baseline": baseline,
        "contributions": effects,
        "score": 1 / (1 + exp(-baseline - sum(effects.values()))),
    }


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=400)
    case: Scenario | None = None


def terms(text):
    return set(re.findall(r"[a-z]{3,}", text.lower())) - set(
        "the and for does how are with what which why this that from have about".split()
    )


@app.post("/ask")
def ask(query: Query):
    """Return evidence only. Optional Qwen inference runs on the visitor's device."""
    words = terms(query.question)
    ranking = sorted(
        (
            (len(words & terms(title + " " + note)), title)
            for title, note in NOTES.items()
        ),
        reverse=True,
    )
    sources = {title: NOTES[title] for score, title in ranking[:2] if score}
    result = {
        "generated": False,
        "sources": sources,
        "answer": "See matching evidence." if sources else "No matching notes.",
    }
    if query.case:
        result["scenario"] = explain(query.case)
    return result
