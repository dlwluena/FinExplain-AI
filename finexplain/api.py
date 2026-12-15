from fastapi import FastAPI
from pydantic import BaseModel, Field

from .model import Scenario, explain, train
from .notes import CFPB, UCI
from .rag import answer
from .report import VERSION, report

app = FastAPI(
    version=VERSION,
    title="FinExplain AI",
    description="Historical credit model explorer for education. Class 1 = good credit. Class 2 = bad credit. The score estimates the Class 2 label, not verified default risk.",
)


@app.get("/metrics")
def metrics():
    return train()[3]


@app.post("/explain")
def prediction(case: Scenario):
    """Estimate the historical Class 2 (bad credit) label and explain log-odds contributions."""
    return explain(case)


class Query(BaseModel):
    case: Scenario | None = None
    question: str = Field(min_length=3, max_length=400)


@app.post("/ask")
def ask(query: Query):
    result = answer(query.question, query.case)
    result["links"] = {
        k: UCI if k.startswith("UCI") else CFPB
        for k in result["sources"]
        if k.startswith(("UCI", "CFPB"))
    }
    return result


@app.get("/report")
def analysis():
    return report()


@app.get("/", include_in_schema=False)
def dashboard_view():
    from fastapi.responses import HTMLResponse
    from .export import dashboard

    return HTMLResponse(dashboard(local=True))
