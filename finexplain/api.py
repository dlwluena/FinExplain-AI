from fastapi import FastAPI
from pydantic import BaseModel, Field

from .model import Scenario, explain, train
from .rag import answer

app = FastAPI(title="FinExplain AI", description="Historical credit model explorer for education.")


@app.get("/metrics")
def metrics():
    return train()[3]


@app.post("/explain")
def prediction(case: Scenario):
    return explain(case)


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=400)


@app.post("/ask")
def ask(query: Query):
    return answer(query.question)
