import math

import httpx
import pytest
from fastapi.testclient import TestClient

from finexplain.api import app

client = TestClient(app)
case = dict(amount=3500, months=24, credits=1, checking="A12", savings="A61")


def test_score():
    result = client.post("/explain", json=case).json()
    logit = result["baseline"] + sum(result["contributions"].values())
    assert result["score"] == pytest.approx(1 / (1 + math.exp(-logit)))
    assert set(result["contributions"]) == set(case)
    metrics = client.get("/metrics").json()
    assert (metrics["train"], metrics["test"]) == (800, 200)


@pytest.mark.parametrize("change", [{"amount": -1}, {"checking": "A99"}, {"age": 42}])
def test_invalid(change):
    assert client.post("/explain", json=case | change).status_code == 422


def test_local_retrieval(monkeypatch):
    def offline(*args, **kwargs):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(httpx, "post", offline)
    data = client.post("/ask", json={"question": "What are positive SHAP values?"}).json()
    assert "Model · SHAP" in data["sources"]
    assert not data["generated"]
