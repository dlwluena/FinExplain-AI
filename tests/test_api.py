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
    data = client.post(
        "/ask", json={"question": "What are positive SHAP values?"}
    ).json()
    assert "Model · SHAP" in data["sources"]
    assert not data["generated"]


def test_audit():
    result = client.get("/report").json()
    assert result["holdout"] == client.get("/metrics").json()
    assert len(result["comparison"]) == 3
    assert sum(row["n"] for row in result["audit"]) == 200
    assert set(result["importance"]) == set(case)
    assert result["eda"]["bad"] == 300
    for key in case:
        groups = [r for r in result["eda"]["groups"] if r["feature"] == key]
        assert sum(r["count"] for r in groups) == 1000
        assert sum(r["rate"] * r["count"] for r in groups) == pytest.approx(300)


def test_scenario_context(monkeypatch):
    score = client.post("/explain", json=case).json()["score"]

    def generate(url, **kwargs):
        assert f"{score:.1%}" in kwargs["json"]["prompt"]
        return httpx.Response(
            200, json={"response": "Example"}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", generate)
    response = client.post(
        "/ask",
        json={
            "question": "What does the German Credit cost matrix mean?",
            "case": case,
        },
    ).json()
    assert response["generated"]
    assert "Scenario · Computed" in response["sources"]
    assert "UCI · Cost matrix" in response["links"]


def test_shap_all_test_records():
    from finexplain.model import train, split_data, group
    import numpy as np

    prep, model, explainer, _ = train()
    x = prep.transform(split_data()[1])
    values = explainer(x)
    np.testing.assert_allclose(
        values.base_values + group(values.values).sum(axis=1),
        model.decision_function(x),
        atol=1e-10,
    )


def test_label_definitions():
    from finexplain.model import dataset

    labels = dataset()[1]
    assert labels.value_counts().to_dict() == {0: 700, 1: 300}
    description = client.get("/openapi.json").json()["info"]["description"]
    assert "Class 1 = good credit" in description
    assert "Class 2 = bad credit" in description


def test_portable_model():
    from finexplain.export import snapshot
    from finexplain.model import Scenario, explain

    data = snapshot()
    for months in range(4, 73):
        scenario = Scenario(
            **(
                case
                | {
                    "months": months,
                    "checking": f"A1{months % 4 + 1}",
                    "savings": f"A6{months % 5 + 1}",
                    "amount": 250 + months * 200,
                    "credits": months % 4 + 1,
                }
            )
        )
        expected = explain(scenario)
        total = data["base"]
        for key, value in scenario.model_dump().items():
            lookup = data["effects"][key]
            if isinstance(value, int):
                low, high = map(int, lookup)
                effect = lookup[str(low)] + (lookup[str(high)] - lookup[str(low)]) * (
                    value - low
                ) / (high - low)
            else:
                effect = lookup[value]
            assert effect == pytest.approx(expected["contributions"][key])
            total += effect
        assert 1 / (1 + math.exp(-total)) == pytest.approx(expected["score"])
