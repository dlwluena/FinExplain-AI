from fastapi.testclient import TestClient
import pytest
from finexplain.cloud import app
from finexplain.notes import NOTES

client = TestClient(app)
case = {"amount": 3500, "months": 24, "credits": 1, "checking": "A12", "savings": "A61"}


def test_hosted_page():
    page = client.get("/").text
    assert "const hosted=true;" in page
    assert "Explain with Qwen" in page
    assert client.get("/metrics").json()["test"] == 200
    assert client.get("/report").json()["eda"]["records"] == 1000


@pytest.mark.parametrize("term,expected", [(24, 0.460), (72, 0.823)])
def test_prediction(term, expected):
    data = client.post("/explain", json=case | {"months": term}).json()
    assert data["score"] == pytest.approx(expected, abs=0.0005)
    assert set(data["contributions"]) == set(case)


def test_retrieval():
    data = client.post(
        "/ask", json={"question": "What do positive SHAP values mean?", "case": case}
    ).json()
    assert data["sources"]["Model · SHAP"] == NOTES["Model · SHAP"]
    assert data["scenario"]["score"] == pytest.approx(0.46, abs=0.0005)
    assert not data["generated"]
    assert client.post("/explain", json=case | {"months": 99}).status_code == 422
