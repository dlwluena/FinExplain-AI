"""Export the additive linear SHAP model to a portable HTML dashboard."""

from pathlib import Path
import json

from .labels import CHECKING, SAVINGS
from .model import Scenario, explain
from .report import report
from .notes import NOTES

ROOT = Path(__file__).resolve().parents[1]


def snapshot():
    case = Scenario(months=24, amount=3500, credits=1, checking="A12", savings="A61")
    base = explain(case)
    fields = {}
    for key, domain in {
        "months": [4, 72],
        "amount": [250, 18424],
        "credits": [1, 4],
        "checking": CHECKING,
        "savings": SAVINGS,
    }.items():
        fields[key] = {
            str(value): explain(case.model_copy(update={key: value}))["contributions"][
                key
            ]
            for value in domain
        }
    return dict(
        report=report(),
        base=base["baseline"],
        effects=fields,
        labels=dict(checking=CHECKING, savings=SAVINGS),
    )


def dashboard(local=False):
    template = (ROOT / "web/index.html").read_text()
    return (
        template.replace("__NOTES__", json.dumps(NOTES, ensure_ascii=True))
        .replace("__HOSTED__", "false")
        .replace("__DATA__", json.dumps(snapshot(), ensure_ascii=True))
        .replace("__LOCAL__", json.dumps(local))
    )


if __name__ == "__main__":
    (ROOT / "docs/index.html").write_text(dashboard())
