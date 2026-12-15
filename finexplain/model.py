from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import shap
from pydantic import BaseModel, ConfigDict, Field
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .labels import CHECKING

ARCHIVE = Path(__file__).resolve().parents[1] / "data/uci.zip"
DIGEST = "e12d9d5def6845c0622634a1cd2ab87fa470668c4298f1ec52a4e403376a435b"


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    months: int = Field(ge=4, le=72)
    amount: int = Field(ge=250, le=18424)
    credits: int = Field(ge=1, le=4)
    checking: str = Field(pattern="^A1[1-4]$")
    savings: str = Field(pattern="^A6[1-5]$")


@lru_cache(maxsize=1)
def dataset():
    if sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI archive checksum")
    with ZipFile(ARCHIVE) as archive:
        df = pd.read_csv(archive.open("german.data"), sep=r"\s+", header=None)
    x = df[[1, 4, 15, 0, 5]].copy()
    x.columns = list(Scenario.model_fields)
    y = (df[20] == 2).astype(int)
    return x, y, df[12]


def split_data():
    x, y, _ = dataset()
    return train_test_split(x, y, stratify=y, random_state=42, test_size=0.2)


@lru_cache(maxsize=1)
def train():
    a, b, ya, yb = split_data()
    prep = ColumnTransformer(
        [
            ("numeric", StandardScaler(), list(a.columns[:3])),
            ("codes", OneHotEncoder(sparse_output=False), list(a.columns[3:])),
        ]
    )
    z = prep.fit_transform(a)
    clf = LogisticRegression().fit(z, ya)
    prob = clf.predict_proba(prep.transform(b))[:, 1]
    metrics = dict(
        train=len(a),
        test=len(b),
        roc_auc=float(roc_auc_score(yb, prob)),
        brier=float(brier_score_loss(yb, prob)),
    )
    return prep, clf, shap.LinearExplainer(clf, z), metrics


def explain(case: Scenario):
    prep, clf, explainer, _ = train()
    row = prep.transform(pd.DataFrame([case.model_dump()]))
    values = explainer(row)
    return dict(
        score=float(clf.predict_proba(row)[0, 1]),
        baseline=float(values.base_values[0]),
        contributions=dict(
            zip(Scenario.model_fields, map(float, group(values.values)[0]))
        ),
    )


def group(values):
    split = 3 + len(CHECKING)
    return np.column_stack(
        [values[:, :3], values[:, 3:split].sum(axis=1), values[:, split:].sum(axis=1)]
    )
