"""Build a reproducible, aggregate-only audit of the fixed training split."""

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from .model import DIGEST, dataset, group, split_data, train

VERSION = "2.0.0"


def explore():
    x, y, _ = dataset()
    rows = []
    for key in x:
        categories = x[key]
        if key in ("months", "amount"):
            categories = pd.qcut(categories, 4, duplicates="drop")
        for label, block in y.groupby(categories, observed=True):
            rows.append(
                dict(
                    feature=key,
                    group=str(label),
                    count=len(block),
                    rate=float(block.mean()),
                )
            )
    return dict(
        records=len(y),
        bad=int(y.sum()),
        missing=int(x.isna().sum().sum()),
        median_amount=float(x.amount.median()),
        groups=rows,
    )


def benchmark():
    a, _, y, _ = split_data()
    prep, lr, _, _ = train()
    models = {
        "Logistic regression": lr,
        "Random forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=8, random_state=42, n_jobs=1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=1
        ),
    }
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    results = []
    for name, model in models.items():
        p = cross_val_predict(
            make_pipeline(prep, model), a, y, cv=folds, method="predict_proba"
        )[:, 1]
        results.append(
            dict(
                model=name,
                auc=float(roc_auc_score(y, p)),
                brier=float(brier_score_loss(y, p)),
            )
        )
    return results


@lru_cache(maxsize=1)
def report():
    eda = explore()
    comparison = benchmark()
    _, b, _, y = split_data()
    prep, model, explainer, metrics = train()
    z = prep.transform(b)
    values = group(explainer(z).values)
    importance = dict(zip(b.columns, map(float, np.abs(values).mean(0))))
    scores = model.predict_proba(z)[:, 1]
    age = dataset()[2].loc[b.index].to_numpy()
    audit = []
    for label, mask in [("Under 30", age < 30), ("30 and over", age >= 30)]:
        audit.append(
            dict(
                group=label,
                n=int(mask.sum()),
                observed=float(y[mask].mean()),
                mean_score=float(scores[mask].mean()),
                brier=float(brier_score_loss(y[mask], scores[mask])),
            )
        )
    fingerprint = sha256(
        (DIGEST + VERSION + str(list(b.columns))).encode()
        + model.coef_.tobytes()
        + model.intercept_.tobytes()
        + prep.named_transformers_["numeric"].scale_.tobytes()
    ).hexdigest()[:12]
    return dict(
        version=VERSION,
        model_id=fingerprint,
        dataset_sha256=DIGEST,
        eda=eda,
        comparison=comparison,
        holdout=metrics,
        importance=importance,
        audit=audit,
    )


if __name__ == "__main__":
    Path("docs/report.json").write_text(json.dumps(report(), indent=2) + "\n")
