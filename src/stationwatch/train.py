"""Build, fit and score models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config

# The measure the model is chosen on. About 1 row in 4 is a 1, so accuracy
# flatters a model that always says "no". Average precision (area under the
# precision-recall curve) only rewards ranking the empty stations high.
SELECTION_METRIC = "average_precision"


def build_model(cfg: Config):
    if cfg.model_type == "logreg":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    # scikit-learn 1.10 replaced C with alpha = 1 / C.
                    LogisticRegression(
                        alpha=1.0 / cfg.logreg_c, max_iter=1000, random_state=cfg.seed
                    ),
                ),
            ]
        )
    return RandomForestClassifier(
        n_estimators=cfg.forest_n_estimators,
        max_depth=cfg.forest_max_depth,
        min_samples_leaf=cfg.forest_min_samples_leaf,
        random_state=cfg.seed,
        n_jobs=1,
    )


def build_baseline() -> DummyClassifier:
    """Always predicts the most common label (0, 'does not run empty')."""
    return DummyClassifier(strategy="most_frequent")


def fit(model, X: pd.DataFrame, y: pd.Series):
    return model.fit(X, y)


def evaluate(model, X: pd.DataFrame, y: pd.Series, threshold: float) -> dict:
    """Metrics at the warning threshold, plus threshold-free ones."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y)) == 2
    return {
        "average_precision": round(float(average_precision_score(y, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4) if has_both else None,
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "threshold": threshold,
        "n_rows": int(len(y)),
        "n_empty": int(tp + fn),
        "caught_empty": int(tp),
        "missed_empty": int(fn),
        "false_alarms": int(fp),
        "true_quiet": int(tn),
    }


def recall_by_group(
    model, X: pd.DataFrame, y: pd.Series, threshold: float
) -> dict[str, dict]:
    """Where the model misses most: share of empty stations caught, by group."""
    proba = model.predict_proba(X)[:, 1]
    pred = proba >= threshold
    rush = X["hour"].isin([7, 8, 9, 16, 17, 18]) & (X["weekday"] < 5)
    groups = {
        "rush hour (weekday 7-9, 16-18)": rush,
        "outside rush hour": ~rush,
        "event nearby": X["event_nearby"] == 1,
        "no event": X["event_nearby"] == 0,
        "raining (rain_mm > 0)": X["rain_mm"] > 0,
        "dry": X["rain_mm"] == 0,
        "5 or more bikes now": X["bikes_now"] >= 5,
        "fewer than 5 bikes now": X["bikes_now"] < 5,
    }
    out = {}
    yv = y.to_numpy()
    for name, mask in groups.items():
        m = mask.to_numpy()
        empties = int(yv[m].sum())
        caught = int((pred[m] & (yv[m] == 1)).sum())
        out[name] = {
            "rows": int(m.sum()),
            "empty": empties,
            "caught": caught,
            "recall": round(caught / empties, 4) if empties else None,
        }
    return out
