"""Models. The trivial baseline is provided; everything else is yours (D2).

The trivial baseline calls every row legitimate. Its purpose is to be scored
with your metric and with accuracy, side by side, so that the gap is on the
page before you train anything real (D1.5).
"""

import csv
import datetime
import time

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config
from src import features, metrics

CATEGORICAL_COLS = ["payment_type", "employment_status", "housing_status", "source", "device_os"]


def log_run(model, settings, split, results, notes="", author=""):
    """Append one row per metric in results to experiments/log.csv."""
    date = datetime.date.today().isoformat()
    with open(config.EXPERIMENT_LOG, "a", newline="") as f:
        writer = csv.writer(f)
        for metric, value in results.items():
            writer.writerow([date, author, model, settings, split, metric, round(float(value), 4), notes])


def always_legitimate(n_rows: int) -> np.ndarray:
    """Scores for the trivial baseline: 0.0 for every row.

    With every score tied at 0, no threshold can separate fraud from
    legitimate. Under your track's metric that reads as "catches nothing"
    (or, on Track 1, "blocks everything to catch 85%"). Under accuracy it
    reads as 99% on most tracks. Both are correct, and that's the point.
    """
    return np.zeros(n_rows, dtype="float32")


def make_preprocessor(X):
    """Median fill and scaling for numbers, one-hot for categories; fitted on train only."""
    numeric_cols = [col for col in X.columns if col not in CATEGORICAL_COLS]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
    ])


def operating_point(y, scores):
    """Metrics at the threshold that gives 5% false positives on these rows."""
    threshold = metrics.threshold_at_fpr(y, scores, 0.05)
    flagged = (scores >= threshold).astype(int)
    return {
        "recall_at_5fpr": metrics.recall_at_fpr(y, scores, 0.05),
        "precision_at_op": precision_score(y, flagged, zero_division=0),
        "recall_at_op": recall_score(y, flagged),
        "accuracy_at_op": accuracy_score(y, flagged),
        "threshold": threshold,
    }


# D2.1: the baseline model.
def train_logreg(train, valid, author=""):
    """Train the logistic regression baseline on train, score it on valid and log the run."""
    X_train, y_train = features.build_features(train), train["fraud_bool"]
    X_valid, y_valid = features.build_features(valid), valid["fraud_bool"]

    # class_weight="balanced" handles the ~1% fraud rate; C is left at sklearn's default (1.0).
    model = Pipeline([
        ("prep", make_preprocessor(X_train)),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=config.SEED)),
    ])
    start = time.time()
    model.fit(X_train, y_train)
    seconds = time.time() - start

    s_train = model.predict_proba(X_train)[:, 1]
    s_valid = model.predict_proba(X_valid)[:, 1]
    train_results = {"recall_at_5fpr": metrics.recall_at_fpr(y_train, s_train, 0.05)}
    valid_results = {**operating_point(y_valid, s_valid), "roc_auc": roc_auc_score(y_valid, s_valid),
                     "train_seconds": seconds}

    settings = f"class_weight=balanced, seed={config.SEED}"
    log_run("logreg", settings, "train=months 0-1", train_results, notes="baseline", author=author)
    log_run("logreg", settings, "valid=month 2", valid_results, notes="baseline", author=author)
    return model, {"train_recall_at_5fpr": train_results["recall_at_5fpr"], **valid_results}


# D2.2: the main model.
def train_tree(train, valid, max_depth=None, min_samples_leaf=20, notes="", author=""):
    """Train a decision tree on train, score it on valid and log the run."""
    X_train, y_train = features.build_features(train), train["fraud_bool"]
    X_valid, y_valid = features.build_features(valid), valid["fraud_bool"]

    # class_weight="balanced" handles the ~1% fraud rate. max_depth and min_samples_leaf
    # limit how far the tree can grow, which is what keeps it from memorising train.
    model = Pipeline([
        ("prep", make_preprocessor(X_train)),
        ("tree", DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                        class_weight="balanced", random_state=config.SEED)),
    ])
    start = time.time()
    model.fit(X_train, y_train)
    seconds = time.time() - start

    s_train = model.predict_proba(X_train)[:, 1]
    s_valid = model.predict_proba(X_valid)[:, 1]
    train_results = {"recall_at_5fpr": metrics.recall_at_fpr(y_train, s_train, 0.05)}
    valid_results = {**operating_point(y_valid, s_valid), "roc_auc": roc_auc_score(y_valid, s_valid),
                     "n_leaves": model["tree"].get_n_leaves(), "train_seconds": seconds}

    settings = f"max_depth={max_depth}, min_samples_leaf={min_samples_leaf}, class_weight=balanced, seed={config.SEED}"
    log_run("decision_tree", settings, "train=months 0-1", train_results, notes=notes, author=author)
    log_run("decision_tree", settings, "valid=month 2", valid_results, notes=notes, author=author)
    return model, {"train_recall_at_5fpr": train_results["recall_at_5fpr"], **valid_results}


