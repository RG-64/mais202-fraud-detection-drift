"""Drift signals for Track 10.

Two kinds of signal, kept apart on purpose:

- Live signals (psi, flag_rate) need only the model's scores. They are what
  predict() uses, because the newest month never has labels yet.
- The lagging check (label_check) needs fraud labels, which arrive weeks or
  months later. It is only used offline: to say which past months really were
  failing, so the live levels can be chosen by cost.
"""

import numpy as np
from src import features


def psi(reference, new, bins=10, eps=1e-6):
    """Population stability index of `new` scores against `reference` scores.

    Bins are the reference's quantiles. Duplicate edges collapse, which matters
    because a decision tree's scores take few distinct values.
    """
    reference = np.asarray(reference, dtype="float64")
    new = np.asarray(new, dtype="float64")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:           # every reference score identical
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p_ref = np.clip(np.histogram(reference, edges)[0] / len(reference), eps, None)
    p_new = np.clip(np.histogram(new, edges)[0] / len(new), eps, None)
    return float(np.sum((p_new - p_ref) * np.log(p_new / p_ref)))


def flag_rate(scores, threshold):
    """Share of applications at or above the cutoff. Needs no labels.

    Fraud is about 1% of applications, so this is almost the false-positive
    rate, and it is the analysts' workload. Unlike PSI it has a direction:
    it rises when the model starts flagging too much.
    """
    return float(np.mean(np.asarray(scores) >= threshold))


def cutoff_for_flag_rate(scores, rate):
    """The cutoff that flags `rate` of these scores. Needs no labels.

    Used after a retrain: the newest month has no labels, so the new cutoff
    is set to flag the same share of applications as validation did.
    """
    return float(np.quantile(np.asarray(scores, dtype="float64"), 1 - rate))


# A month whose false-alarm rate goes above this is failing (the target is 5%).
# decision.train_levels turns it into the flag-rate retrain level.
FAILING_FPR = 0.075


def label_check(y_true, scores, threshold, base_recall, max_fpr=FAILING_FPR, max_recall_drop=0.05):
    """The lagging check, once a month's labels have arrived.

    A month is failing if the cutoff lets through too many false alarms
    (FPR above max_fpr, against a 5% target) or catches clearly less fraud
    than on validation.
    """
    y = np.asarray(y_true)
    flagged = np.asarray(scores) >= threshold
    recall = float((flagged & (y == 1)).sum() / max((y == 1).sum(), 1))
    fpr = float((flagged & (y == 0)).sum() / max((y == 0).sum(), 1))
    return {"recall": recall, "fpr": fpr,
            "failing": bool(fpr > max_fpr or recall < base_recall - max_recall_drop)}


def score(model, df):
    """Fraud scores from any fitted pipeline in models.py."""
    return model.predict_proba(features.build_features(df))[:, 1]
