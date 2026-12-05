"""Drift signals for Track 10.

Two kinds of signal, kept apart on purpose:

- Live signals (psi, flag_rate) need only the model's scores. They are what
  predict() uses, because the newest month never has labels yet.
- The lagging check (label_check) needs fraud labels, which arrive weeks or
  months later. It is only used offline: to say which past months really were
  failing, so the live levels can be chosen by cost.
"""

import numpy as np
import pandas as pd
from src import features, metrics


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


# Columns left out of the per-feature drift ranking. The velocity columns count applications
# over the last hours or weeks, so they track the calendar: their PSI against any other month
# is 0.2-5 even when nothing about the applicants has changed, and they would top every list.
FEATURE_PSI_SKIP = ("fraud_bool", "month", "velocity_6h", "velocity_24h", "velocity_4w")


def category_psi(reference, new, eps=1e-6):
    """PSI over the categories of a categorical or few-valued column (missing is a category)."""
    reference, new = pd.Series(reference).fillna("NA"), pd.Series(new).fillna("NA")
    cats = pd.Index(pd.concat([reference, new]).unique())
    p = np.clip(reference.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(), eps, None)
    q = np.clip(new.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def feature_psi(reference_rows, new_rows, skip=FEATURE_PSI_SKIP) -> dict:
    """{column: PSI of `new_rows` against `reference_rows`}, largest first. Needs no labels.

    Explains a drift alarm: which inputs moved. A column with 12 distinct values or fewer
    (or a text column) is compared category by category, any other on the reference's deciles.
    """
    out = {}
    for col in reference_rows.columns:
        if col in skip:
            continue
        ref, new = reference_rows[col], new_rows[col]
        few = not pd.api.types.is_numeric_dtype(ref) or ref.nunique() <= 12
        out[col] = category_psi(ref, new) if few else psi(ref, new)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def flag_rate(scores, threshold):
    """Share of applications at or above the cutoff. Needs no labels.

    Fraud is about 1% of applications, so this is almost the false-positive
    rate, and it is the analysts' workload. Unlike PSI it has a direction:
    it rises when the model starts flagging too much.
    """
    return float(np.mean(np.asarray(scores) >= threshold))


TARGET_FPR = 0.05


def lagged_cutoff(model, previous_rows, fpr=TARGET_FPR):
    """The cutoff for month m: the one that flags `fpr` of the legitimate applications of month
    m-1, scored by the model in use now. Labels arrive a month late, so m-1 is the newest month
    that has them. For month 3 this is the validation cutoff.

    Tested against keeping one cutoff until the next retrain (set by flag share on the retrain
    month): with XGBoost it caught 55.6% of fraud in months 3-7 against 52.9%, at 5.3% false
    alarms against 4.7%, and two failing months against four.
    """
    return float(metrics.threshold_at_fpr(previous_rows["fraud_bool"], score(model, previous_rows), fpr))


def cutoff_for_flag_rate(scores, rate):
    """The cutoff that flags `rate` of these scores. Needs no labels.

    The cutoff policy of the D3 comparison notebook: after a retrain, flag the
    same share of the (unlabelled) newest month as validation did, and keep
    that cutoff until the next retrain. predict() now uses lagged_cutoff instead.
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
