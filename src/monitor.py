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


def score(model, df):
    """Fraud scores from any fitted pipeline in models.py."""
    return model.predict_proba(features.build_features(df))[:, 1]