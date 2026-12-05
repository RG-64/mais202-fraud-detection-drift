"""predict(): one function that the demo and the evaluation both call.

The contract is fixed so that app.py, tests/test_predict.py and your own
evaluation code all agree on what goes in and what comes out. The model
part is yours (D2.6).

Output, for every track:

    {"score": float, "decision": str, "reasons": list[str]}

plus "host" (the hostname that was scored) on Track 6, and optionally
"gate" (which rule fired) on Track 1. "decision" must be one of
decision.DECISIONS[track]. "reasons" is for the person reading the demo:
short strings, most important first, and an empty list is allowed.

Input, by track:

    1, 2   a DataFrame of one card's recent transactions, oldest first, with
           the Sparkov columns (at least cc_num, amt, unix_time)
    3      one transfer as a dict of PaySim columns
    4      one application as a dict of Base.csv columns
    6      a URL as a string; predict() reduces it to the hostname
    7      one transaction as a dict with V1..V28, Amount and Time
    9      an Elliptic txId (int); predict() looks it up in the data
    10     a month index (int); score is the drift measure for that month
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config
from src import data, features, models, monitor
from src.decision import DECISIONS, decide

REQUIRED_KEYS = ("score", "decision", "reasons")
# The deployed model. After changing it, rerun decision.choose_thresholds(model, months, name)
# so that models/thresholds.json matches it, then `python app.py --precompute`.
MODEL_FILE = "xgboost.joblib"
VALID_MONTH = 2   # the validation month: the reference, and the cutoff in thresholds.json

# The minimum each dict-shaped input has to carry. The loaders have the full
# column lists; these are the ones a model can't do without.
_REQUIRED_FIELDS = {
    3: ("step", "type", "amount"),
    4: ("month", "customer_age"),
    7: tuple(f"V{i}" for i in range(1, 29)) + ("Amount", "Time"),
}


def validate_input(track: int, x) -> None:
    """Raise TypeError or ValueError if x isn't the right shape for the track."""
    if track in (1, 2):
        if not isinstance(x, pd.DataFrame):
            raise TypeError(f"Track {track} expects a DataFrame of one card's transactions, got {type(x).__name__}")
        if len(x) == 0:
            raise ValueError("Empty DataFrame: predict() needs at least one transaction")
        missing = {"cc_num", "amt", "unix_time"} - set(x.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        if x["cc_num"].nunique() != 1:
            raise ValueError("predict() scores one card at a time; the rows have more than one cc_num")
        if not x["unix_time"].is_monotonic_increasing:
            raise ValueError("Rows must be oldest first (sort by unix_time)")
    elif track in (3, 4, 7):
        if not isinstance(x, dict):
            raise TypeError(f"Track {track} expects a dict of one row's columns, got {type(x).__name__}")
        missing = [f for f in _REQUIRED_FIELDS[track] if f not in x]
        if missing:
            raise ValueError(f"Missing fields: {missing}")
    elif track == 6:
        if not isinstance(x, str) or not x.strip():
            raise TypeError("Track 6 expects a non-empty URL string")
    elif track in (9, 10):
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
            raise TypeError(f"Track {track} expects an int, got {type(x).__name__}")
        if track == 10 and not 0 <= int(x) <= 7:
            raise ValueError("Month index must be between 0 and 7")
    else:
        raise ValueError(f"Unknown track {track}")


def validate_output(track: int, out) -> dict:
    """Raise if `out` doesn't meet the contract; return it unchanged if it does.

    Used by app.py and tests/test_predict.py. Call it on your own output
    while you're wiring things up: it tells you what's off.
    """
    if not isinstance(out, dict):
        raise TypeError(f"predict() must return a dict, got {type(out).__name__}")
    missing = [k for k in REQUIRED_KEYS if k not in out]
    if missing:
        raise ValueError(f"predict() output is missing keys: {missing}")
    score = out["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float, np.integer, np.floating)):
        raise TypeError(f"'score' must be a float, got {type(score).__name__}")
    if not np.isfinite(float(score)):
        raise ValueError(f"'score' must be a finite number, got {score}")
    if out["decision"] not in DECISIONS[track]:
        raise ValueError(f"'decision' must be one of {DECISIONS[track]}, got {out['decision']!r}")
    reasons = out["reasons"]
    if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
        raise TypeError("'reasons' must be a list of strings")
    if track == 6 and not isinstance(out.get("host"), str):
        raise ValueError("Track 6 output must include 'host', the hostname that was scored")
    return out


def load_model():
    """Load whatever predict() needs: the model named by MODEL_FILE from models/,
    the threshold and alert levels from models/thresholds.json, and the
    applications of each month (Base.csv must already be in data/baf/)."""
    with open(config.MODELS_DIR / "thresholds.json") as f:
        thresholds = json.load(f)
    if data._find_local(data._dataset_dir(None, "baf"), "Base.csv") is None:
        raise FileNotFoundError("Base.csv isn't in data/baf/")
    pool, deployment = data.load_track10()
    return {
        "decision_tree": models.load_saved(MODEL_FILE.removesuffix(".joblib")),
        "thresholds": thresholds,
        "months": {**{m: pool[pool["month"] == m] for m in (0, 1, 2)}, **deployment},
    }


_MODEL = None


def predict(x, model=None) -> dict:
    """Score one input and turn the score into a decision. See the module
    docstring for the contract.

    Track 10: x is a month. Two label-free signals are computed on that
    month's scores, because the newest month has no labels yet:
      - PSI against the reference month's scores (returned as "score")
      - flag rate: share of applications at or above the cutoff
        (returned as "flag_rate")
    Either can trigger alert or retrain; the levels are in thresholds.json.
    The cutoff ("cutoff") is reset every month on the previous month's labels,
    which have arrived by then: 5% false alarms on month x-1, scored by the
    current model (monitor.lagged_cutoff). Months 0-2 use the validation cutoff.
    "feature_psi" ranks the inputs by how far they moved from the reference
    month; the top three go in the reasons. It explains an alarm, never raises one.

    model: pass an object to use instead of load_model(). Handy for tests.
    Optional keys: "reference_scores" and "reference_month" (after a retrain),
    "threshold" (a fixed cutoff instead of the lagged one).
    """
    track = config.require_track()
    validate_input(track, x)

    global _MODEL
    if model is None:
        if _MODEL is None:
            _MODEL = load_model()
        model = _MODEL
    t = model["thresholds"]

    fitted = model.get("model")
    if fitted is None:
        fitted = model["decision_tree"]        # in case a test passes the old key

    reference = model.get("reference_scores")
    if reference is None:
        reference = monitor.score(fitted, model["months"][2])
        model["reference_scores"] = reference

    rows = model["months"][x]
    scores = monitor.score(fitted, rows)
    drift = monitor.psi(reference, scores)
    cutoff = model.get("threshold")    # a caller can fix the cutoff; otherwise it follows the labels
    if cutoff is None:
        cutoff = monitor.lagged_cutoff(fitted, model["months"][x - 1]) if x > VALID_MONTH else float(t["threshold"])
    flags = monitor.flag_rate(scores, cutoff)
    decision = decide(drift, flags, t)
    # Which inputs moved, against the same reference month as the scores. Explains an alarm; never triggers one.
    inputs = monitor.feature_psi(model["months"][model.get("reference_month", 2)], rows)

    def verdict(value, alert, retrain, fmt):
        if retrain is not None and value >= retrain:
            return f"over the retrain level ({retrain:{fmt}})"
        if alert is not None and value >= alert:
            return f"over the alert level ({alert:{fmt}})"
        return "normal" + ("" if alert is None else f" (alert at {alert:{fmt}})")

    signals = [
        (flags >= (t.get("flag_alert") or np.inf),
         f"Flag rate {flags:.1%}, {verdict(flags, t.get('flag_alert'), t.get('flag_retrain'), '.1%')}"),
        (drift >= (t.get("alert") or np.inf),
         f"Score PSI {drift:.3f}, {verdict(drift, t.get('alert'), t.get('retrain'), '.3f')}"),
    ]
    reasons = [text for fired, text in sorted(signals, key=lambda s: not s[0])]   # the signal that fired first
    top = [f"{col.replace('_', ' ')} ({v:.2f})" for col, v in list(inputs.items())[:3]]
    reasons.append("Inputs that moved most: " + ", ".join(top))
    return validate_output(track, {"score": drift, "flag_rate": flags, "decision": decision, "reasons": reasons,
                                   "cutoff": cutoff, "feature_psi": inputs})
