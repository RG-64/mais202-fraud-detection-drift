"""The cost of each kind of mistake, and the thresholds that follow from it.

The table format is provided. The numbers are yours (D1.6), and the rules
that turn scores into decisions are yours too (D3.1).
"""

import config
import json
import numpy as np
from src import metrics, monitor

# The decisions each track's system can make. predict() must return one of
# these for your track; test_predict.py checks it.
DECISIONS = {
    1: ("allow", "block"),
    2: ("allow", "hold"),
    3: ("release", "hold"),
    4: ("approve", "verify", "decline"),
    6: ("open", "warn", "block"),
    7: ("queue", "skip"),
    9: ("escalate", "watch", "clear"),
    10: ("keep", "alert", "retrain"),
}

# What was actually true, per track. "fraud" covers phishing and illicit too.
TRUTHS = ("legit", "fraud")

# One entry per (truth, decision) pair, in dollars, for your track. A cost
# can be a number or the string "amount", meaning the transaction's own
# amount (a missed fraud usually costs what it took).
#
# Fill in every pair for your track. The two defaults the deliverable
# document gives: a missed fraud costs its amount, and a wrongly blocked
# customer costs $15, unless you can argue for other numbers. Tracks with a
# middle decision (verify, warn, watch, alert) have to price that step too:
# a manual check isn't free, and a warning that's ignored isn't a block.
#
# TODO D1.6: replace every None below with a number or "amount", and justify
# each one in the report.
COSTS = {
    ("legit", "keep"): 0, # Correct decision and no action
    ("legit", "alert"): 500, # Cost of analysts (pay) to review
    ("legit", "retrain"): 2000, # Cost of retrain
    ("fraud", "keep"): 114000, # Cost of missed fraud
    ("fraud", "alert"): 57500, # Cost of review + Cost of retrain + Frac of cost of missed fraud
    ("fraud", "retrain"): 2000 # Cost of retrain - cost of missed fraud

}


def cost_table_template(track: int | None = None) -> dict:
    """Every (truth, decision) pair for a track, with None as the cost.

    Copy the printed result into COSTS above and fill in the numbers.
    """
    track = config.require_track() if track is None else track
    return {(truth, decision): None for truth in TRUTHS for decision in DECISIONS[track]}


def check_costs(track: int | None = None) -> None:
    """Raise if COSTS is missing a pair or still has a None in it."""
    track = config.require_track() if track is None else track
    missing = [pair for pair in cost_table_template(track) if pair not in COSTS]
    empty = [pair for pair, cost in COSTS.items() if cost is None]
    if missing or empty:
        raise ValueError(
            f"COSTS in src/decision.py is incomplete (D1.6). Missing: {missing}; still None: {empty}"
        )


# Track 10 -------------------------------------------------------------------
#
# Live decision: two label-free signals, each with an alert and a retrain level.
#   psi        how far the score distribution moved (any direction)
#   flag rate  share of applications above the cutoff (direction: too many alarms)
# A level of None means "never act on this signal".
#
# The levels predict() uses are chosen on the train pool only (months 0-2), with
# no deployment month, labelled or not: see train_levels(). choose_drift_levels()
# and walk_forward() below choose levels by cost on labelled deployment months
# instead; they are kept for the walk-forward row of the D3 comparison notebook.

SIGNALS = (("psi", "alert", "retrain"), ("flag_rate", "flag_alert", "flag_retrain"))

# PSI levels: how many times bigger than the largest shift between two train-pool
# months a shift must be to alert / retrain. PSI grows with the square of a small
# shift, so the PSI levels are these factors squared times the largest train PSI.
SHIFT_ALERT, SHIFT_RETRAIN = 1.5, 2.0
# Flag-rate levels: the false-alarm rate at which to alert / retrain. Retrain on the
# line where monitor.label_check calls a month failing, alert halfway to it from 5%.
FPR_ALERT, FPR_RETRAIN = 0.0625, monitor.FAILING_FPR


def flag_rate_at_fpr(fpr: float, fraud_rate: float, recall: float) -> float:
    """Share of applications flagged when legitimate ones are flagged at `fpr` and fraud at `recall`."""
    return fpr * (1 - fraud_rate) + recall * fraud_rate


def train_levels(scores_by_month: dict, y_valid, valid_month: int = 2) -> dict:
    """The cutoff and the four levels, from the train pool only.

    scores_by_month: {month: the model's scores} for the train-pool months, at least two.
    y_valid: the labels of valid_month, the validation month, which is also the reference.
    These are the only labels used.

    - cutoff: 5% FPR on the validation month.
    - flag-rate levels: the flag rate to expect if the false-alarm rate reached
      FPR_ALERT / FPR_RETRAIN, at the validation month's fraud rate and recall.
    - PSI levels: SHIFT_ALERT² / SHIFT_RETRAIN² times the largest PSI between two
      train-pool months, so a shift 1.5 / 2 times bigger than any seen in training.
      Months 0-1 are the model's own training months. A model fit on month 0 alone
      and scored on month 2 out of time moves by no more (PSI 0.002 for XGBoost,
      against 0.006 between months 0 and 1), so in-sample scores don't understate it.
    """
    if len(scores_by_month) < 2:
        raise ValueError("train_levels needs the scores of at least two train-pool months")
    y_valid = np.asarray(y_valid)
    ref = np.asarray(scores_by_month[valid_month])
    threshold = float(metrics.threshold_at_fpr(y_valid, ref, 0.05))
    recall = float(np.mean(ref[y_valid == 1] >= threshold))
    fraud_rate = float(y_valid.mean())
    train_psi = max(monitor.psi(scores_by_month[a], scores_by_month[b])
                    for a in scores_by_month for b in scores_by_month if a != b)
    return {"threshold": threshold, "base_flag_rate": monitor.flag_rate(ref, threshold),
            "alert": SHIFT_ALERT ** 2 * train_psi, "retrain": SHIFT_RETRAIN ** 2 * train_psi,
            "flag_alert": flag_rate_at_fpr(FPR_ALERT, fraud_rate, recall),
            "flag_retrain": flag_rate_at_fpr(FPR_RETRAIN, fraud_rate, recall),
            "chosen_on": f"months {min(scores_by_month)}-{max(scores_by_month)} (train pool); "
                         f"labels of month {valid_month} only",
            "train_max_psi": train_psi, "valid_recall": recall, "valid_fraud_rate": fraud_rate}


PSI_BACKSTOP = {"alert": 0.10, "retrain": 0.25}   # rule of thumb: 0.1 moderate, 0.25 large shift


def default_levels(base_flag_rate: float) -> dict:
    """Levels to use before any month has labels: the PSI rule of thumb
    and 25% / 50% more alarms than on validation."""
    return {**PSI_BACKSTOP,
            "flag_alert": 1.25 * base_flag_rate, "flag_retrain": 1.50 * base_flag_rate}


def decide(psi: float, flag_rate: float, levels: dict) -> str:
    """keep / alert / retrain from the two live signals. Either signal can trigger."""
    values = {"psi": psi, "flag_rate": flag_rate}

    def over(signal, key):
        level = levels.get(key)
        return level is not None and values[signal] >= level

    if any(over(sig, r) for sig, _, r in SIGNALS):
        return "retrain"
    if any(over(sig, a) for sig, a, _ in SIGNALS):
        return "alert"
    return "keep"


def _candidates(values):
    """Levels worth trying for one signal: act on every month (0), halfway
    between neighbouring observed values, or never (None). Halfway points keep
    a level from sitting exactly on one month's value."""
    v = sorted(set(float(x) for x in values))
    return [0.0] + [(a + b) / 2 for a, b in zip(v, v[1:])] + [None]


def _pairs(values):
    """(alert, retrain) pairs with alert <= retrain, least sensitive first, so
    that ties go to the rule that acts less."""
    c = _candidates(values)[::-1]
    key = lambda x: float("inf") if x is None else x
    return [(a, r) for r in c for a in c if key(a) <= key(r)]


def total_cost(signals_by_month, failing_by_month, levels):
    total = 0
    for m, (p, f) in signals_by_month.items():
        truth = "fraud" if failing_by_month[m] else "legit"
        total += COSTS[(truth, decide(p, f, levels))]
    return total


def choose_drift_levels(signals_by_month, failing_by_month):
    """Pick the four levels with the lowest total COSTS.

    signals_by_month: {month: (psi, flag_rate)}, label-free.
    failing_by_month: {month: bool}, from monitor.label_check on labelled months.
    """
    psi_pairs = _pairs([p for p, _ in signals_by_month.values()])
    flag_pairs = _pairs([f for _, f in signals_by_month.values()])
    best = None
    for pa, pr in psi_pairs:
        for fa, fr in flag_pairs:
            levels = {"alert": pa, "retrain": pr, "flag_alert": fa, "flag_retrain": fr}
            cost = total_cost(signals_by_month, failing_by_month, levels)
            if best is None or cost < best[0]:
                best = (cost, levels)
    cost, levels = best
    # A signal that never mattered on these months comes out as None. Keep the
    # PSI rule of thumb as a backstop (e.g. for scores drifting down) whenever
    # it costs nothing on the labelled months.
    for key, value in PSI_BACKSTOP.items():
        trial = {**levels, key: value}
        if levels[key] is None and _ordered(trial) and total_cost(signals_by_month, failing_by_month, trial) == cost:
            levels = trial
    return levels


def _ordered(levels):
    key = lambda x: float("inf") if x is None else x
    return key(levels["alert"]) <= key(levels["retrain"]) and key(levels["flag_alert"]) <= key(levels["flag_retrain"])


def walk_forward(signals_by_month, failing_by_month, base_flag_rate, label_lag=1):
    """Honest estimate of how the rule does on months it has not seen.

    Each month m is decided with levels chosen only on months whose labels
    have arrived by then (months <= m - label_lag). With none yet, the
    default levels are used. Returns one row per month.
    """
    rows = []
    for m in sorted(signals_by_month):
        known = [k for k in signals_by_month if k <= m - label_lag]
        if known:
            levels = choose_drift_levels({k: signals_by_month[k] for k in known},
                                         {k: failing_by_month[k] for k in known})
            source = f"chosen on months {min(known)}-{max(known)}"
        else:
            levels, source = default_levels(base_flag_rate), "defaults (no labels yet)"
        p, f = signals_by_month[m]
        d = decide(p, f, levels)
        truth = "fraud" if failing_by_month[m] else "legit"
        rows.append({"month": m, "psi": p, "flag_rate": f, "decision": d,
                     "failing": failing_by_month[m], "cost": COSTS[(truth, d)], "levels": source})
    return rows


def calibrate(model, months, train_months=(0, 1, 2)):
    """Everything predict() needs in thresholds.json, for any fitted model, from the
    train pool only: train_levels() on the model's scores of months 0-2, with month 2
    (validation) as the reference. No deployment month is read.
    The demo uses it to compare models without a thresholds file for each.
    """
    valid_month = max(train_months)
    scores = {m: monitor.score(model, months[m]) for m in train_months}
    return train_levels(scores, months[valid_month]["fraud_bool"], valid_month)


def choose_thresholds(model, months, model_name=""):
    """Track 10: calibrate() the deployed model and save the result to
    models/thresholds.json, which predict() reads. months: {month: DataFrame},
    of which only the train-pool months 0-2 are used."""
    result = {"model": model_name, **calibrate(model, months)} if model_name else calibrate(model, months)
    with open(config.MODELS_DIR / "thresholds.json", "w") as f:
        json.dump(result, f, indent=1)
    return result
