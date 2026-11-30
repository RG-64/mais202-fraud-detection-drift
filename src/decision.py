"""The cost of each kind of mistake, and the thresholds that follow from it.

The table format is provided. The numbers are yours (D1.6), and the rules
that turn scores into decisions are yours too (D3.1).
"""

import config
import json
import numpy as np
from src import metrics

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
# The levels are chosen by cost on past months whose labels have arrived
# (monitor.label_check says which of those were failing). The newest month is
# never used to choose its own levels.

SIGNALS = (("psi", "alert", "retrain"), ("flag_rate", "flag_alert", "flag_retrain"))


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


def choose_thresholds(y_true, scores, signals_by_month, failing_by_month):
    """Track 10: the 5% FPR score cutoff, plus the drift levels for alert and retrain.

    y_true, scores: the validation month (labelled), scored by the model.
    signals_by_month, failing_by_month: the labelled deployment months, see
    choose_drift_levels. Saves to models/thresholds.json, which predict() reads.
    """
    threshold = float(metrics.threshold_at_fpr(y_true, scores, 0.05))
    base_flag_rate = float(np.mean(np.asarray(scores) >= threshold))
    levels = choose_drift_levels(signals_by_month, failing_by_month)
    result = {"threshold": threshold, "base_flag_rate": base_flag_rate, **levels}
    with open(config.MODELS_DIR / "thresholds.json", "w") as f:
        json.dump(result, f, indent=1)
    return result


def calibrate(model, months, deployment=(3, 4, 5, 6, 7)):
    """Everything predict() needs in thresholds.json, for any fitted model.

    The same steps as the notebook's calibration cells: the 5% FPR cutoff and
    the normal flag rate on month 2 (validation), then the drift levels chosen
    by cost on the deployment months, once their labels have arrived.
    The demo uses it to compare models without a thresholds file for each.
    """
    from src import monitor

    y_valid = months[2]["fraud_bool"].to_numpy()
    ref = monitor.score(model, months[2])
    threshold = float(metrics.threshold_at_fpr(y_valid, ref, 0.05))
    valid_recall = metrics.recall_at_fpr(y_valid, ref, 0.05)
    signals, failing = {}, {}
    for m in deployment:
        s = monitor.score(model, months[m])
        signals[m] = (monitor.psi(ref, s), monitor.flag_rate(s, threshold))
        failing[m] = monitor.label_check(months[m]["fraud_bool"], s, threshold, valid_recall)["failing"]
    return {"threshold": threshold, "base_flag_rate": monitor.flag_rate(ref, threshold),
            **choose_drift_levels(signals, failing)}
