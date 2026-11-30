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


def choose_thresholds(y_true, scores, amounts=None, psi_by_month=None, failing_by_month=None):
    """Track 10: the 5% FPR score cutoff, plus the PSI levels for alert and retrain.

    Returns {"threshold": ..., "alert": ..., "retrain": ...} and saves it to
    models/thresholds.json, which predict() reads.
    """
    threshold = metrics.threshold_at_fpr(y_true, scores, 0.05)
    hi = max(psi_by_month.values()) * 1.2 or 0.3
    levels = choose_drift_levels(
        psi_by_month, failing_by_month,
        alert_grid=np.linspace(0, hi, 60),
        retrain_grid=np.linspace(0, hi, 60),
    )
    result = {"threshold": float(threshold), **levels}
    with open(config.MODELS_DIR / "thresholds.json", "w") as f:
        json.dump(result, f)
    return result

def choose_drift_levels(psi_by_month, failing_by_month, alert_grid, retrain_grid):
    """Pick (alert, retrain) PSI levels with the lowest total COSTS."""
    best = None
    for a in alert_grid:
        for r in retrain_grid:
            if r < a:
                continue
            total = 0
            for m, p in psi_by_month.items():
                decision = "retrain" if p >= r else "alert" if p >= a else "keep"
                truth = "fraud" if failing_by_month[m] else "legit"
                total += COSTS[(truth, decision)]
            if best is None or total < best[0]:
                best = (total, a, r)
    return {"alert": best[1], "retrain": best[2]}