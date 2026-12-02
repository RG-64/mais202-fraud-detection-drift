# Final Results and Demo (Deliverable 3)

Team: 8
Track: 10 (Model Drift)

## 1. Decision Layer

Our final fraud model is XGBoost (`models/xgboost.joblib`). It beat both the logistic regression and the decision tree from D2 and gets 54.9% recall at 5% FPR on month 2. Every application above a score of 0.0357 is flagged. That cutoff is the one that flags 5% of legitimate applications in month 2.

The decision layer runs once a month and outputs keep, alert or retrain. It doesn't need labels, which matters because labels show up about a month late. It watches two signals:

- **PSI** of this month's scores against the reference month (month 2), i.e. how much the score distribution has moved.
- **Flag rate**, the share of applications above the cutoff. On validation this was 5.4%.

Levels, all set on months 0 to 2 only:

| Decision | PSI at or above | Flag rate at or above |
|---|---|---|
| Alert | 0.0143 | 6.7% |
| Retrain | 0.0255 | 7.9% |

Either signal can trigger an action, and retrain wins if both fire. We set the PSI levels at 1.5x and 2x (squared) the biggest shift we saw between any two training months. The flag-rate levels are the flag rates we'd expect if the false-alarm rate climbed to 6.25% and 7.5%. We call a month "failing" if its false-alarm rate goes over 7.5% or its recall falls more than 5 points below validation. We picked these levels instead of the pure cost-minimizing ones because with only three labelled months, cost alone tends to fire on almost everything. We also tried a walk-forward version that re-picks the levels each month as labels arrive (row 4b below).

## 2. In Plain Words

Once a month, check two things: how far the model's scores have shifted from month 2, and what share of applications got flagged.

- **Keep:** both numbers are normal. Do nothing.
- **Alert:** the flag rate is above 6.7% or the shift is above 0.014. An analyst looks at the month and checks whether the extra flags are real fraud or just noise. No retrain yet.
- **Retrain:** the flag rate is above 7.9% or the shift is above 0.026. Retrain the model with the same settings on every month that has labels, make the current month the new reference, and reset the cutoff so it flags the same share as before.

## 3. Comparison on the Test Set

Test set = months 3 to 7, run once. Costs come from our D1 table: $114,000 for a failing month we keep, $57,500 for a failing month we only alert on, $2,000 for a retrain, $500 for a false alert.

| System | Recall at 5% FPR | False positives | Failing months | Total cost |
|---|---|---|---|---|
| Do nothing (all legitimate) | 0.0% | 0 | 5 | $570,000 |
| Existing rule | none on Track 10 | | | |
| Main model, fixed D2 cutoff | 54.9% | 44,451 | 2 | **$228,000** |
| Full decision layer | 55.6% | 29,821 | 4 | $231,000 |
| Decision layer, walk-forward | 55.7% | 29,119 | 4 | $234,000 |

The model by itself cuts expected cost by about 60% compared with doing nothing. Honestly, though, the decision layer didn't beat just leaving the D2 model alone. It caught the drift in month 3 (flag rate 9.1%) and retrained, which cost only $2,000 and cut false positives by about a third over the five months. The catch is that the retrained model's new cutoff caught less fraud: recall at the cutoff dropped from about 58% to about 46%, so months 5 to 7 started counting as failing. The monitor alerted in months 5 and 7 but missed month 6, and that one miss cost $114k. We think the main problem is that three months of history is very little to tune levels on. The other problem is how we reset the cutoff after a retrain. Matching the flag share protects analyst workload, but it gives up recall.

## 4. Demo

Run `python app.py` locally and open the address it prints, or run `import app; app.demo.launch(share=True)` from a Colab cell to get a temporary public link. There's no permanent hosted version.

The demo plays months 0 to 7 as a slideshow. For each month it shows the PSI, the flag rate, the keep/alert/retrain decision and the reason for it. When the monitor says retrain, the model gets retrained right there. You can switch between saved models (XGBoost, logistic regression, logistic regression with splines, decision tree), hit "Compare models" to run them all through the same monitor side by side, and look at a chart comparing fraud and legit applications on any column. Everything is precomputed in `models/demo/`, so it loads fast and never touches the raw data. A recording is in `reports/`.

## 5. README

## 6. Showcase

**Our model catches about 55% of fraudulent applications while flagging only 5% of honest ones, compared with 0% for doing nothing. That cuts the expected cost over five months from $570k to $228k.**

## 7. Mentor Notes

Most of the last mentor session was about our false positives. Our mentor suggested splitting the model's mistakes into two groups. The first group is the "easy" false positives that land right next to the threshold. The second group is the ones scored well above it, which the model is confidently wrong about. The idea was to then train a second step on our past results, so it could learn how each kind of false positive comes about. He suggested doing that by modelling the boundary between flagged and not-flagged as an explicit function, so the cases near the line could be handled separately instead of everything getting a single cutoff.

We think this is a good direction, and it fits what our error analysis already showed: most false positives cluster in a few groups (e.g. BA housing on Windows, keep-alive off, free email). We didn't have time to implement it before the deadline. The closest thing we tried was the logistic regression with splines model, which lets the boundary bend as a smooth function of each feature. But we never split errors by distance to the threshold or trained anything specifically on the near-threshold cases. It's the first thing we'd add next, together with a better way to reset the cutoff after a retrain.
