# models/

The saved models and thresholds that `predict()` and the demo use. Keep
everything here small: GitHub refuses files over 100 MB.

| File | What it is |
|---|---|
| `logreg.joblib` | the logistic regression baseline (D2.1), from `train_logreg()` in `src/models.py` |
| `decision_tree.joblib` | the main model (D2.2), the best tree from `tune_tree()`: `min_samples_leaf=200`, `max_leaf_nodes=256` |
| `thresholds.json` | the tree's 5% FPR threshold on month 2, and the alert and retrain levels `predict()` uses |
| `timelines/<model>.json` | the demo's saved run for each model: every month's decision, the retrains, and the levels used. Made by `python app.py --precompute` |

The demo (`app.py`) reads `timelines/` so its page starts without simulating anything.
Each file stores a fingerprint of its model file, `thresholds.json` and the monitor code in
`src/`. If one of those changes, the app redoes that run on first use (about a minute).
So after retraining a model or changing the monitor, run `python app.py --precompute` and
commit `timelines/` along with the model.

Both models are sklearn pipelines (preprocessing and model together), trained
on months 0 and 1 and saved with `joblib.dump` in the "Save the models (D2.6)"
cells of `notebooks/starter_track10_George_stale_model.ipynb`. To update them,
rerun those cells and push.

`predict(month)` loads the tree and `thresholds.json` once, scores that month's
applications and returns the share above the threshold (5% on month 2):
keep below `alert`, alert from `alert`, retrain from `retrain`. The levels are
placeholders until D3.1 sets them from the cost table.

They were saved with scikit-learn 1.6.1 (Colab's version), which `requirements.txt` pins.
A joblib file only loads reliably with the same scikit-learn version, so if `joblib.load` fails, check the version
first.
