# models/

The saved models and thresholds that `predict()` and the demo use. Keep
everything here small: GitHub refuses files over 100 MB.

| File | What it is |
|---|---|
| `logreg.joblib` | the logistic regression baseline (D2.1), from `train_logreg()` in `src/models.py` |
| `decision_tree.joblib` | the main model (D2.2), the best tree from `tune_tree()`: `min_samples_leaf=200`, `max_leaf_nodes=256` |
| `logreg_splines.joblib` | logistic regression on spline curves of each continuous column, `C=1.0` |
| `xgboost.joblib` | **the deployed model** (`MODEL_FILE` in `src/predict.py`): `max_depth=3`, 365 trees, `lr=0.05` |
| `thresholds.json` | XGBoost's 5% FPR cutoff on month 2, and the alert and retrain levels `predict()` uses, chosen on months 0-2 only by `decision.choose_thresholds()` |
| `demo/<model>.json` | the demo's saved run for each model: every month's decision, the retrains, and the levels used |
| `demo/distributions.json` | the bars of the demo's distribution chart, for every column, month and group |

Everything the demo page (`app.py`) draws is read from `demo/`. The page never scores,
retrains or opens Base.csv, so it starts in seconds and runs without the dataset.
`python app.py --precompute` writes the folder (it needs Base.csv). It keeps a run that
still matches its model file, `thresholds.json` and the monitor code in `src/`, and redoes
any other; `--force` redoes them all. After retraining a model or changing the monitor, run
it and commit `demo/` along with the model. If you forget, the page still shows the old run
and prints a warning in the console.

All the models are sklearn pipelines (preprocessing and model together), trained
on months 0 and 1 and saved with `joblib.dump` in the "Save the models (D2.6)"
cells of `notebooks/starter_track10_George_stale_model.ipynb`. To update them,
rerun those cells and push. After changing the deployed model, rerun
`decision.choose_thresholds(model, months, name)` and `python app.py --precompute`.

`predict(month)` loads the deployed model and `thresholds.json` once, scores that
month's applications and computes two signals: the PSI against month 2's scores and the
flag rate (share above the cutoff). Either one can trigger alert or retrain. The levels
use the train pool only: the flag-rate levels are where false alarms would reach 6.25%
(alert) and 7.5% (retrain); the PSI levels are 1.5² and 2² times the largest PSI between
two of months 0-2.

They were saved with scikit-learn 1.6.1 (Colab's version), which `requirements.txt` pins.
A joblib file only loads reliably with the same scikit-learn version, so if `joblib.load` fails, check the version
first.
