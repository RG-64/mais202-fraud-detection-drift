# Is the fraud model going stale?

MAIS 202, Fall 2026, Team 8, Track 10 ("Noticing when a fraud model goes stale").

A bank scores account applications with a fraud model trained on the past. Months
later the applicants have changed, but the fraud labels arrive too late to show it.
This project watches a deployed model **without labels** and decides, each month,
whether to **keep** it, raise an **alert**, or **retrain** it.

- **Data:** the Bank Account Fraud dataset (BAF, NeurIPS 2022, `Base.csv`): 1M
  applications over 8 months, about 1% fraud.
- **Model:** XGBoost, trained on months 0-1. Month 2 is the validation month and
  sets the cutoff that flags 5% of legitimate applications.
- **Monitor:** two label-free signals each month: the **PSI** (population
  stability index) of the model's scores against month 2, and the **flag rate**
  (the share of applications over the cutoff). Each has an alert level and a
  retrain level, chosen on months 0-2 only. On retrain, the model is refit on
  every month whose labels have arrived (labels come one month late). The cutoff
  is reset every month on the newest labelled month: 5% false alarms on month
  m-1. Per-feature PSI against the reference month says which inputs moved.
- **Test:** months 3-7, scored month by month as if deployed.

## Results on the test months (3-7)

| System | Recall at 5% FPR | FPR at the live cutoff | False positives | Cost |
|---|---|---|---|---|
| Do nothing (all legitimate) | 0.000 | 0.0% | 0 | $570,000 |
| XGBoost, frozen D2 cutoff | 0.549 | 7.5% | 44,451 | $228,000 |
| **XGBoost + monitor (our system)** | **0.556** | **5.0%** | **29,821** | $231,000 |

The model's ranking held up (recall at 5% FPR was 0.549 on validation too). The
frozen cutoff did not: the false-alarm rate drifted up to 9% in months 3-4. The
monitor caught that in month 3, retrained once and brought false alarms back to
the 5% budget, a third fewer than the frozen model. Under our cost table it costs
about the same, because the cutoff reset after the retrain is too strict for
months 5-7. The full analysis is in
[`notebooks/track10_d3_test_comparison.ipynb`](notebooks/track10_d3_test_comparison.ipynb)
and the numbers are in [`reports/d3_test_comparison.csv`](reports/d3_test_comparison.csv).
A screen recording of the demo is in [`reports/`](reports/).

**Since then: the cutoff follows the labels.** The table above keeps one cutoff
until the next retrain. Resetting it every month to 5% false alarms on the
previous month (whose labels have just arrived) fixes the too-strict months:

| XGBoost + monitor, months 3-7 | Fraud caught at the cutoff | False alarms | Months failing (FPR > 7.5% or recall down 5 pts) |
|---|---|---|---|
| One cutoff until the next retrain | 52.9% | 4.7% | 4 (3, 5, 6, 7) |
| **Cutoff reset on month m-1 labels** | **55.6%** | **5.3%** | **2 (3, 5)** |

Same decisions (retrain after month 3, alerts in months 5 and 7). Fraud caught
equals the best possible at 5% false alarms with hindsight (55.6%). The cost of a
one-month lag: a sudden shift is followed, not anticipated (month 5 drops to 3.0%
false alarms, then month 6 overshoots to 6.0%).

---

## Run it from a fresh Colab session

About 10 minutes. You need a Google account, a Kaggle account (for the data), and
read access to this GitHub repository.

### Before you start: three Colab Secrets

In Colab, open the **key icon** in the left sidebar and add these. For each one,
switch **Notebook access** on.

| Secret | Where to get it | Needed for |
|---|---|---|
| `GITHUB_TOKEN` | GitHub → Settings → Developer settings → Personal access tokens → Fine-grained token with read access to `RG-64/mais202-alert-ranking` (Contents: read-only) | cloning, while the repository is private. Skip it if the repository is public. |
| `KAGGLE_USERNAME` | your Kaggle username | downloading the data |
| `KAGGLE_KEY` | Kaggle → Settings → API → *Create New Token*. The downloaded `kaggle.json` contains the key. | downloading the data |

Never paste a token into a notebook cell.

### Cell 1: get the code and the packages (about 1 minute)

Open a new notebook (File → New notebook) and run:

```python
import os, subprocess, sys
from google.colab import userdata

REPO = "RG-64/mais202-alert-ranking"
HERE = "/content/mais202-alert-ranking"

try:
    url = f"https://{userdata.get('GITHUB_TOKEN')}@github.com/{REPO}.git"
except Exception:
    url = f"https://github.com/{REPO}.git"          # no token: works if the repository is public

if not os.path.isdir(HERE):
    subprocess.run(["git", "clone", "--quiet", url, HERE], check=True)
os.chdir(HERE)
sys.path.insert(0, HERE)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print("ready:", os.getcwd())
```

`requirements.txt` pins `scikit-learn==1.6.1`, the version the saved models were
made with. If pip asks you to restart the runtime, do Runtime → Restart session
and run Cell 1 again.

### Cell 2: download the data (a few minutes, first time only)

```python
for name in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
    os.environ[name] = userdata.get(name)

from src import data
pool, deployment = data.load_track10()
print(f"train pool (months 0-2): {len(pool):,} applications")
for month, batch in deployment.items():
    print(f"month {month}: {len(batch):,} applications, {batch['fraud_bool'].mean():.2%} fraud")
```

This downloads the BAF dataset from Kaggle
([`sgpjesus/bank-account-fraud-dataset-neurips-2022`](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022))
and copies `Base.csv` to `data/baf/`. The train pool has 397,039 applications.

### Cell 3: run the system and the tests

```python
from src.predict import predict

for month in range(8):
    out = predict(month)
    print(f"month {month}: {out['decision']:8s} {out['reasons'][0]}")

!python -m pytest -q
```

`predict(month)` scores that month's applications with the deployed model and
returns `{"score": PSI, "decision": "keep" | "alert" | "retrain", "reasons": [...]}`,
plus the flag rate, the cutoff and the per-feature PSI.
With the saved model (never retrained here), months 0-2 say `keep` and month 3
says `retrain` (flag rate 9.1%, retrain level 7.9%). The tests end with
`19 passed, 40 skipped`. The skipped ones are for other tracks.

### Cell 4: open the demo

```python
import app
app.demo.launch(share=True)
```

Click the `https://….gradio.live` link it prints. The link lasts as long as the
Colab session.

The demo reads its precomputed runs from `models/demo/`, so it also works without
Cell 2: Cells 1 and 4 are enough to see it.

**Things to try in the demo:**

- **Process the months yourself (Monitor page).** It opens on month 2
  (validation). Each click on **Process month m** scores the next month and
  shows the decision, the two drift signals against their levels, the cutoff
  (reset on last month's labels), and how last month went now that its labels
  are in. When the decision is retrain, the button becomes **Retrain**. The
  month buttons jump back to any month already processed.
- **Drift signals** (no labels) and **Performance** (labels, a month late) are
  charted separately.
- **Input drift** ranks the inputs by how far they drifted from the reference
  month (per-feature PSI). The tick on each bar is the most that input moved
  between training months. Click an input to compare its distribution in the
  reference month and this month.
- **Pick another model** (logistic regression, splines, decision tree) to run it
  through the same monitor, or open **Compare models** to see them side by side.
- **Replay page** (navbar, or `/replay`): the same run played as a slideshow
  over months 0-7, then a slider. Handy for a quick demo.

---

## Reproduce the results (optional, about an hour)

The saved models, thresholds and demo runs are committed, so you don't need to
redo any of this to run the demo. To rebuild them from the data:

1. **Train the models.** Open
   [`notebooks/starter_track10_George_stale_model.ipynb`](https://colab.research.google.com/github/RG-64/mais202-alert-ranking/blob/main/notebooks/starter_track10_George_stale_model.ipynb)
   in Colab. If the repository is private, Colab asks you to authorize GitHub. In
   section 2, set `USE_DRIVE = False`, unless you want the data cached in your
   Google Drive. Then Runtime → Run all. Sections 10-15 train and compare the
   logistic regression, decision tree, random forest, XGBoost and spline logistic
   regression on months 0-1, with month 2 as validation. Sections 16-17 show the
   drift and the retraining strategies. "Save the models (D2.6)" writes the
   `.joblib` files to `models/`. The last cell pushes to GitHub. Without write
   access it fails, which is fine.
2. **Choose the thresholds** for the deployed model. This uses months 0-2 only:

   ```python
   from src import data, decision, models
   pool, _ = data.load_track10()
   months = {m: pool[pool["month"] == m].reset_index(drop=True) for m in (0, 1, 2)}
   decision.choose_thresholds(models.load_saved("xgboost"), months, "xgboost")   # writes models/thresholds.json
   ```

3. **Recompute the demo's runs:** `!python app.py --precompute --force` (it needs
   `data/baf/Base.csv`). This writes `models/demo/`.
4. **Run the test comparison.** Open
   [`notebooks/track10_d3_test_comparison.ipynb`](https://colab.research.google.com/github/RG-64/mais202-alert-ranking/blob/main/notebooks/track10_d3_test_comparison.ipynb),
   set `USE_DRIVE = False` in the setup cell and Run all. It writes
   `reports/d3_test_comparison.csv` and `reports/d3_test_per_month.csv`.

With the committed models, steps 2 and 3 reproduce the committed
`thresholds.json` and `models/demo/` exactly. Retraining in step 1 can shift the
numbers slightly.

## Running on a laptop instead

Python 3.11 or later, from the repository root:

```bash
pip install -r requirements.txt
export KAGGLE_USERNAME=... KAGGLE_KEY=...      # only to download the data
python app.py                                   # the demo; open the address it prints
python -m pytest -q
```

Use `scikit-learn==1.6.1` (pinned) or the saved models won't load.

## What's where

```
app.py               the Gradio demo; `python app.py --precompute` rebuilds models/demo/
config.py            TRACK = 10, SEED = 42, paths
src/data.py          download and load BAF; months 0-2 = train pool, 3-7 = deployment/test
src/split.py         validation split: train = months 0-1, validation = month 2
src/features.py      features fed to every model
src/models.py        model training (logistic regression, tree search) and loading saved models
src/metrics.py       the track metric: recall at 5% false-positive rate
src/monitor.py       PSI, flag rate, and the lagging label check
src/decision.py      cost table, alert and retrain levels (choose_thresholds), and decide()
src/predict.py       predict(month): the deployed model + monitor; MODEL_FILE = xgboost.joblib
models/              saved models, thresholds.json, and demo/ (the demo's precomputed runs); see models/README.md
notebooks/           training (starter_track10_George_stale_model), the D3 test run (track10_d3_test_comparison)
experiments/log.csv  one row per model trained
reports/             proposal, preliminary and final reports, result CSVs, figures, demo recording
tests/               metric, leakage and predict() contract tests, on small synthetic fixtures
data/                not committed; filled by Cell 2
```

## Troubleshooting

- **"SecretNotFoundError" or "Notebook access" error.** The secret is missing, or
  its Notebook access switch is off. Open the key icon and check.
- **`git clone` fails with "Repository not found".** The repository is private and
  `GITHUB_TOKEN` is missing, expired, or doesn't cover this repository.
- **Kaggle download fails with 401 or 403.** Wrong username or key, or the Kaggle
  account isn't phone-verified yet. Make a new token, update the secret, rerun
  Cell 2.
- **`joblib.load` fails or warns about versions.** scikit-learn isn't 1.6.1.
  Rerun Cell 1, and restart the session if pip asks you to.
- **`FileNotFoundError: Base.csv isn't in data/baf/`.** `predict()` and
  `--precompute` need the data. Run Cell 2 first.
- **The demo prints a warning about an out-of-date run.** A model or
  `thresholds.json` changed after `models/demo/` was written. Run
  `!python app.py --precompute`.
- **Out of memory.** Restart the session and run only the cells you need. A free
  Colab session loads `Base.csv` comfortably, but keeping several trained models
  and copies of the data in memory adds up.

## Team

Abdullah Wassal, George Rayal and Jacob Flancman. See [`TEAM.md`](TEAM.md).
