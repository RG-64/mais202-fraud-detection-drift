# MAIS 202 Fall 2026 final project template

One repository per team, created from this template. It holds the data
loaders and fixed test split for every track, the stubs you fill in for each
deliverable, the tests that check your metric, a demo app that runs on day
one, and the report templates. Nothing here needs to be pulled again later:
everything for D1, D2 and D3 is already in place.

Template version: the `VERSION` file, printed by every notebook's setup cell;
the changelog is at the bottom of this file.

## Start here

1. **One person.** Click *Use this template* on GitHub, name the repository
   after your team, and invite your teammates, your TPM, Ben and Pierre as
   collaborators (usernames are on Slack). Then set `TRACK` in `config.py`
   to your track number and push. One team, one repository.
2. **Everyone.** Create a GitHub token and a Kaggle API token, and put them
   in Colab Secrets as `GITHUB_TOKEN`, `KAGGLE_USERNAME` and `KAGGLE_KEY`.
   Secrets belong to your Google account, so each teammate does this once.
   Track 6 (Phishing links) doesn't need the Kaggle ones. Never paste a
   token into a notebook cell.
3. **Everyone.** In Colab, File → Open notebook → GitHub tab → paste your
   repository URL → `notebooks/00_getting_started.ipynb`, and run it. About
   an hour. You come out of it with your first commit.
4. **Everyone.** Open your track's starter, `notebooks/starter_track<NN>_*.ipynb`,
   and run it top to bottom. It downloads the data, loads it, shows the
   basic numbers and hands you the fixed test split. The `TODO D1.x` cells
   mark where your work begins.

## What's where

```
config.py            TRACK (set it), SEED, paths. Nothing else to change.
notebooks/           00_getting_started, one starter per track, and your own notebooks
src/data.py          download, load and the fixed test split, every track  (provided; don't edit)
src/split.py         your validation split (D1.2), one function every teammate imports
src/features.py      your features (D1.4); one worked example is there
src/metrics.py       your track's metric (D1.5); stubs with the full definition in each docstring
src/models.py        the trivial baseline (provided); your models (D2.1, D2.2)
src/decision.py      the cost table format (provided); your costs (D1.6) and thresholds (D3.1)
src/predict.py       the predict() contract (provided); your wiring (D2.6)
app.py               the Gradio demo; runs on a placeholder until predict() works
tests/               test_metrics.py (your metric), test_leakage.py (the split), test_predict.py (the contract)
tests/fixtures/      tiny synthetic files the tests run on; no real data
experiments/log.csv  one row per model you train, starting with the baseline
reports/             the three report templates, with the headings already in
models/              small saved weights and thresholds only
data/                ignored by Git; filled by the loaders
TEAM.md              one line per teammate, added as each person's first commit
```

Code goes in `src/` as functions, one notebook per person in `notebooks/`.
The reason is Git: `.py` files merge line by line, `.ipynb` files don't.
Save notebooks with File → Save a copy in GitHub; push `src/` changes with
`git` from a cell (the getting-started notebook shows the commands).

## Where each deliverable's work goes

| Deliverable | Code | Report |
|---|---|---|
| D1 Project Proposal | `src/split.py`, with `tests/test_leakage.py` green; `src/features.py`; `src/metrics.py` with the tests green; costs in `src/decision.py` | `reports/Project Proposal.md` → export to `.pdf` |
| D2 Preliminary Results | `src/models.py`; `predict()` in `src/predict.py`; rows in `experiments/log.csv` | `reports/Preliminary Results.md` → `.pdf` |
| D3 Final Results and Demo | thresholds in `src/decision.py`; `app.py` showing your system; a clean README (this file, rewritten for your project) | `reports/Final Results.md` → `.pdf` |

## What changes at each stage

| File | D1 | D2 | D3 | After that |
|---|---|---|---|---|
| `config.py` | set `TRACK` once | | | never |
| `src/data.py` | | | | never (provided) |
| `src/split.py` | write `make_validation_split` (D1.2) | | | frozen: changing the split voids every number reported so far |
| `src/features.py` | three features (D1.4) | add what the models need | | |
| `src/metrics.py` | the metric, tests green (D1.5) | | | frozen after D1 |
| `src/decision.py` | the costs (D1.6) | | `choose_thresholds` (D3.1) | |
| `src/models.py` | | baseline and main model (D2.1, D2.2) | | |
| `src/predict.py` | | wire the model (D2.6) | wire the thresholds (D3.1) | |
| `models/` | | save small weights | save `thresholds.json` | |
| `experiments/log.csv` | baseline row (optional) | one row per run | | |
| `app.py` | | | title and examples (D3.4) | |
| `reports/` | Project Proposal | Preliminary Results | Final Results | |
| `README.md` | | | rewrite for your project (D3.5) | |
| `notebooks/` | exploration plots, in your own notebook | training runs | the final comparison | |

"Frozen" means the number it produces is being compared across
deliverables. If one of those has to change, say so in the next report and
re-report the earlier numbers under the new version.

## Writing the report

The `.md` files in `reports/` are outlines: the headings, and one line on
what goes under each. Write the report wherever your team writes
(Google Docs is fine), keep the headings, export it as PDF, and put the PDF
in `reports/` with the exact name the deliverable asks for. The easiest way
to get a PDF into the repository is GitHub's web interface: open the
`reports/` folder, *Add file → Upload files*, commit. Plot images go in
`reports/figures/` so they're in the repository with the report.

`experiments/log.csv` is one row per model you train. The header is the
format; the first row to add is the trivial baseline on your validation
set, for example:

```
2026-11-10,amira,always_legitimate,-,valid,recall_at_fpr_0.01,0.0,baseline from src/models.py
```

## Running the tests

```
pytest -q
```

from the repository root, or `!python -m pytest -q` in a Colab cell after
the setup cell. GitHub Actions runs the same command on every push; the
result shows as a tick or a cross next to the commit.

What the result means:

- **Everything skipped**: `TRACK` is still `None` in `config.py`.
- **Metric tests fail**: expected until D1.5 is done. The message names the
  function to write and the case that fails. `pytest -q tests/test_metrics.py`
  runs only those.
- **`test_predict.py` skipped** with "not wired yet (D2.6)": expected until
  your model is in `predict()`.
- **`test_validation_split_does_not_leak` skipped**: expected until
  `src/split.py` is written. Green means D1.2's checks pass.
- **The other leakage tests fail**: tell your TPM; those check the provided split.

A red cross on a commit doesn't block anything. It's information.

## Files not to edit

`src/data.py`, everything in `tests/` (except tests you add yourself),
`.github/workflows/tests.yml`, `VERSION`, and `config.py` beyond the `TRACK`
line. The same copies sit in all eight team repositories. If one has a bug,
the staff fix it once and push the fix to every repository as a commit
called "Template fix <date>"; `git pull` (the setup cell does it) and you
have it. An edit of your own to one of these files would be overwritten by
that push, which is the reason not to make one. If you think a file is
wrong, tell your TPM, with the input and the output you got.

A fixed starter notebook replaces the original only. Your own copies aren't
touched, so the announcement will say which cell to update in them.

## The demo

```
import app
app.demo.launch(share=True)
```

in a Colab cell, after the setup cell, gives a public link that lasts as long
as the session. Before D2.6 it shows a placeholder decision; once
`predict()` returns the contract it shows your system, with no change to
`app.py`. For D3.4, edit the title and examples at the top of `app.py`.

## FAQ

**"Colab Secret X is missing or not shared with this notebook."** Open the
key icon in the left sidebar. Either the secret isn't there, or its
*Notebook access* switch is off for this notebook.

**Kaggle download fails with 401 or 403.** The username or key is wrong, or
the Kaggle account isn't verified (Kaggle → Settings → verify with a phone
number). Regenerate the key, update the secret, restart the runtime.

**`git push` is rejected.** Someone pushed first. `git pull`, then push
again. If the pull reports a conflict in a notebook, you have two people
editing the same `.ipynb`; keep one copy and rename the other.

**The session ran out of memory.** Don't rerun the same cell. Load fewer
columns, use the `nrows=` argument on the loader for exploration, or work
on `df.sample(...)`. The getting-started notebook's section 3 has the
pattern.

**A token got committed.** Revoke it first (GitHub token settings, or
Kaggle → Settings → Expire API token), make a new one, update the secret.
Only then fix the notebook; removing the cell doesn't remove it from the
history. Don't count on GitHub revoking it for you: that only happens in
public repositories.

## Changelog

- `2026-11-06`: first release.
