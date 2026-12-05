"""The demo for Track 10: a month-by-month monitor for a deployed fraud model.

    python app.py                              # local, then open the address it prints
    import app; app.demo.launch(share=True)    # from a Colab cell, gives a public link

Two pages:

- Monitor (/): a live dashboard. It opens on month 2, the validation month, and each click on
  "Process month m" scores the next month with predict(): the decision, the two drift signals
  against their levels, the cutoff (reset every month on the previous month's labels, which
  arrive a month late), last month's results now that its labels are in, and the inputs that
  drifted most from the reference month (per-feature PSI). When the decision is retrain, the
  next click retrains the model on months 0 to m-1 and month m becomes the new reference. The
  month buttons jump back to any month already processed.
- Replay (/replay): the same run played as a slideshow over months 0-7, then a slider.

Neither page scores, retrains or reads Base.csv: everything they draw is read from
models/demo/ (one run per model, plus the distribution chart's bars), which is committed.
That folder is written by

    python app.py --precompute                 # after retraining a model or changing the monitor
    python app.py --precompute --force         # redo every run, even the up-to-date ones
"""

from __future__ import annotations

import functools
import hashlib
import html
import inspect
import json
import time

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.base import clone

import config
from src import decision, features, monitor
from src import models as model_zoo
from src import predict as predict_module
from src.predict import load_model, predict

if config.require_track() != 10:
    raise SystemExit("This demo is written for Track 10.")

MONTHS = list(range(8))
VALID_MONTH = predict_module.VALID_MONTH
FIRST_DEPLOYMENT_MONTH = VALID_MONTH + 1
CACHE_VERSION = "7"   # bump when the simulation below changes, so old runs are redone
MODEL_FILE = getattr(predict_module, "MODEL_FILE", "decision_tree.joblib")
DEFAULT_MODEL = MODEL_FILE.removesuffix(".joblib")
AVAILABLE = [DEFAULT_MODEL] + sorted(p.stem for p in config.MODELS_DIR.glob("*.joblib") if p.stem != DEFAULT_MODEL)
TOP_FEATURES = 8   # bars in the drift chart

# Dark theme, from the dataviz reference palette (dark steps). Status colours always sit next to
# the word they stand for; series colours are the categorical slots, in order.
FONT = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"
INK, TEXT, MUTED, GRID = "#f4f4f5", "#d4d4d8", "#a1a1aa", "#2e2e33"
LINE = "#8b8b94"
# Per decision: (mark on the chart, text on the badge, badge background).
STYLE = {"keep": ("#5a9e68", "#7ee07e", "rgba(12, 163, 12, 0.16)"),
         "alert": ("#c9a04c", "#fdd27a", "rgba(250, 178, 25, 0.16)"),
         "retrain": ("#c25e5e", "#ff9d9d", "rgba(208, 59, 59, 0.20)")}
NEUTRAL = ("#71717a", "#d4d4d8", "rgba(113, 113, 122, 0.2)")
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
REF_COLOR, NOW_COLOR = SERIES[0], SERIES[1]   # distribution chart: reference month vs this month
# Per-feature PSI, rule of thumb: under 0.1 stable, 0.1-0.25 moderate, 0.25 and up large.
PSI_MODERATE, PSI_LARGE = 0.10, 0.25


def month_role(m: int) -> str:
    return {0: "train", 1: "train", 2: "validation"}.get(m, "live")


def label(name: str) -> str:
    return model_zoo.MODEL_LABELS.get(name, name.replace("_", " "))


def color(name: str) -> str:
    return SERIES[AVAILABLE.index(name) % len(SERIES)]


def pretty(col: str) -> str:
    return col.replace("_", " ")


def pct(v, digits=1) -> str:
    return "–" if v is None else f"{v:.{digits}%}"


# ---------------------------------------------------------------------------
# The simulation, run once by --precompute: score each month, retrain when predict() says so
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _default_state() -> dict:
    """What predict() loads: the default model, models/thresholds.json and the applications of every month."""
    return load_model()


@functools.lru_cache(maxsize=None)
def base_model(name: str = DEFAULT_MODEL) -> dict:
    """predict()'s state for one saved model. The default model keeps thresholds.json; any other
    is calibrated the way the notebook does it (decision.calibrate), so all are judged alike."""
    state = _default_state()
    if name == DEFAULT_MODEL:
        return state
    model = model_zoo.load_saved(name)
    shared = {k: v for k, v in state.items() if k not in ("reference_scores", "threshold")}
    return {**shared, "model": model, "decision_tree": model,
            "thresholds": decision.calibrate(model, state["months"])}


def fitted_model(state: dict):
    return state.get("model") if state.get("model") is not None else state["decision_tree"]


def retrain(state: dict, month: int):
    """Refit the same settings on months 0..month-1 (the ones with labels). Month `month` becomes
    the reference that later months' scores and inputs are compared with."""
    months = state["months"]
    fit_rows = pd.concat([months[m] for m in range(month)], ignore_index=True)
    start = time.time()
    model = clone(fitted_model(state)).fit(features.build_features(fit_rows), fit_rows["fraud_bool"])
    new_state = {**state, "model": model, "decision_tree": model, "reference_month": month,
                 "reference_scores": monitor.score(model, months[month])}
    return new_state, {"rows": len(fit_rows), "seconds": round(time.time() - start, 1)}


def at_cutoff(model, rows, cutoff) -> dict:
    """What the cutoff did to the month, with its labels: fraud caught and false alarms."""
    y = rows["fraud_bool"].to_numpy()
    flagged = monitor.score(model, rows) >= cutoff
    return {"caught": float(flagged[y == 1].mean()), "false_alarms": float(flagged[y == 0].mean())}


def _simulate(name: str) -> list[dict]:
    """One record per month: what predict() said, what the cutoff did once the labels came in,
    and the retrain that followed, if any. "frozen_*" is the same monitor never retraining."""
    base = base_model(name)
    state, version, timeline = {**base, "reference_month": VALID_MONTH}, 0, []
    trained_on = "months 0-1"
    for m in MONTHS:
        out = predict(m, model=state)
        frozen = out if version == 0 else predict(m, model=base)
        rows = state["months"][m]
        rec = {"month": m, "decision": out["decision"], "reasons": out["reasons"],
               "psi": float(out["score"]), "flag_rate": float(out["flag_rate"]), "cutoff": float(out["cutoff"]),
               "feature_psi": {k: round(float(v), 4) for k, v in out["feature_psi"].items()},
               "reference_month": state["reference_month"], "trained_on": trained_on, "model_version": version,
               **at_cutoff(fitted_model(state), rows, out["cutoff"]),
               "frozen_decision": frozen["decision"], "frozen_psi": float(frozen["score"]),
               "frozen_flag_rate": float(frozen["flag_rate"]), "retrain": None}
        f = at_cutoff(fitted_model(base), rows, frozen["cutoff"])
        rec.update(frozen_caught=f["caught"], frozen_false_alarms=f["false_alarms"])
        if out["decision"] == "retrain" and m >= FIRST_DEPLOYMENT_MONTH:
            state, info = retrain(state, m)
            version += 1
            trained_on = f"months 0-{m - 1}"
            rec["retrain"] = {"trained_on": trained_on, **info}
        timeline.append(rec)
    return timeline


def training_feature_psi() -> dict:
    """{column: the largest PSI between a training month (0 or 1) and the validation month}:
    how much each input moves when nothing is wrong."""
    months = _default_state()["months"]
    per_month = [monitor.feature_psi(months[VALID_MONTH], months[m]) for m in range(VALID_MONTH)]
    return {c: round(max(p[c] for p in per_month), 4) for c in per_month[0]}


# Everything the page draws is read from here; only `python app.py --precompute` writes it.
DEMO_DIR = config.MODELS_DIR / "demo"
DISTRIBUTIONS_FILE = DEMO_DIR / "distributions.json"
PRECOMPUTE_HINT = "Run <code>python app.py --precompute</code> once (it needs Base.csv in data/baf/), then commit models/demo/."
# What a saved run depends on, besides the model file. Base.csv isn't in the list: it is a fixed public file.
SOURCES = ("models/thresholds.json", "src/predict.py", "src/monitor.py", "src/features.py", "src/decision.py",
           "src/models.py", "src/metrics.py")


def source_key(name: str) -> str:
    """Fingerprint of the model file, thresholds.json and the code that scores and decides. Line endings are
    normalised so that a Windows checkout and a Linux one (Colab) agree on it."""
    h = hashlib.sha256(f"{CACHE_VERSION}|{name}|{DEFAULT_MODEL}".encode())
    for path in [config.MODELS_DIR / f"{name}.joblib"] + [config.ROOT / p for p in SOURCES]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def run_path(name: str):
    return DEMO_DIR / f"{name}.json"


@functools.lru_cache(maxsize=None)
def saved_run(name: str = DEFAULT_MODEL) -> dict:
    """{"key", "thresholds", "training_feature_psi", "timeline"} for one model, from models/demo/<name>.json.
    A run made from an older model or older monitor code is still shown, with a warning in the console."""
    path = run_path(name)
    if not path.exists():
        raise FileNotFoundError(f"no saved run for {name} ({path.relative_to(config.ROOT).as_posix()})")
    run = json.loads(path.read_text(encoding="utf-8"))
    try:
        stale = run.get("key") != source_key(name)
    except OSError:   # the .joblib isn't here: nothing to compare with, the saved run is all there is
        stale = False
    if stale:
        print(f"[demo] models/demo/{name}.json was made from an older {name}.joblib, thresholds.json or monitor "
              "code. Showing it anyway; run `python app.py --precompute` to update it.")
    return run


def timeline_of(name: str = DEFAULT_MODEL) -> list[dict]:
    return saved_run(name)["timeline"]


def thresholds(name: str = DEFAULT_MODEL) -> dict:
    """The validation cutoff and the levels: thresholds.json for the default model, decision.calibrate for the others."""
    return saved_run(name)["thresholds"]


def precompute(force: bool = False):
    """Write everything the page draws to models/demo/: one run per model and the distribution chart's
    bars. A run that still matches its model and the monitor code is kept unless force=True."""
    DEMO_DIR.mkdir(exist_ok=True)
    train_psi = None
    for name in AVAILABLE:
        path, start = run_path(name), time.time()
        key = source_key(name)
        if not force and path.exists() and json.loads(path.read_text(encoding="utf-8")).get("key") == key:
            print(f"{name}: up to date")
            continue
        try:
            train_psi = train_psi or training_feature_psi()
            run = {"key": key, "thresholds": base_model(name)["thresholds"], "training_feature_psi": train_psi,
                   "timeline": _simulate(name)}
        except Exception as e:   # e.g. xgboost not installed on this machine
            print(f"{name}: failed, {type(e).__name__}: {e}")
            continue
        path.write_text(json.dumps(run, indent=1, default=float), encoding="utf-8")
        print(f"{name}: wrote {path.relative_to(config.ROOT).as_posix()} ({time.time() - start:.0f} s)")
    start = time.time()
    DISTRIBUTIONS_FILE.write_text(json.dumps(compute_distributions(), separators=(",", ":")), encoding="utf-8")
    print(f"distributions: wrote {DISTRIBUTIONS_FILE.relative_to(config.ROOT).as_posix()} ({time.time() - start:.0f} s)")


# ---------------------------------------------------------------------------
# Distribution bars, for --precompute
# ---------------------------------------------------------------------------

COLUMNS = [c for c in pd.read_csv(config.ROOT / "tests" / "fixtures" / "baf" / "Base.csv", nrows=0).columns
           if c not in ("fraud_bool", "month")]
COLUMNS = ["customer_age"] + [c for c in COLUMNS if c != "customer_age"]
SENTINEL_MISSING = {"prev_address_months_count", "current_address_months_count", "bank_months_count",
                    "session_length_in_minutes", "device_distinct_emails_8w"}   # -1 means missing
GROUPS = (("legitimate", 0), ("fraud", 1))


def missing_mask(col: str, v: pd.Series) -> pd.Series:
    if col in SENTINEL_MISSING:
        return v == -1
    if col == "intended_balcon_amount":
        return v < 0
    return v.isna()


def compute_distributions() -> dict:
    """Bars for every column, month and group (legitimate / fraud). Each bar is a share of that group's
    non-missing values that month. A column with 12 values or fewer is drawn as categories; any other is
    cut into 30 bins, the same in every month (0.5-99.5th percentile of all months, the rest clipped into
    the end bins), so two months compare bar for bar."""
    months = _default_state()["months"]
    out = {"counts": {str(m): {g: int((months[m]["fraud_bool"] == flag).sum()) for g, flag in GROUPS}
                      for m in MONTHS},
           "columns": {}}
    for col in COLUMNS:
        values = pd.concat([months[m][col] for m in MONTHS])
        present = values[~missing_mask(col, values)]
        entry = {"months": {}}
        if not pd.api.types.is_numeric_dtype(values) or present.nunique() <= 12:
            cats = (sorted(present.unique()) if pd.api.types.is_numeric_dtype(values)
                    else present.value_counts().index.tolist())
            entry.update(kind="categorical", labels=[
                str(int(c)) if isinstance(c, (int, float, np.integer, np.floating)) and float(c).is_integer() else str(c)
                for c in cats])
        else:
            lo, hi = np.percentile(present, [0.5, 99.5])
            edges = np.linspace(lo, hi if hi > lo else lo + 1, 31)
            entry.update(kind="numeric", edges=[float(f"{e:.6g}") for e in edges])
        for m in MONTHS:
            rows, groups = months[m], {}
            for g, flag in GROUPS:
                v = rows.loc[rows["fraud_bool"] == flag, col]
                miss = missing_mask(col, v)
                v, n = v[~miss], max(int((~miss).sum()), 1)
                if entry["kind"] == "categorical":
                    counts = v.value_counts().reindex(cats, fill_value=0).to_numpy()
                else:
                    counts, _ = np.histogram(np.clip(v, lo, hi), bins=edges)
                groups[g] = {"share": [round(float(c) / n, 6) for c in counts],
                             "missing": round(float(miss.mean()) if len(miss) else 0.0, 6)}
            entry["months"][str(m)] = groups
        out["columns"][col] = entry
    return out


@functools.lru_cache(maxsize=1)
def distributions() -> dict:
    if not DISTRIBUTIONS_FILE.exists():
        raise FileNotFoundError(f"{DISTRIBUTIONS_FILE.relative_to(config.ROOT).as_posix()} is missing")
    return json.loads(DISTRIBUTIONS_FILE.read_text(encoding="utf-8"))


def all_applications(col: str, m: int):
    """Shares over every application of month m (legitimate and fraud together), and the share missing."""
    dist = distributions()
    groups, counts = dist["columns"][col]["months"][str(m)], dist["counts"][str(m)]
    weights = {g: counts[g] * (1 - groups[g]["missing"]) for g, _ in GROUPS}
    total = max(sum(weights.values()), 1)
    share = sum(np.array(groups[g]["share"]) * weights[g] for g, _ in GROUPS) / total
    missing = sum(counts[g] * groups[g]["missing"] for g, _ in GROUPS) / max(sum(counts.values()), 1)
    return share, missing


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def view_state(timeline, upto: int, retrained: bool) -> dict:
    """The model and reference in force once month `upto` is processed (after its retrain, if applied)."""
    rec = timeline[upto]
    if retrained and rec["retrain"]:
        return {"version": rec["model_version"] + 1, "trained_on": rec["retrain"]["trained_on"], "reference": upto}
    return {"version": rec["model_version"], "trained_on": rec["trained_on"], "reference": rec["reference_month"]}


def labelled(timeline, upto: int) -> list[dict]:
    """Months whose labels are in by month `upto`: up to the one before (validation has them from the start)."""
    return [r for r in timeline if VALID_MONTH <= r["month"] <= max(VALID_MONTH, upto - 1)]


def zone(value, alert, retrain_level) -> str:
    if retrain_level is not None and value >= retrain_level:
        return "retrain"
    if alert is not None and value >= alert:
        return "alert"
    return "keep"


def dark_layout(fig, height, **kwargs):
    fig.update_layout(
        height=height, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT, size=12),
        hoverlabel=dict(bgcolor="#27272a", bordercolor="#3f3f46", font=dict(family=FONT, size=12, color=INK)),
        **kwargs)


def month_ticks():
    return [f"{m}<br><span style='font-size:10px;color:{MUTED}'>{month_role(m)}</span>" for m in MONTHS]


def empty_figure(text: str, height=330):
    fig = go.Figure()
    fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", text=text, showarrow=False,
                       font=dict(size=13, color=MUTED))
    dark_layout(fig, height, margin=dict(l=8, r=8, t=8, b=8))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def message_html(title: str, body: str) -> str:
    return f'<div class="panel"><b>{title}</b><div>{body}</div></div>'


# ---------------------------------------------------------------------------
# Monitor page: panels
# ---------------------------------------------------------------------------

def level_note(value, alert, retrain_level, fmt) -> str:
    """Where a signal sits against its levels, in words (the colour is never the only cue)."""
    z = zone(value, alert, retrain_level)
    if z == "retrain":
        return f'<span style="color:{STYLE["retrain"][1]}">above retrain level</span> ({retrain_level:{fmt}})'
    if z == "alert":
        return f'<span style="color:{STYLE["alert"][1]}">above alert level</span> ({alert:{fmt}})'
    return "below alert level" + ("" if alert is None else f" ({alert:{fmt}})")


def status_html(timeline, upto: int, retrained: bool, name: str) -> str:
    """The row under the month bar: the decision, this month's label-free signals, last month's results."""
    rec, t = timeline[upto], thresholds(name)
    live = upto >= FIRST_DEPLOYMENT_MONTH
    if live:
        d = rec["decision"]
        sub = ""
        if rec["retrain"]:
            sub = f"retrained on {rec['retrain']['trained_on']}" if retrained else "retrain not applied yet"
        decision = (f'<div class="decision" style="border-color:{STYLE[d][0]}"><div class="label">Decision, month {upto}</div>'
                    f'<div class="word" style="color:{STYLE[d][1]}">{d.capitalize()}</div>'
                    f'<div class="sub">{sub}</div></div>')
        flag_sub = level_note(rec["flag_rate"], t.get("flag_alert"), t.get("flag_retrain"), ".2%")
        psi_sub = level_note(rec["psi"], t.get("alert"), t.get("retrain"), ".3f")
        cutoff_sub = f"5% false alarms on month {upto - 1}"
    else:
        decision = (f'<div class="decision"><div class="label">Month {upto}, validation</div>'
                    f'<div class="word muted">No decision</div><div class="sub">model trained on months 0-1</div></div>')
        flag_sub = psi_sub = "reference month"
        cutoff_sub = "5% false alarms on month 2"
    last = labelled(timeline, upto)[-1]
    over = last["false_alarms"] > monitor.FAILING_FPR
    stat = lambda title, value, sub: (f'<div class="stat"><div class="label">{title}</div>'
                                      f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')
    return f"""
<div class="status">
  {decision}
  <div class="group">
    <div class="group-title">This month, from the scores alone</div>
    <div class="stats">
      {stat("Flag rate", pct(rec["flag_rate"], 2), flag_sub)}
      {stat(f"Score PSI vs month {rec['reference_month']}", f"{rec['psi']:.3f}", psi_sub)}
      {stat("Cutoff", f"{rec['cutoff']:.3f}", cutoff_sub)}
    </div>
  </div>
  <div class="group">
    <div class="group-title">Month {last['month']}, labels in</div>
    <div class="stats">
      {stat("Fraud caught", pct(last["caught"], 0), "at the cutoff")}
      {stat("False alarms", pct(last["false_alarms"]),
            f'<span style="color:{STYLE["retrain"][1]}">over the 7.5% limit</span>' if over else "target 5%")}
    </div>
  </div>
</div>"""


def log_html(timeline, upto: int, retrained: bool) -> str:
    """One row per live month processed so far, newest first."""
    known = {r["month"] for r in labelled(timeline, upto)}
    rows = []
    for r in reversed([r for r in timeline if FIRST_DEPLOYMENT_MONTH <= r["month"] <= upto]):
        d = r["decision"]
        caught = pct(r["caught"], 0) if r["month"] in known else '<span class="muted">next month</span>'
        fa = pct(r["false_alarms"]) if r["month"] in known else '<span class="muted">next month</span>'
        action = ""
        if r["retrain"]:
            action = (f"retrained on {r['retrain']['trained_on']}" if r["month"] < upto or retrained
                      else "retrain pending")
        top = ", ".join(pretty(c) for c in list(r["feature_psi"])[:2])
        rows.append(f'<tr><td>{r["month"]}</td><td style="color:{STYLE[d][1]}">{d}</td><td>{pct(r["flag_rate"])}</td>'
                    f'<td>{r["psi"]:.3f}</td><td>{r["cutoff"]:.3f}</td><td>{caught}</td><td>{fa}</td>'
                    f'<td class="muted">{top}</td><td>{action}</td></tr>')
    if not rows:
        rows = ['<tr><td colspan="9" class="muted">Nothing processed yet.</td></tr>']
    return f"""
<table class="log">
  <tr><th>Month</th><th>Decision</th><th>Flag rate</th><th>PSI</th><th>Cutoff</th><th>Fraud caught</th>
      <th>False alarms</th><th>Most drifted</th><th></th></tr>
  {"".join(rows)}
</table>"""


# ---------------------------------------------------------------------------
# Monitor page: charts
# ---------------------------------------------------------------------------

def level_line(fig, y, text, color_, row, col):
    fig.add_hline(y=y, line=dict(color=color_, width=1, dash="dot"), layer="below", row=row, col=col,
                  annotation_text=text, annotation_position="top right",
                  annotation_font=dict(size=10, color=color_))


def finish_month_axes(fig, upto: int, height: int):
    fig.add_vrect(x0=upto - 0.4, x1=upto + 0.4, fillcolor="#ffffff", opacity=0.06, line_width=0, layer="below",
                  row="all", col="all")
    dark_layout(fig, height, margin=dict(l=52, r=16, t=34, b=44), hovermode="closest", showlegend=False)
    for a in fig.layout.annotations:
        if a.text and a.yref and a.yref.endswith("paper") and a.y and a.y >= 1:   # the panel titles
            a.update(x=a.x - 0.215, xanchor="left", font=dict(size=13, color=INK))
    fig.update_xaxes(range=[-0.5, 7.5], tickvals=MONTHS, ticktext=month_ticks(), showgrid=False, zeroline=False,
                     fixedrange=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, fixedrange=True)
    return fig


def signals_figure(timeline, upto: int, retrained: bool, name: str):
    """The two label-free signals over the months processed so far, against their alert and retrain levels."""
    t = thresholds(name)
    shown = [r for r in timeline if r["month"] <= upto]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=(
        "Flag rate: share of applications over the cutoff", "Score PSI: how far the scores moved from the reference"))
    panels = [(1, "flag_rate", t.get("flag_alert"), t.get("flag_retrain"), ".0%", ".2%"),
              (2, "psi", t.get("alert"), t.get("retrain"), ".3f", ".3f")]
    for col, key, alert, retrain_level, axis_fmt, fmt in panels:
        ymax = max([r[key] for r in timeline] + [v for v in (alert, retrain_level) if v is not None]) * 1.25
        if retrain_level is not None:
            fig.add_hrect(y0=retrain_level, y1=ymax, fillcolor=STYLE["retrain"][0], opacity=0.07, line_width=0,
                          layer="below", row=1, col=col)
            level_line(fig, retrain_level, f"retrain {retrain_level:{fmt}}", STYLE["retrain"][0], 1, col)
        if alert is not None:
            fig.add_hrect(y0=alert, y1=retrain_level or ymax, fillcolor=STYLE["alert"][0], opacity=0.06, line_width=0,
                          layer="below", row=1, col=col)
            level_line(fig, alert, f"alert {alert:{fmt}}", STYLE["alert"][0], 1, col)
        zones = [zone(r[key], alert, retrain_level) if r["month"] >= FIRST_DEPLOYMENT_MONTH else None for r in shown]
        fig.add_scatter(
            x=[r["month"] for r in shown], y=[r[key] for r in shown], mode="lines+markers", cliponaxis=False,
            line=dict(color=LINE, width=2), row=1, col=col,
            marker=dict(size=10, color=[STYLE[z][0] if z else NEUTRAL[0] for z in zones],
                        line=dict(color="#18181b", width=2)),
            customdata=[[r["decision"] if z else month_role(r["month"])] for z, r in zip(zones, shown)],
            hovertemplate=f"Month %{{x}}: %{{y:{fmt}}}<br>%{{customdata[0]}}<extra></extra>")
        for r in shown:
            if r["retrain"] and (r["month"] < upto or retrained):
                fig.add_scatter(x=[r["month"]], y=[r[key]], mode="markers", hoverinfo="skip", cliponaxis=False,
                                marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color=INK, width=1.5)),
                                row=1, col=col)
                fig.add_annotation(x=r["month"], y=r[key], text="retrained", showarrow=False, yshift=22,
                                   font=dict(size=10, color=INK), row=1, col=col)
        fig.update_yaxes(range=[0, ymax], tickformat=axis_fmt, row=1, col=col)
    return finish_month_axes(fig, upto, 300)


def performance_figure(timeline, upto: int, name: str):
    """What the cutoff did, once each month's labels are in (a month late)."""
    t = thresholds(name)
    known = labelled(timeline, upto)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=(
        "Fraud caught at the cutoff", "False alarms: legitimate applications flagged"))
    panels = [(1, "caught", 0.8), (2, "false_alarms", 0.1)]
    for col, key, ymax in panels:
        if key == "caught" and t.get("valid_recall") is not None:
            level_line(fig, t["valid_recall"], f"validation {t['valid_recall']:.0%}", MUTED, 1, col)
        if key == "false_alarms":
            fig.add_hrect(y0=monitor.FAILING_FPR, y1=ymax, fillcolor=STYLE["retrain"][0], opacity=0.07, line_width=0,
                          layer="below", row=1, col=col)
            level_line(fig, monitor.FAILING_FPR, f"failing {monitor.FAILING_FPR:.1%}", STYLE["retrain"][0], 1, col)
            level_line(fig, monitor.TARGET_FPR, "target 5%", MUTED, 1, col)
        bad = [key == "false_alarms" and r[key] > monitor.FAILING_FPR for r in known]
        fig.add_scatter(
            x=[r["month"] for r in known], y=[r[key] for r in known], mode="lines+markers", cliponaxis=False,
            line=dict(color=SERIES[0], width=2), row=1, col=col,
            marker=dict(size=9, color=[STYLE["retrain"][0] if b else SERIES[0] for b in bad],
                        line=dict(color="#18181b", width=2)),
            hovertemplate="Month %{x}: %{y:.1%}<extra></extra>")
        if upto >= FIRST_DEPLOYMENT_MONTH:   # this month's point waits for its labels
            fig.add_annotation(x=upto, y=ymax * 0.08, text="labels<br>next month", showarrow=False,
                               font=dict(size=10, color=MUTED), row=1, col=col)
        fig.update_yaxes(range=[0, ymax], tickformat=".0%", row=1, col=col)
    return finish_month_axes(fig, upto, 300)


def psi_status(v: float) -> tuple[str, str]:
    if v >= PSI_LARGE:
        return STYLE["retrain"][0], "large"
    if v >= PSI_MODERATE:
        return STYLE["alert"][0], "moderate"
    return NEUTRAL[0], "small"


def drift_figure(rec, train_psi: dict, selected: str | None = None):
    """The inputs that moved most from the reference month, by PSI. The tick is the most the input
    moved between training months, i.e. how much it moves when nothing is wrong."""
    items = list(rec["feature_psi"].items())[:TOP_FEATURES][::-1]   # largest on top
    names, vals = [pretty(c) for c, _ in items], [v for _, v in items]
    status = [psi_status(v) for v in vals]
    fig = go.Figure()
    fig.add_bar(x=vals, y=names, orientation="h", showlegend=False, cliponaxis=False,
                marker=dict(color=[s[0] for s in status], cornerradius=3,
                            line=dict(color=[INK if c == selected else "rgba(0,0,0,0)" for c, _ in items], width=1.5)),
                text=[f"{v:.2f}" for v in vals], textposition="outside", textfont=dict(color=TEXT, size=11),
                customdata=[[s[1]] for s in status],
                hovertemplate="%{y}: PSI %{x:.3f} (%{customdata[0]} shift)<extra></extra>")
    fig.add_scatter(x=[train_psi.get(c, 0) for c, _ in items], y=names, mode="markers",
                    name="most seen between training months",
                    marker=dict(symbol="line-ns", size=16, line=dict(color=MUTED, width=2)),
                    hovertemplate="%{y}: up to %{x:.3f} between training months<extra></extra>")
    xmax = max(vals + [train_psi.get(c, 0) for c, _ in items] + [PSI_LARGE]) * 1.2
    for level, word in ((PSI_MODERATE, "moderate"), (PSI_LARGE, "large")):
        fig.add_vline(x=level, line=dict(color=MUTED, width=1, dash="dot"), layer="below")
        fig.add_annotation(x=level, y=1, yref="paper", text=word, showarrow=False, yanchor="bottom",
                           font=dict(size=10, color=MUTED))
    dark_layout(fig, 400, margin=dict(l=8, r=24, t=26, b=40), bargap=0.35,
                legend=dict(orientation="h", x=0, y=-0.08, yanchor="top", font=dict(size=11, color=MUTED)))
    fig.update_xaxes(range=[0, xmax], gridcolor=GRID, zeroline=False, fixedrange=True)
    fig.update_yaxes(automargin=True, fixedrange=True, tickfont=dict(size=12, color=TEXT))
    return fig


def distribution_figure(col: str, ref: int, now: int):
    """One input, every application: the reference month against this month."""
    entry = distributions()["columns"][col]
    categorical = entry["kind"] == "categorical"
    fig = go.Figure()
    series = [(f"month {ref} (reference)", ref, REF_COLOR)] + ([(f"month {now}", now, NOW_COLOR)] if now != ref else [])
    notes = []
    for nm, m, c in series:
        share, missing = all_applications(col, m)
        if missing > 0.001:
            notes.append(f"month {m}: {missing:.0%} missing")
        if categorical:
            fig.add_bar(x=entry["labels"], y=share, name=nm, marker=dict(color=c, cornerradius=3),
                        hovertemplate=f"%{{x}}: %{{y:.1%}}<extra>{nm}</extra>")
        else:
            edges = np.array(entry["edges"])
            fig.add_scatter(x=np.r_[edges[0], edges], y=np.r_[0, share, 0], mode="lines", name=nm,
                            line=dict(color=c, width=2, shape="hv"),
                            fill="tozeroy" if m == ref else None, fillcolor="rgba(51, 140, 237, 0.15)",
                            hovertemplate=f"≈ %{{x:.3g}}: %{{y:.1%}}<extra>{nm}</extra>")
    dark_layout(fig, 310, margin=dict(l=48, r=16, t=28, b=44), barmode="group", bargap=0.2,
                legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom", font=dict(size=11)))
    fig.update_yaxes(tickformat=".0%", gridcolor=GRID, zeroline=False, fixedrange=True,
                     title=dict(text="share of applications", font=dict(size=11, color=MUTED)))
    fig.update_xaxes(showgrid=False, zeroline=False, fixedrange=True, type="category" if categorical else "linear",
                     title=dict(text=pretty(col) + (f"  ({', '.join(notes)}, left out)" if notes else ""),
                                font=dict(size=11, color=MUTED)))
    return fig


# ---------------------------------------------------------------------------
# Monitor page: state and events
# ---------------------------------------------------------------------------

# Shown before anything has drifted: a few inputs worth a look.
STARTING_INPUTS = ["customer_age", "income", "credit_risk_score", "proposed_credit_limit", "housing_status",
                   "payment_type", "zip_count_4w", "name_email_similarity"]


def new_session(name: str = DEFAULT_MODEL) -> dict:
    """Where a session starts: the validation month, nothing processed yet. `furthest` is the last month
    processed (and whether its retrain was applied), so the month buttons can jump back and forth."""
    return {"name": name, "upto": VALID_MONTH, "retrained": False, "furthest": VALID_MONTH,
            "furthest_retrained": False, "feature": None}


def next_label(timeline, s) -> tuple[str, bool]:
    rec, nxt = timeline[s["upto"]], s["upto"] + 1
    if rec["retrain"] and not s["retrained"]:
        return f"Retrain on {rec['retrain']['trained_on']}", True
    if nxt > MONTHS[-1]:
        return "All months processed", False
    return (f"Next: month {nxt}" if nxt <= s["furthest"] else f"Process month {nxt}"), True


def input_choices(timeline, s) -> list[str]:
    if s["upto"] < FIRST_DEPLOYMENT_MONTH:
        return STARTING_INPUTS
    return list(timeline[s["upto"]]["feature_psi"])[:TOP_FEATURES]


def feature_for(timeline, s) -> str:
    """The input the distribution chart shows: the user's pick, else the one that drifted most."""
    return s.get("feature") or input_choices(timeline, s)[0]


def month_buttons(timeline, s) -> list:
    out = []
    for m in MONTHS:
        text = f"{m}  {month_role(m)}" if m < FIRST_DEPLOYMENT_MONTH else str(m)
        classes = ["month-btn"]
        if FIRST_DEPLOYMENT_MONTH <= m <= s["furthest"]:
            d = timeline[m]["decision"]
            text = f"{m}  {d}"
            classes.append(f"d-{d}")
        if m == s["upto"]:
            classes.append("current")
        out.append(gr.update(value=text, interactive=m <= s["furthest"], elem_classes=classes))
    return out


def render(s: dict):
    """Every output of the monitor page, for session state s."""
    name, upto, retrained = s["name"], s["upto"], s["retrained"]
    try:
        run = saved_run(name)
    except Exception as e:
        hint = PRECOMPUTE_HINT if isinstance(e, FileNotFoundError) else ""
        msg = message_html("Couldn't load the months", f"{html.escape(f'{type(e).__name__}: {e}')}<br>{hint}")
        return (s, *[gr.update() for _ in MONTHS], msg, None, None, "", None, gr.update(), None, "",
                gr.update(interactive=False))
    timeline = run["timeline"]
    rec = timeline[upto]
    feature = feature_for(timeline, s)
    choices = input_choices(timeline, s)
    if feature not in choices:
        choices = choices + [feature]
    live = upto >= FIRST_DEPLOYMENT_MONTH
    drift = (drift_figure(rec, run.get("training_feature_psi", {}), feature) if live
             else empty_figure("Inputs are compared with the reference month from month 3 on", 400))
    try:
        dist = distribution_figure(feature, rec["reference_month"], upto)
    except Exception as e:   # distributions.json missing or out of date
        dist = empty_figure(f"Couldn't draw {html.escape(feature)}: {type(e).__name__}")
    drift_title = (f"## Input drift\nMonth {upto} against month {rec['reference_month']}, the reference. "
                   "Click an input to compare its distribution." if live else
                   "## Input drift\nClick an input to see its distribution.")
    text, can_go = next_label(timeline, s)
    return (s, *month_buttons(timeline, s), status_html(timeline, upto, retrained, name),
            signals_figure(timeline, upto, retrained, name), performance_figure(timeline, upto, name),
            drift_title, drift, gr.update(choices=[(pretty(c), c) for c in choices], value=feature), dist,
            log_html(timeline, upto, retrained), gr.update(value=text, interactive=can_go))


def start(name):
    return render(new_session(name or DEFAULT_MODEL))


def step_forward(s):
    timeline = timeline_of(s["name"])
    if timeline[s["upto"]]["retrain"] and not s["retrained"]:
        s = {**s, "retrained": True}
    elif s["upto"] < MONTHS[-1]:
        s = {**s, "upto": s["upto"] + 1, "retrained": False}
    if (s["upto"], s["retrained"]) > (s["furthest"], s["furthest_retrained"]):
        s = {**s, "furthest": s["upto"], "furthest_retrained": s["retrained"]}
    return render(s)


def jump_to(m: int):
    """Handler for one month button: show month m as it was once processed."""
    def handler(s):
        timeline = timeline_of(s["name"])
        done = m < s["furthest"] or (m == s["furthest"] and s["furthest_retrained"])
        return render({**s, "upto": m, "retrained": bool(timeline[m]["retrain"]) and done})
    return handler


def pick_feature(s, col):
    s = {**s, "feature": col}
    run = saved_run(s["name"])
    rec = run["timeline"][s["upto"]]
    drift = (drift_figure(rec, run.get("training_feature_psi", {}), col) if s["upto"] >= FIRST_DEPLOYMENT_MONTH
             else gr.update())
    return s, drift, distribution_figure(col, rec["reference_month"], s["upto"])


# ---------------------------------------------------------------------------
# Comparing the saved models
# ---------------------------------------------------------------------------

def comparison_figure(timelines: dict):
    """Fraud caught and false alarms at each model's own cutoff, months 2-7 (hindsight labels)."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=("Fraud caught at the cutoff", "False alarms at the cutoff"))
    shown = [m for m in MONTHS if m >= VALID_MONTH]
    for name, tl in timelines.items():
        recs = [r for r in tl if r["month"] in shown]
        common = dict(name=label(name), legendgroup=name, mode="lines+markers", cliponaxis=False,
                      line=dict(color=color(name), width=2), marker=dict(color=color(name), size=8))
        for col, key in ((1, "caught"), (2, "false_alarms")):
            fig.add_scatter(x=shown, y=[r[key] for r in recs], row=1, col=col, showlegend=col == 1, **common,
                            customdata=[[r["decision"]] for r in recs],
                            hovertemplate=f"{label(name)}<br>month %{{x}}: %{{y:.1%}} · %{{customdata[0]}}<extra></extra>")
    fig.add_hline(y=monitor.TARGET_FPR, line=dict(color=MUTED, width=1, dash="dash"), row=1, col=2)
    dark_layout(fig, 340, margin=dict(l=48, r=16, t=70, b=40),
                legend=dict(orientation="h", x=0, y=1.22, font=dict(size=12, color=TEXT)), hovermode="closest")
    for a in fig.layout.annotations:
        a.update(font=dict(size=13, color=INK))
    fig.update_xaxes(tickvals=shown, showgrid=False, zeroline=False, fixedrange=True)
    fig.update_yaxes(tickformat=".0%", gridcolor=GRID, zeroline=False, fixedrange=True, rangemode="tozero")
    return fig


def comparison_html(timelines: dict, failed: dict) -> str:
    avg = lambda xs: sum(xs) / len(xs)
    live = lambda tl: [r for r in tl if r["month"] >= FIRST_DEPLOYMENT_MONTH]
    rows = []
    for name, tl in sorted(timelines.items(), key=lambda kv: -avg([r["caught"] for r in live(kv[1])])):
        dep = live(tl)
        retrains = ", ".join(str(r["month"]) for r in dep if r["retrain"]) or "none"
        over = sum(r["false_alarms"] > monitor.FAILING_FPR for r in dep)
        rows.append(
            f'<tr><td><span class="dot" style="background:{color(name)}"></span>{html.escape(label(name))}</td>'
            f'<td>{avg([r["caught"] for r in dep]):.1%}</td><td>{avg([r["false_alarms"] for r in dep]):.1%}</td>'
            f'<td>{over}</td><td>{avg([r["frozen_caught"] for r in dep]):.1%}</td><td>{retrains}</td></tr>')
    notes = "".join(f'<div class="muted">{html.escape(label(n))} left out: {html.escape(e)}</div>'
                    for n, e in failed.items())
    return f"""
<table class="log">
  <tr><th>Model</th><th>Fraud caught</th><th>False alarms</th><th>Months over 7.5%</th>
      <th>Caught if never retrained</th><th>Retrained after month</th></tr>
  {"".join(rows)}
</table>
<p class="muted">Months 3-7, each model with its own cutoff and levels, measured with the labels.</p>{notes}"""


def compare_models():
    timelines, failed = {}, {}
    for name in AVAILABLE:
        try:
            timelines[name] = timeline_of(name)
        except Exception as e:   # e.g. no saved run for it in models/demo/
            failed[name] = f"{type(e).__name__}: {e}"
    if not timelines:
        return None, comparison_html({}, failed)
    return comparison_figure(timelines), comparison_html(timelines, failed)


# ---------------------------------------------------------------------------
# Replay page: the same saved run, played as a slideshow
# ---------------------------------------------------------------------------

def frames(timeline):
    """The slideshow: every month is scored; a month that retrains gets two more steps."""
    for rec in timeline:
        yield rec["month"], "scored"
        if rec["retrain"]:
            yield rec["month"], "retraining"
            yield rec["month"], "retrained"


PAUSE = {"scored": 1.6, "retraining": 1.4, "retrained": 2.4}
MEANING = {"keep": "The model's scores and alarm volume look the way they did on the reference month.",
           "alert": "The scores or the alarm volume have moved. Worth a look before it gets worse.",
           "retrain": "The scores or the alarm volume have moved too far. Retrain the model on recent months."}


def final_phase(rec) -> str:
    return "retrained" if rec["retrain"] else "scored"


def next_cutoff(timeline, m: int):
    return timeline[m + 1]["cutoff"] if m + 1 < len(timeline) else None


def replay_figure(timeline, upto: int, phase: str, name: str = DEFAULT_MODEL):
    """Two panels, one per signal, each with its own zones, and the never-retrained run dotted behind."""
    t = thresholds(name)
    shown = [r for r in timeline if r["month"] <= upto]
    done = lambda r: r["retrain"] and (r["month"] < upto or phase == "retrained")
    retrained_any = any(r["retrain"] for r in timeline)
    psi_max = max([r["psi"] for r in timeline] + [r["frozen_psi"] for r in timeline]
                  + [v for v in (t.get("alert"), t.get("retrain"), 0.02) if v is not None]) * 1.25
    psi_max = max([psi_max] + [r["psi"] * 1.9 for r in timeline if r["retrain"]])   # room for the bubble
    flag_max = max([r["flag_rate"] for r in timeline] + [r["frozen_flag_rate"] for r in timeline]
                   + [v for v in (t.get("flag_alert"), t.get("flag_retrain")) if v is not None]) * 1.2
    panels = [(1, "psi", "frozen_psi", t.get("alert"), t.get("retrain"), psi_max, ".3~f", "PSI", "%{y:.3f}"),
              (2, "flag_rate", "frozen_flag_rate", t.get("flag_alert"), t.get("flag_retrain"), flag_max, ".0%",
               "flag rate", "%{y:.1%}")]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.13, subplot_titles=(
        "PSI: how far the model's scores have drifted from the reference month",
        "Flag rate: share of the month's applications over the cutoff"))
    for row, key, frozen_key, alert, retrain_level, ymax, fmt, signal, value_fmt in panels:
        a = ymax if alert is None else alert
        rl = ymax if retrain_level is None else retrain_level
        for y0, y1, d in ((0, a, "keep"), (a, rl, "alert"), (rl, ymax, "retrain")):
            if y1 > y0:
                fig.add_hrect(y0=y0, y1=y1, fillcolor=STYLE[d][0], opacity=0.08, line_width=0, layer="below", row=row, col=1)
        for level, d in ((retrain_level, "retrain"), (alert, "alert")):
            if level is not None:
                fig.add_hline(y=level, line=dict(color=STYLE[d][0], width=1, dash="dot"), layer="below", row=row, col=1)
        fig.add_vline(x=2.5, line=dict(color="#52525b", width=1, dash="dash"), layer="below", row=row, col=1)
        if retrained_any:
            fig.add_scatter(x=[r["month"] for r in shown], y=[r[frozen_key] for r in shown], mode="lines+markers",
                            name="if never retrained", legendgroup="frozen", showlegend=row == 1,
                            line=dict(color="#63636b", width=1.5, dash="dot"), marker=dict(size=5, color="#63636b"),
                            cliponaxis=False, row=row, col=1,
                            hovertemplate=f"Month %{{x}}, never retrained: {signal} {value_fmt}<extra></extra>")
        fig.add_scatter(
            x=[r["month"] for r in shown], y=[r[key] for r in shown], mode="lines+markers", cliponaxis=False,
            line=dict(color="#8b8b94", width=2), showlegend=False, row=row, col=1,
            marker=dict(size=10, color=[STYLE[zone(r[key], alert, retrain_level)][0] for r in shown]),
            customdata=[[r["decision"], r["reference_month"], zone(r[key], alert, retrain_level)] for r in shown],
            hovertemplate=(f"Month %{{x}}: {signal} {value_fmt} (%{{customdata[2]}} on its own)<br>"
                           "decision: <b>%{customdata[0]}</b> · reference month %{customdata[1]}<extra></extra>"))
        cur = shown[-1]
        fig.add_scatter(x=[upto], y=[cur[key]], mode="markers", hoverinfo="skip", showlegend=False, cliponaxis=False,
                        marker=dict(size=24, color="rgba(0,0,0,0)", line=dict(color=INK, width=1.5)), row=row, col=1)
        fig.update_yaxes(range=[0, ymax], tickformat=fmt, gridcolor=GRID, zeroline=False, fixedrange=True,
                         title=dict(text=signal, font=dict(size=12, color=MUTED)), row=row, col=1)
    for r in shown:   # the retrain, explained in a bubble above the point (PSI panel)
        if done(r):
            nc = next_cutoff(timeline, r["month"])
            fig.add_annotation(
                x=r["month"], y=r["psi"], ax=0, ay=-46, showarrow=True, arrowhead=0, arrowwidth=1.2,
                arrowcolor="#6b97cf", standoff=8, bgcolor="#1c2330", bordercolor="#6b97cf", borderwidth=1, borderpad=6,
                align="left", font=dict(size=11, color=TEXT), yanchor="bottom", row=1, col=1,
                text=f"<b>retrained</b> · new reference: month {r['month']}"
                     + ("" if nc is None else f"<br>cutoff {r['cutoff']:.3f} → {nc:.3f} next month"))
    if phase == "retraining":
        fig.add_annotation(x=upto, y=shown[-1]["psi"], xshift=18, xanchor="left", showarrow=False,
                           font=dict(size=12, color=INK), row=1, col=1,
                           text=f"<b>retraining</b> on {shown[-1]['retrain']['trained_on']}…")
    fig.add_annotation(x=2.58, y=1, xref="x", yref="y domain", text="deployment →", showarrow=False,
                       xanchor="left", yanchor="top", font=dict(size=11, color=MUTED))
    ticks = []
    for m in MONTHS:
        tick = f"<b>{m}</b><br><span style='font-size:11px;color:{MUTED}'>{month_role(m)}</span>"
        if m <= upto:
            d = timeline[m]["decision"]
            tick += f"<br><span style='font-size:11px;color:{STYLE[d][0]}'><b>{d}</b></span>"
        ticks.append(tick)
    dark_layout(fig, 600, margin=dict(l=60, r=24, t=56, b=88),
                legend=dict(orientation="h", x=1, xanchor="right", y=1.1, font=dict(size=12, color=TEXT)))
    for a in fig.layout.annotations[:2]:   # the two panel titles: left-aligned
        a.update(x=0, xanchor="left", font=dict(size=14, color=INK))
    fig.update_xaxes(range=[-0.5, 7.5], tickvals=MONTHS, ticktext=ticks, showgrid=False, zeroline=False, fixedrange=True)
    return fig


def replay_rules_html(timeline, upto: int, phase: str, name: str = DEFAULT_MODEL) -> str:
    t, rec = thresholds(name), timeline[upto]
    fmt = lambda v, f: "never" if v is None else format(v, f)
    ranges = {"keep": "both signals below their alert levels",
              "alert": f"flag rate ≥ {fmt(t.get('flag_alert'), '.1%')} or PSI ≥ {fmt(t.get('alert'), '.3f')}",
              "retrain": f"flag rate ≥ {fmt(t.get('flag_retrain'), '.1%')} or PSI ≥ {fmt(t.get('retrain'), '.3f')}"}
    rules = "".join(
        f'<div class="rule{" active" if d == rec["decision"] else ""}">'
        f'<span class="dot" style="background:{STYLE[d][0]}"></span><span class="name">{d}</span>'
        f'<span class="range">{ranges[d]}</span></div>' for d in STYLE)
    vs = view_state(timeline, upto, phase == "retrained")
    history = [r for r in timeline if r["retrain"] and (r["month"] < upto or (r["month"] == upto and phase == "retrained"))]
    changes = "".join(f'<li>after month {r["month"]}: trained on {r["retrain"]["trained_on"]}</li>'
                      for r in history) or "<li>none yet</li>"
    cutoff_from = f"5% false alarms on month {upto - 1}" if upto > VALID_MONTH else "5% false alarms on validation"
    return f"""
<div class="side">
  <div class="card">
    <div class="card-title">Decision rules</div>
    {rules}
    <div class="muted small">Both signals need no labels. Levels chosen on the training months only.</div>
  </div>
  <div class="card">
    <div class="card-title">Model</div>
    <div class="model-line"><b>{label(name)}</b>, trained on {vs['trained_on']}</div>
    <div class="model-line">reference month: <b>{vs['reference']}</b></div>
    <div class="model-line">cutoff: <span class="mid">{rec['cutoff']:.3f}</span></div>
    <div class="muted small">{cutoff_from}, reset every month as the labels arrive</div>
    <div class="card-subtitle">Retrains: {len(history)}</div>
    <ul class="history">{changes}</ul>
  </div>
</div>"""


def replay_state_html(timeline, upto: int, phase: str, name: str = DEFAULT_MODEL) -> str:
    rec = timeline[upto]
    d, m = rec["decision"], rec["month"]
    _, ink, background = STYLE.get(d, NEUTRAL)
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in rec["reasons"]) or "<li>(no reasons given)</li>"
    event = ""
    if rec["retrain"] and phase in ("retraining", "retrained"):
        rt = rec["retrain"]
        if phase == "retraining":
            event = (f'<div class="event"><b>Retraining</b> the {label(name)} on {rt["trained_on"]} '
                     f'({rt["rows"]:,} applications). Month {m} will become the reference…</div>')
        else:
            nc = next_cutoff(timeline, m)
            event = (f'<div class="event"><b>Retrained</b> on {rt["trained_on"]} ({rt["rows"]:,} applications). '
                     f'Month {m} is the new reference.'
                     + ("" if nc is None else f' Next month\'s cutoff, set on month {m}\'s labels: <b>{nc:.3f}</b>.')
                     + '</div>')
    frozen = ""
    if rec["model_version"] > 0:
        frozen = (f'<div class="muted small">Without any retraining, month {m} would have PSI '
                  f'{rec["frozen_psi"]:.3f} against month 2 (<b>{rec["frozen_decision"]}</b>).</div>')
    return f"""
<div class="state">
  <div class="badge" style="background:{background}">
    <div class="word" style="color:{ink} !important">{html.escape(d.upper())}</div>
    <div class="meaning" style="color:{ink} !important">{MEANING.get(d, "")}</div>
  </div>
  <div class="detail">
    <div class="card-title">Month {m} · {month_role(m)}</div>
    <div class="big">flag rate {rec["flag_rate"]:.1%} · PSI {rec["psi"]:.3f} <span class="muted unit">against month {rec["reference_month"]}</span></div>
    <ul class="reasons">{reasons}</ul>
    {event}{frozen}
  </div>
</div>"""


def replay_render(timeline, upto, phase, name):
    return (replay_figure(timeline, upto, phase, name), replay_rules_html(timeline, upto, phase, name),
            replay_state_html(timeline, upto, phase, name))


_LATEST: dict[str, int] = {}   # per browser tab: the id of its newest slideshow


def wait(seconds: float, current) -> bool:
    """Sleep, but give up as soon as a newer slideshow has started. False means stop."""
    end = time.time() + seconds
    while time.time() < end:
        if not current():
            return False
        time.sleep(0.1)
    return current()


def play(name=DEFAULT_MODEL, request: gr.Request = None):
    """The slideshow. Yields one page state per step; the slider unlocks at the end. Picking another
    model starts a new slideshow, and this one stops at its next step."""
    session = getattr(request, "session_hash", None) or "local"
    run_id = _LATEST[session] = _LATEST.get(session, 0) + 1
    current = lambda: _LATEST.get(session) == run_id
    locked = gr.update(interactive=False)
    try:
        timeline = timeline_of(name)
    except Exception as e:
        hint = PRECOMPUTE_HINT if isinstance(e, FileNotFoundError) else ""
        yield (None, "", message_html("Couldn't load the months", f"{html.escape(f'{type(e).__name__}: {e}')}<br>{hint}"),
               locked)
        return
    for m, phase in frames(timeline):
        yield (*replay_render(timeline, m, phase, name), gr.update(value=m, interactive=False))
        if not wait(PAUSE[phase], current):
            return
    yield (*replay_render(timeline, MONTHS[-1], final_phase(timeline[-1]), name),
           gr.update(value=MONTHS[-1], interactive=True))


def replay_go_to(m, name=DEFAULT_MODEL):
    timeline = timeline_of(name)
    m = int(m)
    return replay_render(timeline, m, final_phase(timeline[m]), name)


# ---------------------------------------------------------------------------
# The pages
# ---------------------------------------------------------------------------

CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important; font-family: FONT;}
.muted {color: var(--body-text-color-subdued);}

/* Monitor page */
#monitor h1 {font-size: 1.45rem; font-weight: 700; margin: 0;}
#monitor h2 {font-size: 1.1rem; font-weight: 650; margin: 0.6rem 0 0.1rem;}
#monitor .prose p {color: var(--body-text-color-subdued); margin: 0;}
#month-bar {gap: 4px; align-items: stretch;}
#month-bar .month-btn {min-width: 0; border-radius: 4px; font-weight: 500; border: 1px solid var(--border-color-primary);
    background: var(--block-background-fill); box-shadow: none;}
#month-bar .month-btn[disabled] {opacity: 0.4;}
#month-bar .month-btn.current {outline: 2px solid #f4f4f5; outline-offset: -2px; font-weight: 700;}
#month-bar .d-keep {border-bottom: 3px solid #5a9e68;}
#month-bar .d-alert {border-bottom: 3px solid #c9a04c;}
#month-bar .d-retrain {border-bottom: 3px solid #c25e5e;}
#next-btn {font-weight: 650; border-radius: 4px;}

.status {display: grid; grid-template-columns: 1fr 2.6fr 1.7fr; gap: 12px; align-items: stretch;}
.decision {border: 1px solid var(--border-color-primary); border-left-width: 6px; border-radius: 4px; padding: 12px 16px;
    display: flex; flex-direction: column; justify-content: center;}
.decision .word {font-size: 2rem; font-weight: 700; line-height: 1.15;}
.label {font-size: 0.8rem; color: var(--body-text-color-subdued);}
.sub {font-size: 0.8rem; color: var(--body-text-color-subdued); margin-top: 2px;}
.group {border: 1px solid var(--border-color-primary); border-radius: 4px; padding: 10px 14px;}
.group-title {font-size: 0.8rem; font-weight: 600; margin-bottom: 6px;}
.stats {display: flex; gap: 22px;}
.stat {flex: 1;}
.stat .value {font-size: 1.5rem; font-weight: 650; font-variant-numeric: tabular-nums;}
@media (max-width: 900px) {.status {grid-template-columns: 1fr;} .stats {flex-wrap: wrap;}}

table.log {width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 0.88rem;}
table.log th {text-align: left; font-weight: 600; color: var(--body-text-color-subdued); padding: 6px 10px;}
table.log td {padding: 6px 10px; white-space: nowrap;}
table.log, table.log tr, table.log th, table.log td {border: none !important;}
table.log tr {border-bottom: 1px solid var(--border-color-primary) !important;}
.dot {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px;}
#inputs .wrap {gap: 4px;}
#inputs label {padding: 3px 9px !important; font-size: 0.85rem;}

/* Replay page (the earlier slideshow view) */
#replay #hero h1 {font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em; margin: 0.3rem 0 0.2rem;}
#replay #hero p {color: var(--body-text-color-subdued); font-size: 1.02rem; max-width: 920px;}
#replay .card {background: var(--block-background-fill); border: 1px solid var(--border-color-primary); border-radius: 14px;
    padding: 16px 18px;}
#replay .card-title {font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--body-text-color-subdued); font-weight: 700; margin-bottom: 10px;}
#replay .card-subtitle {font-weight: 700; margin-top: 12px;}
#replay .rule {display: flex; align-items: center; gap: 10px; padding: 7px 10px; border-radius: 9px; margin: 2px 0;}
#replay .rule.active {background: rgba(255, 255, 255, 0.06); box-shadow: inset 0 0 0 1px var(--border-color-primary);}
#replay .rule .dot {width: 12px; height: 12px; border-radius: 50%; flex: none; margin: 0;}
#replay .rule .name {font-weight: 700; width: 62px;}
#replay .rule .range {color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums;}
#replay .model-line {margin-bottom: 4px;}
#replay .mid {font-size: 1.35rem; font-weight: 800; font-variant-numeric: tabular-nums;}
#replay .big {font-size: 2rem; font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1.15; margin-top: 8px;}
#replay .big .unit {font-size: 1rem; font-weight: 500;}
#replay .small {font-size: 0.84rem; margin-top: 6px; line-height: 1.4;}
#replay .history {margin: 6px 0 0 1.1em; padding: 0; font-variant-numeric: tabular-nums;}
#replay .state {display: flex; gap: 20px; align-items: stretch; background: var(--block-background-fill);
    border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 16px;}
#replay .badge {min-width: 230px; max-width: 260px; border-radius: 12px; padding: 18px 20px; display: flex;
    flex-direction: column; justify-content: center;}
#replay .badge .word {font-size: 2.1rem; font-weight: 800 !important; letter-spacing: 0.06em; line-height: 1;}
#replay .badge .meaning {font-size: 0.92rem; margin-top: 8px; line-height: 1.35;}
#replay .detail {flex: 1;}
#replay .reasons {margin: 8px 0 0 1.1em; padding: 0;}
#replay .event {margin-top: 12px; padding: 10px 14px; border-radius: 10px; background: rgba(57, 135, 229, 0.14);
    border-left: 4px solid #3987e5;}
#replay #chart-row {align-items: stretch;}
#replay #side-col > div, #replay #side-col .html-container, #replay #side-col .prose {height: 100%;}
#replay .side {height: 100%; display: flex; flex-direction: column; gap: 12px;}
#replay .side .card {flex: 1 1 auto; margin: 0;}
""".replace("FONT", FONT)

# The charts are drawn for a dark page, so the page always opens in dark mode.
FORCE_DARK = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'dark') {
    url.searchParams.set('__theme', 'dark');
    window.location.href = url.href;
  }
}"""
THEME = gr.themes.Base(primary_hue="blue", neutral_hue="zinc", radius_size="sm",
                       font=[gr.themes.Font("system-ui"), "sans-serif"])
STYLE_KWARGS = {"theme": THEME, "css": CSS, "js": FORCE_DARK}
STYLE_IN_LAUNCH = all(k in inspect.signature(gr.Blocks.launch).parameters for k in STYLE_KWARGS)   # Gradio 6+
quiet = dict(show_progress="hidden")   # no loading outlines flashing on every step

with gr.Blocks(title="Fraud model monitor", **({} if STYLE_IN_LAUNCH else STYLE_KWARGS)) as demo:
    gr.Navbar(main_page_name="Monitor")
    with gr.Column(elem_id="monitor"):
        session = gr.State(new_session())
        with gr.Row(equal_height=True):
            gr.Markdown("# Fraud model monitor\nBank account applications, one month at a time.")
            model_pick = gr.Dropdown([(label(n), n) for n in AVAILABLE], value=DEFAULT_MODEL, label="Model",
                                     scale=0, min_width=240)
        with gr.Row(elem_id="month-bar", equal_height=True):
            month_btns = [gr.Button(str(m), size="sm", elem_classes=["month-btn"], scale=1, min_width=60)
                          for m in MONTHS]
            next_btn = gr.Button("Process month 3", variant="primary", elem_id="next-btn", scale=2, min_width=200)
        status = gr.HTML()

        gr.Markdown("## Drift signals\nComputed from this month's scores, no labels needed. "
                    "These decide keep, alert or retrain.")
        signals_plot = gr.Plot(show_label=False)

        gr.Markdown("## Performance\nMeasured once a month's fraud labels arrive, one month later. "
                    "Each month's cutoff is set on the previous month's labels.")
        perf_plot = gr.Plot(show_label=False)

        drift_md = gr.Markdown("## Input drift")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                drift_plot = gr.Plot(show_label=False)
            with gr.Column(scale=1):
                inputs_pick = gr.Radio([], label="Input", elem_id="inputs")
                dist_plot = gr.Plot(show_label=False)

        gr.Markdown("## Log")
        log = gr.HTML()

        with gr.Accordion("Compare models", open=False):
            compare_btn = gr.Button("Run every saved model through the monitor", size="sm")
            compare_plot = gr.Plot(show_label=False)
            compare_table = gr.HTML()

    outputs = [session, *month_btns, status, signals_plot, perf_plot, drift_md, drift_plot, inputs_pick, dist_plot,
               log, next_btn]
    demo.load(start, inputs=[model_pick], outputs=outputs, **quiet)
    model_pick.input(start, inputs=[model_pick], outputs=outputs, **quiet)
    next_btn.click(step_forward, inputs=[session], outputs=outputs, **quiet)
    for m, btn in zip(MONTHS, month_btns):
        btn.click(jump_to(m), inputs=[session], outputs=outputs, **quiet)
    inputs_pick.input(pick_feature, inputs=[session, inputs_pick], outputs=[session, drift_plot, dist_plot], **quiet)
    compare_btn.click(compare_models, outputs=[compare_plot, compare_table], **quiet)

with demo.route("Replay", "/replay"):
    gr.Navbar(main_page_name="Monitor")
    with gr.Column(elem_id="replay"):
        gr.Markdown(
            "# Is the fraud model going stale?\n"
            "A model trained on months 0-1 of bank account applications scores how risky each one is. "
            "Month 2 is its reference: each month, the monitor compares the model's scores with the reference "
            "month's using the **population stability index (PSI)**, and counts the share of applications over the "
            "cutoff (the **flag rate**). When either signal moves, the monitor raises an **alert**, and past a second "
            "level it **retrains** the model.",
            elem_id="hero")
        with gr.Row():
            replay_model = gr.Dropdown([(label(n), n) for n in AVAILABLE], value=DEFAULT_MODEL, label="Model",
                                       scale=0, min_width=300)
            replay_slider = gr.Slider(0, 7, value=0, step=1, label="Month (unlocks when the slideshow ends)",
                                      interactive=False, scale=1)
        with gr.Row(equal_height=True, elem_id="chart-row"):
            with gr.Column(scale=3):
                replay_plot = gr.Plot(show_label=False)
            with gr.Column(scale=1, min_width=280, elem_id="side-col"):
                replay_rules = gr.HTML()
        replay_state = gr.HTML()
    replay_outputs = [replay_plot, replay_rules, replay_state]
    demo.load(play, inputs=[replay_model], outputs=replay_outputs + [replay_slider], concurrency_limit=8, **quiet)
    replay_model.input(play, inputs=[replay_model], outputs=replay_outputs + [replay_slider], concurrency_limit=8,
                       trigger_mode="multiple", **quiet)
    replay_slider.input(replay_go_to, inputs=[replay_slider, replay_model], outputs=replay_outputs, **quiet)

if STYLE_IN_LAUNCH:   # so that app.demo.launch(share=True) from Colab gets the styling too
    _launch = demo.launch
    demo.launch = lambda *args, **kwargs: _launch(*args, **{**STYLE_KWARGS, **kwargs})


if __name__ == "__main__":
    import sys
    if "--precompute" in sys.argv:
        precompute(force="--force" in sys.argv)
    else:
        demo.launch(share="google.colab" in sys.modules)
