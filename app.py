"""The demo for Track 10: is the fraud model going stale?

    python app.py                              # local, then open the address it prints
    import app; app.demo.launch(share=True)    # from a Colab cell, gives a public link

The page plays months 0-7 as a slideshow. Each month is scored with predict(), which
returns two label-free signals (the PSI of the model's scores that month against its scores
on the reference month, and the flag rate: the share of applications above the cutoff), the
decision (keep, alert or retrain) and the reasons. When predict() says retrain, the page
retrains the model the way section 17 of the notebook does: same settings, fitted on months
0 to m-1 (labels arrive a month late), and month m becomes the new reference. Month m has no
labels yet, so the new cutoff is the one that flags the same share of month m as validation did. Later months are scored with the new model, still through
predict(). When the slideshow ends, the slider moves through the months. Picking a model
plays the slideshow again with any model saved in models/ (the default one uses thresholds.json,
the others are calibrated the same way when picked), and "Compare models" runs every saved
model through the same monitor side by side. Under the
decision, a chart compares legitimate and fraudulent applications on any column, in one
month or two.

The page itself never scores, retrains or reads Base.csv: everything it draws is read from
models/demo/ (one run per model, plus the distribution chart's bars), which is committed.
That folder is written by

    python app.py --precompute                 # after retraining a model or changing the monitor
    python app.py --precompute --force         # redo every run, even the up-to-date ones

Decisions and levels come from predict() and models/thresholds.json at precompute time.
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
from src import data, decision, features, metrics, monitor
from src import models as model_zoo
from src import predict as predict_module
from src.predict import load_model, predict

if config.require_track() != 10:
    raise SystemExit("This demo is written for Track 10.")

MONTHS = list(range(8))
FIRST_DEPLOYMENT_MONTH = 3
CACHE_VERSION = "5"   # bump when the simulation below changes, so old caches are ignored
MODEL_FILE = getattr(predict_module, "MODEL_FILE", "decision_tree.joblib")
DEFAULT_MODEL = MODEL_FILE.removesuffix(".joblib")
AVAILABLE = [DEFAULT_MODEL] + sorted(p.stem for p in config.MODELS_DIR.glob("*.joblib") if p.stem != DEFAULT_MODEL)

# Dark theme. Series colours are the dark steps of the dataviz reference palette; status colours
# are its fixed status steps, always shown next to the word they stand for.
FONT = "Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
INK, TEXT, MUTED, GRID = "#f4f4f5", "#d4d4d8", "#a1a1aa", "#2e2e33"
LEGIT, FRAUD, RETRAINED = "#3987e5", "#e66767", "#6b97cf"
# Per decision: (mark on the chart, text on the badge, badge background). The marks are toned
# down from the palette's status steps so the chart doesn't shout.
STYLE = {"keep": ("#5a9e68", "#7ee07e", "rgba(12, 163, 12, 0.16)"),
         "alert": ("#c9a04c", "#fdd27a", "rgba(250, 178, 25, 0.16)"),
         "retrain": ("#c25e5e", "#ff9d9d", "rgba(208, 59, 59, 0.20)")}
NEUTRAL = ("#71717a", "#d4d4d8", "rgba(113, 113, 122, 0.2)")
# One colour per model in the comparison: the reference palette's dark categorical slots, in order.
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]
MEANING = {"keep": "The model's scores and alarm volume look the way they did on the reference month.",
           "alert": "The scores or the alarm volume have moved. Worth a look before it gets worse.",
           "retrain": "The scores or the alarm volume have moved too far. Retrain the model on recent months."}


def month_role(m: int) -> str:
    return {0: "train", 1: "train", 2: "validation"}.get(m, "deployment")


def label(name: str) -> str:
    return model_zoo.MODEL_LABELS.get(name, name.replace("_", " "))


def color(name: str) -> str:
    return SERIES[AVAILABLE.index(name) % len(SERIES)]


# ---------------------------------------------------------------------------
# The simulation: score each month, retrain when predict() says so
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


def levels(name: str = DEFAULT_MODEL) -> dict:
    """The alert and retrain levels on the PSI, when the thresholds have them (None means never)."""
    t = thresholds(name)
    return {k: float(t[k]) for k in ("alert", "retrain") if isinstance(t.get(k), (int, float))}


def flag_levels(name: str = DEFAULT_MODEL) -> dict:
    """The alert and retrain levels on the flag rate, and the validation flag rate."""
    t = thresholds(name)
    return {k: t.get(k) for k in ("flag_alert", "flag_retrain", "base_flag_rate")}


def retrain(state: dict, month: int):
    """Refit the same settings on months 0..month-1. Month `month` becomes the reference:
    its scores are what later months are compared with, and the new threshold is chosen on it."""
    months = state["months"]
    fit_rows = pd.concat([months[m] for m in range(month)], ignore_index=True)
    start = time.time()
    model = clone(fitted_model(state)).fit(features.build_features(fit_rows), fit_rows["fraud_bool"])
    reference = monitor.score(model, months[month])
    # No labels for month `month` yet: flag the same share of it as validation did.
    threshold = monitor.cutoff_for_flag_rate(reference, state["thresholds"]["base_flag_rate"])
    new_state = {**state, "model": model, "decision_tree": model, "reference_scores": reference,
                 "threshold": threshold}
    return new_state, {"rows": len(fit_rows), "seconds": round(time.time() - start, 1), "threshold": threshold}


# Everything the page draws is read from here; only `python app.py --precompute` writes it.
DEMO_DIR = config.MODELS_DIR / "demo"
DISTRIBUTIONS_FILE = DEMO_DIR / "distributions.json"
PRECOMPUTE_HINT = "Run <code>python app.py --precompute</code> once (it needs Base.csv in data/baf/), then commit models/demo/."
# What a saved run depends on, besides the model file. Base.csv isn't in the list: it is a fixed public file.
SOURCES = ("models/thresholds.json", "src/predict.py", "src/monitor.py", "src/features.py", "src/decision.py",
           "src/models.py")


def source_key(name: str) -> str:
    """Fingerprint of the model file, thresholds.json and the code that scores and decides. Line endings are
    normalised so that a Windows checkout and a Linux one (Colab) agree on it."""
    h = hashlib.sha256(f"{CACHE_VERSION}|{name}|{DEFAULT_MODEL}".encode())
    for path in [config.MODELS_DIR / f"{name}.joblib"] + [config.ROOT / p for p in SOURCES]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def recall_at_5(model, rows) -> float:
    """Share of the month's fraud caught at a 5% false-alarm rate. Needs the labels, so it is
    hindsight: shown to compare models, never used by the monitor."""
    return float(metrics.recall_at_fpr(rows["fraud_bool"], monitor.score(model, rows), 0.05))


def run_path(name: str):
    return DEMO_DIR / f"{name}.json"


@functools.lru_cache(maxsize=None)
def saved_run(name: str = DEFAULT_MODEL) -> dict:
    """{"key", "thresholds", "timeline"} for one model, read from models/demo/<name>.json. The page
    never scores or retrains anything: if the file is missing it says to run --precompute, and if it
    was made from an older model or older monitor code it is still shown, with a warning in the console."""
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


def simulate(name: str = DEFAULT_MODEL) -> list[dict]:
    return saved_run(name)["timeline"]


def thresholds(name: str = DEFAULT_MODEL) -> dict:
    """The cutoff and levels the run used: thresholds.json for the default model, decision.calibrate for the others."""
    return saved_run(name)["thresholds"]


def _simulate(name: str) -> list[dict]:
    """One record per month: what predict() said, and the retrain that followed, if any."""
    base = base_model(name)
    state, version, timeline = base, 0, []
    threshold = float(base["thresholds"]["threshold"])
    reference_month, trained_on = 2, "months 0-1"
    for m in MONTHS:
        out = predict(m, model=state)
        frozen = out if version == 0 else predict(m, model=base)
        rec = {"month": m, "score": float(out["score"]), "flag_rate": float(out["flag_rate"]),
               "decision": out["decision"], "reasons": out["reasons"],
               "frozen_score": float(frozen["score"]), "frozen_flag_rate": float(frozen["flag_rate"]),
               "frozen_decision": frozen["decision"],
               "threshold": threshold, "reference_month": reference_month, "trained_on": trained_on,
               "model_version": version, "retrain": None,
               "recall": recall_at_5(fitted_model(state), state["months"][m]),
               "frozen_recall": None}
        rec["frozen_recall"] = rec["recall"] if version == 0 else recall_at_5(fitted_model(base), base["months"][m])
        if out["decision"] == "retrain" and m >= FIRST_DEPLOYMENT_MONTH:
            new_state, info = retrain(state, m)
            version += 1
            after = predict(m, model=new_state)
            rec["retrain"] = {"trained_on": f"months 0-{m - 1}", "rows": info["rows"], "seconds": info["seconds"],
                              "old_threshold": threshold, "new_threshold": info["threshold"],
                              "score_after": float(after["score"]), "flag_after": float(after["flag_rate"])}
            state, threshold = new_state, info["threshold"]
            reference_month, trained_on = m, f"months 0-{m - 1}"
        timeline.append(rec)
    return timeline


def precompute(force: bool = False):
    """Write everything the page draws to models/demo/: one run per model (scored month by month,
    retrained when predict() says so) and the distribution chart's bars. A run that still matches its
    model and the monitor code is kept unless force=True. Rerun after retraining a model, changing
    thresholds.json or the monitor code, then commit models/demo/."""
    DEMO_DIR.mkdir(exist_ok=True)
    for name in AVAILABLE:
        path, start = run_path(name), time.time()
        key = source_key(name)
        if not force and path.exists() and json.loads(path.read_text(encoding="utf-8")).get("key") == key:
            print(f"{name}: up to date")
            continue
        try:
            run = {"key": key, "thresholds": base_model(name)["thresholds"], "timeline": _simulate(name)}
        except Exception as e:   # e.g. xgboost not installed on this machine
            print(f"{name}: failed, {type(e).__name__}: {e}")
            continue
        path.write_text(json.dumps(run, indent=1, default=float), encoding="utf-8")
        print(f"{name}: wrote {path.relative_to(config.ROOT).as_posix()} ({time.time() - start:.0f} s)")
    start = time.time()
    DISTRIBUTIONS_FILE.write_text(json.dumps(compute_distributions(), separators=(",", ":")), encoding="utf-8")
    print(f"distributions: wrote {DISTRIBUTIONS_FILE.relative_to(config.ROOT).as_posix()} ({time.time() - start:.0f} s)")


def frames(timeline):
    """The slideshow: every month is scored; a month that retrains gets two more steps."""
    for rec in timeline:
        yield rec["month"], "scored"
        if rec["retrain"]:
            yield rec["month"], "retraining"
            yield rec["month"], "retrained"


PAUSE = {"scored": 1.6, "retraining": 1.4, "retrained": 2.4}


def final_phase(rec) -> str:
    return "retrained" if rec["retrain"] else "scored"


# ---------------------------------------------------------------------------
# The timeline chart and the panels beside and under it
# ---------------------------------------------------------------------------

CHART_HEIGHT = 600


def dark_layout(fig, height, **kwargs):
    fig.update_layout(
        height=height, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT, size=13),
        hoverlabel=dict(bgcolor="#27272a", bordercolor="#3f3f46", font=dict(family=FONT, size=12, color=INK)),
        **kwargs)


def signal_zone(value: float, alert, retrain) -> str:
    """Which zone one signal is in on its own (None means that level is never reached)."""
    if retrain is not None and value >= retrain:
        return "retrain"
    if alert is not None and value >= alert:
        return "alert"
    return "keep"


def add_zones(fig, row: int, alert, retrain, ymax: float):
    """Shade keep / alert / retrain for one signal and draw its levels."""
    a = ymax if alert is None else alert
    r = ymax if retrain is None else retrain
    for y0, y1, d in [(0, a, "keep"), (a, r, "alert"), (r, ymax, "retrain")]:
        if y1 > y0:
            fig.add_hrect(y0=y0, y1=y1, fillcolor=STYLE[d][0], opacity=0.08, line_width=0, layer="below", row=row, col=1)
    for level, d in ((retrain, "retrain"), (alert, "alert")):
        if level is not None and not (d == "alert" and level == retrain):   # equal levels: one line
            fig.add_hline(y=level, line=dict(color=STYLE[d][0], width=1, dash="dot"), layer="below", row=row, col=1)


def timeline_figure(timeline, upto: int, phase: str, name: str = DEFAULT_MODEL):
    """Two panels, one per signal, each with its own zones. Either signal past its retrain level
    retrains, so a point is coloured by the zone it is in, and the decision is written under the month."""
    lv, fl = levels(name), flag_levels(name)
    shown = [r for r in timeline if r["month"] <= upto]
    done = lambda r: r["retrain"] and (r["month"] < upto or phase == "retrained")
    retrained_any = any(r["retrain"] for r in timeline)

    psi_max = max([r["score"] for r in timeline] + [r["frozen_score"] for r in timeline]
                  + list(lv.values()) + [0.02]) * 1.25
    # Room above each retrained point for the bubble that explains it.
    psi_max = max([psi_max] + [r["score"] * 1.9 for r in timeline if r["retrain"]])
    flag_max = max([r["flag_rate"] for r in timeline] + [r["frozen_flag_rate"] for r in timeline]
                   + [v for v in fl.values() if v is not None]) * 1.2

    panels = [  # row, value key, value after retraining, frozen key, alert, retrain, y max, axis format, name
        (1, "score", "score_after", "frozen_score", lv.get("alert"), lv.get("retrain"), psi_max, ".3~f", "PSI"),
        (2, "flag_rate", "flag_after", "frozen_flag_rate", fl["flag_alert"], fl["flag_retrain"], flag_max, ".0%",
         "flag rate"),
    ]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.13, subplot_titles=(
        "PSI: how far the model's scores have drifted from the reference month",
        "Flag rate: share of the month's applications over the cutoff"))

    for row, key, after_key, frozen_key, alert, retrain_level, ymax, fmt, signal in panels:
        add_zones(fig, row, alert, retrain_level, ymax)
        fig.add_vline(x=2.5, line=dict(color="#52525b", width=1, dash="dash"), layer="below", row=row, col=1)
        value_fmt = "%{y:.3f}" if row == 1 else "%{y:.1%}"

        if retrained_any:
            fig.add_scatter(x=[r["month"] for r in shown], y=[r[frozen_key] for r in shown], mode="lines+markers",
                            name="if never retrained", legendgroup="frozen", showlegend=row == 1,
                            line=dict(color="#63636b", width=1.5, dash="dot"), marker=dict(size=5, color="#63636b"),
                            cliponaxis=False, row=row, col=1,
                            hovertemplate=f"Month %{{x}}, never retrained: {signal} {value_fmt}<extra></extra>")

        xs, ys = [], []
        for r in shown:
            xs.append(r["month"]); ys.append(r[key])
            if done(r):
                xs.append(r["month"]); ys.append(r["retrain"][after_key])
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#8b8b94", width=2), hoverinfo="skip",
                        showlegend=False, cliponaxis=False, row=row, col=1)

        fig.add_scatter(
            x=[r["month"] for r in shown], y=[r[key] for r in shown], mode="markers", cliponaxis=False,
            marker=dict(size=10, color=[STYLE[signal_zone(r[key], alert, retrain_level)][0] for r in shown]),
            customdata=[[r["decision"], r["reference_month"], signal_zone(r[key], alert, retrain_level)] for r in shown],
            showlegend=False, row=row, col=1,
            hovertemplate=(f"Month %{{x}}: {signal} {value_fmt} (%{{customdata[2]}} on its own)<br>"
                           "decision: <b>%{customdata[0]}</b> · reference month %{customdata[1]}<extra></extra>"))

        after = [r for r in shown if done(r)]
        if after:
            fig.add_scatter(
                x=[r["month"] for r in after], y=[r["retrain"][after_key] for r in after], mode="markers",
                name="after retraining", legendgroup="after", showlegend=row == 1, cliponaxis=False, row=row, col=1,
                marker=dict(size=9, color="#18181b", line=dict(color=RETRAINED, width=2)),
                hovertemplate=f"Month %{{x}} after retraining: {signal} {value_fmt} (it is the new reference)<extra></extra>")
        for r in after:
            axis = "" if row == 1 else str(row)
            fig.add_annotation(x=r["month"], y=r["retrain"][after_key], ax=r["month"], ay=r[key], axref=f"x{axis}",
                               ayref=f"y{axis}", showarrow=True, arrowhead=2, arrowsize=1.1,
                               arrowwidth=1.5, arrowcolor=RETRAINED, text="", standoff=7, startstandoff=7, row=row, col=1)

        cur = shown[-1]
        cur_y = cur["retrain"][after_key] if phase == "retrained" and cur["retrain"] else cur[key]
        fig.add_scatter(x=[upto], y=[cur_y], mode="markers", hoverinfo="skip", showlegend=False, cliponaxis=False,
                        marker=dict(size=24, color="rgba(0,0,0,0)", line=dict(color=INK, width=1.5)), row=row, col=1)

        fig.update_yaxes(range=[0, ymax], tickformat=fmt, gridcolor=GRID, zeroline=False, fixedrange=True,
                         title=dict(text=signal, font=dict(size=12, color=MUTED)), row=row, col=1)

    # The retrain, explained in a bubble above the point that was retrained (PSI panel).
    for r in shown:
        if done(r):
            rt = r["retrain"]
            fig.add_annotation(
                x=r["month"], y=r["score"], ax=0, ay=-46, showarrow=True, arrowhead=0, arrowwidth=1.2,
                arrowcolor=RETRAINED, standoff=8, bgcolor="#1c2330", bordercolor=RETRAINED, borderwidth=1, borderpad=6,
                align="left", font=dict(size=11, color=TEXT), yanchor="bottom", row=1, col=1,
                text=f"<b>retrained</b> · new reference: month {r['month']}<br>"
                     f"threshold {rt['old_threshold']:.3f} → {rt['new_threshold']:.3f}")
    if phase == "retraining":
        fig.add_annotation(x=upto, y=shown[-1]["score"], xshift=18, xanchor="left",
                           showarrow=False, font=dict(size=12, color=INK), row=1, col=1,
                           text=f"<b>retraining</b> on {shown[-1]['retrain']['trained_on']}…")
    fig.add_annotation(x=2.58, y=1, xref="x", yref="y domain", text="deployment →", showarrow=False,
                       xanchor="left", yanchor="top", font=dict(size=11, color=MUTED))

    ticks = []
    for m in MONTHS:
        t = f"<b>{m}</b><br><span style='font-size:11px;color:{MUTED}'>{month_role(m)}</span>"
        if m <= upto:
            d = timeline[m]["decision"]
            t += f"<br><span style='font-size:11px;color:{STYLE.get(d, NEUTRAL)[0]}'><b>{d}</b></span>"
        ticks.append(t)
    dark_layout(
        fig, CHART_HEIGHT, margin=dict(l=60, r=24, t=56, b=88),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.1, font=dict(size=12, color=TEXT)))
    for a in fig.layout.annotations[:2]:   # the two panel titles: left-aligned
        a.update(x=0, xanchor="left", font=dict(size=14, color=INK))
    fig.update_xaxes(range=[-0.5, 7.5], tickvals=MONTHS, ticktext=ticks, showgrid=False, zeroline=False, fixedrange=True)
    return fig


def rules_html(timeline, upto: int, phase: str, name: str = DEFAULT_MODEL) -> str:
    lv, rec = levels(name), timeline[upto]
    fl = flag_levels(name)
    fmt = lambda v, f: "never" if v is None else format(v, f)
    ranges = {"keep": "both signals below their alert levels",
              "alert": f"flag rate ≥ {fmt(fl['flag_alert'], '.1%')} or PSI ≥ {fmt(lv.get('alert'), '.3f')}",
              "retrain": f"flag rate ≥ {fmt(fl['flag_retrain'], '.1%')} or PSI ≥ {fmt(lv.get('retrain'), '.3f')}"}
    rules = "".join(
        f'<div class="rule{" active" if d == rec["decision"] else ""}">'
        f'<span class="dot" style="background:{STYLE[d][0]}"></span><span class="name">{d}</span>'
        f'<span class="range">{ranges[d]}</span></div>' for d in STYLE)

    retrained_now = phase == "retrained" and rec["retrain"]
    if retrained_now:
        threshold, reference, trained_on = rec["retrain"]["new_threshold"], upto, rec["retrain"]["trained_on"]
    else:
        threshold, reference, trained_on = rec["threshold"], rec["reference_month"], rec["trained_on"]
    history = [r for r in timeline if r["retrain"] and (r["month"] < upto or (r["month"] == upto and retrained_now))]
    changes = "".join(f'<li>after month {r["month"]}: {r["retrain"]["old_threshold"]:.3f} → '
                      f'<b>{r["retrain"]["new_threshold"]:.3f}</b></li>' for r in history) or "<li>none yet</li>"
    return f"""
<div class="side">
  <div class="card">
    <div class="card-title">Decision rules</div>
    {rules}
    <div class="muted small">Both signals need no labels. Flag rate: share of applications over the cutoff
    (validation: {fmt(fl['base_flag_rate'], '.1%')}). Levels chosen on the training months only: the flag rate
    where false alarms would reach 6.25% (alert) and 7.5% (retrain); the PSI of a shift 1.5× (alert) and 2×
    (retrain) the largest one seen between training months.</div>
  </div>
  <div class="card">
    <div class="card-title">Model</div>
    <div class="model-line"><b>{label(name)}</b>, trained on {trained_on}</div>
    <div class="model-line">reference month: <b>{reference}</b></div>
    <div class="model-line">threshold: <span class="mid">{threshold:.3f}</span></div>
    <div class="muted small">flags {fmt(fl['base_flag_rate'], '.1%')} of the reference month's applications</div>
    <div class="card-subtitle">Retrains: {len(history)}</div>
    <ul class="history">{changes}</ul>
  </div>
</div>"""


def state_html(timeline, upto: int, phase: str, name: str = DEFAULT_MODEL) -> str:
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
            event = (f'<div class="event"><b>Retrained</b> on {rt["trained_on"]} ({rt["rows"]:,} applications). '
                     f'Month {m} is the new reference, and the threshold chosen on it moves '
                     f'<b>{rt["old_threshold"]:.3f} → {rt["new_threshold"]:.3f}</b>. '
                     f'Against itself, month {m} now has PSI {rt["score_after"]:.3f}.</div>')
    frozen = ""
    if rec["model_version"] > 0:
        frozen = (f'<div class="muted small">Without any retraining, month {m} would have PSI '
                  f'{rec["frozen_score"]:.3f} against month 2 (<b>{rec["frozen_decision"]}</b>).</div>')
    return f"""
<div class="state">
  <div class="badge" style="background:{background}">
    <div class="word" style="color:{ink} !important">{html.escape(d.upper())}</div>
    <div class="meaning" style="color:{ink} !important">{MEANING.get(d, "")}</div>
  </div>
  <div class="detail">
    <div class="card-title">Month {m} · {month_role(m)}</div>
    <div class="big">flag rate {rec["flag_rate"]:.1%} · PSI {rec["score"]:.3f} <span class="muted unit">against month {rec["reference_month"]}</span></div>
    <ul class="reasons">{reasons}</ul>
    {event}{frozen}
  </div>
</div>"""


def message_html(title: str, body: str) -> str:
    return f'<div class="card"><div class="card-title">{title}</div><div>{body}</div></div>'


# ---------------------------------------------------------------------------
# Distributions: legitimate vs fraudulent, in one month or two
# ---------------------------------------------------------------------------

COLUMNS = [c for c in pd.read_csv(config.ROOT / "tests" / "fixtures" / "baf" / "Base.csv", nrows=0).columns
           if c not in ("fraud_bool", "month")]
COLUMNS = ["customer_age"] + [c for c in COLUMNS if c != "customer_age"]
SENTINEL_MISSING = {"prev_address_months_count", "current_address_months_count", "bank_months_count",
                    "session_length_in_minutes", "device_distinct_emails_8w"}   # -1 means missing


def missing_mask(col: str, v: pd.Series) -> pd.Series:
    if col in SENTINEL_MISSING:
        return v == -1
    if col == "intended_balcon_amount":
        return v < 0
    return v.isna()


GROUPS = [("legitimate", 0, LEGIT), ("fraud", 1, FRAUD)]


def compute_distributions() -> dict:
    """The distribution chart's bars for every column, month and group, for --precompute. Each bar is a
    share of that group's non-missing values that month. A column with 12 values or fewer is drawn as
    categories; any other is cut into 30 bins, the same bins in every month (0.5-99.5th percentile of all
    months, the rest clipped into the end bins), so two months compare bar for bar."""
    months = _default_state()["months"]
    out = {"counts": {str(m): {g: int((months[m]["fraud_bool"] == flag).sum()) for g, flag, _ in GROUPS}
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
            for g, flag, _ in GROUPS:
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


def distribution_figure(col: str, month: str, compare: str):
    """Drawn from models/demo/distributions.json: no data is read here."""
    dist = distributions()
    entry = dist["columns"][col]
    sel = [int(month)] + ([int(compare)] if compare not in (None, "", "none") and int(compare) != int(month) else [])
    categorical = entry["kind"] == "categorical"

    titles = []
    for m in sel:
        n = dist["counts"][str(m)]
        titles.append(f"<b>Month {m}</b> · {month_role(m)}   "
                      f"<span style='color:{MUTED}'>{n['legitimate']:,} legitimate · {n['fraud']:,} fraud</span>")
    fig = make_subplots(rows=1, cols=len(sel), shared_yaxes=True, subplot_titles=titles, horizontal_spacing=0.06)

    if not categorical:
        edges = np.array(entry["edges"])
        centers, width = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]

    notes = []
    for i, m in enumerate(sel, start=1):
        for name, _, color in GROUPS:
            group = entry["months"][str(m)][name]
            if group["missing"] > 0:
                notes.append(f"month {m} {name}: {group['missing']:.0%} missing")
            common = dict(name=name, legendgroup=name, showlegend=i == 1, marker_color=color, row=1, col=i)
            if categorical:
                fig.add_bar(x=entry["labels"], y=group["share"], **common,
                            hovertemplate=f"{col} = %{{x}}<br>%{{y:.1%}} of {name}<extra>month {m}</extra>")
            else:
                fig.add_bar(x=centers, y=group["share"], width=width, opacity=0.6, **common,
                            hovertemplate=f"{col} ≈ %{{x:.3g}}<br>%{{y:.1%}} of {name}<extra>month {m}</extra>")

    dark_layout(fig, 380, barmode="group" if categorical else "overlay", bargap=0.15 if categorical else 0.02,
                margin=dict(l=60, r=24, t=70, b=56),
                legend=dict(orientation="h", x=1, xanchor="right", y=1.2, font=dict(color=TEXT)))
    for a in fig.layout.annotations:   # subplot titles: left-aligned
        a.update(font=dict(size=13, color=INK), x=a.x - (0.5 / len(sel)) + 0.005, xanchor="left")
    fig.update_yaxes(tickformat=".0%", gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title_text="share of the group", title_font=dict(color=MUTED), row=1, col=1)
    fig.update_xaxes(title_text=col.replace("_", " ") + ("" if not notes else "   (missing values left out)"),
                     title_font=dict(color=MUTED), showgrid=False, type="category" if categorical else "linear")
    return fig, (" · ".join(notes) if notes else "")


def distribution_outputs(col, month, compare):
    try:
        fig, note = distribution_figure(col, month, compare)
    except Exception as e:   # keep the page up if one column can't be drawn
        hint = f" {PRECOMPUTE_HINT}" if isinstance(e, FileNotFoundError) else ""
        return None, f"Couldn't draw `{col}`: {html.escape(f'{type(e).__name__}: {e}')}.{hint}"
    return fig, (f"<span class='muted small'>{note}</span>" if note else "")


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def render(timeline, upto, phase, compare, col, name=DEFAULT_MODEL):
    fig, note = distribution_outputs(col, str(upto), compare)
    return (timeline_figure(timeline, upto, phase, name), rules_html(timeline, upto, phase, name),
            state_html(timeline, upto, phase, name), fig, note)


_LATEST: dict[str, int] = {}   # per browser tab: the id of its newest slideshow


def wait(seconds: float, current) -> bool:
    """Sleep, but give up as soon as a newer slideshow has started. False means stop."""
    end = time.time() + seconds
    while time.time() < end:
        if not current():
            return False
        time.sleep(0.1)
    return current()


def play(col, compare, name=DEFAULT_MODEL, request: gr.Request = None):
    """The slideshow. Yields one page state per step; the slider unlocks at the end. Picking another
    model starts a new slideshow, and this one stops at its next step."""
    session = getattr(request, "session_hash", None) or "local"
    run_id = _LATEST[session] = _LATEST.get(session, 0) + 1
    current = lambda: _LATEST.get(session) == run_id
    locked = gr.Slider(interactive=False)
    yield (None, "", message_html("Loading", f"Loading the saved run of the {html.escape(label(name))}."),
           None, "", locked, gr.Dropdown())
    try:
        timeline = simulate(name)
    except Exception as e:
        hint = PRECOMPUTE_HINT if isinstance(e, FileNotFoundError) else ""
        yield (None, "", message_html("Couldn't load the months", f"{html.escape(f'{type(e).__name__}: {e}')}<br>{hint}"),
               None, "", locked, gr.Dropdown())
        return
    for m, phase in frames(timeline):
        yield (*render(timeline, m, phase, compare, col, name), gr.Slider(value=m, interactive=False),
               gr.Dropdown(value=str(m)))
        if not wait(PAUSE[phase], current):
            return
    yield (*render(timeline, MONTHS[-1], final_phase(timeline[-1]), compare, col, name),
           gr.Slider(value=MONTHS[-1], interactive=True), gr.Dropdown(value=str(MONTHS[-1])))


def go_to(m, col, compare, name=DEFAULT_MODEL):
    timeline = simulate(name)
    m = int(m)
    return (*render(timeline, m, final_phase(timeline[m]), compare, col, name), gr.Dropdown(value=str(m)))


# ---------------------------------------------------------------------------
# Comparing the saved models
# ---------------------------------------------------------------------------

def comparison_figure(timelines: dict):
    """Two panels on their own axes: fraud caught (hindsight) and the flag rate the monitor watches."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09, subplot_titles=(
        "Fraud caught at 5% false alarms (recall, with hindsight labels)",
        "Flag rate at the model's cutoff (no labels: what the monitor sees)"))
    shown = [m for m in MONTHS if m >= 2]
    for name, tl in timelines.items():
        recs = [r for r in tl if r["month"] in shown]
        common = dict(name=label(name), legendgroup=name, mode="lines+markers", cliponaxis=False,
                      line=dict(color=color(name), width=2),
                      marker=dict(color=color(name), size=7))
        fig.add_scatter(x=shown, y=[r["recall"] for r in recs], row=1, col=1, **common,
                        customdata=[[r["decision"]] for r in recs],
                        hovertemplate=f"{label(name)}<br>month %{{x}}: recall %{{y:.1%}} · %{{customdata[0]}}<extra></extra>")
        fig.add_scatter(x=shown, y=[r["flag_rate"] for r in recs], row=1, col=2, showlegend=False, **common,
                        customdata=[[r["decision"]] for r in recs],
                        hovertemplate=f"{label(name)}<br>month %{{x}}: flag rate %{{y:.1%}} · %{{customdata[0]}}<extra></extra>")
        retrained = [r for r in recs if r["retrain"]]
        for col_i, key in ((1, "recall"), (2, "flag_rate")):
            fig.add_scatter(x=[r["month"] for r in retrained], y=[r[key] for r in retrained], row=1, col=col_i,
                            mode="markers", showlegend=False, legendgroup=name, hoverinfo="skip", cliponaxis=False,
                            marker=dict(size=17, color="rgba(0,0,0,0)", line=dict(color=color(name), width=2)))
    dark_layout(fig, 400, margin=dict(l=60, r=24, t=90, b=56),
                legend=dict(orientation="h", x=0, y=1.25, font=dict(size=12, color=TEXT)), hovermode="closest")
    for a in fig.layout.annotations:
        a.update(font=dict(size=13, color=INK))
    fig.update_xaxes(tickvals=shown, ticktext=[f"{m}<br><span style='font-size:11px;color:{MUTED}'>{month_role(m)}</span>"
                                                for m in shown], showgrid=False, zeroline=False, fixedrange=True)
    fig.update_yaxes(tickformat=".0%", gridcolor=GRID, zeroline=False, fixedrange=True)
    return fig


def comparison_html(timelines: dict, failed: dict) -> str:
    def avg(xs):
        return sum(xs) / len(xs)

    rows = []
    for name, tl in sorted(timelines.items(), key=lambda kv: -avg([r["recall"] for r in kv[1] if r["month"] >= 3])):
        dep = [r for r in tl if r["month"] >= 3]
        retrains = [str(r["month"]) for r in dep if r["retrain"]]
        alerts = [str(r["month"]) for r in dep if r["decision"] == "alert"]
        rows.append(
            f'<tr><td><span class="dot" style="background:{color(name)}"></span>{html.escape(label(name))}</td>'
            f'<td>{tl[2]["recall"]:.1%}</td><td><b>{avg([r["recall"] for r in dep]):.1%}</b></td>'
            f'<td>{min(r["recall"] for r in dep):.1%}</td>'
            f'<td>{avg([r["frozen_recall"] for r in dep]):.1%}</td>'
            f'<td>{max(r["flag_rate"] for r in dep):.1%}</td>'
            f'<td>{", ".join(retrains) or "none"}</td><td>{", ".join(alerts) or "none"}</td></tr>')
    notes = "".join(f'<div class="muted small">{html.escape(label(n))} left out: {html.escape(e)}</div>'
                    for n, e in failed.items())
    return f"""
<div class="card">
  <div class="card-title">Models side by side, months 3-7</div>
  <div class="table-wrap"><table class="compare">
    <tr><th>model</th><th>recall, month 2</th><th>recall, months 3-7</th><th>worst month</th>
        <th>if never retrained</th><th>highest flag rate</th><th>retrained after month</th><th>alerts</th></tr>
    {"".join(rows)}
  </table></div>
  <div class="muted small">Recall is the share of fraud caught at a 5% false-alarm rate, measured with the labels in
  hindsight: it ranks the models but the monitor never sees it. Each model runs through the same monitor
  (its own cutoff and levels, chosen the same way on its training months) and retrains when it says so; circles on the
  chart mark those retrains.</div>{notes}
</div>"""


def compare_models():
    yield None, message_html("Comparing", "Loading every model's saved run.")
    timelines, failed = {}, {}
    for name in AVAILABLE:
        try:
            timelines[name] = simulate(name)
        except Exception as e:   # e.g. no saved run for it in models/demo/
            failed[name] = f"{type(e).__name__}: {e}"
    if not timelines:
        yield None, comparison_html({}, failed)
        return
    yield comparison_figure(timelines), comparison_html(timelines, failed)


CSS = """
.gradio-container {max-width: 1240px !important; margin: 0 auto !important; font-family: %(font)s;}
#hero h1 {font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em; margin: 0.3rem 0 0.2rem;}
#hero p {color: var(--body-text-color-subdued); font-size: 1.02rem; max-width: 920px;}
.card {background: var(--block-background-fill); border: 1px solid var(--border-color-primary); border-radius: 14px;
       padding: 16px 18px;}
.card-title {font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--body-text-color-subdued);
             font-weight: 700; margin-bottom: 10px;}
.card-subtitle {font-weight: 700; margin-top: 12px;}
.rule {display: flex; align-items: center; gap: 10px; padding: 7px 10px; border-radius: 9px; margin: 2px 0;}
.rule.active {background: rgba(255, 255, 255, 0.06); box-shadow: inset 0 0 0 1px var(--border-color-primary);}
.rule .dot {width: 12px; height: 12px; border-radius: 50%%; flex: none;}
.rule .name {font-weight: 700; width: 62px;}
.rule .range {color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums;}
.model-line {margin-bottom: 4px;}
.mid {font-size: 1.35rem; font-weight: 800; font-variant-numeric: tabular-nums;}
.big {font-size: 2rem; font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1.15; margin-top: 8px;}
.big .unit {font-size: 1rem; font-weight: 500;}
.muted {color: var(--body-text-color-subdued);}
.small {font-size: 0.84rem; margin-top: 6px; line-height: 1.4;}
.history {margin: 6px 0 0 1.1em; padding: 0; font-variant-numeric: tabular-nums;}
.state {display: flex; gap: 20px; align-items: stretch; background: var(--block-background-fill);
        border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 16px;}
.badge {min-width: 230px; max-width: 260px; border-radius: 12px; padding: 18px 20px; display: flex;
        flex-direction: column; justify-content: center;}
.badge .word {font-size: 2.1rem; font-weight: 800 !important; letter-spacing: 0.06em; line-height: 1;}
.badge .meaning {font-size: 0.92rem; margin-top: 8px; line-height: 1.35;}
.detail {flex: 1;}
.reasons {margin: 8px 0 0 1.1em; padding: 0;}
.table-wrap {overflow-x: auto;}
.compare {width: 100%%; border-collapse: collapse; font-variant-numeric: tabular-nums;}
.compare th {text-align: left; font-weight: 600; color: var(--body-text-color-subdued); font-size: 0.84rem;
             padding: 6px 10px; border-bottom: 1px solid var(--border-color-primary);}
.compare td {padding: 8px 10px; border-bottom: 1px solid var(--border-color-primary); white-space: nowrap;}
.compare .dot {display: inline-block; width: 10px; height: 10px; border-radius: 50%%; margin-right: 8px;}
.event {margin-top: 12px; padding: 10px 14px; border-radius: 10px; background: rgba(57, 135, 229, 0.14);
        border-left: 4px solid #3987e5;}

/* The two cards beside the chart share the chart's height. */
#chart-row {align-items: stretch;}
#side-col > div, #side-col .html-container, #side-col .prose {height: 100%%;}   /* the row stretches #side-col */
.side {height: 100%%; display: flex; flex-direction: column; gap: 12px;}
.side .card {flex: 1 1 auto; margin: 0;}
""" % {"font": FONT}

# The charts are drawn for a dark page, so the page always opens in dark mode.
FORCE_DARK = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'dark') {
    url.searchParams.set('__theme', 'dark');
    window.location.href = url.href;
  }
}"""
THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="zinc")
STYLE_KWARGS = {"theme": THEME, "css": CSS, "js": FORCE_DARK}
STYLE_IN_LAUNCH = all(k in inspect.signature(gr.Blocks.launch).parameters for k in STYLE_KWARGS)   # Gradio 6+

with gr.Blocks(title="Is the fraud model going stale?", **({} if STYLE_IN_LAUNCH else STYLE_KWARGS)) as demo:
    gr.Markdown(
        "# Is the fraud model going stale?\n"
        "A model trained on months 0-1 of bank account applications scores how risky each one is "
        "(pick which model below). "
        "Month 2 is its reference: each month, the monitor compares the model's scores with the reference month's "
        "using the **population stability index (PSI)**, and counts the share of applications over the cutoff "
        "(the **flag rate**). When either signal moves, the applications no longer look like the ones the model "
        "learned from: the monitor raises an **alert**, and past a second level it **retrains** the model.",
        elem_id="hero")
    with gr.Row(elem_id="controls"):
        model_pick = gr.Dropdown([(label(n), n) for n in AVAILABLE], value=DEFAULT_MODEL, label="Model",
                                 scale=0, min_width=300)
        slider = gr.Slider(0, 7, value=0, step=1, label="Month (unlocks when the slideshow ends)", interactive=False, scale=1)
    with gr.Row(equal_height=True, elem_id="chart-row"):
        with gr.Column(scale=3):
            timeline_plot = gr.Plot(show_label=False)
        with gr.Column(scale=1, min_width=280, elem_id="side-col"):
            rules = gr.HTML()
    state = gr.HTML()

    gr.Markdown("## Which model holds up best?\nRuns every model saved in `models/` through the same monitor, "
                "months 2-7.")
    compare_btn = gr.Button("Compare models", variant="secondary", scale=0, min_width=200)
    compare_plot = gr.Plot(show_label=False)
    compare_table = gr.HTML()

    gr.Markdown("## What do the applications look like?\nEach bar is the share of that group's applications, so "
                "the rare fraud cases (about 1%) are comparable with the legitimate ones.")
    with gr.Row():
        column = gr.Dropdown([(c.replace("_", " "), c) for c in COLUMNS], value="customer_age", label="Column", scale=2)
        dist_month = gr.Dropdown([(f"{m} · {month_role(m)}", str(m)) for m in MONTHS], value="0",
                                 label="Month (follows the slideshow)", scale=1)
        compare = gr.Dropdown([("no comparison", "none")] + [(f"{m} · {month_role(m)}", str(m)) for m in MONTHS],
                              value="none", label="Compare with month", scale=1)
    dist_plot = gr.Plot(show_label=False)
    dist_note = gr.HTML()

    show_outputs = [timeline_plot, rules, state, dist_plot, dist_note]
    play_outputs = show_outputs + [slider, dist_month]
    quiet = dict(show_progress="hidden")   # no loading outlines flashing on every step of the slideshow
    play_inputs = [column, compare, model_pick]
    demo.load(play, inputs=play_inputs, outputs=play_outputs, concurrency_limit=8, **quiet)
    # Picking a model plays its months. "multiple" so a pick mid-slideshow isn't ignored; play()
    # stops the older slideshow itself.
    model_pick.input(play, inputs=play_inputs, outputs=play_outputs, concurrency_limit=8,
                     trigger_mode="multiple", **quiet)
    slider.input(go_to, inputs=[slider, column, compare, model_pick], outputs=show_outputs + [dist_month], **quiet)
    compare_btn.click(compare_models, outputs=[compare_plot, compare_table], concurrency_limit=2,
                      trigger_mode="once", **quiet)
    for control in (column, dist_month, compare):
        control.input(distribution_outputs, inputs=[column, dist_month, compare], outputs=[dist_plot, dist_note], **quiet)

if STYLE_IN_LAUNCH:   # so that app.demo.launch(share=True) from Colab gets the styling too
    _launch = demo.launch
    demo.launch = lambda *args, **kwargs: _launch(*args, **{**STYLE_KWARGS, **kwargs})


if __name__ == "__main__":
    import sys
    if "--precompute" in sys.argv:
        precompute(force="--force" in sys.argv)
    else:
        demo.launch(share="google.colab" in sys.modules)
