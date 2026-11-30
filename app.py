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
predict(). When the slideshow ends, the slider moves through the months. The model picker
replays the slideshow with any model saved in models/ (the default one uses thresholds.json,
the others are calibrated the same way when picked), and "Compare models" runs every saved
model through the same monitor side by side. Under the
decision, a chart compares legitimate and fraudulent applications on any column, in one
month or two.

Decisions and levels come from predict() and models/thresholds.json, so new levels show
up here without editing this file. The first run scores every month and caches the result
in data/, so later starts are quick.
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
CACHE_VERSION = "4"   # bump when the simulation below changes, so old caches are ignored
MODEL_FILE = getattr(predict_module, "MODEL_FILE", "decision_tree.joblib")
DEFAULT_MODEL = MODEL_FILE.removesuffix(".joblib")
AVAILABLE = [DEFAULT_MODEL] + sorted(p.stem for p in config.MODELS_DIR.glob("*.joblib") if p.stem != DEFAULT_MODEL)

# Dark theme. Series colours are the dark steps of the dataviz reference palette; status colours
# are its fixed status steps, always shown next to the word they stand for.
FONT = "Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
INK, TEXT, MUTED, GRID = "#f4f4f5", "#d4d4d8", "#a1a1aa", "#2e2e33"
LEGIT, FRAUD, RETRAINED = "#3987e5", "#e66767", "#3987e5"
# Per decision: (mark on the chart, text on the badge, badge background).
STYLE = {"keep": ("#0ca30c", "#7ee07e", "rgba(12, 163, 12, 0.16)"),
         "alert": ("#fab219", "#fdd27a", "rgba(250, 178, 25, 0.16)"),
         "retrain": ("#d03b3b", "#ff9d9d", "rgba(208, 59, 59, 0.20)")}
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
    """The alert and retrain levels on the PSI, when thresholds.json has them (None means never)."""
    t = base_model(name)["thresholds"]
    return {k: float(t[k]) for k in ("alert", "retrain") if isinstance(t.get(k), (int, float))}


def flag_levels(name: str = DEFAULT_MODEL) -> dict:
    """The alert and retrain levels on the flag rate, and the validation flag rate."""
    t = base_model(name)["thresholds"]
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


def _cache_path(name: str):
    """The cache is only reused for the same model, levels, monitor code and data file."""
    h = hashlib.sha256(f"{CACHE_VERSION}|{name}|{DEFAULT_MODEL}".encode())
    for path in (config.MODELS_DIR / "thresholds.json", config.MODELS_DIR / f"{name}.joblib",
                 config.ROOT / "src" / "predict.py", config.ROOT / "src" / "monitor.py",
                 config.ROOT / "src" / "features.py", config.ROOT / "src" / "decision.py",
                 config.ROOT / "src" / "models.py"):
        h.update(path.read_bytes())
    base_csv = data._find_local(data._dataset_dir(None, "baf"), "Base.csv")
    if base_csv is not None:
        h.update(f"{base_csv.resolve()}|{base_csv.stat().st_size}|{base_csv.stat().st_mtime_ns}".encode())
    return config.ROOT / "data" / f"demo_timeline_{name}_{h.hexdigest()[:12]}.json"


def recall_at_5(model, rows) -> float:
    """Share of the month's fraud caught at a 5% false-alarm rate. Needs the labels, so it is
    hindsight: shown to compare models, never used by the monitor."""
    return float(metrics.recall_at_fpr(rows["fraud_bool"], monitor.score(model, rows), 0.05))


@functools.lru_cache(maxsize=None)
def simulate(name: str = DEFAULT_MODEL) -> list[dict]:
    """One record per month: what predict() said, and the retrain that followed, if any."""
    cache = _cache_path(name)
    if cache.exists():
        return json.loads(cache.read_text())

    base = base_model(name)
    state, version, timeline = base, 0, []
    threshold = float(base["thresholds"]["threshold"])
    reference_month, trained_on = 2, "months 0-1"
    for m in MONTHS:
        out = predict(m, model=state)
        frozen = out if version == 0 else predict(m, model=base)
        rec = {"month": m, "score": float(out["score"]), "flag_rate": float(out["flag_rate"]),
               "decision": out["decision"], "reasons": out["reasons"],
               "frozen_score": float(frozen["score"]), "frozen_decision": frozen["decision"],
               "threshold": threshold, "reference_month": reference_month, "trained_on": trained_on,
               "model_version": version, "retrain": None,
               "recall": recall_at_5(fitted_model(state), state["months"][m]),
               "frozen_recall": None}
        rec["frozen_recall"] = rec["recall"] if version == 0 else recall_at_5(fitted_model(base), base["months"][m])
        if out["decision"] == "retrain" and m >= FIRST_DEPLOYMENT_MONTH:
            new_state, info = retrain(state, m)
            version += 1
            rec["retrain"] = {"trained_on": f"months 0-{m - 1}", "rows": info["rows"], "seconds": info["seconds"],
                              "old_threshold": threshold, "new_threshold": info["threshold"],
                              "score_after": float(predict(m, model=new_state)["score"])}
            state, threshold = new_state, info["threshold"]
            reference_month, trained_on = m, f"months 0-{m - 1}"
        timeline.append(rec)

    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(timeline, indent=1))
    return timeline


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

CHART_HEIGHT = 480


def dark_layout(fig, height, **kwargs):
    fig.update_layout(
        height=height, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT, size=13),
        hoverlabel=dict(bgcolor="#27272a", bordercolor="#3f3f46", font=dict(family=FONT, size=12, color=INK)),
        **kwargs)


def timeline_figure(timeline, upto: int, phase: str, name: str = DEFAULT_MODEL):
    lv = levels(name)
    ymax = max([r["score"] for r in timeline] + [r["frozen_score"] for r in timeline]
               + list(lv.values()) + [0.02]) * 1.25
    shown = [r for r in timeline if r["month"] <= upto]
    done = lambda r: r["retrain"] and (r["month"] < upto or phase == "retrained")
    fig = go.Figure()

    # The decision zones, the same ones listed beside the chart.
    if {"alert", "retrain"} <= lv.keys():
        for y0, y1, name in [(0, lv["alert"], "keep"), (lv["alert"], lv["retrain"], "alert"), (lv["retrain"], ymax, "retrain")]:
            fig.add_hrect(y0=y0, y1=y1, fillcolor=STYLE[name][0], opacity=0.09, line_width=0, layer="below")
        for name in ("alert", "retrain"):
            fig.add_hline(y=lv[name], line=dict(color=STYLE[name][0], width=1, dash="dot"), layer="below")
    fig.add_vline(x=2.5, line=dict(color="#52525b", width=1, dash="dash"), layer="below")
    fig.add_annotation(x=2.58, y=ymax, text="deployment →", showarrow=False, xanchor="left", yanchor="top",
                       font=dict(size=11, color=MUTED))

    if any(r["retrain"] for r in timeline):
        fig.add_scatter(x=[r["month"] for r in shown], y=[r["frozen_score"] for r in shown], mode="lines+markers",
                        name="if never retrained", line=dict(color="#71717a", width=2, dash="dot"),
                        marker=dict(size=6, color="#71717a"), cliponaxis=False,
                        hovertemplate="Month %{x}, never retrained: PSI %{y:.3f}<extra></extra>")

    xs, ys = [], []
    for r in shown:
        xs.append(r["month"]); ys.append(r["score"])
        if done(r):
            xs.append(r["month"]); ys.append(r["retrain"]["score_after"])
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#a1a1aa", width=2.5), hoverinfo="skip",
                    showlegend=False, cliponaxis=False)

    fig.add_scatter(
        x=[r["month"] for r in shown], y=[r["score"] for r in shown], mode="markers+text", cliponaxis=False,
        text=[r["decision"] for r in shown], textposition="top center", textfont=dict(size=12, color=TEXT),
        marker=dict(size=15, color=[STYLE.get(r["decision"], NEUTRAL)[0] for r in shown], line=dict(color="#18181b", width=2)),
        customdata=[[r["decision"], r["reference_month"]] for r in shown], showlegend=False,
        hovertemplate="Month %{x}: <b>%{customdata[0]}</b><br>PSI %{y:.3f} against month %{customdata[1]}<extra></extra>")

    after = [r for r in shown if done(r)]
    if after:
        fig.add_scatter(
            x=[r["month"] for r in after], y=[r["retrain"]["score_after"] for r in after], mode="markers",
            name="after retraining", cliponaxis=False,
            marker=dict(size=13, color="#18181b", line=dict(color=RETRAINED, width=3)),
            hovertemplate="Month %{x} after retraining: PSI %{y:.3f} (it is the new reference)<extra></extra>")
    for r in after:
        rt = r["retrain"]
        fig.add_annotation(x=r["month"], y=rt["score_after"], ax=r["month"], ay=r["score"], xref="x", yref="y",
                           axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2,
                           arrowcolor=RETRAINED, text="", standoff=9, startstandoff=9)
        fig.add_annotation(x=r["month"], y=(r["score"] + rt["score_after"]) / 2, xshift=12, xanchor="left",
                           showarrow=False, align="left", font=dict(size=11, color=TEXT),
                           text=f"<b>retrained</b><br>new reference: month {r['month']}<br>"
                                f"threshold {rt['old_threshold']:.3f} → {rt['new_threshold']:.3f}")

    cur = shown[-1]
    cur_y = cur["retrain"]["score_after"] if phase == "retrained" and cur["retrain"] else cur["score"]
    fig.add_scatter(x=[upto], y=[cur_y], mode="markers", hoverinfo="skip", showlegend=False, cliponaxis=False,
                    marker=dict(size=32, color="rgba(0,0,0,0)", line=dict(color=INK, width=2)))
    if phase == "retraining":
        fig.add_annotation(x=upto, y=cur["score"], xshift=22, xanchor="left", showarrow=False,
                           font=dict(size=12, color=INK), text=f"<b>retraining</b> on {cur['retrain']['trained_on']}…")

    dark_layout(
        fig, CHART_HEIGHT, margin=dict(l=60, r=24, t=52, b=64),
        title=dict(text="How far the model's scores have drifted: PSI against the reference month",
                   x=0.01, y=0.97, font=dict(size=15, color=INK)),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.07, font=dict(size=12, color=TEXT)),
        xaxis=dict(range=[-0.5, 7.5], tickvals=MONTHS, showgrid=False, zeroline=False, fixedrange=True,
                   ticktext=[f"<b>{m}</b><br><span style='font-size:11px;color:{MUTED}'>{month_role(m)}</span>" for m in MONTHS]),
        yaxis=dict(range=[0, ymax], tickformat=".3~f", gridcolor=GRID, zeroline=False, fixedrange=True,
                   title=dict(text="PSI", font=dict(size=12, color=MUTED))),
    )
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
    (validation: {fmt(fl['base_flag_rate'], '.1%')}). PSI rule of thumb: under 0.1 stable, over 0.25 a large shift.
    Levels chosen by cost on past months once their labels arrived.</div>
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


def distribution_figure(col: str, month: str, compare: str):
    months = base_model()["months"]
    sel = [int(month)] + ([int(compare)] if compare not in (None, "", "none") and int(compare) != int(month) else [])
    data_by_month = {m: months[m] for m in sel}
    values = pd.concat([data_by_month[m][col] for m in sel])
    present = values[~missing_mask(col, values)]
    categorical = not pd.api.types.is_numeric_dtype(values) or present.nunique() <= 12

    titles = []
    for m in sel:
        y = data_by_month[m]["fraud_bool"]
        titles.append(f"<b>Month {m}</b> · {month_role(m)}   "
                      f"<span style='color:{MUTED}'>{int((y == 0).sum()):,} legitimate · {int((y == 1).sum()):,} fraud</span>")
    fig = make_subplots(rows=1, cols=len(sel), shared_yaxes=True, subplot_titles=titles, horizontal_spacing=0.06)

    if categorical:
        cats = sorted(present.unique()) if pd.api.types.is_numeric_dtype(values) else present.value_counts().index.tolist()
        labels = [str(int(c)) if isinstance(c, (int, float, np.integer, np.floating)) and float(c).is_integer() else str(c)
                  for c in cats]
    else:
        lo, hi = np.percentile(present, [0.5, 99.5])
        edges = np.linspace(lo, hi if hi > lo else lo + 1, 31)
        centers, width = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]

    notes = []
    for i, m in enumerate(sel, start=1):
        rows = data_by_month[m]
        for name, flag, color in [("legitimate", 0, LEGIT), ("fraud", 1, FRAUD)]:
            v = rows.loc[rows["fraud_bool"] == flag, col]
            miss = missing_mask(col, v)
            if miss.any():
                notes.append(f"month {m} {name}: {miss.mean():.0%} missing")
            v = v[~miss]
            n = max(len(v), 1)
            common = dict(name=name, legendgroup=name, showlegend=i == 1, marker_color=color, row=1, col=i)
            if categorical:
                share = v.value_counts().reindex(cats, fill_value=0) / n
                fig.add_bar(x=labels, y=share.values, **common,
                            hovertemplate=f"{col} = %{{x}}<br>%{{y:.1%}} of {name}<extra>month {m}</extra>")
            else:
                counts, _ = np.histogram(np.clip(v, lo, hi), bins=edges)
                fig.add_bar(x=centers, y=counts / n, width=width, opacity=0.6, **common,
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
        return None, f"Couldn't draw `{col}`: {type(e).__name__}: {e}"
    return fig, (f"<span class='muted small'>{note}</span>" if note else "")


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def render(timeline, upto, phase, compare, col, name=DEFAULT_MODEL):
    fig, note = distribution_outputs(col, str(upto), compare)
    return (timeline_figure(timeline, upto, phase, name), rules_html(timeline, upto, phase, name),
            state_html(timeline, upto, phase, name), fig, note)


def play(col, compare, name=DEFAULT_MODEL):
    """The slideshow. Yields one page state per step; the slider unlocks at the end."""
    locked = gr.Slider(interactive=False)
    yield (None, "", message_html("Loading", f"Scoring the months with the {html.escape(label(name))}. "
                                  "The first run of a model can take a few minutes; later runs use a cache."),
           None, "", locked, gr.Dropdown())
    try:
        timeline = simulate(name)
    except Exception as e:
        hint = ("Base.csv isn't in data/baf/. Run <code>python -c \"from src import data; data.load_track10()\"</code> "
                "once to download it." if isinstance(e, FileNotFoundError) else "")
        yield (None, "", message_html("Couldn't score the months", f"{html.escape(f'{type(e).__name__}: {e}')}<br>{hint}"),
               None, "", locked, gr.Dropdown())
        return
    for m, phase in frames(timeline):
        yield (*render(timeline, m, phase, compare, col, name), gr.Slider(value=m, interactive=False),
               gr.Dropdown(value=str(m)))
        time.sleep(PAUSE[phase])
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
                      marker=dict(color=color(name), size=8, line=dict(color="#18181b", width=2)))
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
  (its own cutoff and levels, chosen by the same cost table) and retrains when it says so; circles on the
  chart mark those retrains.</div>{notes}
</div>"""


def compare_models():
    yield None, message_html("Comparing", "Scoring every saved model through the monitor. "
                             "The first run retrains some of them and can take several minutes; later runs use a cache.")
    timelines, failed = {}, {}
    for name in AVAILABLE:
        try:
            timelines[name] = simulate(name)
        except Exception as e:   # e.g. xgboost not installed on this machine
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
        "using the **population stability index (PSI)**. When the scores drift, the applications no longer look "
        "like the ones the model learned from: the monitor raises an **alert**, and past a second level it "
        "**retrains** the model.",
        elem_id="hero")
    with gr.Row(elem_id="controls"):
        replay = gr.Button("▶  Play the months", variant="primary", scale=0, min_width=200)
        model_pick = gr.Dropdown([(label(n), n) for n in AVAILABLE], value=DEFAULT_MODEL, label="Model",
                                 scale=0, min_width=240)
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
    on_load = demo.load(play, inputs=play_inputs, outputs=play_outputs, concurrency_limit=8, **quiet)
    on_play = replay.click(play, inputs=play_inputs, outputs=play_outputs, cancels=[on_load], concurrency_limit=8,
                           trigger_mode="once", **quiet)   # a second click while it plays is ignored
    model_pick.input(play, inputs=play_inputs, outputs=play_outputs, cancels=[on_load, on_play],
                     concurrency_limit=8, **quiet)   # a new model replays the slideshow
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
    demo.launch(share="google.colab" in sys.modules)
