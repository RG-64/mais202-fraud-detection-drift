"""The demo for Track 10: is the fraud model going stale?

    python app.py                              # local, then open the address it prints
    import app; app.demo.launch(share=True)    # from a Colab cell, gives a public link

The page plays months 0-7 as a slideshow. Each month is scored with predict(), which
returns the score (the share of the month's applications the tree flags), the decision
(keep, alert or retrain) and the reasons. When predict() says retrain, the page retrains
the tree the way section 15 of the notebook does: same settings, fitted on months 0 to m-1,
with a new 5% FPR threshold chosen on month m. Later months are then scored with the new
model, still through predict(). When the slideshow ends, the slider moves through the months.
Under the decision, a chart compares legitimate and fraudulent applications on any column,
in one month or two.

Decisions and levels come from predict() and models/thresholds.json, so new thresholds show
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
from src import data, features, metrics
from src.predict import load_model, predict

if config.require_track() != 10:
    raise SystemExit("This demo is written for Track 10.")

MONTHS = list(range(8))
FIRST_DEPLOYMENT_MONTH = 3
CACHE_VERSION = "1"   # bump when the simulation below changes, so old caches are ignored

FONT = "Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
INK, MUTED, GRID = "#101828", "#667085", "#eef0f3"
LEGIT, FRAUD, RETRAINED = "#2a78d6", "#e0453a", "#2a78d6"
# Per decision: (mark on the chart, text on the badge, badge background).
STYLE = {"keep": ("#2e9d63", "#0b5d33", "#e3f4ea"),
         "alert": ("#e3a008", "#7a5200", "#fff4d6"),
         "retrain": ("#d0453a", "#8c1d15", "#fde4e1")}
NEUTRAL = ("#98a2b3", "#344054", "#f2f4f7")
MEANING = {"keep": "The model behaves the way it did on validation.",
           "alert": "The model flags more applications than it should. Worth a look.",
           "retrain": "The model has drifted too far. Retrain it on recent months."}


def month_role(m: int) -> str:
    return {0: "train", 1: "train", 2: "validation"}.get(m, "deployment")


# ---------------------------------------------------------------------------
# The simulation: score each month, retrain when predict() says so
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def base_model() -> dict:
    """What predict() loads: the saved tree, models/thresholds.json and the applications of every month."""
    return load_model()


def levels() -> dict:
    """The alert and retrain levels on the flag rate, when thresholds.json has them."""
    t = base_model()["thresholds"]
    return {k: float(t[k]) for k in ("alert", "retrain") if isinstance(t.get(k), (int, float))}


def retrain(state: dict, month: int):
    """Refit the tree's settings on months 0..month-1, then choose the 5% FPR threshold on `month`."""
    months = state["months"]
    fit_rows = pd.concat([months[m] for m in range(month)], ignore_index=True)
    start = time.time()
    tree = clone(state["decision_tree"]).fit(features.build_features(fit_rows), fit_rows["fraud_bool"])
    held_out = months[month]
    scores = tree.predict_proba(features.build_features(held_out))[:, 1]
    threshold = float(metrics.threshold_at_fpr(held_out["fraud_bool"], scores, 0.05))
    new_state = {**state, "decision_tree": tree, "thresholds": {**state["thresholds"], "threshold": threshold}}
    return new_state, {"rows": len(fit_rows), "seconds": round(time.time() - start, 1)}


def _cache_path():
    """The cache is only reused for the same model, thresholds and data file."""
    h = hashlib.sha256(CACHE_VERSION.encode())
    for name in ("thresholds.json", "decision_tree.joblib"):
        h.update((config.MODELS_DIR / name).read_bytes())
    base_csv = data._find_local(data._dataset_dir(None, "baf"), "Base.csv")
    if base_csv is not None:
        h.update(f"{base_csv.resolve()}|{base_csv.stat().st_size}|{base_csv.stat().st_mtime_ns}".encode())
    return config.ROOT / "data" / f"demo_timeline_{h.hexdigest()[:12]}.json"


@functools.lru_cache(maxsize=1)
def simulate() -> list[dict]:
    """One record per month: what predict() said, and the retrain that followed, if any."""
    cache = _cache_path()
    if cache.exists():
        return json.loads(cache.read_text())

    base = base_model()
    state, version, timeline = base, 0, []
    for m in MONTHS:
        out = predict(m, model=state)
        frozen = out if version == 0 else predict(m, model=base)
        rec = {"month": m, "score": float(out["score"]), "decision": out["decision"], "reasons": out["reasons"],
               "frozen_score": float(frozen["score"]), "frozen_decision": frozen["decision"],
               "threshold": float(state["thresholds"]["threshold"]), "model_version": version, "retrain": None}
        if out["decision"] == "retrain" and m >= FIRST_DEPLOYMENT_MONTH:
            new_state, info = retrain(state, m)
            version += 1
            rec["retrain"] = {"trained_on": f"months 0-{m - 1}", **info,
                              "old_threshold": rec["threshold"],
                              "new_threshold": float(new_state["thresholds"]["threshold"]),
                              "score_after": float(predict(m, model=new_state)["score"])}
            state = new_state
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

def timeline_figure(timeline, upto: int, phase: str):
    lv = levels()
    ymax = max([r["score"] for r in timeline] + [r["frozen_score"] for r in timeline]
               + list(lv.values()) + [0.06]) * 1.22
    shown = [r for r in timeline if r["month"] <= upto]
    done = lambda r: r["retrain"] and (r["month"] < upto or phase == "retrained")
    fig = go.Figure()

    # The decision zones, the same ones listed beside the chart.
    if {"alert", "retrain"} <= lv.keys():
        for y0, y1, name in [(0, lv["alert"], "keep"), (lv["alert"], lv["retrain"], "alert"), (lv["retrain"], ymax, "retrain")]:
            fig.add_hrect(y0=y0, y1=y1, fillcolor=STYLE[name][0], opacity=0.08, line_width=0, layer="below")
        for name in ("alert", "retrain"):
            fig.add_hline(y=lv[name], line=dict(color=STYLE[name][0], width=1, dash="dot"), layer="below")
    fig.add_vline(x=2.5, line=dict(color="#d0d5dd", width=1, dash="dash"), layer="below")
    fig.add_annotation(x=2.58, y=ymax, text="deployment →", showarrow=False, xanchor="left", yanchor="top",
                       font=dict(size=11, color=MUTED))

    if any(r["retrain"] for r in timeline):
        fig.add_scatter(x=[r["month"] for r in shown], y=[r["frozen_score"] for r in shown], mode="lines+markers",
                        name="if never retrained", line=dict(color="#b8bfca", width=2, dash="dot"),
                        marker=dict(size=6, color="#b8bfca"),
                        hovertemplate="Month %{x}, never retrained: %{y:.1%} flagged<extra></extra>")

    xs, ys = [], []
    for r in shown:
        xs.append(r["month"]); ys.append(r["score"])
        if done(r):
            xs.append(r["month"]); ys.append(r["retrain"]["score_after"])
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#475467", width=2.5), hoverinfo="skip", showlegend=False)

    fig.add_scatter(
        x=[r["month"] for r in shown], y=[r["score"] for r in shown], mode="markers+text",
        text=[r["decision"] for r in shown], textposition="top center", textfont=dict(size=12, color="#344054"),
        marker=dict(size=15, color=[STYLE.get(r["decision"], NEUTRAL)[0] for r in shown], line=dict(color="white", width=2)),
        customdata=[[r["decision"], r["threshold"]] for r in shown], showlegend=False,
        hovertemplate="Month %{x}: <b>%{customdata[0]}</b><br>%{y:.1%} of applications flagged"
                      "<br>model threshold %{customdata[1]:.3f}<extra></extra>")

    after = [r for r in shown if done(r)]
    if after:
        fig.add_scatter(
            x=[r["month"] for r in after], y=[r["retrain"]["score_after"] for r in after], mode="markers",
            name="after retraining", marker=dict(size=13, color="white", line=dict(color=RETRAINED, width=3)),
            customdata=[[r["retrain"]["new_threshold"]] for r in after],
            hovertemplate="Month %{x} after retraining: %{y:.1%} flagged<br>new threshold %{customdata[0]:.3f}<extra></extra>")
    for r in after:
        rt = r["retrain"]
        fig.add_annotation(x=r["month"], y=rt["score_after"], ax=r["month"], ay=r["score"], xref="x", yref="y",
                           axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2,
                           arrowcolor=RETRAINED, text="", standoff=9, startstandoff=9)
        fig.add_annotation(x=r["month"], y=(r["score"] + rt["score_after"]) / 2, xshift=12, xanchor="left",
                           showarrow=False, align="left", font=dict(size=11, color="#344054"),
                           text=f"<b>retrained</b><br>threshold {rt['old_threshold']:.3f} → {rt['new_threshold']:.3f}")

    cur = shown[-1]
    cur_y = cur["retrain"]["score_after"] if phase == "retrained" and cur["retrain"] else cur["score"]
    fig.add_scatter(x=[upto], y=[cur_y], mode="markers", hoverinfo="skip", showlegend=False,
                    marker=dict(size=32, color="rgba(0,0,0,0)", line=dict(color=INK, width=2)))
    if phase == "retraining":
        fig.add_annotation(x=upto, y=cur["score"], xshift=22, xanchor="left", showarrow=False,
                           font=dict(size=12, color=INK), text=f"<b>retraining</b> on {cur['retrain']['trained_on']}…")

    fig.update_layout(
        height=440, margin=dict(l=56, r=24, t=48, b=64), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family=FONT, color="#344054", size=13),
        title=dict(text="Share of each month's applications the model flags", x=0.01, y=0.97,
                   font=dict(size=15, color=INK)),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.08, font=dict(size=12)),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, size=12)),
        xaxis=dict(range=[-0.5, 7.5], tickvals=MONTHS, showgrid=False, zeroline=False, fixedrange=True,
                   ticktext=[f"<b>{m}</b><br><span style='font-size:11px;color:{MUTED}'>{month_role(m)}</span>" for m in MONTHS]),
        yaxis=dict(range=[0, ymax], tickformat=".0%", gridcolor=GRID, zeroline=False, fixedrange=True),
    )
    return fig


def rules_html(timeline, upto: int, phase: str) -> str:
    lv, rec = levels(), timeline[upto]
    if {"alert", "retrain"} <= lv.keys():
        ranges = {"keep": f"below {lv['alert']:.1%}", "alert": f"{lv['alert']:.1%} to {lv['retrain']:.1%}",
                  "retrain": f"{lv['retrain']:.1%} or more"}
    else:
        ranges = {d: "see models/thresholds.json" for d in STYLE}
    rules = "".join(
        f'<div class="rule{" active" if d == rec["decision"] else ""}">'
        f'<span class="dot" style="background:{STYLE[d][0]}"></span><span class="name">{d}</span>'
        f'<span class="range">{ranges[d]}</span></div>' for d in STYLE)

    retrained_now = phase == "retrained" and rec["retrain"]
    threshold = rec["retrain"]["new_threshold"] if retrained_now else rec["threshold"]
    history = [r for r in timeline if r["retrain"] and (r["month"] < upto or (r["month"] == upto and retrained_now))]
    set_on = f"month {history[-1]['month']}" if history else "month 2"
    changes = "".join(f'<li>after month {r["month"]}: {r["retrain"]["old_threshold"]:.3f} → '
                      f'<b>{r["retrain"]["new_threshold"]:.3f}</b></li>' for r in history) or "<li>none yet</li>"
    return f"""
<div class="card">
  <div class="card-title">Decision rules</div>
  {rules}
  <div class="muted small">on the share of a month's applications the model flags</div>
</div>
<div class="card">
  <div class="card-title">Model threshold</div>
  <div class="big">{threshold:.3f}</div>
  <div class="muted small">An application is flagged when its score is at least this. Set on {set_on} so that
  5% of legitimate applications are flagged.</div>
  <div class="card-subtitle">Retrains: {len(history)}</div>
  <ul class="history">{changes}</ul>
</div>"""


def state_html(timeline, upto: int, phase: str) -> str:
    rec = timeline[upto]
    d, m = rec["decision"], rec["month"]
    _, ink, background = STYLE.get(d, NEUTRAL)
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in rec["reasons"]) or "<li>(no reasons given)</li>"
    event = ""
    if rec["retrain"] and phase in ("retraining", "retrained"):
        rt = rec["retrain"]
        if phase == "retraining":
            event = (f'<div class="event"><b>Retraining</b> the tree on {rt["trained_on"]} '
                     f'({rt["rows"]:,} applications), then choosing a new threshold on month {m}…</div>')
        else:
            event = (f'<div class="event"><b>Retrained</b> on {rt["trained_on"]} ({rt["rows"]:,} applications). '
                     f'New threshold chosen on month {m}: <b>{rt["old_threshold"]:.3f} → {rt["new_threshold"]:.3f}</b>. '
                     f'With it, month {m} flags {rt["score_after"]:.1%} instead of {rec["score"]:.1%}.</div>')
    frozen = ""
    if rec["model_version"] > 0:
        frozen = (f'<div class="muted small">Without any retraining, month {m} would flag {rec["frozen_score"]:.1%} '
                  f'(<b>{rec["frozen_decision"]}</b>).</div>')
    return f"""
<div class="state">
  <div class="badge" style="background:{background}">
    <div class="word" style="color:{ink} !important">{html.escape(d.upper())}</div>
    <div class="meaning" style="color:{ink} !important">{MEANING.get(d, "")}</div>
  </div>
  <div class="detail">
    <div class="card-title">Month {m} · {month_role(m)}</div>
    <div class="big">{rec["score"]:.1%} <span class="muted unit">of applications flagged</span></div>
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
    data = {m: months[m] for m in sel}
    values = pd.concat([data[m][col] for m in sel])
    present = values[~missing_mask(col, values)]
    categorical = not pd.api.types.is_numeric_dtype(values) or present.nunique() <= 12

    titles = []
    for m in sel:
        y = data[m]["fraud_bool"]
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
        for name, flag, color in [("legitimate", 0, LEGIT), ("fraud", 1, FRAUD)]:
            v = data[m].loc[data[m]["fraud_bool"] == flag, col]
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
                fig.add_bar(x=centers, y=counts / n, width=width, opacity=0.55, **common,
                            hovertemplate=f"{col} ≈ %{{x:.3g}}<br>%{{y:.1%}} of {name}<extra>month {m}</extra>")

    fig.update_layout(
        barmode="group" if categorical else "overlay", bargap=0.15 if categorical else 0.02,
        height=380, margin=dict(l=56, r=24, t=70, b=56), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family=FONT, color="#344054", size=13),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.2),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, size=12)),
    )
    for a in fig.layout.annotations:   # subplot titles: left-aligned, smaller
        a.update(font=dict(size=13, color=INK), x=a.x - (0.5 / len(sel)) + 0.005, xanchor="left")
    fig.update_yaxes(tickformat=".0%", gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title_text="share of the group", row=1, col=1)
    fig.update_xaxes(title_text=col.replace("_", " ") + ("" if not notes else "   (missing values left out)"),
                     showgrid=False, type="category" if categorical else "linear")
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

def render(timeline, upto, phase, compare, col):
    fig, note = distribution_outputs(col, str(upto), compare)
    return (timeline_figure(timeline, upto, phase), rules_html(timeline, upto, phase),
            state_html(timeline, upto, phase), fig, note)


def play(col, compare):
    """The slideshow. Yields one page state per step; the slider unlocks at the end."""
    locked = gr.Slider(interactive=False)
    yield (None, "", message_html("Loading", "Reading the applications and scoring the months. "
                                  "The first run can take a minute; later runs use a cache."),
           None, "", locked, gr.Dropdown())
    try:
        timeline = simulate()
    except Exception as e:
        hint = ("Base.csv isn't in data/baf/. Run <code>python -c \"from src import data; data.load_track10()\"</code> "
                "once to download it." if isinstance(e, FileNotFoundError) else "")
        yield (None, "", message_html("Couldn't score the months", f"{html.escape(f'{type(e).__name__}: {e}')}<br>{hint}"),
               None, "", locked, gr.Dropdown())
        return
    for m, phase in frames(timeline):
        yield (*render(timeline, m, phase, compare, col), gr.Slider(value=m, interactive=False), gr.Dropdown(value=str(m)))
        time.sleep(PAUSE[phase])
    yield (*render(timeline, MONTHS[-1], final_phase(timeline[-1]), compare, col),
           gr.Slider(value=MONTHS[-1], interactive=True), gr.Dropdown(value=str(MONTHS[-1])))


def go_to(m, col, compare):
    timeline = simulate()
    m = int(m)
    return (*render(timeline, m, final_phase(timeline[m]), compare, col), gr.Dropdown(value=str(m)))


CSS = """
.gradio-container {max-width: 1220px !important; margin: 0 auto !important; font-family: %(font)s;}
#hero h1 {font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em; margin: 0.3rem 0 0.2rem;}
#hero p {color: #475467; font-size: 1.02rem; max-width: 900px;}
.card {background: #fff; border: 1px solid #e4e7ec; border-radius: 14px; padding: 16px 18px; margin-bottom: 12px;
       box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);}
.card-title {font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; color: #667085; font-weight: 700;
             margin-bottom: 10px;}
.card-subtitle {font-weight: 700; margin-top: 12px; color: #344054;}
.rule {display: flex; align-items: center; gap: 10px; padding: 7px 10px; border-radius: 9px; margin: 2px 0;}
.rule.active {background: #f2f4f7; box-shadow: inset 0 0 0 1px #d0d5dd;}
.rule .dot {width: 12px; height: 12px; border-radius: 50%%; flex: none;}
.rule .name {font-weight: 700; width: 62px; color: #101828;}
.rule .range {color: #475467; font-variant-numeric: tabular-nums;}
.big {font-size: 2rem; font-weight: 800; color: #101828; font-variant-numeric: tabular-nums; line-height: 1.15;}
.big .unit {font-size: 1rem; font-weight: 500;}
.muted {color: #667085;}
.small {font-size: 0.85rem; margin-top: 6px;}
.history {margin: 6px 0 0 1.1em; padding: 0; color: #344054; font-variant-numeric: tabular-nums;}
.state {display: flex; gap: 20px; align-items: stretch; background: #fff; border: 1px solid #e4e7ec;
        border-radius: 14px; padding: 16px; box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);}
.badge {min-width: 230px; max-width: 260px; border-radius: 12px; padding: 18px 20px; display: flex;
        flex-direction: column; justify-content: center;}
.badge .word {font-size: 2.1rem; font-weight: 800 !important; letter-spacing: 0.06em; line-height: 1;}
.badge .meaning {font-size: 0.92rem; margin-top: 8px; line-height: 1.35;}
.detail {flex: 1;}
.reasons {margin: 8px 0 0 1.1em; padding: 0; color: #344054;}
.event {margin-top: 12px; padding: 10px 14px; border-radius: 10px; background: #eef4fc; color: #1e3a5f;
        border-left: 4px solid #2a78d6;}
#controls {align-items: center;}
""" % {"font": FONT}

# Gradio's dark mode would fight the white charts, so the page always opens in light mode.
FORCE_LIGHT = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
  }
}"""
THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
STYLE_KWARGS = {"theme": THEME, "css": CSS, "js": FORCE_LIGHT}
STYLE_IN_LAUNCH = all(k in inspect.signature(gr.Blocks.launch).parameters for k in STYLE_KWARGS)   # Gradio 6+

with gr.Blocks(title="Is the fraud model going stale?", **({} if STYLE_IN_LAUNCH else STYLE_KWARGS)) as demo:
    gr.Markdown(
        "# Is the fraud model going stale?\n"
        "A decision tree trained on months 0-1 of bank account applications flags the riskiest ones. Its threshold "
        "was set on month 2, where it flags 5% of legitimate applications. Each month the monitor measures the share "
        "of applications the model flags. When that share climbs, the applications no longer look like the ones the "
        "model learned from: the monitor raises an **alert**, and past a second level it **retrains** the model.",
        elem_id="hero")
    with gr.Row(elem_id="controls"):
        replay = gr.Button("▶  Play the months", variant="primary", scale=0, min_width=200)
        slider = gr.Slider(0, 7, value=0, step=1, label="Month (unlocks when the slideshow ends)", interactive=False, scale=1)
    with gr.Row(equal_height=False):
        with gr.Column(scale=3):
            timeline_plot = gr.Plot(show_label=False)
        with gr.Column(scale=1, min_width=260):
            rules = gr.HTML()
    state = gr.HTML()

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
    on_load = demo.load(play, inputs=[column, compare], outputs=play_outputs, concurrency_limit=8, **quiet)
    replay.click(play, inputs=[column, compare], outputs=play_outputs, cancels=[on_load], concurrency_limit=8,
                 trigger_mode="once", **quiet)   # a second click while it plays is ignored
    slider.input(go_to, inputs=[slider, column, compare], outputs=show_outputs + [dist_month], **quiet)
    for control in (column, dist_month, compare):
        control.input(distribution_outputs, inputs=[column, dist_month, compare], outputs=[dist_plot, dist_note], **quiet)

if STYLE_IN_LAUNCH:   # so that app.demo.launch(share=True) from Colab gets the styling too
    _launch = demo.launch
    demo.launch = lambda *args, **kwargs: _launch(*args, **{**STYLE_KWARGS, **kwargs})


if __name__ == "__main__":
    import sys
    demo.launch(share="google.colab" in sys.modules)
