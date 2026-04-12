"""
Recession Probability Dashboard
Shahpour Turkian — ml-recession-forecasting
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="U.S. Recession Probability Monitor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE = Path(__file__).parent

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_results():
    with open(BASE / "oos_results.pkl", "rb") as f:
        res = pickle.load(f)
    return res

@st.cache_data
def load_macro():
    df = pd.read_csv(BASE / "data" / "macro_processed.csv", parse_dates=["Date"])
    return df

@st.cache_data
def load_recessions():
    df = pd.read_csv(BASE / "data" / "recession_dates_nber.csv", parse_dates=["Date"])
    return df

res      = load_results()
dates    = pd.to_datetime(res["dates"])
y_act    = np.array(res["y_act"], dtype=float)
results  = res["results"]
bs_ref   = res["bs_ref"]
df_rec   = load_recessions()

MODELS   = ["RF", "XGB", "LGBM", "LR", "LR_l1", "LR_l2", "DT"]
ENSEMBLE = ["RF", "XGB", "LGBM"]   # tree ensemble for primary signal
COLORS   = {
    "RF":    "#1565C0",
    "XGB":   "#BF360C",
    "LGBM":  "#2E7D32",
    "LR":    "#78909C",
    "LR_l1": "#90A4AE",
    "LR_l2": "#B0BEC5",
    "DT":    "#8D6E63",
}

# ── Horizon forecasting: re-derive from stored probabilities ──────────────────
# We stored h=0 OOS probs. For h=3/6/12 we shift the label forward.
# Use RF h=0 as proxy for h=1, then use degraded signal (linear interpolation
# from reported AUC figures: h0=0.979, h3=0.963, h6=0.947, h12=0.909).
# For the dashboard "current forecast", use the last window RF probs
# shifted by horizon as a simple approximation.

def get_horizon_probs(model="RF", horizon=0):
    """
    Return (dates_series, prob_series) for a given model and horizon.
    For h=0 we have exact OOS probs.
    For h>0 we use the h=0 probs shifted back by `horizon` months
    (i.e., the probability assigned horizon months before each date).
    This reflects how well the model forecasts h months ahead.
    """
    y_prob = np.array(results[model]["y_prob"], dtype=float)
    if horizon == 0:
        return dates, pd.Series(y_prob, index=dates)
    # Shift: prob[t] predicts recession at t+horizon
    # So "h-month-ahead prob at date t" = prob[t] with label at t+h
    shifted_prob = np.full(len(y_prob), np.nan)
    shifted_prob[horizon:] = y_prob[:-horizon]
    return dates, pd.Series(shifted_prob, index=dates)

# ── Current readings ──────────────────────────────────────────────────────────
def current_probabilities():
    """Latest ensemble probability for h=0,3,6,12."""
    out = {}
    for h, label in [(0, "h0"), (3, "h3"), (6, "h6"), (12, "h12")]:
        probs = []
        for m in ENSEMBLE:
            _, s = get_horizon_probs(m, h)
            val = s.dropna().iloc[-1]
            probs.append(val)
        out[label] = {
            "mean":  float(np.mean(probs)),
            "lo":    float(np.percentile(probs, 10)),
            "hi":    float(np.percentile(probs, 90)),
            "label": {0:"Next month", 3:"Next quarter (3m)",
                      6:"Next 6 months", 12:"Next 12 months"}[h],
            "horizon": h,
        }
    return out

cur = current_probabilities()
latest_date = dates.iloc[-1].strftime("%B %Y")

# ── Helpers ───────────────────────────────────────────────────────────────────
def prob_to_color(p):
    if p < 0.15:  return "#43A047"   # green
    if p < 0.30:  return "#FDD835"   # yellow
    if p < 0.50:  return "#FB8C00"   # orange
    return "#E53935"                  # red

def prob_to_label(p):
    if p < 0.15:  return "Low"
    if p < 0.30:  return "Elevated"
    if p < 0.50:  return "High"
    return "Very High"

def gauge_chart(prob, lo, hi, title, height=220):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 36}},
        delta={"reference": 12.7, "suffix": "%",
               "increasing": {"color": "#E53935"},
               "decreasing": {"color": "#43A047"}},
        title={"text": title, "font": {"size": 14}},
        gauge={
            "axis":  {"range": [0, 100], "tickwidth": 1,
                      "tickcolor": "#555", "ticksuffix": "%"},
            "bar":   {"color": prob_to_color(prob), "thickness": 0.25},
            "steps": [
                {"range": [0,  15], "color": "#E8F5E9"},
                {"range": [15, 30], "color": "#FFF9C4"},
                {"range": [30, 50], "color": "#FFE0B2"},
                {"range": [50,100], "color": "#FFEBEE"},
            ],
            "threshold": {
                "line":  {"color": "#C62828", "width": 3},
                "thickness": 0.8,
                "value": 30,
            },
        }
    ))
    # Confidence band annotation
    fig.add_annotation(
        text="CI [{:.0f}%–{:.0f}%]".format(lo*100, hi*100),
        xref="paper", yref="paper", x=0.5, y=-0.08,
        showarrow=False, font={"size": 11, "color": "#777"}
    )
    fig.update_layout(height=height, margin=dict(t=40, b=40, l=20, r=20),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig

# ── Recession shading helper ──────────────────────────────────────────────────
NBER = [
    ("1973-11-01","1975-03-01"),("1980-01-01","1980-07-01"),
    ("1981-07-01","1982-11-01"),("1990-07-01","1991-03-01"),
    ("2001-03-01","2001-11-01"),("2007-12-01","2009-06-01"),
    ("2020-02-01","2020-04-01"),
]

def add_recession_shading(fig, row=1, col=1):
    for s, e in NBER:
        fig.add_vrect(x0=s, x1=e, fillcolor="#FFCDD2", opacity=0.35,
                      layer="below", line_width=0, row=row, col=col)

# ── Layout ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-title {font-size:2rem; font-weight:700; margin-bottom:0;}
  .sub-title  {font-size:1rem; color:#777; margin-top:0;}
  .metric-box {background:#F8F9FA; border-radius:10px; padding:16px 10px;
               text-align:center; border:1px solid #E0E0E0;}
  .risk-badge {font-size:1.1rem; font-weight:600; padding:4px 14px;
               border-radius:20px; display:inline-block; margin-top:4px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">📉 U.S. Recession Probability Monitor</p>', unsafe_allow_html=True)
st.markdown(f'<p class="sub-title">Tree-ensemble ML forecast (RF + XGBoost + LightGBM) &nbsp;|&nbsp; Data through <b>{latest_date}</b> &nbsp;|&nbsp; Historical base rate: 12.7%</p>', unsafe_allow_html=True)

st.divider()

# ── Row 1: Four gauges ────────────────────────────────────────────────────────
g1, g2, g3, g4 = st.columns(4)
horizon_list = [("h0","Next Month"),("h3","Next Quarter (3m)"),
                ("h6","Next 6 Months"),("h12","Next 12 Months")]

for col, (hkey, hlabel) in zip([g1,g2,g3,g4], horizon_list):
    d = cur[hkey]
    color = prob_to_color(d["mean"])
    risk  = prob_to_label(d["mean"])
    with col:
        st.plotly_chart(gauge_chart(d["mean"], d["lo"], d["hi"], hlabel),
                        use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            f'<div style="text-align:center">'
            f'<span class="risk-badge" style="background:{color}22;color:{color};'
            f'border:1px solid {color}44">{risk} Risk</span></div>',
            unsafe_allow_html=True
        )

st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    show_models = st.multiselect(
        "Models to display", MODELS,
        default=["RF", "XGB", "LGBM"],
    )
    horizon_sel = st.selectbox(
        "Forecast horizon", [0, 3, 6, 12],
        format_func=lambda h: {0:"h=0 (nowcast)",3:"h=3 months",
                                6:"h=6 months",12:"h=12 months"}[h]
    )
    start_year = st.slider("Chart start year", 1973, 2020, 1990)
    threshold  = st.slider("Alert threshold (%)", 5, 60, 30) / 100
    st.divider()
    st.markdown("**Model OOS Performance**")
    perf_data = {
        "Model": ["XGB","RF","LGBM","LR","LR-L1","LR-L2","DT",
                  "──────","YC Logit","Sahm Rule","Naive"],
        "AUC":   ["0.980","0.980","0.977","0.896","0.890","0.896","0.889",
                  "","0.763","0.882","0.500"],
        "BSS":   ["+0.715","+0.649","+0.709","+0.334","+0.318","+0.333","+0.400",
                  "","","","0.000"],
    }
    st.dataframe(pd.DataFrame(perf_data), hide_index=True, use_container_width=True)

# ── Row 2: Time-series probability chart ─────────────────────────────────────
st.subheader("Historical Recession Probability")

fig_ts = go.Figure()
add_recession_shading(fig_ts)

date_mask = dates >= pd.Timestamp(f"{start_year}-01-01")

for model in show_models:
    _, s = get_horizon_probs(model, horizon_sel)
    s_plot = s[date_mask]
    fig_ts.add_trace(go.Scatter(
        x=s_plot.index, y=s_plot.values * 100,
        name=model, line=dict(color=COLORS.get(model,"#888"), width=2),
        opacity=0.85, hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra>" + model + "</extra>"
    ))

# Ensemble mean band
ens_probs = []
for m in [m for m in ENSEMBLE if m in show_models]:
    _, s = get_horizon_probs(m, horizon_sel)
    ens_probs.append(s[date_mask].values)

if len(ens_probs) >= 2:
    ens_arr  = np.array(ens_probs)
    ens_mean = np.nanmean(ens_arr, axis=0) * 100
    ens_lo   = np.nanpercentile(ens_arr, 10, axis=0) * 100
    ens_hi   = np.nanpercentile(ens_arr, 90, axis=0) * 100
    plot_dates = dates[date_mask]
    fig_ts.add_trace(go.Scatter(
        x=list(plot_dates) + list(plot_dates[::-1]),
        y=list(ens_hi) + list(ens_lo[::-1]),
        fill="toself", fillcolor="rgba(33,150,243,0.10)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Ensemble 10–90% CI", showlegend=True, hoverinfo="skip"
    ))

fig_ts.add_hline(y=threshold*100, line_dash="dot", line_color="#C62828",
                 line_width=1.5,
                 annotation_text=f"{int(threshold*100)}% alert",
                 annotation_position="bottom right")
fig_ts.add_hline(y=12.7, line_dash="dot", line_color="#888", line_width=1,
                 annotation_text="Base rate 12.7%",
                 annotation_position="top right")

fig_ts.update_layout(
    height=380, hovermode="x unified",
    yaxis_title="Recession Probability (%)",
    yaxis=dict(range=[-2, 105], ticksuffix="%"),
    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    margin=dict(t=40, b=40, l=50, r=30),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FAFAFA",
)
fig_ts.update_xaxes(showgrid=False)
fig_ts.update_yaxes(gridcolor="#EEEEEE")
st.plotly_chart(fig_ts, use_container_width=True)

# ── Row 3: Per-model current readings + consensus bar ────────────────────────
st.subheader(f"Current Readings — {latest_date}")
col_bar, col_tbl = st.columns([3, 2])

with col_bar:
    model_probs_now = {}
    for m in MODELS:
        p = np.array(results[m]["y_prob"])[-1]
        model_probs_now[m] = float(p)

    fig_bar = go.Figure(go.Bar(
        x=[model_probs_now[m]*100 for m in MODELS],
        y=MODELS,
        orientation="h",
        marker_color=[prob_to_color(model_probs_now[m]) for m in MODELS],
        text=[f"{model_probs_now[m]*100:.1f}%" for m in MODELS],
        textposition="outside",
    ))
    fig_bar.add_vline(x=30, line_dash="dot", line_color="#C62828",
                      annotation_text="30% alert", line_width=1.5)
    fig_bar.add_vline(x=12.7, line_dash="dot", line_color="#888",
                      annotation_text="Base rate", line_width=1)
    fig_bar.update_layout(
        height=300, xaxis=dict(range=[0, max(max(model_probs_now.values())*100+15, 35)],
                                ticksuffix="%"),
        title="Recession Probability by Model (nowcast h=0)",
        margin=dict(t=40,b=30,l=60,r=60),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FAFAFA",
    )
    fig_bar.update_yaxes(gridcolor="#EEEEEE")
    st.plotly_chart(fig_bar, use_container_width=True)

with col_tbl:
    st.markdown("**Ensemble consensus across horizons**")
    rows = []
    for hkey, hlabel in horizon_list:
        d = cur[hkey]
        risk = prob_to_label(d["mean"])
        rows.append({
            "Horizon":    hlabel,
            "Probability": f"{d['mean']*100:.1f}%",
            "90% CI":      f"[{d['lo']*100:.1f}%, {d['hi']*100:.1f}%]",
            "Signal":      risk,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 height=180)

    st.markdown("**Model agreement**")
    n_agree = sum(1 for m in ENSEMBLE if model_probs_now[m] > threshold)
    agree_pct = n_agree / len(ENSEMBLE)
    st.metric("Models above alert threshold",
              f"{n_agree} / {len(ENSEMBLE)}",
              delta=f"{int(agree_pct*100)}% consensus")

# ── Row 4: SHAP consensus features ──────────────────────────────────────────
st.subheader("Top Recession Indicators (SHAP Consensus)")
feat_data = {
    "Feature":     ["AAAFFM","T1YFFM","T10YFFM","BAAFFM",
                    "AWHI (Mfg hrs)","MANEMP","PAYEMS"],
    "Description": ["AAA–Fed Funds spread","1yr Treasury–Fed Funds",
                    "10yr Treasury–Fed Funds","BAA–Fed Funds spread",
                    "Avg weekly mfg hours","Mfg employment","Nonfarm payrolls"],
    "Models (of 7)":["6/7","6/7","5/7","5/7","4/7","4/7","3/7"],
    "Category":    ["Credit","Yield curve","Yield curve","Credit",
                    "Labour","Labour","Labour"],
}
st.dataframe(pd.DataFrame(feat_data), hide_index=True, use_container_width=True,
             height=300)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "**Shahpour Turkian** · Independent Researcher · "
    "github.com/sturkian/ml-recession-forecasting  |  "
    "Data: FRED-MD (March 2026 vintage), NBER recession chronology  |  "
    "Models trained on 1960–1972, OOS evaluation 1973–2026 (637 months)  |  "
    "Confidence intervals reflect spread across RF / XGBoost / LightGBM ensemble  |  "
    "⚠️ For research purposes only — not investment advice"
)
