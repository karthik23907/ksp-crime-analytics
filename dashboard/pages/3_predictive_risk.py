"""
Predictive Risk — XGBoost solvability model. Shows metrics, feature
importance, and a what-if predictor for a new hypothetical case.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.analytics_descriptive import load_cases  # noqa: E402
from src.model_predictive import predict_risk     # noqa: E402

METRICS = ROOT / "data" / "processed" / "metrics.json"

st.set_page_config(page_title="Predictive Risk", page_icon="📈", layout="wide")
st.title("📈 Predictive Risk / Solvability Model")
st.caption("XGBoost classifier trained on the KSP FIR schema.")

if not METRICS.exists():
    st.error("Model artifacts not found. Run `python src/model_predictive.py` first.")
    st.stop()

metrics = json.loads(METRICS.read_text())

c1, c2, c3 = st.columns(3)
c1.metric("Accuracy",  f"{metrics['accuracy']*100:.1f} %")
c2.metric("ROC AUC",   f"{metrics['roc_auc']:.3f}")
c3.metric("Test size", f"{metrics['n_test']:,}")

st.divider()

st.subheader("Top drivers of case solvability")
imp_df = pd.DataFrame(metrics["top_features"]).sort_values("importance")
fig = px.bar(imp_df, x="importance", y="feature", orientation="h",
             template="plotly_dark", color="importance",
             color_continuous_scale="viridis")
fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig, use_container_width=True)

st.divider()

# --------------------------------------------------- what-if
st.subheader("What-if: score a hypothetical case")

df = load_cases()
districts     = sorted(df.district_name.unique())
crime_heads   = sorted(df.crime_head.unique())
crime_names   = sorted(df.crime_name.unique())
categories    = sorted(df.case_category.dropna().unique())
gravities     = sorted(df.gravity.dropna().unique())

with st.form("whatif"):
    a, b, c = st.columns(3)
    district   = a.selectbox("District", districts)
    crime_head = b.selectbox("Crime head (major)", crime_heads)
    crime_name = c.selectbox("Crime sub-head", crime_names)

    d, e, f = st.columns(3)
    category = d.selectbox("Case category", categories)
    gravity  = e.selectbox("Gravity", gravities)
    delay    = f.slider("Reporting delay (days)", 0, 30, 1)

    g, h, i = st.columns(3)
    n_acc = g.slider("# Accused", 0, 10, 1)
    n_vic = h.slider("# Victims", 0, 10, 1)
    age   = i.slider("Avg. age of accused", 15, 80, 30)

    submitted = st.form_submit_button("Predict solvability")

if submitted:
    record = {
        "district_name":     district,
        "crime_head":        crime_head,
        "crime_name":        crime_name,
        "case_category":     category,
        "gravity":           gravity,
        "report_delay_days": delay,
        "n_accused":         n_acc,
        "n_victims":         n_vic,
        "avg_accused_age":   age,
        "month": 6, "year": 2025, "dow": 2,
    }
    prob = predict_risk(record)
    st.metric("Predicted probability of solving the case", f"{prob*100:.1f} %")
    if prob >= 0.7:
        st.success("High solvability — allocate standard investigation resources.")
    elif prob >= 0.4:
        st.warning("Medium solvability — consider additional forensic / network work.")
    else:
        st.error("Low solvability — flag for specialist / senior officer review.")
