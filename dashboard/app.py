"""
dashboard/app.py
----------------
Streamlit entry point. The four analytical modules live under
dashboard/pages/ and are auto-discovered by Streamlit's multi-page mode.

Run with:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.analytics_descriptive import (  # noqa: E402
    load_cases, monthly_trend, top_districts, top_crimes,
    solvability_by_crime,
)

st.set_page_config(
    page_title="KSP Crime Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ header
st.title("KSP Crime Analytics & Visualization Platform")
st.caption("AI-driven analytics prototype for Karnataka State Police data "
           "(synthetic demo dataset).")

# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def _cases():
    return load_cases()

df = _cases()
if df.empty:
    st.error("No data found. Run `python src/generate_data.py` and "
             "`python src/etl_pipeline.py` first.")
    st.stop()

# ------------------------------------------------------------------ KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Cases",      f"{len(df):,}")
c2.metric("Districts",        df.district_name.nunique())
c3.metric("Crime Categories", df.crime_name.nunique())
c4.metric("Overall Solve Rate",
          f"{(df.is_solved.mean() * 100):.1f} %")

st.divider()

# ------------------------------------------------------------------ charts
left, right = st.columns([2, 1])

with left:
    st.subheader("Monthly Crime Trend")
    mt = monthly_trend(df)
    fig = px.line(mt, x="month", y="cases", markers=True,
                  template="plotly_dark")
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Top Crime Types")
    tc = top_crimes(df, n=8)
    fig = px.bar(tc, x="cases", y="crime_name", orientation="h",
                 template="plotly_dark")
    fig.update_layout(height=360, yaxis={"categoryorder": "total ascending"},
                      margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

l2, r2 = st.columns(2)
with l2:
    st.subheader("Top Districts by Case Volume")
    td = top_districts(df, n=10)
    fig = px.bar(td, x="cases", y="district_name", orientation="h",
                 template="plotly_dark", color="cases",
                 color_continuous_scale="reds")
    fig.update_layout(height=420, yaxis={"categoryorder": "total ascending"},
                      margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

with r2:
    st.subheader("Solve Rate by Crime Type")
    sb = solvability_by_crime(df).head(10)
    fig = px.bar(sb, x="solve_rate", y="crime_name", orientation="h",
                 template="plotly_dark",
                 color="solve_rate", color_continuous_scale="greens",
                 hover_data=["total", "solved"])
    fig.update_layout(height=420, yaxis={"categoryorder": "total ascending"},
                      xaxis_title="Solve rate (%)",
                      margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.info(
    "Use the sidebar to open the individual modules:\n"
    "**1. Hotspot Map** · **2. Network Analysis** · "
    "**3. Predictive Risk** · **4. AI Briefing**",
    icon="ℹ️",
)
