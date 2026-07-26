"""
AI Briefing — sends a compact analytics snapshot to Claude and shows the
executive briefing it returns.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.ai_briefing import generate_briefing  # noqa: E402
from src.analytics_descriptive import (        # noqa: E402
    load_cases, top_districts, top_crimes, compute_hotspots,
)
from src.analytics_network import (             # noqa: E402
    build_graph, centrality_table, detect_communities,
)

st.set_page_config(page_title="AI Briefing", page_icon="🧠", layout="wide")
st.title("🧠 AI-Generated Intelligence Briefing")
st.caption("Powered by Anthropic Claude. Requires ANTHROPIC_API_KEY.")

if not os.environ.get("ANTHROPIC_API_KEY"):
    st.warning(
        "`ANTHROPIC_API_KEY` is not set in the environment. "
        "Export it and restart Streamlit to enable this tab.\n\n"
        '```bash\nexport ANTHROPIC_API_KEY="sk-ant-..."\n```'
    )

# ------------------------------------------------------------------ filters
with st.sidebar:
    st.header("Briefing scope")
    df_all = load_cases()
    districts = sorted(df_all.district_name.unique())
    crimes    = sorted(df_all.crime_name.unique())

    picked_districts = st.multiselect("Districts (optional)", districts)
    picked_crimes    = st.multiselect("Crime types (optional)", crimes)

    d_range = st.date_input(
        "Date range",
        value=(df_all.reported_date.min().date(),
               df_all.reported_date.max().date()),
    )
    include_network = st.checkbox("Include network highlights", value=True)
    max_tokens = st.slider("Max output tokens", 400, 2000, 1200, 100)

# ------------------------------------------------------------------ scope
df = df_all.copy()
if picked_districts:
    df = df[df.district_name.isin(picked_districts)]
if picked_crimes:
    df = df[df.crime_name.isin(picked_crimes)]
if isinstance(d_range, tuple) and len(d_range) == 2:
    import pandas as pd
    df = df[(df.reported_date >= pd.Timestamp(d_range[0])) &
            (df.reported_date <= pd.Timestamp(d_range[1]))]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Cases",    f"{len(df):,}")
k2.metric("Districts", df.district_name.nunique() if not df.empty else 0)
k3.metric("Crime types", df.crime_name.nunique() if not df.empty else 0)
k4.metric("Solve rate",
          f"{(df.is_solved.mean()*100):.1f} %" if not df.empty else "0.0 %")

st.divider()

if st.button("🪄 Generate AI briefing", type="primary", use_container_width=True):
    if df.empty:
        st.error("No cases match the selected filters.")
        st.stop()

    with st.spinner("Composing briefing…"):
        payload = {
            "period": f"{df.reported_date.min().date()} to "
                      f"{df.reported_date.max().date()}",
            "filters": {
                "districts": picked_districts or "ALL",
                "crimes":    picked_crimes or "ALL",
            },
            "total_cases": int(len(df)),
            "solve_rate":  round(float(df.is_solved.mean()) * 100, 2),
            "top_districts": top_districts(df, n=8).to_dict(orient="records"),
            "top_crimes":    top_crimes(df,    n=8).to_dict(orient="records"),
            "hotspots":      compute_hotspots(df).head(8)
                             .to_dict(orient="records"),
        }

        if include_network:
            G = build_graph(min_shared_cases=1)
            partition = detect_communities(G)
            payload["network"] = {
                "nodes": G.number_of_nodes(),
                "edges": G.number_of_edges(),
                "communities": len(set(partition.values())) if partition else 0,
                "key_players": centrality_table(G, top_n=8)
                               .to_dict(orient="records"),
            }

        try:
            briefing = generate_briefing(payload, max_tokens=max_tokens)
        except Exception as e:
            st.error(f"Claude API error: {e}")
            st.stop()

    st.subheader("Executive briefing")
    st.markdown(briefing)

    with st.expander("View data payload sent to Claude"):
        st.json(payload)
