"""
Network Analysis — co-accused graph with Louvain communities, rendered with PyVis.
"""
from __future__ import annotations
import sys
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.analytics_network import (
    build_graph,
    detect_communities,
    centrality_table,
    graph_stats,
)

from src.analytics_descriptive import load_cases  # noqa: E402

st.set_page_config(page_title="Network Analysis", page_icon="🕸️", layout="wide")
st.title("🕸️ Criminological Network & Link Analysis")
st.caption("Co-accused graph, community detection (Louvain), centrality metrics.")

# ------------------------------------------------------------------ filters
with st.sidebar:
    st.header("Graph filters")
    df = load_cases()
    district = st.selectbox("District", ["All"] + sorted(df.district_name.unique()))
    crime    = st.selectbox("Crime type", ["All"] + sorted(df.crime_name.unique()))
    min_shared = st.slider("Min shared cases (edge)", 1, 5, 1)
    max_nodes  = st.slider("Max nodes to render", 50, 800, 250, 50)

# ------------------------------------------------------------------ build
G = build_graph(
    min_shared_cases=min_shared,
    district=None if district == "All" else district,
    crime=None if crime == "All" else crime,
)

stats = graph_stats(G)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Nodes",       f"{stats['nodes']:,}")
c2.metric("Edges",       f"{stats['edges']:,}")
c3.metric("Components",  f"{stats['components']:,}")
c4.metric("Density",     f"{stats['density']}")

if G.number_of_nodes() == 0:
    st.warning("No network data for these filters.")
    st.stop()

# limit to top-degree nodes for rendering speed
if G.number_of_nodes() > max_nodes:
    top_nodes = sorted(G.degree, key=lambda x: x[1], reverse=True)[:max_nodes]
    G = G.subgraph([n for n, _ in top_nodes]).copy()

partition = detect_communities(G)
palette   = ["#ef476f", "#ffd166", "#06d6a0", "#118ab2", "#f78c6b",
             "#8338ec", "#3a86ff", "#fb5607", "#43aa8b", "#ff006e"]

# ------------------------------------------------------------------ pyvis
net = Network(height="620px", width="100%", bgcolor="#0e1117",
              font_color="white", notebook=False, cdn_resources="in_line")
net.force_atlas_2based(gravity=-40, central_gravity=0.005,
                       spring_length=90, spring_strength=0.05)

for n, data in G.nodes(data=True):
    comm = partition.get(n, 0)
    net.add_node(
        n,
        label=data.get("label", n),
        title=(f"<b>{data.get('label', n)}</b><br>"
               f"Cases: {data.get('cases', 0)}<br>"
               f"Districts: {data.get('districts', '')}<br>"
               f"Crimes: {data.get('crimes', '')}<br>"
               f"Community: {comm}"),
        color=palette[comm % len(palette)],
        size=8 + min(int(data.get("cases", 1)) * 2, 40),
    )

for u, v, edata in G.edges(data=True):
    net.add_edge(u, v, value=edata.get("weight", 1),
                 title=f"shared cases: {edata.get('weight', 1)}")

# render to temp html and embed
html = net.generate_html()

with tempfile.NamedTemporaryFile(
    delete=False,
    suffix=".html",
    mode="w",
    encoding="utf-8"
) as f:
    f.write(html)
    html_path = f.name

components.html(
    Path(html_path).read_text(encoding="utf-8"),
    height=640,
    scrolling=True
)

# ------------------------------------------------------------------ key players
st.divider()
st.subheader("Key players (top centrality)")
st.dataframe(centrality_table(G, top_n=30), use_container_width=True)
