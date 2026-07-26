"""
Hotspot Map — geographic clusters of crime using DBSCAN, rendered with Folium.
"""
from __future__ import annotations

import sys
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.analytics_descriptive import (  # noqa: E402
    load_cases, compute_hotspots, district_summary,
)

st.set_page_config(page_title="Hotspot Map", page_icon="🗺️", layout="wide")
st.title("🗺️ Crime Hotspot Map")
st.caption("Geospatial DBSCAN clustering over reported case locations.")

# ------------------------------------------------------------------ filters
with st.sidebar:
    st.header("Filters")
    all_df = load_cases()
    districts = sorted(all_df.district_name.unique())
    crimes    = sorted(all_df.crime_name.unique())

    picked_districts = st.multiselect("Districts", districts)
    picked_crimes    = st.multiselect("Crime types", crimes)

    d_range = st.date_input(
        "Date range",
        value=(all_df.reported_date.min().date(),
               all_df.reported_date.max().date()),
    )

    layer_mode = st.radio("Layer",
                          ["Hotspot clusters", "Heatmap", "Individual cases"],
                          index=0)

    eps_km      = st.slider("Cluster radius (km)", 0.5, 10.0, 2.0, 0.5)
    min_samples = st.slider("Min cases per cluster", 5, 100, 25, 5)

# ------------------------------------------------------------------ load
filters = {
    "district_ids":  [i + 1 for i, d in enumerate(sorted(all_df.district_name.unique()))
                      if d in picked_districts] if picked_districts else None,
    "crime_type_ids": None,
    "start": pd.Timestamp(d_range[0]) if isinstance(d_range, tuple) else None,
    "end":   pd.Timestamp(d_range[1]) if isinstance(d_range, tuple) else None,
}
df = load_cases()
if picked_districts:
    df = df[df.district_name.isin(picked_districts)]
if picked_crimes:
    df = df[df.crime_name.isin(picked_crimes)]
if isinstance(d_range, tuple) and len(d_range) == 2:
    df = df[(df.reported_date >= pd.Timestamp(d_range[0])) &
            (df.reported_date <= pd.Timestamp(d_range[1]))]

# ------------------------------------------------------------------ KPIs
k1, k2, k3 = st.columns(3)
k1.metric("Cases in view", f"{len(df):,}")
k2.metric("Districts",     df.district_name.nunique())
k3.metric("Crime types",   df.crime_name.nunique())

# ------------------------------------------------------------------ map
center = [15.3173, 75.7139]  # Karnataka centroid
fmap = folium.Map(location=center, zoom_start=7, tiles="CartoDB dark_matter")

if df.empty:
    st.warning("No cases match the selected filters.")
else:
    if layer_mode == "Heatmap":
        pts = df[["latitude", "longitude"]].dropna().values.tolist()
        HeatMap(pts, radius=12, blur=18, min_opacity=0.3).add_to(fmap)

    elif layer_mode == "Individual cases":
        cluster = MarkerCluster().add_to(fmap)
        for _, r in df.sample(min(2000, len(df)), random_state=1).iterrows():
            folium.CircleMarker(
                location=(r.latitude, r.longitude),
                radius=3,
                color="#ff5757",
                fill=True,
                fill_opacity=0.7,
                popup=folium.Popup(
                    f"<b>{r.crime_name}</b><br>"
                    f"{r.district_name}<br>"
                    f"{r.reported_date.date()}",
                    max_width=250,
                ),
            ).add_to(cluster)

    else:  # Hotspot clusters
        hs = compute_hotspots(df, eps_km=eps_km, min_samples=min_samples)
        if hs.empty:
            st.info("No clusters found for these parameters. Try lowering "
                    "'Min cases per cluster' or expanding the date range.")
        else:
            for _, r in hs.iterrows():
                folium.CircleMarker(
                    location=(r.center_lat, r.center_lon),
                    radius=min(6 + r.cases ** 0.5, 30),
                    color="#ffb703",
                    fill=True,
                    fill_color="#fb8500",
                    fill_opacity=0.65,
                    popup=folium.Popup(
                        f"<b>Cluster #{int(r.cluster)}</b><br>"
                        f"Cases: {int(r.cases)}<br>"
                        f"Top crime: {r.top_crime}",
                        max_width=260,
                    ),
                ).add_to(fmap)
            st.subheader("Top hotspots")
            st.dataframe(hs.head(20), use_container_width=True)

st_folium(fmap, width=None, height=620, returned_objects=[])

# ------------------------------------------------------------------ district table
st.divider()
st.subheader("District summary")
st.dataframe(district_summary(df), use_container_width=True)
