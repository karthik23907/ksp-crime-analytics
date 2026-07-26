"""
analytics_network.py
--------------------
Co-accused network built from Accused.PersonID (stable identity across cases).
- Nodes  : distinct offenders (PersonID)
- Edges  : two offenders present in the same CaseMasterID
- Weight : number of shared cases

Runs Louvain community detection and centrality metrics.
"""
from __future__ import annotations

import sqlite3
from itertools import combinations
from pathlib import Path
from typing import Optional

import community as community_louvain
import networkx as nx
import pandas as pd

ROOT    = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "ksp_crime.db"


def _load_accused_cases() -> pd.DataFrame:
    q = """
    SELECT  a.PersonID          AS person_id,
            a.AccusedName        AS full_name,
            a.CaseMasterID       AS case_id,
            csh.CrimeHeadName    AS crime_name,
            d.DistrictName       AS district_name
      FROM Accused a
      JOIN CaseMaster    c   ON c.CaseMasterID     = a.CaseMasterID
      JOIN CrimeSubHead  csh ON csh.CrimeSubHeadID = c.CrimeMinorHeadID
      JOIN District      d   ON d.DistrictID        = c.DistrictID
    """
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(q, conn)


def build_graph(min_shared_cases: int = 1,
                district: Optional[str] = None,
                crime: Optional[str] = None) -> nx.Graph:
    df = _load_accused_cases()
    if district:
        df = df[df.district_name == district]
    if crime:
        df = df[df.crime_name == crime]
    if df.empty:
        return nx.Graph()

    df["node"] = df.person_id.astype(str)

    node_attr = (df.groupby("node")
                   .agg(display_name=("full_name", "first"),
                        cases=("case_id", "nunique"),
                        districts=("district_name",
                                   lambda s: ", ".join(sorted(set(s)))),
                        crimes=("crime_name",
                                lambda s: ", ".join(sorted(set(s)))))
                   .reset_index())

    G = nx.Graph()
    for _, r in node_attr.iterrows():
        G.add_node(r.node,
                   label=r.display_name,
                   cases=int(r.cases),
                   districts=r.districts,
                   crimes=r.crimes)

    edge_weights: dict[tuple[str, str], int] = {}
    for _, grp in df.groupby("case_id"):
        nodes = grp.node.unique().tolist()
        if len(nodes) < 2:
            continue
        for u, v in combinations(sorted(nodes), 2):
            edge_weights[(u, v)] = edge_weights.get((u, v), 0) + 1

    for (u, v), w in edge_weights.items():
        if w >= min_shared_cases:
            G.add_edge(u, v, weight=w)

    if district or crime:
        G.remove_nodes_from(list(nx.isolates(G)))
    return G


def detect_communities(G: nx.Graph) -> dict[str, int]:
    if G.number_of_edges() == 0:
        return {n: 0 for n in G.nodes}
    return community_louvain.best_partition(G, weight="weight", random_state=42)


def centrality_table(G: nx.Graph, top_n: int = 25) -> pd.DataFrame:
    if G.number_of_nodes() == 0:
        return pd.DataFrame()
    deg = nx.degree_centrality(G)
    btw = (nx.betweenness_centrality(G, k=min(200, len(G)), seed=42)
           if G.number_of_nodes() > 1 else {n: 0 for n in G.nodes})
    rows = []
    for n in G.nodes:
        rows.append({
            "person_id": n,
            "name": G.nodes[n].get("label", n),
            "cases": G.nodes[n].get("cases", 0),
            "degree_centrality": round(deg.get(n, 0), 4),
            "betweenness": round(btw.get(n, 0), 4),
            "districts": G.nodes[n].get("districts", ""),
            "crimes": G.nodes[n].get("crimes", ""),
        })
    return (pd.DataFrame(rows)
              .sort_values(["betweenness", "degree_centrality"], ascending=False)
              .head(top_n)
              .reset_index(drop=True))


def graph_stats(G: nx.Graph) -> dict:
    if G.number_of_nodes() == 0:
        return {"nodes": 0, "edges": 0, "components": 0, "density": 0.0}
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "components": nx.number_connected_components(G),
        "density": round(nx.density(G), 5),
    }