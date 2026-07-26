import sys
from pathlib import Path
import pandas as pd
import sqlite3

# -------------------------------
# Project Setup
# -------------------------------
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB = ROOT / "data" / "ksp_crime.db"

print("Project Root :", ROOT)
print("Database Path:", DB)
print("Database Exists:", DB.exists())

if not DB.exists():
    raise FileNotFoundError(
        f"Database not found!\nExpected location:\n{DB}"
    )

conn = sqlite3.connect(DB)

# -------------------------------
# Available Tables
# -------------------------------
print("Database Tables:")
print(pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table'",
    conn
))

# -------------------------------
# 1. Peek at CaseMaster
# -------------------------------
print("\n===== CaseMaster =====")
cases = pd.read_sql_query(
    "SELECT * FROM CaseMaster LIMIT 10",
    conn
)
print(cases)

# -------------------------------
# 2. Descriptive Analytics
# -------------------------------
from src.analytics_descriptive import (
    load_cases,
    monthly_trend,
    top_districts,
    top_crimes,
    compute_hotspots
)

df = load_cases()

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nMonthly Trend:")
print(monthly_trend(df).tail(12))

print("\nTop Crimes:")
print(top_crimes(df))

# Uncomment if needed
# print("\nTop Districts:")
# print(top_districts(df))

# -------------------------------
# 3. Crime Hotspots (DBSCAN)
# -------------------------------
print("\nCrime Hotspots:")
hotspots = compute_hotspots(
    df,
    eps_km=2.0,
    min_samples=25
)
print(hotspots.head(10))

# -------------------------------
# 4. Criminal Network Analysis
# -------------------------------
from src.analytics_network import (
    build_graph,
    graph_stats,
    centrality_table
)

G = build_graph(min_shared_cases=1)

print("\nNetwork Statistics:")
print(graph_stats(G))

print("\nCentrality Table:")
print(centrality_table(G, top_n=15))

# -------------------------------
# 5. Predictive Risk Model
# -------------------------------
from src.model_predictive import predict_risk

sample_case = {
    "district_name": "Bengaluru Urban",
    "crime_head": "Property",
    "crime_name": "Theft",
    "weapon_used": "None",
    "motive": "Financial",
    "report_delay_days": 1,
    "n_accused": 1,
    "n_victims": 1,
    "avg_prior_offences": 0.5,
    "month": 6,
    "year": 2025,
    "dow": 2,
}

prediction = predict_risk(sample_case)

print("\nPredicted Risk:")
print(prediction)

# -------------------------------
# Close Database Connection
# -------------------------------
conn.close()