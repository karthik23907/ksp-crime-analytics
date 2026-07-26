"""
analytics_descriptive.py
------------------------
Descriptive analytics against the KSP FIR schema.
`load_cases()` returns a denormalised view keyed on CaseMaster with the
column aliases the dashboard already expects (case_id, district_name,
crime_head, crime_name, latitude, longitude, reported_date, is_solved…).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

ROOT    = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "ksp_crime.db"

# case statuses considered "solved" for analytics
SOLVED_STATUS_IDS = (3, 4, 6)   # Charge Sheeted / Convicted / Closed-Undetected


def get_conn() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


# ---------------------------------------------------------------- queries
def load_cases(filters: Optional[dict] = None) -> pd.DataFrame:
    q = """
    SELECT
        c.CaseMasterID                          AS case_id,
        c.CrimeNo                               AS crime_no,
        c.CrimeRegisteredDate                   AS reported_date,
        c.IncidentFromDate                      AS occurred_date,
        c.Latitude                              AS latitude,
        c.Longitude                             AS longitude,
        c.BriefFacts                            AS brief_facts,
        d.DistrictID                            AS district_id,
        d.DistrictName                          AS district_name,
        d.Latitude                              AS d_lat,
        d.Longitude                             AS d_lon,
        ch.CrimeHeadID                          AS crime_head_id,
        ch.CrimeGroupName                       AS crime_head,
        csh.CrimeSubHeadID                      AS crime_type_id,
        csh.CrimeHeadName                       AS crime_name,
        cs.CaseStatusID                         AS status_id,
        cs.CaseStatusName                       AS status_name,
        cc.LookupValue                          AS case_category,
        go.LookupValue                          AS gravity,
        u.UnitID                                AS ps_id,
        u.UnitName                              AS ps_name,
        CASE WHEN c.CaseStatusID IN (3, 4, 6) THEN 1 ELSE 0 END AS is_solved
    FROM CaseMaster c
    JOIN District          d   ON d.DistrictID     = c.DistrictID
    JOIN CrimeHead         ch  ON ch.CrimeHeadID   = c.CrimeMajorHeadID
    JOIN CrimeSubHead      csh ON csh.CrimeSubHeadID = c.CrimeMinorHeadID
    JOIN CaseStatusMaster  cs  ON cs.CaseStatusID  = c.CaseStatusID
    LEFT JOIN CaseCategory   cc ON cc.CaseCategoryID   = c.CaseCategoryID
    LEFT JOIN GravityOffence go ON go.GravityOffenceID = c.GravityOffenceID
    LEFT JOIN Unit           u  ON u.UnitID             = c.PoliceStationID
    """
    with get_conn() as conn:
        df = pd.read_sql_query(q, conn, parse_dates=["reported_date", "occurred_date"])

    if filters:
        if filters.get("district_ids"):
            df = df[df.district_id.isin(filters["district_ids"])]
        if filters.get("crime_type_ids"):
            df = df[df.crime_type_id.isin(filters["crime_type_ids"])]
        if filters.get("start"):
            df = df[df.reported_date >= pd.to_datetime(filters["start"])]
        if filters.get("end"):
            df = df[df.reported_date <= pd.to_datetime(filters["end"])]
    return df


# ---------------------------------------------------------------- trends
def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["month", "cases"])
    return (df.assign(month=df.reported_date.dt.to_period("M").dt.to_timestamp())
              .groupby("month").size().reset_index(name="cases"))


def yearly_trend(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["year", "cases"])
    return (df.assign(year=df.reported_date.dt.year)
              .groupby("year").size().reset_index(name="cases"))


def top_districts(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return (df.groupby("district_name").size().reset_index(name="cases")
              .sort_values("cases", ascending=False).head(n))


def top_crimes(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return (df.groupby("crime_name").size().reset_index(name="cases")
              .sort_values("cases", ascending=False).head(n))


def solvability_by_crime(df: pd.DataFrame) -> pd.DataFrame:
    out = (df.groupby("crime_name")
             .agg(total=("case_id", "count"),
                  solved=("is_solved", "sum"))
             .reset_index())
    out["solve_rate"] = (out.solved / out.total * 100).round(1)
    return out.sort_values("total", ascending=False)


# ---------------------------------------------------------------- hotspots
def compute_hotspots(df: pd.DataFrame,
                     eps_km: float = 2.0,
                     min_samples: int = 25) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["latitude", "longitude"]).copy()
    coords = df[["latitude", "longitude"]].to_numpy()
    if len(coords) < min_samples:
        return pd.DataFrame()

    eps = eps_km / 6371.0    # km -> radians
    labels = DBSCAN(eps=eps, min_samples=min_samples,
                    metric="haversine").fit(np.radians(coords)).labels_
    df["cluster"] = labels
    df = df[df.cluster != -1]
    if df.empty:
        return pd.DataFrame()

    return (df.groupby("cluster")
              .agg(cases=("case_id", "count"),
                   center_lat=("latitude", "mean"),
                   center_lon=("longitude", "mean"),
                   top_crime=("crime_name",
                              lambda s: s.value_counts().index[0]))
              .reset_index()
              .sort_values("cases", ascending=False))


def district_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    out = (df.groupby(["district_id", "district_name", "d_lat", "d_lon"])
             .agg(total_cases=("case_id", "count"),
                  solved=("is_solved", "sum"))
             .reset_index())
    out["solve_rate"] = (out.solved / out.total_cases * 100).round(1)
    return out.sort_values("total_cases", ascending=False)
