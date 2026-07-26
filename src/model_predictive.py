"""
model_predictive.py
-------------------
XGBoost solvability classifier trained on the KSP FIR schema.

Target : is_solved = (CaseStatusID IN (3, 4, 6))
Features:
    - district, crime head, crime name, case category, gravity
    - reporting delay (days)
    - # accused / # victims per case
    - avg age of accused
    - month / year / day-of-week of registration

Artifacts saved to data/processed/:
    - model.json          (XGBoost booster)
    - feature_cols.json   (feature schema)
    - metrics.json
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT     = Path(__file__).resolve().parents[1]
DB_PATH  = ROOT / "data" / "ksp_crime.db"
OUT_DIR  = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH    = OUT_DIR / "model.json"
FEATURES_PATH = OUT_DIR / "feature_cols.json"
METRICS_PATH  = OUT_DIR / "metrics.json"

CAT_COLS = ["district_name", "crime_head", "crime_name",
            "case_category", "gravity"]
NUM_COLS = ["report_delay_days", "n_accused", "n_victims",
            "avg_accused_age", "month", "year", "dow"]


def _load_dataset() -> pd.DataFrame:
    q = """
    SELECT
        c.CaseMasterID                          AS case_id,
        c.CrimeRegisteredDate                   AS reported_date,
        c.IncidentFromDate                      AS occurred_date,
        d.DistrictName                          AS district_name,
        ch.CrimeGroupName                       AS crime_head,
        csh.CrimeHeadName                       AS crime_name,
        cc.LookupValue                          AS case_category,
        go.LookupValue                          AS gravity,
        (SELECT COUNT(*) FROM Accused a WHERE a.CaseMasterID = c.CaseMasterID)
                                                AS n_accused,
        (SELECT COUNT(*) FROM Victim  v WHERE v.CaseMasterID = c.CaseMasterID)
                                                AS n_victims,
        (SELECT AVG(a.AgeYear) FROM Accused a WHERE a.CaseMasterID = c.CaseMasterID)
                                                AS avg_accused_age,
        CASE WHEN c.CaseStatusID IN (3, 4, 6) THEN 1 ELSE 0 END
                                                AS is_solved
    FROM CaseMaster c
    JOIN District      d  ON d.DistrictID     = c.DistrictID
    JOIN CrimeHead     ch ON ch.CrimeHeadID   = c.CrimeMajorHeadID
    JOIN CrimeSubHead  csh ON csh.CrimeSubHeadID = c.CrimeMinorHeadID
    LEFT JOIN CaseCategory   cc ON cc.CaseCategoryID   = c.CaseCategoryID
    LEFT JOIN GravityOffence go ON go.GravityOffenceID = c.GravityOffenceID
    """
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(q, conn, parse_dates=["reported_date", "occurred_date"])

    df["report_delay_days"] = (df.reported_date - df.occurred_date).dt.days.fillna(0)
    df["month"] = df.reported_date.dt.month
    df["year"]  = df.reported_date.dt.year
    df["dow"]   = df.reported_date.dt.dayofweek
    df["avg_accused_age"] = df.avg_accused_age.fillna(df.avg_accused_age.mean())
    df["n_accused"] = df.n_accused.fillna(0).astype(int)
    df["n_victims"] = df.n_victims.fillna(0).astype(int)
    df["case_category"] = df.case_category.fillna("Unknown")
    df["gravity"]       = df.gravity.fillna("Unknown")
    return df


def _prep(df: pd.DataFrame):
    X = pd.get_dummies(df[CAT_COLS + NUM_COLS], columns=CAT_COLS, drop_first=False)
    y = df["is_solved"].astype(int)
    return X, y


def train():
    df = _load_dataset()
    X, y = _prep(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9, eval_metric="auc",
        n_jobs=-1, random_state=42,
    )
    model.fit(X_tr, y_tr)

    p = model.predict_proba(X_te)[:, 1]
    acc = accuracy_score(y_te, (p >= 0.5).astype(int))
    auc = roc_auc_score(y_te, p)

    imp = (pd.DataFrame({"feature": X.columns,
                         "importance": model.feature_importances_})
             .sort_values("importance", ascending=False)
             .head(20))

    model.save_model(MODEL_PATH)
    FEATURES_PATH.write_text(json.dumps(list(X.columns)))
    METRICS_PATH.write_text(json.dumps({
        "accuracy": round(acc, 4),
        "roc_auc":  round(auc, 4),
        "n_train":  int(len(X_tr)),
        "n_test":   int(len(X_te)),
        "top_features": imp.to_dict(orient="records"),
    }, indent=2))

    print(f"[model] acc={acc:.3f}  auc={auc:.3f}")
    print(f"[model] artifacts -> {OUT_DIR}")


def load_model():
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    return model, json.loads(FEATURES_PATH.read_text())


def predict_risk(record: dict) -> float:
    model, feature_cols = load_model()
    row = pd.DataFrame([record])
    row = pd.get_dummies(row)
    for c in feature_cols:
        if c not in row.columns:
            row[c] = 0
    return float(model.predict_proba(row[feature_cols])[0, 1])


def predict_batch(df: pd.DataFrame) -> np.ndarray:
    model, feature_cols = load_model()
    X = pd.get_dummies(df)
    for c in feature_cols:
        if c not in X.columns:
            X[c] = 0
    return model.predict_proba(X[feature_cols])[:, 1]


if __name__ == "__main__":
    train()
