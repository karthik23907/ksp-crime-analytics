"""
etl_pipeline.py
---------------
Loads raw CSVs into the SQLite database defined by db_schema.sql.
Order matters – lookup tables are inserted before dependents.

Usage:
    python src/etl_pipeline.py
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT      = Path(__file__).resolve().parents[1]
RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DB_PATH   = ROOT / "data" / "ksp_crime.db"
SCHEMA    = Path(__file__).with_name("db_schema.sql")
PROCESSED.mkdir(parents=True, exist_ok=True)


# (csv_name, sql_table_name)  — loaded in this order
LOAD_ORDER = [
    ("gender.csv",                "GenderMaster"),
    ("state.csv",                 "State"),
    ("district.csv",              "District"),
    ("unit_type.csv",             "UnitType"),
    ("unit.csv",                  "Unit"),
    ("rank.csv",                  "Rank"),
    ("designation.csv",           "Designation"),
    ("court.csv",                 "Court"),
    ("employee.csv",              "Employee"),
    ("case_status.csv",           "CaseStatusMaster"),
    ("case_category.csv",         "CaseCategory"),
    ("gravity_offence.csv",       "GravityOffence"),
    ("crime_head.csv",            "CrimeHead"),
    ("crime_sub_head.csv",        "CrimeSubHead"),
    ("religion.csv",              "ReligionMaster"),
    ("caste.csv",                 "CasteMaster"),
    ("occupation.csv",            "OccupationMaster"),
    ("act.csv",                   "Act"),
    ("section.csv",               "Section"),
    ("crime_head_act_section.csv", "CrimeHeadActSection"),
    ("case_master.csv",           "CaseMaster"),
    ("complainant.csv",           "ComplainantDetails"),
    ("accused.csv",               "Accused"),
    ("victim.csv",                "Victim"),
    ("act_section_association.csv", "ActSectionAssociation"),
    ("arrest_surrender.csv",      "ArrestSurrender"),
    ("chargesheet.csv",           "ChargesheetDetails"),
]


def build_db():
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    with SCHEMA.open() as f:
        conn.executescript(f.read())

    for fname, tbl in LOAD_ORDER:
        path = RAW / fname
        if not path.exists():
            print(f"[etl] MISSING {fname} — skipped")
            continue
        df = pd.read_csv(path)
        # persist a "processed" copy (identical here — placeholder for cleaning)
        df.to_csv(PROCESSED / fname, index=False)
        df.to_sql(tbl, conn, if_exists="append", index=False)
        print(f"[etl] {len(df):>7,} rows -> {tbl}")

    conn.commit()
    conn.close()
    print(f"[etl] SQLite DB written to {DB_PATH}")


if __name__ == "__main__":
    build_db()
