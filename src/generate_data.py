"""
generate_data.py
----------------
Synthetic KSP FIR data generator that mirrors the official Karnataka Police
FIR ER schema (26 tables). Outputs CSVs into data/raw/.

Usage:
    python src/generate_data.py
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

# ---------------------------------------------------------------- config
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
fake = Faker("en_IN")
Faker.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
RAW  = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

N_CASES = 5000

# ---------------------------------------------------------------- lookups
KA_DISTRICTS = [
    ("Bengaluru Urban", 12.9716, 77.5946), ("Bengaluru Rural", 13.2846, 77.6900),
    ("Mysuru", 12.2958, 76.6394), ("Mangaluru", 12.9141, 74.8560),
    ("Belagavi", 15.8497, 74.4977), ("Kalaburagi", 17.3297, 76.8343),
    ("Hubballi-Dharwad", 15.3647, 75.1240), ("Ballari", 15.1394, 76.9214),
    ("Vijayapura", 16.8302, 75.7100), ("Shivamogga", 13.9299, 75.5681),
    ("Tumakuru", 13.3409, 77.1010), ("Davanagere", 14.4644, 75.9218),
    ("Udupi", 13.3409, 74.7421), ("Chikkamagaluru", 13.3161, 75.7720),
    ("Hassan", 13.0033, 76.1004), ("Mandya", 12.5218, 76.8951),
    ("Kodagu", 12.3375, 75.8069), ("Chamarajanagar", 11.9236, 76.9456),
    ("Kolar", 13.1362, 78.1296), ("Chikkaballapur", 13.4355, 77.7315),
    ("Ramanagara", 12.7211, 77.2799), ("Chitradurga", 14.2251, 76.3980),
    ("Haveri", 14.7935, 75.4048), ("Gadag", 15.4310, 75.6355),
    ("Koppal", 15.3547, 76.1548), ("Raichur", 16.2076, 77.3463),
    ("Yadgir", 16.7700, 77.1367), ("Bidar", 17.9133, 77.5301),
    ("Uttara Kannada", 14.7935, 74.6869), ("Bagalkote", 16.1848, 75.6961),
]

GENDERS = [(1, "Male"), (2, "Female"), (3, "Other")]

CRIME_HEADS = [
    (1, "Body Offences"), (2, "Property Offences"), (3, "Economic Offences"),
    (4, "Cyber Crimes"), (5, "Crimes Against Women & Children"),
    (6, "Narcotics"), (7, "Public Order"),
]

CRIME_SUBHEADS = [
    # (id, head_id, name)
    (1, 1, "Murder"), (2, 1, "Attempt to Murder"), (3, 1, "Assault"),
    (4, 1, "Grievous Hurt"),
    (5, 2, "Theft"), (6, 2, "Burglary"), (7, 2, "Robbery"),
    (8, 2, "Dacoity"), (9, 2, "Vehicle Theft"),
    (10, 3, "Cheating"), (11, 3, "Forgery"), (12, 3, "Criminal Breach of Trust"),
    (13, 4, "Cybercrime"), (14, 4, "Online Fraud"), (15, 4, "Data Theft"),
    (16, 5, "Rape"), (17, 5, "Dowry Harassment"), (18, 5, "Kidnapping (Minor)"),
    (19, 5, "POCSO"),
    (20, 6, "Drug Trafficking"), (21, 6, "Drug Possession"),
    (22, 7, "Rioting"), (23, 7, "Unlawful Assembly"),
]

ACTS = [
    ("IPC",     "Indian Penal Code",            "IPC"),
    ("CrPC",    "Code of Criminal Procedure",   "CrPC"),
    ("NDPS",    "NDPS Act",                     "NDPS"),
    ("ITAct",   "Information Technology Act",   "IT Act"),
    ("POCSO",   "Protection of Children from Sexual Offences", "POCSO"),
    ("MVAct",   "Motor Vehicles Act",           "MVA"),
]

# (ActCode, SectionCode, description, mapped crime_subhead_ids)
SECTIONS = [
    ("IPC",   "302",  "Murder",              [1]),
    ("IPC",   "307",  "Attempt to Murder",   [2]),
    ("IPC",   "323",  "Voluntarily causing hurt", [3]),
    ("IPC",   "325",  "Grievous hurt",       [4]),
    ("IPC",   "379",  "Theft",               [5, 9]),
    ("IPC",   "457",  "House-breaking",      [6]),
    ("IPC",   "392",  "Robbery",             [7]),
    ("IPC",   "395",  "Dacoity",             [8]),
    ("IPC",   "420",  "Cheating",            [10]),
    ("IPC",   "468",  "Forgery",             [11]),
    ("IPC",   "406",  "Criminal breach of trust", [12]),
    ("ITAct", "66",   "Computer offences",   [13]),
    ("ITAct", "66D",  "Cheating by impersonation online", [14, 15]),
    ("IPC",   "376",  "Rape",                [16]),
    ("IPC",   "498A", "Cruelty by husband",  [17]),
    ("IPC",   "363",  "Kidnapping",          [18]),
    ("POCSO", "6",    "Aggravated penetrative sexual assault", [19]),
    ("NDPS",  "20",   "Punishment for cannabis contravention", [20, 21]),
    ("NDPS",  "22",   "Punishment for psychotropic substances", [20, 21]),
    ("IPC",   "147",  "Rioting",             [22]),
    ("IPC",   "141",  "Unlawful assembly",   [23]),
]

CASE_STATUSES = [
    (1, "Registered"), (2, "Under Investigation"), (3, "Charge Sheeted"),
    (4, "Convicted"), (5, "Acquitted"), (6, "Closed - Undetected"),
    (7, "Closed - Mistake of Fact"),
]
SOLVED_STATUS_IDS = {3, 4, 6}

CASE_CATEGORIES  = [(1, "Cognizable"), (2, "Non-Cognizable"), (3, "Suo Motu")]
GRAVITY_OFFENCES = [(1, "Heinous"), (2, "Serious"), (3, "Minor")]

RELIGIONS   = [(1, "Hindu"), (2, "Muslim"), (3, "Christian"), (4, "Sikh"),
               (5, "Jain"), (6, "Buddhist"), (7, "Other")]
CASTES      = [(1, "General"), (2, "OBC"), (3, "SC"), (4, "ST"), (5, "Other")]
OCCUPATIONS = [(i + 1, n) for i, n in enumerate([
    "Farmer", "Labourer", "Business", "Student", "IT Professional",
    "Driver", "Unemployed", "Government Employee", "Housewife", "Retired"
])]
UNIT_TYPES  = [(1, "Police Station", "District"), (2, "Circle", "District"),
               (3, "Sub-Division", "District"), (4, "Commissionerate", "City")]
RANKS = [(i + 1, n, i + 1) for i, n in enumerate([
    "Constable", "Head Constable", "ASI", "SI", "PSI", "PI", "DySP", "SP", "DIG"
])]
DESIGNATIONS = [(i + 1, n, i + 1) for i, n in enumerate([
    "Beat Officer", "Investigating Officer", "Station House Officer",
    "Circle Inspector", "Sub-Divisional Officer", "District Chief"
])]


# ---------------------------------------------------------------- helpers
def rand_date(start: datetime, end: datetime) -> datetime:
    return start + timedelta(days=random.randint(0, (end - start).days))


def to_df(rows, cols):
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------- generation
def generate():
    # --- reference / lookup tables ---
    gender = to_df(GENDERS, ["GenderID", "GenderName"])
    state = to_df([(1, "Karnataka", 1, 1)],
                  ["StateID", "StateName", "NationalityID", "Active"])

    districts = to_df(
        [(i + 1, n, 1, lat, lon, 1) for i, (n, lat, lon) in enumerate(KA_DISTRICTS)],
        ["DistrictID", "DistrictName", "StateID", "Latitude", "Longitude", "Active"],
    )
    unit_types  = to_df(UNIT_TYPES, ["UnitTypeID", "UnitTypeName", "CityDistState"])
    ranks       = to_df(RANKS, ["RankID", "RankName", "Hierarchy"])
    ranks["Active"] = 1
    designations = to_df(DESIGNATIONS, ["DesignationID", "DesignationName", "SortOrder"])
    designations["Active"] = 1

    # units (police stations)
    unit_rows, uid = [], 1
    for _, d in districts.iterrows():
        for k in range(random.randint(4, 7)):
            unit_rows.append((uid, f"{d.DistrictName} PS-{k+1}", 1, None, 1,
                              1, int(d.DistrictID), 1))
            uid += 1
    units = to_df(unit_rows, ["UnitID", "UnitName", "TypeID", "ParentUnit",
                              "NationalityID", "StateID", "DistrictID", "Active"])

    # courts
    court_rows, cid = [], 1
    for _, d in districts.iterrows():
        for k in range(random.randint(1, 3)):
            court_rows.append((cid, f"{d.DistrictName} Court-{k+1}",
                               int(d.DistrictID), 1, 1))
            cid += 1
    courts = to_df(court_rows, ["CourtID", "CourtName", "DistrictID",
                                "StateID", "Active"])

    # employees
    emp_rows = []
    for i in range(2000):
        d = districts.sample(1).iloc[0]
        unit_pool = units[units.DistrictID == d.DistrictID]
        u = unit_pool.sample(1).iloc[0]
        emp_rows.append((
            i + 1, int(d.DistrictID), int(u.UnitID),
            random.choice(ranks.RankID.tolist()),
            random.choice(designations.DesignationID.tolist()),
            f"KGID{i+1:06d}", fake.first_name(),
            fake.date_of_birth(minimum_age=25, maximum_age=58).isoformat(),
            random.choice([1, 2]), random.randint(1, 8),
            int(random.random() < 0.03),
            fake.date_between(start_date="-30y", end_date="-1y").isoformat(),
        ))
    employees = to_df(emp_rows, [
        "EmployeeID", "DistrictID", "UnitID", "RankID", "DesignationID",
        "KGID", "FirstName", "EmployeeDOB", "GenderID", "BloodGroupID",
        "PhysicallyChallenged", "AppointmentDate",
    ])

    case_status  = to_df(CASE_STATUSES,  ["CaseStatusID", "CaseStatusName"])
    case_cat     = to_df(CASE_CATEGORIES, ["CaseCategoryID", "LookupValue"])
    gravity      = to_df(GRAVITY_OFFENCES, ["GravityOffenceID", "LookupValue"])
    crime_heads  = to_df(CRIME_HEADS, ["CrimeHeadID", "CrimeGroupName"])
    crime_heads["Active"] = 1
    crime_subs   = to_df(CRIME_SUBHEADS,
                         ["CrimeSubHeadID", "CrimeHeadID", "CrimeHeadName"])
    crime_subs["SeqID"] = crime_subs.CrimeSubHeadID
    religion   = to_df(RELIGIONS,   ["ReligionID", "ReligionName"])
    caste      = to_df(CASTES,      ["caste_master_id", "caste_master_name"])
    occupation = to_df(OCCUPATIONS, ["OccupationID", "OccupationName"])

    acts = to_df(ACTS, ["ActCode", "ActDescription", "ShortName"])
    acts["Active"] = 1
    sections = to_df([(a, s, desc) for a, s, desc, _ in SECTIONS],
                     ["ActCode", "SectionCode", "SectionDescription"])
    sections["Active"] = 1

    # crime_head <-> act/section mapping
    chas_rows = []
    for act_code, sec_code, _desc, sub_ids in SECTIONS:
        head_ids = {int(crime_subs.loc[crime_subs.CrimeSubHeadID == sid,
                                       "CrimeHeadID"].iloc[0]) for sid in sub_ids}
        for hid in head_ids:
            chas_rows.append((hid, act_code, sec_code))
    chas = to_df(chas_rows, ["CrimeHeadID", "ActCode", "SectionCode"])

    # ---------- weights ----------
    d_w = np.ones(len(districts))
    d_w[districts.DistrictName == "Bengaluru Urban"] = 15
    d_w[districts.DistrictName == "Mysuru"] = 5
    d_w[districts.DistrictName == "Mangaluru"] = 4
    d_w[districts.DistrictName == "Hubballi-Dharwad"] = 4
    d_w = d_w / d_w.sum()

    sub_w = np.ones(len(crime_subs))
    common = ["Theft", "Assault", "Cheating", "Cybercrime", "Burglary",
              "Vehicle Theft"]
    for name in common:
        sub_w[crime_subs.CrimeHeadName == name] = 4
    sub_w = sub_w / sub_w.sum()

    # ---------- CaseMaster ----------
    start_dt = datetime(2020, 1, 1)
    end_dt   = datetime(2025, 12, 31)

    cases = []
    for i in range(N_CASES):
        d  = districts.sample(1, weights=d_w).iloc[0]
        sh = crime_subs.sample(1, weights=sub_w).iloc[0]
        head_id = int(sh.CrimeHeadID)
        unit_pool = units[units.DistrictID == d.DistrictID]
        u = unit_pool.sample(1).iloc[0]
        occ_from = rand_date(start_dt, end_dt)
        occ_to   = occ_from + timedelta(hours=random.randint(0, 48))
        reg_date = occ_from + timedelta(days=random.randint(0, 5))
        info_dt  = occ_from + timedelta(hours=random.randint(0, 24))

        lat = float(d.Latitude)  + np.random.normal(0, 0.08)
        lon = float(d.Longitude) + np.random.normal(0, 0.08)

        status_id = random.choices(
            [s[0] for s in CASE_STATUSES],
            weights=[0.05, 0.35, 0.25, 0.10, 0.05, 0.15, 0.05],
        )[0]

        court_pool = courts[courts.DistrictID == d.DistrictID]
        court_id = int(court_pool.sample(1).iloc[0].CourtID) if not court_pool.empty else None
        emp_pool = employees[employees.DistrictID == d.DistrictID]
        io_id = int(emp_pool.sample(1).iloc[0].EmployeeID) if not emp_pool.empty else 1

        gravity_id = 1 if head_id in (1, 5) else (2 if head_id in (2, 3, 6) else 3)
        cat_id = random.choices([1, 2, 3], [0.75, 0.20, 0.05])[0]

        yr = reg_date.year
        crime_no = f"{d.DistrictID:03d}{u.UnitID:04d}{yr}{i+1:06d}"
        case_no  = crime_no[-9:]

        cases.append({
            "CaseMasterID":       i + 1,
            "CrimeNo":            crime_no,
            "CaseNo":             case_no,
            "CrimeRegisteredDate": reg_date.date().isoformat(),
            "PolicePersonID":     io_id,
            "PoliceStationID":    int(u.UnitID),
            "CaseCategoryID":     cat_id,
            "GravityOffenceID":   gravity_id,
            "CrimeMajorHeadID":   head_id,
            "CrimeMinorHeadID":   int(sh.CrimeSubHeadID),
            "CaseStatusID":       status_id,
            "CourtID":            court_id,
            "IncidentFromDate":   occ_from.isoformat(sep=" "),
            "IncidentToDate":     occ_to.isoformat(sep=" "),
            "InfoReceivedPSDate": info_dt.isoformat(sep=" "),
            "Latitude":           round(lat, 5),
            "Longitude":          round(lon, 5),
            "BriefFacts":         fake.sentence(nb_words=12),
            "DistrictID":         int(d.DistrictID),
        })
    cases_df = pd.DataFrame(cases)

    # ---------- Complainants ----------
    comp_rows = []
    for _, c in cases_df.iterrows():
        for _ in range(random.choices([1, 2], [0.9, 0.1])[0]):
            comp_rows.append({
                "ComplainantID":  len(comp_rows) + 1,
                "CaseMasterID":   int(c.CaseMasterID),
                "ComplainantName": fake.name(),
                "AgeYear":        random.randint(18, 75),
                "OccupationID":   random.choice(occupation.OccupationID.tolist()),
                "ReligionID":     random.choice(religion.ReligionID.tolist()),
                "CasteID":        random.choice(caste.caste_master_id.tolist()),
                "GenderID":       random.choices([1, 2, 3], [0.55, 0.44, 0.01])[0],
            })
    complainants_df = pd.DataFrame(comp_rows)

    # ---------- Accused (with repeat offender pool for network) ----------
    offender_pool = []
    for i in range(int(N_CASES * 0.4)):
        offender_pool.append({
            "PersonID": f"PID{i+1:07d}",
            "AccusedName": fake.name(),
            "AgeYear": random.randint(18, 65),
            "GenderID": random.choices([1, 2], [0.85, 0.15])[0],
        })

    accused_rows = []
    for _, c in cases_df.iterrows():
        n_acc = random.choices([1, 2, 3, 4], weights=[0.6, 0.25, 0.10, 0.05])[0]
        for _ in range(n_acc):
            if random.random() < 0.65:
                p = random.choice(offender_pool)
            else:
                p = {
                    "PersonID": f"PID_new_{len(accused_rows)+1:07d}",
                    "AccusedName": fake.name(),
                    "AgeYear": random.randint(18, 65),
                    "GenderID": random.choices([1, 2], [0.85, 0.15])[0],
                }
            accused_rows.append({
                "AccusedMasterID": len(accused_rows) + 1,
                "CaseMasterID":    int(c.CaseMasterID),
                "AccusedName":     p["AccusedName"],
                "AgeYear":         p["AgeYear"],
                "GenderID":        p["GenderID"],
                "PersonID":        p["PersonID"],
            })
    accused_df = pd.DataFrame(accused_rows)

    # ---------- Victims ----------
    victim_rows = []
    for _, c in cases_df.iterrows():
        n_v = random.choices([0, 1, 2, 3], weights=[0.10, 0.65, 0.20, 0.05])[0]
        for _ in range(n_v):
            victim_rows.append({
                "VictimMasterID": len(victim_rows) + 1,
                "CaseMasterID":   int(c.CaseMasterID),
                "VictimName":     fake.name(),
                "AgeYear":        random.randint(1, 90),
                "GenderID":       random.choices([1, 2, 3], [0.5, 0.49, 0.01])[0],
                "VictimPolice":   int(random.random() < 0.02),
            })
    victims_df = pd.DataFrame(victim_rows)

    # ---------- ActSectionAssociation (per case) ----------
    subhead_to_sections: dict[int, list[tuple[str, str]]] = {}
    for act_code, sec_code, _desc, sub_ids in SECTIONS:
        for sid in sub_ids:
            subhead_to_sections.setdefault(sid, []).append((act_code, sec_code))

    asa_rows, seen = [], set()
    for _, c in cases_df.iterrows():
        pairs = subhead_to_sections.get(int(c.CrimeMinorHeadID), [])
        if not pairs:
            continue
        # main + occasionally an extra
        main = random.choice(pairs)
        chosen = {main}
        if random.random() < 0.25 and len(pairs) > 1:
            chosen.add(random.choice(pairs))
        for j, (act_c, sec_c) in enumerate(chosen):
            key = (int(c.CaseMasterID), act_c, sec_c)
            if key in seen:
                continue
            seen.add(key)
            asa_rows.append({
                "CaseMasterID": int(c.CaseMasterID),
                "ActCode": act_c,
                "SectionCode": sec_c,
                "ActOrderID": j + 1,
                "SectionOrderID": j + 1,
            })
    asa_df = pd.DataFrame(asa_rows)

    # ---------- ArrestSurrender (only for solved-ish cases) ----------
    arrest_rows = []
    solved = cases_df[cases_df.CaseStatusID.isin(SOLVED_STATUS_IDS)]
    solved_ids = set(solved.CaseMasterID.tolist())
    for _, a in accused_df.iterrows():
        if int(a.CaseMasterID) in solved_ids and random.random() < 0.85:
            c = cases_df[cases_df.CaseMasterID == a.CaseMasterID].iloc[0]
            reg = datetime.fromisoformat(c.CrimeRegisteredDate)
            arr = reg + timedelta(days=random.randint(1, 120))
            arrest_rows.append({
                "ArrestSurrenderID":       len(arrest_rows) + 1,
                "CaseMasterID":            int(c.CaseMasterID),
                "ArrestSurrenderTypeID":   random.choices([1, 2], [0.85, 0.15])[0],
                "ArrestSurrenderDate":     arr.date().isoformat(),
                "ArrestSurrenderStateID":  1,
                "ArrestSurrenderDistrictID": int(c.DistrictID),
                "PoliceStationID":         int(c.PoliceStationID),
                "IOID":                    int(c.PolicePersonID),
                "CourtID":                 int(c.CourtID) if pd.notna(c.CourtID) else None,
                "AccusedMasterID":         int(a.AccusedMasterID),
                "IsAccused":               1,
                "IsComplainantAccused":    int(random.random() < 0.05),
            })
    arrests_df = pd.DataFrame(arrest_rows)

    # ---------- ChargesheetDetails ----------
    cs_rows = []
    charge_ids = cases_df[cases_df.CaseStatusID.isin([3, 4])].CaseMasterID.tolist()
    for i, cid in enumerate(charge_ids):
        c = cases_df[cases_df.CaseMasterID == cid].iloc[0]
        reg = datetime.fromisoformat(c.CrimeRegisteredDate)
        cs_rows.append({
            "CSID":           i + 1,
            "CaseMasterID":   int(cid),
            "csdate":         (reg + timedelta(days=random.randint(30, 180)))
                              .isoformat(sep=" "),
            "cstype":         random.choices(["F", "S"], [0.9, 0.1])[0],
            "PolicePersonID": int(c.PolicePersonID),
        })
    cs_df = pd.DataFrame(cs_rows)

    # ---------- write CSVs ----------
    out = {
        "gender.csv":             gender,
        "state.csv":              state,
        "district.csv":           districts,
        "unit_type.csv":          unit_types,
        "unit.csv":                units,
        "rank.csv":                ranks,
        "designation.csv":         designations,
        "court.csv":               courts,
        "employee.csv":            employees,
        "case_status.csv":         case_status,
        "case_category.csv":       case_cat,
        "gravity_offence.csv":     gravity,
        "crime_head.csv":          crime_heads,
        "crime_sub_head.csv":      crime_subs,
        "religion.csv":            religion,
        "caste.csv":               caste,
        "occupation.csv":          occupation,
        "act.csv":                 acts,
        "section.csv":             sections,
        "crime_head_act_section.csv": chas,
        "case_master.csv":         cases_df,
        "complainant.csv":         complainants_df,
        "accused.csv":             accused_df,
        "victim.csv":              victims_df,
        "act_section_association.csv": asa_df,
        "arrest_surrender.csv":    arrests_df,
        "chargesheet.csv":         cs_df,
    }
    for name, df in out.items():
        df.to_csv(RAW / name, index=False)

    print(f"[gen] cases={len(cases_df):,}  complainants={len(complainants_df):,}  "
          f"accused={len(accused_df):,}  victims={len(victims_df):,}  "
          f"arrests={len(arrests_df):,}  chargesheets={len(cs_df):,}")
    print(f"[gen] raw CSVs -> {RAW}")


if __name__ == "__main__":
    generate()