from pathlib import Path

import pandas as pd

COLUMNS = {
    "Rndrng_Prvdr_CCN": "ccn",
    "Rndrng_Prvdr_Org_Name": "name",
    "Rndrng_Prvdr_City": "city",
    "Rndrng_Prvdr_State_Abrvtn": "state",
    "Rndrng_Prvdr_RUCA": "ruca",
    "DRG_Cd": "drg",
    "DRG_Desc": "drg_desc",
    "Tot_Dschrgs": "discharges",
    "Avg_Mdcr_Pymt_Amt": "avg_medicare_pay",
}


def load_inpatient(path: str | Path) -> pd.DataFrame:
    """Stage 1: load the CMS file and preserve leading zeros in identifiers."""
    try:
        data = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        data = pd.read_csv(path, dtype=str, encoding="cp1252", low_memory=False)

    data.columns = data.columns.str.replace("\ufeff", "").str.strip().str.lower()
    data = data.rename(columns={key.lower(): value for key, value in COLUMNS.items()})
    required = set(COLUMNS.values()) - {"city", "ruca"}
    if missing := required - set(data.columns):
        raise ValueError(f"Missing inpatient columns: {sorted(missing)}")
    data = data[[c for c in COLUMNS.values() if c in data]].copy()
    for column in ("discharges", "avg_medicare_pay", "ruca"):
        if column in data:
            data[column] = pd.to_numeric(
                data[column].str.replace(r"[$,]", "", regex=True), errors="coerce"
            )
    data["ccn"] = data["ccn"].str.strip().str.zfill(6)
    data["drg"] = data["drg"].str.strip().str.zfill(3)
    data["drg_desc"] = data["drg_desc"].str.upper().str.strip()
    return data.loc[data["discharges"].fillna(0) > 0].reset_index(drop=True)
