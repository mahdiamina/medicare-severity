import pandas as pd
import pytest

from sevcode.families import build_family_map, parse_severity


@pytest.mark.parametrize("desc,tier,stem", [
    ("HEART FAILURE AND SHOCK WITH MCC", "mcc", "HEART FAILURE AND SHOCK"),
    ("HEART FAILURE AND SHOCK W CC", "cc", "HEART FAILURE AND SHOCK"),
    ("HEART FAILURE AND SHOCK WITHOUT CC/MCC", "none", "HEART FAILURE AND SHOCK"),
    ("SEPTICEMIA OR SEVERE SEPSIS WITHOUT MV >96 HOURS W/O MCC", "no_mcc",
     "SEPTICEMIA OR SEVERE SEPSIS WITHOUT MV >96 HOURS"),
    ("UTERINE AND ADNEXA PROCEDURES WITH CC/MCC", "cc_or_mcc", "UTERINE AND ADNEXA PROCEDURES"),
    ("PERC CARDIOVASC PROC WITH DRUG-ELUTING STENT WITH MCC OR 4+ ARTERIES", "mcc",
     "PERC CARDIOVASC PROC WITH DRUG-ELUTING STENT"),
    ("RESPIRATORY SYSTEM DIAGNOSIS WITH VENTILATOR SUPPORT >96 HOURS", None,
     "RESPIRATORY SYSTEM DIAGNOSIS WITH VENTILATOR SUPPORT >96 HOURS"),
])
def test_parse_severity(desc, tier, stem):
    assert parse_severity(desc) == (tier, stem)


def drgs():
    return pd.DataFrame({"drg": ["291", "292", "293", "871", "872", "742", "743", "207"],
                         "drg_desc": ["HEART FAILURE AND SHOCK WITH MCC", "HEART FAILURE AND SHOCK WITH CC",
                                      "HEART FAILURE AND SHOCK WITHOUT CC/MCC", "SEPSIS WITH MCC",
                                      "SEPSIS WITHOUT MCC", "UTERINE PROCEDURES WITH CC/MCC",
                                      "UTERINE PROCEDURES WITHOUT CC/MCC", "VENT SUPPORT >96 HOURS"]})


def test_family_map_keeps_only_families_with_mcc_tier():
    fam = build_family_map(drgs())
    assert set(fam["drg"]) == {"291", "292", "293", "871", "872"}
    assert fam.groupby("family")["drg"].count().sort_values().tolist() == [2, 3]
    assert fam.loc[fam["drg"] == "291", "is_top"].item()


def test_truncated_and_variant_titles_form_correct_families():
    drgs = pd.DataFrame({"drg": ["837", "838", "839", "216", "217", "219", "220", "221"],
                         "drg_desc": [
                             "CHEMOTHERAPY WITH ACUTE LEUKEMIA AS SECONDARY DIAGNOSIS OR WITH HIGH DOSE CHEMOTHERAPY A",
                             "CHEMOTHERAPY WITH ACUTE LEUKEMIA AS SECONDARY DIAGNOSIS WITH CC OR HIGH DOSE CHEMOTHERAP",
                             "CHEMOTHERAPY WITH ACUTE LEUKEMIA AS SECONDARY DIAGNOSIS WITHOUT CC/MCC",
                             "CARDIAC VALVE AND OTHER MAJOR CARDIOTHORACIC PROCEDURES WITH CARDIAC CATHETERIZATION WIT",
                             "CARDIAC VALVE AND OTHER MAJOR CARDIOTHORACIC PROCEDURES WITH CARDIAC CATHETERIZATION WIT",
                             "CARDIAC VALVE AND OTHER MAJOR CARDIOTHORACIC PROCEDURES WITHOUT CARDIAC CATHETERIZATION",
                             "CARDIAC VALVE AND OTHER MAJOR CARDIOTHORACIC PROCEDURES WITHOUT CARDIAC CATHETERIZATION",
                             "CARDIAC VALVE AND OTHER MAJOR CARDIOTHORACIC PROCEDURES WITHOUT CARDIAC CATHETERIZATION"]})
    fam = build_family_map(drgs)
    groups = fam.groupby("family")["drg"].apply(list).tolist()
    assert sorted(groups) == [["216", "217"], ["219", "220", "221"], ["837", "838", "839"]]
    assert fam.loc[fam["drg"] == "216", "n_tiers"].item() == 3
    assert fam.loc[fam["drg"] == "216", "surgical"].item() and not fam.loc[fam["drg"] == "837", "surgical"].item()
