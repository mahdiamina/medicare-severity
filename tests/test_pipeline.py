from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from sevcode.pipeline import run

ROOT = Path(__file__).resolve().parents[1]


def test_midpoint_and_lower_mcc_sensitivity(tmp_path):
    rows = []
    for i, counts in enumerate(([40, 20, None], [None, 40, 20], [30, 30, 30],
                                [20, 40, 40], [40, 30, 30], [20, 20, 20]), 1):
        for drg, tier, count, pay in zip(["291", "292", "293"],
                                         ["WITH MCC", "WITH CC", "WITHOUT CC/MCC"], counts,
                                         [12000, 8000, 6000]):
            if count is not None:
                rows.append({"Rndrng_Prvdr_CCN": f"{i:06}", "Rndrng_Prvdr_Org_Name": f"Hospital {i}",
                             "Rndrng_Prvdr_State_Abrvtn": "CA", "Rndrng_Prvdr_RUCA": 1,
                             "DRG_Cd": drg, "DRG_Desc": "HEART FAILURE AND SHOCK " + tier,
                             "Tot_Dschrgs": count, "Avg_Mdcr_Pymt_Amt": pay})
    raw = tmp_path / "inpatient.csv"
    pd.DataFrame(rows).to_csv(raw, index=False)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["data"]["inpatient"] = str(raw)
    summary = run(cfg, tmp_path / "output")
    cells = pd.read_csv(tmp_path / "output/family_ratios.csv", dtype={"ccn": str}).set_index("ccn")
    assert cells.loc["000001", ["o_mid", "n_mid", "o_low", "n_low"]].tolist() == [40, 65, 40, 70]
    assert cells.loc["000002", ["o_mid", "n_mid", "o_low", "n_low"]].tolist() == [5, 65, 0, 60]
    assert cells.loc["000001", "pay_gap"] == pytest.approx(4000)
    assert summary["tier1_count"] == 0
    h = pd.read_csv(tmp_path / "output/hospital_scores.csv", dtype={"ccn": str})
    assert (h["exposure_mid"] >= 0).all()
    np.testing.assert_allclose(h["ratio_shrunk"], 1 + h["B"] * (h["ratio"] - 1))


def test_2024_regression(tmp_path):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    raw = ROOT / cfg["data"]["inpatient"]
    if not raw.exists():
        pytest.skip("Place the original 2024 inpatient CSV in data/raw/ to run the real-data regression.")
    cfg["data"]["inpatient"] = str(raw)
    output = tmp_path / "output"
    s = run(cfg, output)
    assert (s["inpatient_rows"], s["hospitals_in_file"], s["severity_families"], s["hospital_family_cells"]) == (145879, 2906, 171, 85460)
    assert [row["hospitals"] for row in s["funnel"]] == [2884, 11, 9, 5, 4]
    assert s["families_by_observed_tier_count"] == {"2": 97, "3": 74}
    assert s["tier1_exposure_mid_usd"] == pytest.approx(19595243.004449412, rel=1e-10)
    candidates = pd.read_csv(output / "review_candidates.csv", dtype={"ccn": str})
    assert candidates["ccn"].tolist() == ["050135", "370091", "050663", "290009"]
    for file in ("weighted_payments.csv", "family_map.csv", "family_ratios.csv", "hospital_scores.csv", "review_candidates.csv"):
        expected = pd.read_csv(ROOT / "outputs" / file, dtype={"ccn": str, "drg": str})
        actual = pd.read_csv(output / file, dtype={"ccn": str, "drg": str})
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-10, atol=1e-10)
