import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sevcode.model import bh_qvalues, estimate_significance, hospital_totals, peer_rates


def test_bh_matches_hand_calculation():
    p = pd.Series([0.01, 0.04, 0.03, 0.5, np.nan], index=list("abcde"))
    q = bh_qvalues(p)
    np.testing.assert_allclose(q, [0.04, 0.0533333333, 0.0533333333, 0.5, np.nan])
    assert q.index.equals(p.index)


def test_leave_one_out_and_national_smoothing():
    cells = pd.DataFrame({"ccn": ["A", "B", "C"], "family": "F", "region": ["West", "West", "East"],
                          "o_mid": [70, 40, 90], "n_mid": [100, 100, 100]})
    p = peer_rates(cells, ["region"], 100)
    national = 200 / 300
    assert p.iloc[0] == pytest.approx((40 + 100 * national) / 200)
    assert p.iloc[1] == pytest.approx((70 + 100 * national) / 200)
    assert p.iloc[2] == pytest.approx(national)


def test_hospital_totals_and_significance():
    cells = pd.DataFrame({"ccn": ["A", "A", "B", "B", "C", "C"], "family": ["F1", "F2"] * 3,
                          "o_mid": [50, 50, 40, 40, 60, 60], "n_mid": [100] * 6})
    totals = hospital_totals(cells, pd.Series(0.5, index=cells.index))
    assert totals.loc["A", ["O", "E", "V", "ratio"]].tolist() == [100, 100, 50, 1]
    h = estimate_significance(totals)
    assert h.loc["C", "z"] > 0 > h.loc["B", "z"]
    assert h.loc["A", "z"] == 0
    assert h.attrs["tau2"] >= 0
    np.testing.assert_allclose(h["p_value"], stats.norm.sf(h["z"]))


def test_probability_clipping():
    cells = pd.DataFrame({"ccn": ["A", "B"], "family": "F", "o_mid": [20, 20], "n_mid": [20, 20]})
    np.testing.assert_allclose(peer_rates(cells, [], 100), [0.9999, 0.9999])
