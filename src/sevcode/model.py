import numpy as np
import pandas as pd
from scipy import stats


def peer_rates(cells: pd.DataFrame, keys: list[str], k: float, scenario: str = "mid") -> pd.Series:
    """Stage 5: pooled, leave-one-out peer rates with national smoothing."""
    o, n = f"o_{scenario}", f"n_{scenario}"
    national = cells.groupby("family")[[o, n]].sum()
    p_nat = cells["family"].map(national[o] / national[n])
    peers = cells.groupby(keys + ["family"])[[o, n]].transform("sum")
    o_peers = peers[o] - cells[o]
    n_peers = peers[n] - cells[n]
    return ((o_peers + k * p_nat) / (n_peers + k)).clip(1e-4, 1 - 1e-4)


def hospital_totals(cells: pd.DataFrame, p: pd.Series, scenario: str = "mid") -> pd.DataFrame:
    """Stage 6: aggregate family counts and the binomial variance for Stage 7."""
    n = cells[f"n_{scenario}"]
    family = pd.DataFrame({"ccn": cells["ccn"], "O": cells[f"o_{scenario}"],
                           "E": n * p, "V": n * p * (1 - p)})
    hospitals = family.groupby("ccn")[["O", "E", "V"]].sum()
    hospitals["n_families"] = cells.groupby("ccn")["family"].nunique()
    hospitals["ratio"] = hospitals["O"] / hospitals["E"]
    return hospitals


def estimate_significance(hospitals: pd.DataFrame, winsor: float = 0.10) -> pd.DataFrame:
    """Stage 7: estimate residual heterogeneity and one-sided significance."""
    h = hospitals.copy()
    s2 = h["V"] / h["E"] ** 2
    z0 = (h["ratio"] - 1) / np.sqrt(s2)
    phi = float((z0.clip(z0.quantile(winsor), z0.quantile(1 - winsor)) ** 2).mean())
    w = 1 / s2
    n = len(h)
    denominator = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(float((n * phi - (n - 1)) / denominator), 0.0) if denominator > 0 else 0.0
    h["se"] = np.sqrt(s2 + tau2)
    h["z"] = (h["ratio"] - 1) / h["se"]
    h["p_value"] = stats.norm.sf(h["z"])
    h.attrs.update(tau2=tau2, phi=phi)
    return h


def bh_qvalues(p: pd.Series) -> pd.Series:
    """Stage 8: Benjamini-Hochberg adjustment, retaining the original index."""
    p = p.astype(float)
    valid = p.dropna()
    order = np.argsort(valid.to_numpy())
    ranked = valid.to_numpy()[order] * len(valid) / np.arange(1, len(valid) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    result = pd.Series(np.nan, index=p.index)
    result.loc[valid.index[order]] = q
    return result
