import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from .families import build_family_map
from .io import load_inpatient
from .model import bh_qvalues, hospital_totals, peer_rates, estimate_significance

REGIONS = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
}
STATE_TO_REGION = {state: region for region, states in REGIONS.items() for state in states.split()}


def run(cfg: dict, out: Path) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    peer = cfg["peer"]
    flags = cfg["flags"]
    k = peer["smoothing_k"]
    q_cutoff = flags["fdr_q"]

    # Stage 1 - The data
    inp = load_inpatient(cfg["data"]["inpatient"])
    inp["payment"] = inp["discharges"] * inp["avg_medicare_pay"]
    payments = inp.groupby("drg").agg(
        discharges=("discharges", "sum"), total_payment=("payment", "sum"),
        hospitals=("ccn", "nunique"),
    )
    payments["weighted_avg_payment"] = payments["total_payment"] / payments["discharges"]

    # Stage 2 - Illness families and the MCC proportion
    fam = build_family_map(inp[["drg", "drg_desc"]])
    matched = inp.merge(fam[["drg", "family", "is_top", "n_tiers", "surgical"]], on="drg")
    keys = ["ccn", "family"]
    top = matched.loc[matched["is_top"]].groupby(keys).agg(
        top_obs=("discharges", "sum"), top_pay=("avg_medicare_pay", "mean"),
    )
    lower = matched.loc[~matched["is_top"]].groupby(keys).agg(
        oth_obs=("discharges", "sum"), oth_rows=("drg", "nunique"),
        oth_pay_x_n=("payment", "sum"),
    )
    cells = matched.groupby(keys).agg(n_tiers=("n_tiers", "first"), surgical=("surgical", "first"))
    cells = cells.join(top).join(lower).reset_index()
    cells["top_missing"] = cells["top_obs"].isna().astype(int)
    cells[["top_obs", "oth_obs", "oth_rows"]] = cells[["top_obs", "oth_obs", "oth_rows"]].fillna(0)
    cells["observed_total"] = cells["top_obs"] + cells["oth_obs"]
    cells["observed_mcc_share"] = cells["top_obs"] / cells["observed_total"]

    # Stage 3 - Filling in the hidden numbers
    missing_max = cfg["suppression_threshold"] - 1
    midpoint = missing_max / 2
    cells["oth_missing"] = (cells["n_tiers"] - 1 - cells["oth_rows"]).clip(lower=0)
    cells["o_mid"] = cells["top_obs"] + midpoint * cells["top_missing"]
    cells["n_mid"] = cells["observed_total"] + midpoint * (cells["top_missing"] + cells["oth_missing"])
    cells["mcc_share_mid"] = cells["o_mid"] / cells["n_mid"]

    # Stage 4 - Groups of similar hospitals
    codes = pd.to_numeric(inp["drg"], errors="coerce")
    inp["complex"] = codes.between(1, 17) | codes.between(20, 27) | codes.between(216, 236)
    metadata = {c: (c, "first") for c in ("name", "state", "city", "ruca") if c in inp}
    attrs = inp.groupby("ccn").agg(**metadata, total_discharges=("discharges", "sum"),
                                    n_drgs=("drg", "nunique"), tertiary=("complex", "any"))
    attrs["region"] = attrs["state"].map(STATE_TO_REGION).fillna("Territories")
    attrs["size_band"] = pd.qcut(attrs["total_discharges"].rank(method="first"), 3,
                                 labels=["small", "medium", "large"]).astype(str)
    attrs["tertiary"] = attrs["tertiary"].map({True: "tertiary", False: "community"})
    ruca = attrs.get("ruca", pd.Series(np.nan, index=attrs.index))
    attrs["urban"] = np.where(ruca.isna(), "unknown", np.where(ruca < 4, "urban", "rural"))
    cells = cells.merge(attrs[["region", "size_band", "tertiary", "urban", "state"]], on="ccn")

    # Stage 5 - The similar-hospital rate
    p = peer_rates(cells, peer["primary"], k)
    cells["peer_rate_mid"] = p

    # Stage 6 - Expected, actual and the score
    cells["E"] = cells["n_mid"] * p
    cells["ratio"] = cells["o_mid"] / cells["E"]
    h = hospital_totals(cells, p)

    # Stage 7 - Statistical variation and the z-score
    h = estimate_significance(h)
    tau2 = h.attrs["tau2"]
    phi = h.attrs["phi"]
    h["s"] = np.sqrt(h["V"]) / h["E"]

    # Stage 8 - Correcting for multiple testing
    h["q_value"] = bh_qvalues(h["p_value"])
    cells["o_low"] = cells["top_obs"]
    cells["n_low"] = cells["observed_total"] + missing_max * cells["oth_missing"]
    p_low = peer_rates(cells, peer["primary"], k, "low")
    low = estimate_significance(hospital_totals(cells, p_low, "low"))
    low["q_value"] = bh_qvalues(low["p_value"])
    h = h.join(low[["ratio", "z", "q_value"]].add_suffix("_low"))
    h["flag_stat"] = (h["q_value"] < q_cutoff) & (h["q_value_low"] < q_cutoff)

    # Stage 9 - Materiality and shrinkage
    s2 = h["V"] / h["E"] ** 2
    h["B"] = tau2 / (tau2 + s2)
    h["ratio_shrunk"] = 1 + h["B"] * (h["ratio"] - 1)
    post_sd = np.sqrt(h["B"] * s2)
    h["ratio_shrunk_lo"] = h["ratio_shrunk"] - 1.96 * post_sd
    h["ratio_shrunk_hi"] = h["ratio_shrunk"] + 1.96 * post_sd
    h["flag_material"] = h["flag_stat"] & (h["ratio_shrunk"] >= flags["min_shrunk_ratio"])

    # Stage 10 - Breadth across illness families (sign test)
    tested = cells.loc[cells["E"] >= 1].copy()
    tested["above"] = (tested["o_mid"] > tested["E"]).astype(int)
    breadth = tested.groupby("ccn").agg(families_tested=("above", "size"), families_above=("above", "sum"))
    breadth["breadth_share"] = breadth["families_above"] / breadth["families_tested"]
    breadth["breadth_p"] = stats.binom.sf(breadth["families_above"] - 1, breadth["families_tested"], 0.5)
    h = h.join(breadth)
    h["flag_broad"] = (h["flag_material"] & (h["families_tested"] >= flags["min_families"])
                       & (h["breadth_share"] >= flags["min_breadth_share"]) & (h["breadth_p"] < 0.05))

    # Stage 11 - Robustness to peer definitions
    h["sig_primary"] = h["flag_stat"]
    for name, group in peer["alternatives"].items():
        significant = pd.Series(True, index=h.index)
        for scenario in ("mid", "low"):
            rate = peer_rates(cells, group, k, scenario)
            scores = estimate_significance(hospital_totals(cells, rate, scenario))
            adjusted = bh_qvalues(scores["p_value"])
            h[f"q_{name}_{scenario}"] = adjusted
            significant &= adjusted < q_cutoff
        h[f"sig_{name}"] = significant
    sig_columns = ["sig_primary", *[f"sig_{name}" for name in peer["alternatives"]]]
    h["peer_defs_significant"] = h[sig_columns].sum(axis=1)
    h["flag_tier1"] = h["flag_broad"] & (h["peer_defs_significant"] >= flags["min_peer_defs"])

    # Stage 12 - The money at stake
    cells["oth_pay"] = cells["oth_pay_x_n"] / cells["oth_obs"].replace(0, np.nan)
    national = matched.groupby(["family", "is_top"])[["payment", "discharges"]].sum()
    national_pay = national["payment"] / national["discharges"]
    national_gap = national_pay.xs(True, level="is_top") - national_pay.xs(False, level="is_top")
    local_gap = cells["top_pay"] - cells["oth_pay"]
    cells["pay_gap"] = local_gap.where(local_gap.notna() & (local_gap > 0), cells["family"].map(national_gap))
    cells["excess_mcc"] = cells["o_mid"] - cells["E"]
    cells["exposure_mid"] = cells["excess_mcc"] * cells["pay_gap"]
    h["exposure_mid"] = cells.groupby("ccn")["exposure_mid"].sum().clip(lower=0)
    h = attrs.join(h, how="inner")
    candidates = h.loc[h["flag_tier1"]].sort_values("exposure_mid", ascending=False).copy()
    candidates["label"] = [f"Hospital {chr(65 + i) if i < 26 else i + 1}" for i in range(len(candidates))]
    h["label"] = candidates["label"]

    # Outputs
    funnel = [("Eligible hospitals", len(h)), ("Stage 8 - Statistical significance", int(h["flag_stat"].sum())),
              ("Stage 9 - Materiality", int(h["flag_material"].sum())),
              ("Stage 10 - Breadth", int(h["flag_broad"].sum())),
              ("Stage 11 - Peer robustness", len(candidates))]
    summary = {
        "data_year_file": str(cfg["data"]["inpatient"]),
        "inpatient_rows": len(inp), "hospitals_in_file": inp["ccn"].nunique(),
        "hospitals_analysed": len(h), "severity_families": cells["family"].nunique(),
        "hospital_family_cells": len(cells),
        "families_by_observed_tier_count": {
            str(t): int(n) for t, n in fam.groupby("family")["drg"].nunique().value_counts().items()
        },
        "families_by_modelled_tier_count": {
            str(t): int(n) for t, n in fam.groupby("family")["n_tiers"].first().value_counts().items()
        },
        "share_cells_with_suppressed_tier": float((cells["top_missing"] + cells["oth_missing"] > 0).mean()),
        "national_mcc_share": float(cells["o_mid"].sum() / cells["n_mid"].sum()),
        "overdispersion_phi": phi, "between_hospital_sd_of_ratio": float(np.sqrt(tau2)),
        "midpoint_significant_count": int((h["q_value"] < q_cutoff).sum()),
        "significant_by_peer_definition": {column[4:]: int(h[column].sum()) for column in sig_columns},
        "funnel": [{"stage": stage, "hospitals": int(count)} for stage, count in funnel],
        "tier1_count": len(candidates), "tier1_excess_mcc_discharges": float((candidates["O"] - candidates["E"]).sum()),
        "tier1_exposure_mid_usd": float(candidates["exposure_mid"].sum()),
    }
    payments.to_csv(out / "weighted_payments.csv")
    fam.to_csv(out / "family_map.csv", index=False)
    family_columns = ["ccn", "family", "surgical", "top_obs", "oth_obs", "top_missing", "oth_missing",
                      "o_mid", "n_mid", "mcc_share_mid", "o_low", "n_low", "peer_rate_mid", "E", "ratio",
                      "pay_gap", "excess_mcc", "exposure_mid"]
    cells[family_columns].to_csv(out / "family_ratios.csv", index=False)
    h.to_csv(out / "hospital_scores.csv")
    candidate_columns = ["label", "name", "state", "region", "size_band", "tertiary", "O", "E", "ratio",
                         "ratio_shrunk", "ratio_shrunk_lo", "ratio_shrunk_hi", "q_value", "q_value_low",
                         "families_above", "families_tested", "breadth_p", "peer_defs_significant", "exposure_mid"]
    candidates[candidate_columns].to_csv(out / "review_candidates.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=int) + "\n")
    lines = ["# 2024 Medicare severity-coding screening", "",
             f"Analysed {len(h):,} hospitals across {summary['severity_families']} DRG families.", "",
             *[f"- {stage}: {count:,}" for stage, count in funnel], "",
             f"Midpoint estimated annual exposure: **${summary['tier1_exposure_mid_usd'] / 1e6:,.1f} million**.",
             "This is benchmark-relative exposure, not confirmed overpayment or recoverable savings."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the twelve-stage Medicare analysis.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", type=Path, help="Override the inpatient CSV path.")
    parser.add_argument("--output", type=Path, help="Override the output directory.")
    args = parser.parse_args()
    with open(args.config) as file:
        config = yaml.safe_load(file)
    if args.input:
        config["data"]["inpatient"] = str(args.input)
    destination = args.output or Path(config["output_dir"])
    run(config, destination)
    from .plots import generate_figures
    generate_figures(destination, config)
    print((destination / "report.md").read_text())
