"""Generate stage-aligned figures from the saved analysis outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd
import yaml

INK, ORANGE, SILVER, MUTED = "#20242A", "#E66F19", "#B9BEC6", "#67717E"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#B9BEC6", "axes.titleweight": "bold",
                     "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, destination, title, note):
    fig.suptitle(title, x=0.07, y=0.98, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.07, 0.02, note, ha="left", va="bottom", fontsize=9, color=MUTED, wrap=True)
    fig.tight_layout(rect=(0.04, 0.10, 0.98, 0.90))
    fig.savefig(destination, dpi=220, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def generate_figures(output, cfg):
    output = Path(output)
    dest = output / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    h = pd.read_csv(output / "hospital_scores.csv", dtype={"ccn": str})
    f = pd.read_csv(output / "family_ratios.csv", dtype={"ccn": str})
    fm = pd.read_csv(output / "family_map.csv", dtype={"drg": str})
    pay = pd.read_csv(output / "weighted_payments.csv", dtype={"drg": str})
    summary = json.loads((output / "summary.json").read_text())
    flags = cfg["flags"]
    q = flags["fdr_q"]
    labels = h["label"].fillna(h["ccn"].radd("CCN "))
    h["display"] = labels
    candidates = h[h.flag_tier1].sort_values("exposure_mid", ascending=False)
    source = "Source: 2024 CMS inpatient provider-service data; repository calculations."
    # Stage 1
    d = pay.set_index("drg").reindex(["872", "871"]).dropna()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    if len(d):
        names = ["Without MCC (872)" if x == "872" else "With MCC (871)" for x in d.index]
        bars = ax.barh(names, d.weighted_avg_payment, color=[SILVER if x == "872" else ORANGE for x in d.index])
        ax.bar_label(bars, labels=[f"${v:,.0f}" for v in d.weighted_avg_payment], padding=5)
        ax.set_xlim(0, d.weighted_avg_payment.max() * 1.24)
    ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.set_xlabel("Discharge-weighted Medicare payment per stay")
    save(fig, dest / "01_weighted_payments.png", "Stage 1 | Sepsis payment difference", source)

    # Stage 2
    counts = fm.groupby("family").agg(observed=("drg", "nunique"), modelled=("n_tiers", "first"))
    tab = pd.DataFrame({"Reported DRG labels": counts.observed.value_counts(),
                        "Modelled severity tiers": counts.modelled.value_counts()}).fillna(0).sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    tab.plot.bar(ax=ax, color=[SILVER, ORANGE], rot=0, width=0.72)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.0f", padding=4)
    ax.set_ylim(0, max(1, tab.max().max()) * 1.25)
    ax.set(xlabel="Number of labels / tiers per family", ylabel="DRG families")
    ax.legend(frameon=False, loc="upper left")
    save(fig, dest / "02_drg_families.png", "Stage 2 | Reported labels and modelled tiers", "Reported labels can omit a severity tier. The model retains the inferred tier structure.\n" + source)

    # Stage 3
    missing = (f.top_missing + f.oth_missing).astype(int).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars = ax.bar(missing.index.astype(str), missing.values, color=[SILVER if i == 0 else ORANGE for i in missing.index])
    ax.bar_label(bars, labels=[f"{v:,}\n({v/len(f):.1%})" for v in missing], padding=4, fontsize=10)
    ax.set_ylim(0, max(missing) * 1.28)
    ax.set(xlabel="Unreported severity tiers per hospital-family cell", ylabel="Hospital-family cells")
    save(fig, dest / "03_unreported_tiers.png", "Stage 3 | Missing severity-tier counts", f"{summary['share_cells_with_suppressed_tier']:.1%} of cells have at least one unreported tier. Midpoint: {(cfg['suppression_threshold']-1)/2:g} stays per missing tier.\n" + source)

    # Stage 4
    fig, ax = plt.subplots(figsize=(9, 4.8))
    groups = h.groupby(["region", "size_band"]).size().unstack(fill_value=0).reindex(columns=["small", "medium", "large"], fill_value=0)
    groups.plot.bar(ax=ax, color=[SILVER, MUTED, ORANGE], rot=0)
    ax.set(xlabel="Region", ylabel="Eligible hospitals")
    ax.legend(title="Size band", frameon=False)
    save(fig, dest / "04_peer_groups.png", "Stage 4 | Hospital peer-group composition", "Size bands are based on reported discharge tertiles. The primary model also uses complexity.\n" + source)

    # Stage 5
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.hexbin(f.peer_rate_mid, f.mcc_share_mid, gridsize=42, bins="log", mincnt=1, cmap="Greys", extent=(0, 1, 0, 1))
    if not candidates.empty:
        a = f[f.ccn == candidates.iloc[0].ccn]
        ax.scatter(a.peer_rate_mid, a.mcc_share_mid, s=22, color=ORANGE, alpha=0.8, label=candidates.iloc[0].label)
        ax.legend(frameon=False, loc="lower right")
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Smoothed peer MCC share", ylabel="Hospital midpoint MCC share")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, dest / "05_peer_baseline.png", "Stage 5 | Peer benchmark vs hospital MCC share", "Darker cells indicate more hospital-family observations (log density). Above the diagonal means above peers.\n" + source)

    # Stage 6
    fig, ax = plt.subplots(figsize=(7.8, 6))
    other = h[~h.flag_tier1]
    ax.scatter(other.E, other.O, s=8, color=SILVER, alpha=0.6, label="Other hospitals")
    ax.scatter(candidates.E, candidates.O, s=55, color=ORANGE, edgecolor="white", zorder=4, label="Final candidates")
    limits = [max(h.E.min(), 0.1), max(h.E.max(), h.O.max()) * 1.08]
    ax.plot(limits, limits, color=MUTED, ls="--", label="Observed = expected")
    ax.set(xscale="log", yscale="symlog", ylim=(0, max(h.O.max(), h.E.max())*1.15), xlabel="Expected MCC discharges", ylabel="Observed / imputed MCC discharges")
    ax.legend(frameon=False, loc="upper left")
    save(fig, dest / "06_observed_expected.png", "Stage 6 | Hospital observed and expected counts", "Each point is a hospital. The vertical axis uses a symmetric log scale to retain zero counts.\n" + source)

    # Stage 7: exact model limits on the sampling-error axis
    tau = summary["between_hospital_sd_of_ratio"]
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.scatter(other.s, other.ratio, s=10, color=SILVER, alpha=0.65, label="Other hospitals")
    ax.scatter(candidates.s, candidates.ratio, s=48, color=ORANGE, edgecolor="white", label="Final candidates", zorder=4)
    x = np.geomspace(h.s.min(), h.s.max(), 300)
    for z, style, text in [(1.96, "--", "95% reference limits"), (3.290526731, "-", "99.9% reference limits")]:
        delta = z * np.sqrt(x*x + tau*tau)
        ax.plot(x, 1+delta, ls=style, color=MUTED, lw=1.1, label=text)
        ax.plot(x, np.maximum(0, 1-delta), ls=style, color=MUTED, lw=1.1)
    ax.axhline(1, color=INK, lw=0.8)
    ax.set(xscale="log", xlabel="Sampling standard error of O/E (smaller = more precise)", ylabel="Observed / expected MCC")
    ax.invert_xaxis()
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, dest / "07_funnel_plot.png", "Stage 7 | O/E and statistical uncertainty", f"Exact model-based two-sided reference limits use SE = sqrt(s² + τ²); τ = {tau:.4f}.\nLower limits truncated at zero; these are not the one-sided FDR selection rule. " + source)

    # Stage 7: volume-based view with illustrative limits
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.scatter(other.E, other.ratio, s=10, color=SILVER, alpha=0.65, label="Other hospitals")
    partial = h[h.flag_stat & ~h.flag_tier1]
    ax.scatter(partial.E, partial.ratio, s=27, color=MUTED, label="Significant, not final")
    ax.scatter(candidates.E, candidates.ratio, s=48, color=ORANGE, edgecolor="white", label="Final candidates", zorder=4)
    x = np.geomspace(h.E.min(), h.E.max(), 300)
    p_bar = summary["national_mcc_share"]
    for z, style, text in [(1.96, "--", "Approx. 95% limits"), (3.290526731, "-", "Approx. 99.9% limits")]:
        delta = z * np.sqrt((1-p_bar)/x + tau*tau)
        ax.plot(x, 1+delta, ls=style, color=MUTED, lw=1.1, label=text)
        ax.plot(x, np.maximum(0, 1-delta), ls=style, color=MUTED, lw=1.1)
    ax.axhline(1, color=INK, lw=0.8)
    ax.set(xscale="log", xlabel="Expected MCC discharges", ylabel="Observed / expected MCC")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, dest / "07_volume_funnel.png", "Stage 7 | O/E by expected discharge volume", "Illustrative limits use a common pooled MCC share; the actual tests use hospital-specific SE.\nAll eligible hospitals shown; shortlist based on the full screening rules. " + source)

    # Stage 8
    d = h[h.q_value < q].sort_values("q_value", ascending=False)
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.32*len(d)+2)))
    y = np.arange(len(d))
    a = -np.log10(d.q_value.clip(lower=1e-300)); b = -np.log10(d.q_value_low.clip(lower=1e-300))
    ax.hlines(y, np.minimum(a,b), np.maximum(a,b), color=SILVER, lw=1.2)
    ax.scatter(a, y, color=INK, s=30, label="Midpoint q")
    ax.scatter(b, y, color=ORANGE, s=30, marker="D", label="Lower-MCC q")
    ax.axvline(-np.log10(q), color=MUTED, ls="--", label=f"q = {q:g}")
    ax.set(yticks=y, yticklabels=d.display, xlabel="−log10(adjusted p-value); higher = stronger evidence", xscale="symlog", xlim=(0, max(2, float(max(a.max(), b.max())))*1.25) if len(d) else (0, 2))
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, dest / "08_significance_sensitivity.png", "Stage 8 | Significance under both assumptions", f"{len(d)} pass midpoint significance; {int(h.flag_stat.sum())} pass both. Symmetric log axis compresses extreme values.\n" + source)

    # Stage 9
    d = h[h.flag_stat].sort_values("ratio_shrunk")
    fig, ax = plt.subplots(figsize=(8.6, max(4.6, 0.35*len(d)+2)))
    y = np.arange(len(d))
    ax.hlines(y, d.ratio_shrunk, d.ratio, color=SILVER, lw=1.5)
    ax.scatter(d.ratio, y, color=MUTED, s=36, label="Raw O/E")
    ax.scatter(d.ratio_shrunk, y, color=ORANGE, s=40, label="Shrunk O/E")
    ax.axvline(flags["min_shrunk_ratio"], color=INK, ls="--", label="Materiality threshold")
    ax.set(yticks=y, yticklabels=d.display, xlabel="Observed / expected MCC ratio")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, dest / "09_shrinkage.png", "Stage 9 | Raw vs shrunk hospital scores", f"{int(h.flag_material.sum())} of {len(d)} statistically significant hospitals meet the shrunk-ratio threshold.\n" + source)

    # Stage 10
    d = h[h.flag_material].sort_values("breadth_share")
    fig, ax = plt.subplots(figsize=(9, max(4.8, 0.40*len(d)+2)))
    bars = ax.barh(d.display, d.breadth_share, color=[ORANGE if flag else SILVER for flag in d.flag_broad])
    ax.bar_label(bars, labels=[f"{int(a)}/{int(t)}  |  p={p:.2g}" for a,t,p in zip(d.families_above,d.families_tested,d.breadth_p)], padding=5, fontsize=9)
    ax.axvline(flags["min_breadth_share"], color=INK, ls="--")
    ax.set(xlim=(0, 1.48), xlabel="Share of tested families above expected")
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, dest / "10_breadth_sign_test.png", "Stage 10 | Breadth and one-sided sign test", f"Orange = passes all breadth rules: ≥{flags['min_families']} families, ≥{flags['min_breadth_share']:.0%} above expected, p < 0.05.\n" + source)

    # Stage 11
    d = h[h.flag_broad].sort_values(["peer_defs_significant", "ratio_shrunk"], ascending=False)
    sig_cols = ["sig_primary", *[f"sig_{name}" for name in cfg["peer"]["alternatives"]]]
    fig, ax = plt.subplots(figsize=(8.5, max(3.8, 0.56*len(d)+2)))
    matrix = d[sig_cols].to_numpy(dtype=int)
    if len(d):
        ax.imshow(matrix, aspect="auto", cmap=ListedColormap(["#E4E6EA", ORANGE]), vmin=0, vmax=1)
        for i,j in np.ndindex(matrix.shape):
            ax.text(j, i, "Pass" if matrix[i,j] else "Fail", ha="center", va="center", fontsize=10, color="white" if matrix[i,j] else INK, fontweight="bold")
    ax.set_xticks(np.arange(len(sig_cols)), ["Primary", "National", "State / size", "Urban / size /\ncomplexity"] if len(sig_cols)==4 else sig_cols)
    ax.set_yticks(np.arange(len(d)), [f"{a}  ({int(b)}/{len(sig_cols)})" for a,b in zip(d.display,d.peer_defs_significant)])
    ax.tick_params(length=0)
    for spine in ax.spines.values(): spine.set_visible(False)
    save(fig, dest / "11_peer_robustness.png", "Stage 11 | Sensitivity to peer definitions", f"Pass means q < {q:g} under both missing-count assumptions. Required: ≥{flags['min_peer_defs']} peer definitions.\n" + source)

    # Stage 12
    d = candidates.sort_values("exposure_mid")
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    bars = ax.barh(d.display, d.exposure_mid/1e6, color=ORANGE)
    ax.bar_label(bars, labels=[f"${v:,.2f}M" for v in d.exposure_mid/1e6], padding=5)
    ax.set_xlim(0, max(1, d.exposure_mid.max()/1e6 if len(d) else 0)*1.25)
    ax.set_xlabel("Midpoint annual benchmark-relative exposure ($ millions)")
    save(fig, dest / "12_exposure_by_candidate.png", "Stage 12 | Estimated exposure by candidate", f"Combined exposure: ${summary['tier1_exposure_mid_usd']/1e6:,.2f}M. Not confirmed overpayment or recoverable savings.\n" + source)

    # Screening overview
    stages = summary["funnel"][::-1]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    vals = [row["hospitals"] for row in stages]
    bars = ax.barh([row["stage"] for row in stages], vals, color=[ORANGE]+[SILVER]*(len(vals)-1))
    ax.bar_label(bars, labels=[f"{v:,}" for v in vals], padding=5, fontweight="bold")
    ax.set(xscale="log", xlabel="Hospitals remaining (log scale)", xlim=(1, max(vals)*2.1))
    save(fig, dest / "00_filter_funnel.png", "Screening overview | From 2,884 hospitals to four" if vals==[4,5,9,11,2884] else "Screening overview | Hospitals remaining", "Sequential filters use the original thresholds; the final count is not imposed by the program.\n" + source)

    if not candidates.empty:
        a = candidates.iloc[0]
        d = f[(f.ccn == a.ccn) & (f.E >= 1)].sort_values("ratio")
        fig, ax = plt.subplots(figsize=(10.5, max(4, 0.26*len(d)+2)))
        ax.scatter(d.ratio, np.arange(len(d)), color=np.where(d.ratio>1, ORANGE, MUTED), s=30)
        ax.axvline(1, color=INK, ls="--", lw=1)
        ax.set(yticks=np.arange(len(d)), yticklabels=[s if len(s)<=53 else s[:50]+"…" for s in d.family], xlabel="Family observed / expected MCC ratio")
        ax.tick_params(axis="y", labelsize=9)
        save(fig, dest / "10_top_candidate_profile.png", f"Stage 10 | {a.label}: family-level profile", f"{int((d.ratio>1).sum())} of {len(d)} tested families above expected. Only families with E ≥ 1 are shown.\n" + source)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate stage-aligned figures from analysis outputs.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    print(generate_figures(args.output or cfg["output_dir"], cfg))
