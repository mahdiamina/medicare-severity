# Medicare severity-coding discovery

**2024 CMS inpatient screening · twelve-stage analysis**

Identify hospitals with unusually high use of the major complication or comorbidity (MCC) tier relative to comparable hospitals, across multiple DRG families. The workflow prioritises candidates for clinical review; it does not determine whether claims were incorrectly coded.

## Run the analysis

From the repository root, using Python 3.10 or later:

```bash
pip install -e ".[dev]"
python -m sevcode.pipeline --config config.yaml
pytest -q
```

Place the supplied 2024 CMS inpatient CSV at `data/raw/inpatient_2024.csv` first. The original public-use filename is `Medicare_IP_Hospitals_by_Provider_and_Service_2024.csv`. Alternatively, pass its location directly:

```bash
python -m sevcode.pipeline --input /path/to/Medicare_IP_Hospitals_by_Provider_and_Service_2024.csv
```

The raw CSV is not bundled. It is available on the [CMS dataset page](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider-and-service). `make data` attempts to download the 2024 inpatient CSV from the CMS catalog. If the catalog changes, download it manually. `make run` and `make test` are shortcuts for the commands above.

For an interactive, stage-by-stage walkthrough, install `pip install -e ".[notebook]"` and open `notebooks/stage_by_stage.ipynb`. Run the notebook from the repository root or the `notebooks` directory. It contains the same twelve stage blocks as the pipeline and calls the same reusable routines. It writes its results and figures to `outputs_notebook/` to avoid overwriting the command-line results.

## Implementation aligned to the final document

The reference is [How the Medicare analysis works](docs/Medicare_Analysis_Guide_Final.docx), Stages 1–12. `src/sevcode/pipeline.py` is the main entry point; its `run` function contains each stage in order. `io.py`, `families.py` and `model.py` contain the small set of reusable data and statistical routines. `drg_reference.py` preserves the DRG title corrections and reference classifications. The CLI and download utility do not need additional function wrappers.

| Stage | Calculation or check | Code |
|---|---|---|
| 1 | Load inpatient records; discharge-weighted Medicare payments | `pipeline.py`, `io.load_inpatient` |
| 2 | Restore DRG labels; construct severity families; observed MCC share | `pipeline.py`, `families.build_family_map` |
| 3 | Midpoint imputation: five discharges per unreported tier | `pipeline.py` |
| 4 | Region, discharge-volume tertile, complexity, urban/rural attributes | `pipeline.py` |
| 5 | National and leave-one-out peer rates; smoothing k = 100 | `model.peer_rates` |
| 6 | Expected and observed MCC counts; hospital O/E | `model.hospital_totals`, `pipeline.py` |
| 7 | Binomial variance, winsorised dispersion, tau, z and p | `model.estimate_significance`, `pipeline.py` |
| 8 | BH-adjusted q-values; repeat under lower-MCC sensitivity | `model.bh_qvalues`, `pipeline.py` |
| 9 | Empirical Bayes shrinkage and materiality | `pipeline.py` |
| 10 | Breadth and one-sided binomial sign test | `pipeline.py` |
| 11 | Repeat benchmarking and testing across four peer definitions | `pipeline.py`, `model.py` |
| 12 | Midpoint benchmark-relative financial exposure | `pipeline.py` |

### Implementation details

- **Stage 2–3:** The family map contains 416 observed DRG labels in 171 families: 97 have two observed labels and 74 have three. The original mapping additionally assumes a missing third tier when a family has a CC label but no reported no-CC/MCC label. Consequently the model uses 52 two-tier and 119 three-tier families. A hospital–family combination enters the analysis only when at least one of its rows is reported. This distinction is essential for reproducing the imputed counts.
- **Stage 4:** Size tertiles are based on visible discharge totals from all 2,906 hospitals, with ties ranked in original hospital-index order. This yields the published boundaries of 407 and 1,677. The complexity proxy uses DRGs 1–17, 20–27 and 216–236. No CMI adjustment is made because CMI depends on the coded DRGs being investigated.
- **Stage 5–7:** National smoothing includes the target hospital; local peer totals exclude it. Peer rates are clipped to [0.0001, 0.9999] to avoid zero binomial variance. Winsorisation uses the 10th and 90th percentiles. The original additional-variance estimator is preserved.
- **Stage 8–11:** The midpoint is the primary estimate. The lower-MCC sensitivity scenario assigns zero to an unreported MCC tier and ten to each unreported lower tier, then rebuilds benchmarks and significance. Both tests must pass. It is not a guaranteed worst-case bound on the relative O/E score because peer rates also change. The old output suffix `_fav` is now `_low` to match the guide. Shrinkage, breadth and exposure use the midpoint estimates. The four peer definitions and thresholds remain configurable in `config.yaml`.
- **Stage 12:** The weighted lower-tier payment is computed from available reported lower-tier rows. If no usable lower-tier payment or MCC payment is available, or if the local gap is non-positive, use the national family gap. A partially unreported lower tier does not by itself trigger fallback. This preserves the original implementation. Family excesses can be negative; the sum of family financial differences is floored at zero at hospital level. Exposure is not a validated overpayment.

The final document does not include 2023 persistence, ownership enrichment, outpatient comparisons, a higher-MCC scenario or synthetic-data analysis. These have therefore been removed from the production pipeline, configuration, notebook and current output set. Small test fixtures are used only for software validation.

## Reproduced 2024 results

| Screening stage | Hospitals |
|---|---:|
| Eligible | 2,884 |
| 8 — Significant under both missing-count assumptions | 11 |
| 9 — Material after shrinkage | 9 |
| 10 — Broad across DRG families | 5 |
| 11 — Robust across peer definitions | 4 |

- 145,879 inpatient hospital–DRG records; 2,906 hospitals before family eligibility filtering.
- 85,460 hospital–family combinations; 76.3% have at least one unreported tier.
- Winsorised dispersion: 7.93099; between-hospital standard deviation on O/E scale: 0.0521933.
- Four-candidate midpoint exposure: **$19,595,243.00** (about $19.6 million annually).

The shortlist is not imposed by the program. The original four hospital IDs, screening indicators, shared numeric hospital metrics and family ratios were reproduced from the supplied 2024 inpatient CSV.

## Outputs

The one-page technical note is available in [PDF](docs/Technical_Note.pdf) and [Word](docs/Technical_Note.docx) format.

| File | Contents |
|---|---|
| `weighted_payments.csv` | DRG-level reported counts and weighted average Medicare payment (Stage 1) |
| `family_map.csv` | DRG-to-family mapping and number of modelled tiers (Stage 2) |
| `family_ratios.csv` | Observed/imputed counts, peer rate, expected MCC, O/E and financial calculations for every hospital–family cell |
| `hospital_scores.csv` | Hospital scores, significance, shrinkage, breadth, peer checks and exposure |
| `review_candidates.csv` | Four final candidates with their screening metrics and midpoint exposure |
| `summary.json` | Data counts, model estimates, stage counts and aggregate exposure |
| `report.md` | Short automatically generated results summary |
| `figures/` | Fifteen high-resolution PNG figures covering Stages 1–12, the screening overview, two funnel views and the leading candidate’s family profile |

The command-line pipeline generates the CSVs and figures together. To regenerate only the plots from existing outputs, run `python -m sevcode.plots --config config.yaml`. The exact uncertainty-based funnel uses the hospital-specific sampling error and estimated heterogeneity; the expected-volume funnel uses illustrative limits based on the pooled MCC rate. Neither set of reference limits substitutes for the actual FDR screening rule.

The committed outputs are regenerated from the twelve-stage analysis. `pytest -q` exercises the DRG mapping, imputation, peer smoothing, significance, BH adjustment, shrinkage and financial calculation. The real-data regression test also runs the entire pipeline and compares the new output tables with the committed outputs if the original CSV is present. `docs/validation.md` records the release verification against the previously supplied repository.

## Data sources and limitations

- CMS, [Medicare Inpatient Hospitals — by Provider and Service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider-and-service), calendar year 2024.
- CMS, [MS-DRG Definitions Manual v41.1, Appendix A](https://www.cms.gov/icd10m/FY2024-version41.1-fullcode-cms/fullcode_cms/P0380.html). The title corrections and version notes are retained in `drg_reference.py`.
- Benjamini and Hochberg (1995), *Controlling the false discovery rate: a practical and powerful approach to multiple testing*, JRSS B, 57(1), 289–300.
- Spiegelhalter (2005), *Funnel plots for comparing institutional performance*, Statistics in Medicine, 24(8), 1185–1202. The implemented winsorised variance estimator is a working approximation, not an independently calibrated clinical model.

Aggregated Original Medicare FFS records do not establish actual patient severity or coding accuracy. Peer groups use proxies, unreported counts are estimated, families can be correlated and the statistical thresholds are modelling choices. Confirm candidates through patient-level clinical and coding review before estimating recoverable savings.

**AI use:** AI-assisted tools contributed to analytical and code drafting, test drafting, source lookups, documentation and slide preparation. This revision also used AI assistance to refactor the pipeline, align it with the final guide, verify regression results and produce stage-aligned figures. The submitter remains responsible for the reasoning, code and interpretation.
