# Release verification

The refactored twelve-stage pipeline was executed on the supplied 2024 CMS inpatient CSV and compared with the original outputs in the uploaded repository.

- Raw CSV SHA-256: `f1d6ebda9b60d706a4d9be5637f09854dc443e3e787056736d934dcd87eb4d9c`.
- Environment: Python 3.13.5, pandas 2.2.3, NumPy 2.3.5, SciPy 1.17.0.
- `pytest -q`: 15 passed (including the full 2024 regression test).
- Hospital scores: exact value equality of all 38 retained columns for all 2,884 hospitals (after renaming the original `_fav` suffix to `_low`; integer-versus-float storage types may differ).
- Family map: exact value equality across all 416 DRG rows.
- Family ratios: exact value equality of the original shared columns across all 85,460 cells.
- Candidates: identical four hospital IDs, order and retained values.
- Screening: 2,884 → 11 → 9 → 5 → 4, with no prior-year filter.
- Midpoint exposure: $19,595,243.004449412, unchanged.
- Notebook: executed end to end; all five CSV tables exactly match the command-line run.

The refactor preserves the original implementation of tier inference, smoothing, probability clipping, variance estimation, selection thresholds and payment fallback. The output files omit analyses outside the final guide. The live CMS download utility was not tested; local execution used the supplied CSV. Regression verifies numerical reproduction, not clinical validity.
