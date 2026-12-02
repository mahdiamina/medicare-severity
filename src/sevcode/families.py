from __future__ import annotations

import re
import warnings

import pandas as pd

SEVERITY_PATTERNS = [
    ("none", re.compile(r"\b(?:WITHOUT|W/O)\s+CC/MCC\b")),
    ("no_mcc", re.compile(r"\b(?:WITHOUT|W/O)\s+MCC\b")),
    ("cc_or_mcc", re.compile(r"\b(?:WITH|W)\s+CC/MCC\b")),
    ("mcc", re.compile(r"\b(?:WITH|W)\s+MCC\b")),
    ("cc", re.compile(r"\b(?:WITH|W)\s+CC\b")),
]

TIER_RANK = {"mcc": 0, "cc_or_mcc": 1, "cc": 1, "no_mcc": 2, "none": 2}
TRUNCATION_LENGTH = 85


def parse_severity(desc: str) -> tuple[str | None, str]:
    """Return (tier, stem) for a DRG title; tier is None if no severity phrase."""
    d = str(desc).upper()
    for tier, pat in SEVERITY_PATTERNS:
        m = pat.search(d)
        if m:
            return tier, d[: m.start()].strip(" ,-")
    return None, d


def build_family_map(drgs: pd.DataFrame) -> pd.DataFrame:
    """Stage 2: restore titles and group related severity tiers."""
    from .drg_reference import FULL_TITLES, is_surgical

    d = drgs.drop_duplicates("drg").copy()
    d["title"] = [FULL_TITLES.get(c, t) for c, t in zip(d["drg"], d["drg_desc"])]
    unresolved = d[(d["drg_desc"].str.len() >= TRUNCATION_LENGTH) & ~d["drg"].isin(FULL_TITLES)]
    if len(unresolved):
        warnings.warn("DRG descriptions possibly truncated and not in drg_reference.FULL_TITLES: "
                      + ", ".join(sorted(unresolved["drg"])))
    parsed = d["title"].map(parse_severity)
    d["tier"] = parsed.map(lambda t: t[0])
    d["stem"] = parsed.map(lambda t: t[1])
    d = d[d["tier"].notna()].copy()
    d["code"] = pd.to_numeric(d["drg"], errors="coerce")
    d = d.sort_values("code").reset_index(drop=True)

    fam_ids, cur, prev = [], None, None
    for r in d.itertuples():
        joins = (prev is not None and r.code - prev.code <= 2 and (r.stem.startswith(prev.stem) or prev.stem.startswith(r.stem))
                 and TIER_RANK[r.tier] > TIER_RANK[prev.tier])
        if not joins:
            cur = f"{r.drg} {r.stem}"
        fam_ids.append(cur)
        prev = r
    d["family"] = fam_ids

    tiers = d.groupby("family")["tier"].agg(set)
    usable = tiers[tiers.map(lambda s: "mcc" in s and len(s) >= 2)].index
    d = d[d["family"].isin(usable)].copy()
    d["is_top"] = d["tier"].eq("mcc")
    d["n_tiers"] = d.groupby("family")["tier"].transform(lambda s: 3 if "cc" in set(s) else s.nunique())
    d["surgical"] = d.groupby("family")["drg"].transform(lambda s: is_surgical(s.iloc[0]))
    d["drg_desc"] = d["title"]
    return d[["drg", "drg_desc", "family", "stem", "tier", "is_top", "n_tiers", "surgical"]].reset_index(drop=True)
