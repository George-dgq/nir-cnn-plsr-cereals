#!/usr/bin/env python3
"""
make_outer_splits.py
====================
Creates the repeated, group-aware, NESTED train / validation / test splits of the
NIR benchmark.

WHAT THE SCRIPT DOES, STEP BY STEP
----------------------------------
1. Reads ONE sensAIfood CRA-W csv file. These files always have 8 metadata columns
   (ID, Spectrometer, Cereal, Variety, Country, Year, Moisture, Protein) followed by
   one column per wavelength (the column name is the wavelength, e.g. "1100").
2. Keeps only the rows that have a reference value for the chosen target
   (sensAIfood writes "missing" as 0, so zeros are treated as missing). With
   --group-by Year, rows WITHOUT a harvest year are left out by default
   (--missing-year drop), because they cannot be placed in a year-grouped fold; the
   number left out is written to audit.md. --missing-year group keeps them as one
   extra "unknown year" group instead.
3. AUDITS the file: samples per harvest year, repeated IDs (replicate scans of the same
   physical sample), identical spectra (duplicated records).
4. Builds GROUPS = sets of rows that must never be separated:
      - rows with the same ID,
      - rows whose spectra are identical,
      - and, with --group-by Year (recommended), all rows from the same harvest year.
5. OUTER LOOP. The choice below counts
   distinct HARVEST YEARS, not groups:
      - grouping by year, at most 10 years (--loyo-max-years): LEAVE-ONE-YEAR-OUT.
        Each year is the test set once; a repeat would give the same partition, so
        there is one repeat and J = number of years outer folds.
      - grouping by year, more than 10 years: year-grouped K-fold, repeated R times;
        years are assigned to folds at random but size-balanced, and the repeats are
        forced to differ.
      - grouping by physical sample (--group-by ID): stratified group K-fold repeated
        R times (stratified on quantile bins of y).
   Every sample is in the test fold exactly once per repeat.
6. INNER LOOP: inside each outer training part, a group-aware inner
   validation set is set aside. With year grouping it always consists of WHOLE years:
   about 20 % of the outer training part (1-2 years) when it holds at least 5 years,
   exactly one year when it holds 3 or 4 years; only with 2 years does it fall back
   to physical-sample groups (shown as inner_scheme in split_summary.csv).
   ALL model selection - preprocessing, PLS latent
   variables, wavelength subset, SVR/XGBoost hyperparameters, CNN-RS architecture,
   early stopping - must use ONLY inner-train and inner-val. The outer test fold is
   used once, for the final prediction.
7. Saves one .npz file per split (row positions AND sample IDs of train/val/test),
   a summary table, the full membership list (split_membership.csv: the
   sample identifiers of every split, for deposition with a paper) and an audit report.

USAGE
-----
Terminal:
    python make_outer_splits.py --csv Wheat_sensAIfood_Protein_5046_NIRS5000_CRAW.csv \
        --target Protein --out splits --group-by Year
Jupyter (the extra arguments Jupyter injects are ignored):
    %run make_outer_splits.py --csv Wheat_sensAIfood_Protein_5046_NIRS5000_CRAW.csv --target Protein
XDS files (the few samples of 2014 are merged into 2015):
    python make_outer_splits.py --csv Wheat_sensAIfood_Protein_500_XDS_CRAW.csv \
        --target Protein --out splits --merge-years 2014:2015
Demo on synthetic data, no files needed:
    python make_outer_splits.py --demo

HOW TO USE THE SPLIT FILES
--------------------------
Loop over the split files, e.g.

    import glob
    for path in sorted(glob.glob("splits/Wheat_Protein_5046_NIRS5000/split_r*_f*.npz")):
        s = np.load(path)
        tr, va, te = s["train_orig_row"], s["val_orig_row"], s["test_orig_row"]
        # X, y = the FULL csv in its original row order (before any row is dropped)
        X_tr, y_tr = X[tr], y[tr]
        X_va, y_va = X[va], y[va]
        X_te, y_te = X[te], y[te]
        ... select everything on (X_tr, X_va), predict X_te ONCE ...

"*_orig_row" are 0-based row positions in the original csv (header excluded), so they
work no matter how your loader later filters rows. "*_id" holds the sample IDs if you
prefer to match by ID.
"""

# =============================================================================
# SECTION A - default parameters (each can also be set on the command line)
# =============================================================================
DEFAULT_GROUP_BY = "Year"     # "Year" (recommended), "ID" (physical sample only) or "none"
DEFAULT_FOLDS = 5             # K outer folds -> outer test fold = about 1/K = 20 % of the data
DEFAULT_REPEATS = 2           # R repeats -> J = K x R = 10 outer test folds in total
DEFAULT_VAL_FRAC = 0.20       # inner validation = 20 % of each outer training part (~16 % of all)
DEFAULT_BINS = 5              # y is cut into this many quantile bins for stratification
DEFAULT_SEED = 42             # master seed; every split derives its own seed from it
DEFAULT_LOYO_MAX_YEARS = 10   # up to this many harvest years: leave-one-year-out (each year tested once);
                              # more years: year-grouped K-fold repeated R times
DEFAULT_MISSING_YEAR = "drop" # rows without a harvest year: "drop" (left out, counted in audit.md)
                              # or "group" (kept together as one extra "unknown year" group)
DEFAULT_MERGE_YEARS = ""      # harvest years merged BEFORE any grouping, "old:new" pairs separated by
                              # commas, e.g. "2014:2015" (XDS files: 2014 has only 6 samples). Empty = none.
MIN_INNER_YEARS = 3           # fewest years in an outer training part for a year-grouped inner
                              # validation set (one whole year is held out); with fewer years the
                              # inner split falls back to physical-sample groups
ROUND_DECIMALS = 6            # spectra are rounded to this many decimals before hashing

import os
import sys
import json
import hashlib
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut

META_COLUMNS = ["ID", "Spectrometer", "Cereal", "Variety", "Country", "Year", "Moisture", "Protein"]


# =============================================================================
# SECTION B - reading the file
# =============================================================================
def _is_number(text):
    """True if a column name can be read as a number, i.e. it is a wavelength column."""
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False


def load_sensaifood_csv(path):
    """
    Returns (meta, X, wavelengths).
      meta        : DataFrame with every non-wavelength column (ID, Year, Protein, ...)
      X           : numpy array, shape (n_rows, n_wavelengths)
      wavelengths : numpy array of the wavelengths in nm
    Raises an error (instead of silently continuing) if the file does not look right.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)
    wl_cols = [c for c in df.columns if _is_number(c)]
    if len(wl_cols) < 10:
        raise ValueError(f"{path}: only {len(wl_cols)} numeric column names were found; "
                         f"the wavelength header may not be numeric. First columns: {list(df.columns[:10])}")
    meta = df[[c for c in df.columns if c not in wl_cols]].copy()
    X = df[wl_cols].to_numpy(dtype=np.float64)
    wavelengths = np.array([float(c) for c in wl_cols])
    return meta, X, wavelengths


# =============================================================================
# SECTION C - grouping: which rows must stay together
# =============================================================================
class UnionFind:
    """
    A tiny "union-find" structure. Think of every row as a node; union(i, j) draws a
    line between two rows. At the end, find(i) tells which connected cluster row i
    belongs to. We use it because one row can be tied to others for several reasons
    (same ID AND same year AND identical spectrum) and all ties must be honoured.
    """

    def __init__(self, n):
        self.parent = np.arange(n)

    def find(self, i):
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:          # path compression: makes later finds fast
            self.parent[i], i = root, self.parent[i]
        return root

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[rj] = ri


def _link_equal_values(uf, values):
    """Tie together every pair of rows that share the same (non-missing) value."""
    first_row_with_value = {}
    for i, v in enumerate(values):
        if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and v.strip() == ""):
            continue
        if v in first_row_with_value:
            uf.union(first_row_with_value[v], i)
        else:
            first_row_with_value[v] = i


def _relabel(roots):
    """Turns arbitrary cluster ids into 0, 1, 2, ... (works with every pandas/numpy version)."""
    return np.unique(np.asarray(roots), return_inverse=True)[1].ravel()


def spectrum_fingerprints(X, decimals=ROUND_DECIMALS):
    """One short text fingerprint per spectrum; identical spectra get identical fingerprints."""
    Xr = np.round(X, decimals)
    return np.array([hashlib.md5(row.tobytes()).hexdigest() for row in Xr])


def build_groups(meta, X, group_by, missing_year=DEFAULT_MISSING_YEAR):
    """
    Returns two integer label arrays (0, 1, 2, ...), one entry per row:
      sample_groups : rows of the same physical sample (same ID or identical spectrum)
      outer_groups  : sample_groups, additionally merged by harvest year if group_by == "Year"
    plus a small dict of facts for the audit report.
    With missing_year == "group", all rows without a year form ONE extra group (otherwise
    each of them would become a tiny group of its own and be counted like a "year").
    """
    n = len(meta)
    ids = [str(v).strip() for v in meta["ID"]] if "ID" in meta else [None] * n
    years = pd.to_numeric(meta["Year"], errors="coerce").to_numpy() if "Year" in meta else np.full(n, np.nan)
    fingerprints = spectrum_fingerprints(X)

    # A physical sample = same ID WITHIN the same year. Laboratory IDs are often reused in
    # later years ("1", "2", ...); tying on ID alone would wrongly merge whole years.
    sample_keys = [None if ids[i] is None else f"{ids[i]}|{int(years[i]) if np.isfinite(years[i]) else '?'}"
                   for i in range(n)]
    uf_sample = UnionFind(n)
    _link_equal_values(uf_sample, sample_keys)
    _link_equal_values(uf_sample, list(fingerprints))     # duplicated records stay together
    sample_groups = _relabel([uf_sample.find(i) for i in range(n)])

    id_series, fp_series = pd.Series(ids), pd.Series(fingerprints)
    year_series = pd.Series(years)
    facts = {
        "n_unique_ID": int(id_series.nunique()) if "ID" in meta else None,
        "n_rows_with_repeated_ID": int(pd.Series(sample_keys).duplicated(keep=False).sum()) if "ID" in meta else None,
        "max_rows_per_ID": int(pd.Series(sample_keys).value_counts().max()) if "ID" in meta else None,
        "n_IDs_reused_in_other_years": int((year_series.groupby(id_series).nunique() > 1).sum()) if "ID" in meta else None,
        "n_rows_with_identical_spectrum": int(fp_series.duplicated(keep=False).sum()),
        "n_identical_spectra_spanning_years": int((year_series.groupby(fp_series).nunique() > 1).sum()),
        "n_physical_sample_groups": int(sample_groups.max() + 1),
        "n_rows_missing_year": int((~np.isfinite(years)).sum()),
    }

    if group_by == "Year":
        if "Year" not in meta:
            raise ValueError("--group-by Year was requested but the file has no Year column.")
        uf_outer = UnionFind(n)
        for i in range(n):                                   # start from the physical-sample ties ...
            uf_outer.union(uf_sample.find(i), i)
        # ... and add the year ties. Rows with no year: one shared "unknown" group when
        # missing_year == "group"; with "drop" they were already removed in make_splits().
        unknown = "unknown year" if missing_year == "group" else None
        _link_equal_values(uf_outer, [float(y) if np.isfinite(y) else unknown for y in years])
        outer_groups = _relabel([uf_outer.find(i) for i in range(n)])
        # years that ended up in the same group (only happens if identical spectra cross years)
        merged = year_series.groupby(outer_groups).apply(lambda s: sorted({int(v) for v in s if np.isfinite(v)}))
        facts["merged_years"] = [m for m in merged if len(m) > 1]
    elif group_by in ("ID", "none"):
        outer_groups = sample_groups.copy()
    else:
        raise ValueError(f"Unknown --group-by value: {group_by}")
    return sample_groups, outer_groups, facts


# =============================================================================
# SECTION D - the splitting itself
# =============================================================================
def quantile_bins(y, n_bins):
    """
    Cuts the reference values into n_bins equally populated bins (labels 0 .. n_bins-1).
    StratifiedGroupKFold needs class labels to stratify on; for a regression target the
    usual trick is to stratify on these bins so every fold covers the whole range of y.
    """
    n_bins = max(2, min(n_bins, len(np.unique(y))))
    edges = np.quantile(y, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.digitize(y, edges)


def balanced_random_group_folds(groups, n_splits, rng):
    """
    Assigns WHOLE groups (e.g. harvest years) to n_splits folds at random while keeping
    the fold sizes as equal as possible. Returns the fold number of every row.

    Why not simply StratifiedGroupKFold(shuffle=True)? With a handful of large groups
    (years), scikit-learn sorts the groups by their class distribution and the shuffle
    only breaks exact ties - so every "repeat" returns the SAME partition. Here the
    groups are taken largest-first with a random jitter (so similar-sized years change
    order between repeats), and each goes to the currently smallest fold.
    """
    uniq, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    # jitter in [1, 3): strong enough that two repeats rarely share most folds,
    # weak enough to keep the fold sizes reasonably even (tested on 8 unequal years)
    jitter = 1.0 + 2.0 * rng.random(len(uniq))
    order = np.argsort(-counts * jitter, kind="stable")
    fold_size = np.zeros(n_splits)
    fold_of_group = np.empty(len(uniq), dtype=int)
    for g in order:
        smallest = np.flatnonzero(fold_size == fold_size.min())
        k = int(rng.choice(smallest))
        fold_of_group[g] = k
        fold_size[k] += counts[g]
    return fold_of_group[inverse.ravel()]


def outer_splits(y, groups, n_folds, n_repeats, n_bins, seed, few_large_groups, loyo_max_groups, n_years=None):
    """
    Yields (repeat, fold, train_part, test_part, scheme_name) with row positions.
    - years, at most loyo_max_groups of them -> leave-one-year-out: every year is the test
                                                set once (one repeat; repeats would be identical)
    - years, more than loyo_max_groups       -> repeated group K-fold, years assigned at random
                                                and size-balanced; repeats forced to differ
    - many small groups (physical samples)   -> repeated stratified group K-fold (scikit-learn)
    - fewer groups than folds                -> leave-one-group-out
    n_years = number of distinct harvest years. The choice between the first two schemes
    uses it rather than the number of groups, so that stray groups (e.g. an "unknown
    year" group) can never switch the scheme.
    """
    n_groups = len(np.unique(groups))
    bins = quantile_bins(y, n_bins)
    dummy_X = np.zeros((len(y), 1))
    if n_groups < 2:
        raise ValueError("Fewer than 2 groups: the data cannot be split by group. Use --group-by ID.")
    n_units = n_years if (few_large_groups and n_years) else n_groups
    if n_groups < n_folds or (few_large_groups and n_units <= loyo_max_groups):
        name = "leave-one-year-out" if few_large_groups else "leave-one-group-out"
        for f, (tr, te) in enumerate(LeaveOneGroupOut().split(dummy_X, bins, groups)):
            yield 0, f, tr, te, f"{name} ({n_groups} groups)"
        return
    if few_large_groups:
        seen = []
        for r in range(n_repeats):
            for attempt in range(100):
                rng = np.random.default_rng(seed + 1000 * r + attempt)
                fold_of_row = balanced_random_group_folds(groups, n_folds, rng)
                partition = frozenset(frozenset(np.unique(groups[fold_of_row == k]).tolist()) for k in range(n_folds))
                if partition not in seen:
                    break
            seen.append(partition)
            for f in range(n_folds):
                yield (r, f, np.flatnonzero(fold_of_row != f), np.flatnonzero(fold_of_row == f),
                       f"year-grouped {n_folds}-fold (random size-balanced assignment) x {n_repeats} repeats")
        return
    for r in range(n_repeats):
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed + 1000 * r)
        for f, (tr, te) in enumerate(splitter.split(dummy_X, bins, groups)):
            yield r, f, tr, te, f"stratified group {n_folds}-fold x {n_repeats} repeats"


def inner_split(train_part, y, inner_groups, fallback_groups, val_frac, n_bins, seed, few_large_groups,
                min_inner_years=MIN_INNER_YEARS):
    """
    Splits ONE outer training part into inner-train and inner-val (row positions).

    With year grouping (few_large_groups=True) the inner validation set is made of WHOLE
    years, so that selection is judged on held-out years, exactly like the final test:
      - at least 1/val_frac years (5 with val_frac = 0.2): the years are dealt into 5
        size-balanced folds and one fold (about 20 %, usually 1-2 years) is held out;
      - min_inner_years to 4 years: exactly one whole year is held out (25-33 %);
      - fewer years: fall back to physical-sample groups (reported as inner_scheme).
    With --group-by ID / none: stratified group split on physical samples.
    """
    n_inner_folds = max(2, int(round(1.0 / val_frac)))
    y_part = y[train_part]
    dummy_X = np.zeros((len(train_part), 1))
    rng = np.random.default_rng(seed)

    if few_large_groups:
        g = inner_groups[train_part]
        n_years_here = len(np.unique(g))
        if n_years_here >= min_inner_years:
            k = min(n_inner_folds, n_years_here)          # k == n_years_here -> one year per fold
            fold = balanced_random_group_folds(g, k, rng)
            label = ("same grouping as outer" if k == n_inner_folds
                     else f"same grouping as outer (one of {n_years_here} years held out)")
            return train_part[fold != 0], train_part[fold == 0], label
        candidates = [(fallback_groups, "physical-sample groups")]
    else:
        candidates = [(inner_groups, "same grouping as outer")]

    for groups, label in candidates:
        g = groups[train_part]
        if len(np.unique(g)) < n_inner_folds:
            continue
        splitter = StratifiedGroupKFold(n_splits=n_inner_folds, shuffle=True, random_state=seed)
        tr_rel, va_rel = next(splitter.split(dummy_X, quantile_bins(y_part, n_bins), g))
        return train_part[tr_rel], train_part[va_rel], label
    raise ValueError("Not enough groups inside an outer training part to form an inner validation set.")


# =============================================================================
# SECTION E - checks: the script refuses to save splits that leak
# =============================================================================
def check_split(tr, va, te, n_rows, outer_groups, sample_groups):
    a, b, c = set(tr), set(va), set(te)
    assert not (a & b) and not (a & c) and not (b & c), "train/val/test overlap"
    assert len(a | b | c) == n_rows, "some rows are in no part"
    assert not (set(outer_groups[te]) & set(outer_groups[np.r_[tr, va]])), "an outer group is split between test and training"
    assert not (set(sample_groups[va]) & set(sample_groups[tr])), "a physical sample is split between inner-train and inner-val"


# =============================================================================
# SECTION F - audit report
# =============================================================================
def audit_lines(path, meta_all, keep, y, wavelengths, target, facts, outer_groups, group_by):
    years = pd.to_numeric(meta_all.loc[keep, "Year"], errors="coerce") if "Year" in meta_all else pd.Series(dtype=float)
    lines = [
        f"# Split audit: {os.path.basename(path)}",
        "",
        f"- rows in file: {len(meta_all)}; rows with a {target} value (non-missing, non-zero): {int(keep.sum())}",
        f"- wavelengths: {len(wavelengths)} from {wavelengths.min():.0f} to {wavelengths.max():.0f} nm "
        f"(median step {np.median(np.diff(wavelengths)):.2f} nm)",
        f"- {target}: mean {y.mean():.2f}, SD {y.std(ddof=1):.2f}, min {y.min():.2f}, max {y.max():.2f}",
        f"- unique IDs: {facts['n_unique_ID']}; rows sharing ID and year with another row (replicate scans): "
        f"{facts['n_rows_with_repeated_ID']} (max rows per sample: {facts['max_rows_per_ID']})",
        f"- IDs that reappear in a different year (treated as different samples): {facts['n_IDs_reused_in_other_years']}",
        f"- rows whose spectrum is identical to another row: {facts['n_rows_with_identical_spectrum']} "
        f"(identical spectra recorded under different years: {facts['n_identical_spectra_spanning_years']})",
        f"- rows left out because the harvest year is missing (--missing-year drop): "
        f"{facts.get('n_rows_dropped_no_year', 0)}",
        f"- rows kept without a year: {facts['n_rows_missing_year']}"
        + (" (kept together as one 'unknown year' group)" if facts['n_rows_missing_year'] and group_by == "Year" else ""),
        f"- physical-sample groups (same ID and year, or identical spectrum): {facts['n_physical_sample_groups']}",
    ]
    if facts.get("merged_years"):
        lines.append(f"- WARNING: identical spectra link these years, so they were merged into one group: "
                     f"{facts['merged_years']}. Check those rows in the raw file.")
    if len(years):
        counts = years.value_counts(dropna=False).sort_index()
        lines += ["", "## Samples per harvest year", "", "| Year | n | share |", "|---|---|---|"]
        for yr, cnt in counts.items():
            label = "missing" if pd.isna(yr) else str(int(yr))
            lines.append(f"| {label} | {cnt} | {cnt / counts.sum():.1%} |")
    sizes = pd.Series(outer_groups).value_counts()
    lines += ["",
              f"## Outer grouping: --group-by {group_by}",
              "",
              f"- number of outer groups: {len(sizes)}",
              f"- largest group: {sizes.iloc[0]} rows ({sizes.iloc[0] / len(outer_groups):.1%} of the data)"]
    return lines


# =============================================================================
# SECTION G - main routine
# =============================================================================
def parse_merge_years(text):
    """
    "2014:2015" -> {2014: 2015}; "2014:2015,1993:1994" -> {2014: 2015, 1993: 1994}; "" -> {}.
    Each pair says: relabel every row of the first year as the second year. Used for a year
    with too few samples to be a test fold of its own (XDS: 6 samples in 2014).
    """
    mapping = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        old, sep, new = part.partition(":")
        if not sep or not old.strip().isdigit() or not new.strip().isdigit():
            raise ValueError(f"--merge-years: '{part}' is not of the form OLD:NEW, e.g. 2014:2015")
        mapping[int(old)] = int(new)
    return mapping


def make_splits(csv, target, out_dir, tag=None, group_by=DEFAULT_GROUP_BY, n_folds=DEFAULT_FOLDS,
                n_repeats=DEFAULT_REPEATS, val_frac=DEFAULT_VAL_FRAC, n_bins=DEFAULT_BINS, seed=DEFAULT_SEED,
                loyo_max_years=DEFAULT_LOYO_MAX_YEARS, missing_year=DEFAULT_MISSING_YEAR,
                merge_years=DEFAULT_MERGE_YEARS):
    meta_all, X_all, wavelengths = load_sensaifood_csv(csv)
    if target not in meta_all:
        raise ValueError(f"Target column '{target}' not found. Columns: {list(meta_all.columns)}")
    if missing_year not in ("drop", "group"):
        raise ValueError("--missing-year must be 'drop' or 'group'")

    # 0) optional: merge a small harvest year into another one, before anything else -----
    merge_map = parse_merge_years(merge_years)
    n_rows_merged = 0
    if merge_map and "Year" in meta_all:
        year_col = pd.to_numeric(meta_all["Year"], errors="coerce")
        n_rows_merged = int(year_col.isin(list(merge_map)).sum())
        meta_all["Year"] = year_col.replace(merge_map)
        if n_rows_merged == 0:
            warnings.warn(f"--merge-years {merge_years}: no row has any of these years; nothing was merged.")

    # 1) keep rows that have a reference value ----------------------------------------
    y_all = pd.to_numeric(meta_all[target], errors="coerce")
    keep = (y_all.notna() & (y_all != 0) & np.isfinite(X_all).all(axis=1)).to_numpy()
    # with year grouping, a row without a harvest year cannot be put in a year fold:
    # by default it is left out (and counted in audit.md)
    year_all = (pd.to_numeric(meta_all["Year"], errors="coerce").to_numpy()
                if "Year" in meta_all else np.full(len(meta_all), np.nan))
    n_dropped_no_year = 0
    if group_by == "Year" and missing_year == "drop" and np.isfinite(year_all[keep]).any():
        n_dropped_no_year = int((keep & ~np.isfinite(year_all)).sum())
        keep = keep & np.isfinite(year_all)
        if n_dropped_no_year:
            warnings.warn(f"{n_dropped_no_year} rows have no harvest year and were left out "
                          f"(use --missing-year group to keep them as one group).")
    orig_row = np.flatnonzero(keep)                 # positions in the original csv
    meta = meta_all.loc[keep].reset_index(drop=True)
    X = X_all[keep]
    y = y_all[keep].to_numpy(dtype=float)
    # plain fixed-width text array, so np.load() can read it without allow_pickle
    ids = np.asarray([str(v).strip() for v in meta["ID"]] if "ID" in meta else [str(i) for i in orig_row], dtype=str)
    years = pd.to_numeric(meta["Year"], errors="coerce").to_numpy() if "Year" in meta else np.full(len(y), np.nan)

    # 2) groups ---------------------------------------------------------------------------
    if group_by == "Year" and ("Year" not in meta or np.isfinite(years).sum() == 0):
        warnings.warn("No usable Year information: falling back to --group-by ID.")
        group_by = "ID"
    sample_groups, outer_groups, facts = build_groups(meta, X, group_by, missing_year)
    facts["n_rows_dropped_no_year"] = n_dropped_no_year
    n_years = len(np.unique(years[np.isfinite(years)]))     # distinct harvest years (decides the scheme)
    if group_by == "Year" and len(np.unique(outer_groups)) < 2:
        warnings.warn("All samples fall into ONE year group (one year only, or identical spectra link the "
                      "years together - see audit.md): falling back to --group-by ID.")
        group_by = "ID"
        outer_groups = sample_groups.copy()

    tag = tag or os.path.splitext(os.path.basename(csv))[0].replace("_sensAIfood", "").replace("_CRAW", "")
    folder = os.path.join(out_dir, tag)
    os.makedirs(folder, exist_ok=True)

    report = audit_lines(csv, meta_all, keep, y, wavelengths, target, facts, outer_groups, group_by)
    if merge_map:
        pairs = ", ".join(f"{a} -> {b}" for a, b in merge_map.items())
        report.append(f"- years merged before splitting (--merge-years): {pairs}; rows relabelled: {n_rows_merged}. "
                      f"The year table above and split_membership.csv show the merged years.")
    if group_by == "Year" and missing_year == "group" and facts["n_rows_missing_year"]:
        report.append("- NOTE: the 'unknown year' group is treated like one more year, so under "
                      "leave-one-year-out it becomes a test fold of its own.")
    largest_share = pd.Series(outer_groups).value_counts().iloc[0] / len(outer_groups)
    if group_by == "Year" and largest_share > 1.5 / n_folds:
        report.append(f"- WARNING: the largest year holds {largest_share:.0%} of the samples, so the test folds "
                      f"cannot be equal in size; check split_summary.csv.")

    # 3) outer + inner splits -------------------------------------------------------------
    summary_rows, membership_rows, test_sets_per_repeat = [], [], {}
    scheme_used = None
    few_large_groups = (group_by == "Year")      # years: few, large groups -> random balanced assignment
    for r, f, outer_train, test, scheme in outer_splits(y, outer_groups, n_folds, n_repeats, n_bins, seed,
                                                        few_large_groups, loyo_max_years, n_years):
        scheme_used = scheme
        split_seed = seed + 1000 * r + 17 * f + 1
        tr, va, inner_scheme = inner_split(outer_train, y, outer_groups, sample_groups, val_frac, n_bins,
                                           split_seed, few_large_groups)
        check_split(tr, va, test, len(y), outer_groups, sample_groups)
        tr, va, test = np.sort(tr), np.sort(va), np.sort(test)
        test_sets_per_repeat.setdefault(r, []).append(frozenset(outer_groups[test]))

        name = f"split_r{r}_f{f}"
        np.savez(os.path.join(folder, name + ".npz"),
                 # positions in the CLEANED table (rows with a reference value only)
                 train_idx=tr, val_idx=va, test_idx=test,
                 # positions in the ORIGINAL csv (header excluded) - use these in your scripts
                 train_orig_row=orig_row[tr], val_orig_row=orig_row[va], test_orig_row=orig_row[test],
                 # sample IDs, for matching by ID and for publication
                 train_id=ids[tr], val_id=ids[va], test_id=ids[test],
                 repeat=r, fold=f, scheme=scheme, inner_scheme=inner_scheme, target=target)

        test_years = sorted({int(v) for v in years[test] if np.isfinite(v)})
        summary_rows.append({
            "split": name, "repeat": r, "fold": f, "outer_scheme": scheme, "inner_scheme": inner_scheme,
            "n_train": len(tr), "n_val": len(va), "n_test": len(test),
            "test_share": round(len(test) / len(y), 3),
            "y_mean_train": round(y[tr].mean(), 3), "y_sd_train": round(y[tr].std(ddof=1), 3),
            "y_mean_val": round(y[va].mean(), 3), "y_mean_test": round(y[test].mean(), 3),
            "y_sd_test": round(y[test].std(ddof=1), 3),
            "test_years": " ".join(map(str, test_years)),
        })
        for role, part in (("train", tr), ("val", va), ("test", test)):
            for i in part:
                membership_rows.append({"split": name, "role": role, "orig_row": int(orig_row[i]),
                                        "ID": ids[i], "Year": years[i], target: y[i]})

    # 4) every sample must be in exactly one test fold per repeat --------------------------
    for r in test_sets_per_repeat:
        tested = pd.DataFrame(membership_rows)
        n_times = tested[(tested.role == "test") & tested.split.str.startswith(f"split_r{r}_")].orig_row.value_counts()
        assert len(n_times) == len(y) and (n_times == 1).all(), f"repeat {r}: not every sample tested exactly once"
    if len(test_sets_per_repeat) > 1:
        first = set(test_sets_per_repeat[0])
        for r in list(test_sets_per_repeat)[1:]:
            if set(test_sets_per_repeat[r]) == first:
                report.append(f"- WARNING: repeat {r} produced the same partition as repeat 0 (too few groups); "
                              f"consider leave-one-year-out instead.")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(folder, "split_summary.csv"), index=False)
    pd.DataFrame(membership_rows).to_csv(os.path.join(folder, "split_membership.csv"), index=False)
    settings = dict(csv=os.path.basename(csv), target=target, group_by=group_by, n_folds=n_folds,
                    n_repeats=n_repeats, val_frac=val_frac, n_bins=n_bins, seed=seed,
                    loyo_max_years=loyo_max_years, missing_year=missing_year,
                    merge_years=merge_years, n_rows_merged=n_rows_merged,
                    n_rows_dropped_no_year=n_dropped_no_year, n_years=n_years, outer_scheme=scheme_used)
    with open(os.path.join(folder, "split_settings.json"), "w") as fh:
        json.dump(settings, fh, indent=2)

    report += ["", f"## Outer scheme used: {scheme_used}", "",
               f"- splits written: {len(summary)}",
               f"- n_train / n_val / n_test (median): {int(summary.n_train.median())} / "
               f"{int(summary.n_val.median())} / {int(summary.n_test.median())}",
               f"- inner validation: {', '.join(sorted(summary.inner_scheme.unique()))}",
               "- checks passed: no overlap between parts; no outer group in both test and training; "
               "no physical sample in both inner-train and inner-val; each sample tested once per repeat."]
    with open(os.path.join(folder, "audit.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")

    print("\n".join(report))
    print(f"\nFiles written to: {os.path.abspath(folder)}")
    return summary


# =============================================================================
# SECTION H - synthetic demo (lets you check the script without the real data)
# =============================================================================
def write_demo_csv(path, n_samples=600, seed=0):
    """A fake file in the sensAIfood layout: 8 years of unequal size, 30 samples scanned
    twice (same ID), 3 duplicated records, protein with a year effect, moisture all zero."""
    rng = np.random.default_rng(seed)
    years = rng.choice(np.arange(2010, 2018), size=n_samples, p=[.08, .10, .12, .15, .18, .15, .12, .10])
    protein = 12 + 0.4 * (years - 2014) + rng.normal(0, 1.2, n_samples)
    wl = np.arange(1100, 2500, 2)
    base = np.exp(-((wl - 1940) / 120) ** 2) + 0.6 * np.exp(-((wl - 2180) / 60) ** 2)
    X = 0.3 + rng.normal(0, 0.02, (n_samples, 1)) + np.outer(protein / 40, base) + rng.normal(0, 0.002, (n_samples, len(wl)))
    ids = np.array([f"S{i:05d}" for i in range(n_samples)])
    rep = rng.choice(n_samples, 30, replace=False)                # replicate scans: same ID, new spectrum
    X = np.vstack([X, X[rep] + rng.normal(0, 0.003, (30, len(wl)))])
    ids, years, protein = np.r_[ids, ids[rep]], np.r_[years, years[rep]], np.r_[protein, protein[rep]]
    dup = rng.choice(n_samples, 3, replace=False)                 # duplicated records: identical rows
    X, ids, years, protein = np.vstack([X, X[dup]]), np.r_[ids, ids[dup]], np.r_[years, years[dup]], np.r_[protein, protein[dup]]
    df = pd.DataFrame(X, columns=[str(w) for w in wl])
    meta = pd.DataFrame({"ID": ids, "Spectrometer": "NIRS5000", "Cereal": "wheat", "Variety": "unknown",
                         "Country": "Belgium", "Year": years, "Moisture": 0.0, "Protein": protein.round(2)})
    pd.concat([meta, df], axis=1).to_csv(path, index=False)
    return path


# =============================================================================
# SECTION I - command line
# =============================================================================
def main():
    p = argparse.ArgumentParser(description="Repeated, group-aware, nested splits for sensAIfood NIR files.")
    p.add_argument("--csv", help="sensAIfood csv file")
    p.add_argument("--target", default="Protein", choices=["Protein", "Moisture"])
    p.add_argument("--out", default="splits", help="output folder (one sub-folder per dataset)")
    p.add_argument("--tag", default=None, help="sub-folder name; default derived from the file name")
    p.add_argument("--group-by", default=DEFAULT_GROUP_BY, choices=["Year", "ID", "none"])
    p.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    p.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    p.add_argument("--val-frac", type=float, default=DEFAULT_VAL_FRAC)
    p.add_argument("--bins", type=int, default=DEFAULT_BINS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--loyo-max-years", type=int, default=DEFAULT_LOYO_MAX_YEARS,
                   help="with --group-by Year: leave-one-year-out if the file has at most this many years")
    p.add_argument("--missing-year", default=DEFAULT_MISSING_YEAR, choices=["drop", "group"],
                   help="with --group-by Year: leave out rows without a year (drop) or keep them as one group")
    p.add_argument("--merge-years", default=DEFAULT_MERGE_YEARS,
                   help='merge harvest years before splitting, "OLD:NEW" pairs separated by commas, '
                        'e.g. 2014:2015 for the XDS files')
    p.add_argument("--demo", action="store_true", help="run on a synthetic file")
    args, _ = p.parse_known_args()      # parse_known_args: Jupyter adds its own arguments

    if args.demo:
        os.makedirs(args.out, exist_ok=True)
        args.csv = write_demo_csv(os.path.join(args.out, "Demo_sensAIfood_Protein_633_NIRS5000_CRAW.csv"))
        args.target = "Protein"
    if not args.csv:
        p.error("--csv is required (or use --demo)")
    make_splits(args.csv, args.target, args.out, args.tag, args.group_by, args.folds,
                args.repeats, args.val_frac, args.bins, args.seed, args.loyo_max_years, args.missing_year,
                args.merge_years)


if __name__ == "__main__":
    main()
