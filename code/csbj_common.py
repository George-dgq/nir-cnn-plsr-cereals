#!/usr/bin/env python3
"""
csbj_common.py
==============
Shared module of the benchmark; every other script imports it. Nothing in this file fits a model.

    datasets        load_dataset(): one sensAIfood csv file -> spectra cut to 1100-2498 nm (700 channels),
                    reference values, harvest years (with the merged years of the XDS files), sample IDs
    split design    iter_splits(): the frozen outer splits written by make_outer_splits.py
                    (results/splits/<dataset>/); cv_folds(): year-grouped CV folds inside one outer
                    training part, K = min(5, number of years)
    preprocessing   the 12 preprocessings and the column standardization, both fitted on the current
                    training rows only
    results         append-only writers for results_long.csv, predictions.csv.gz, selection.csv.gz and
                    histories.csv.gz, a "done" index for resuming after an interruption, and the
                    run-configuration log (software versions, GPU)
    configure()     the three options of the sensitivity analyses, accepted by every model script:
                    --splits-dir (another split folder, e.g. splits_random of make_random_splits.py),
                    --wl-min (lower wavelength limit in nm, e.g. 400 for the XDS files) and
                    --drop-years (harvest years removed from every part of every split)

FOLDER LAYOUT
-------------
    <root>/code/                        this file and the other scripts
    <root>/data/                        the six sensAIfood csv files
    <root>/results/splits/<dataset>/    split_r*_f*.npz, split_summary.csv, split_settings.json
    <root>/results/main/                the main comparison and the architecture controls:
                                        results_long.csv, predictions.csv.gz, selection.csv.gz,
                                        histories.csv.gz, models/, configs/
    <root>/results/<E4|E6|E10|...>/     the other experiments, same structure
    <root>/logs/                        text logs
<root> is the parent folder of code/. It is found from the location of this file, so the scripts work
from a notebook as well as from a terminal.

SELF-CHECK (after freeze_splits.py)
-----------------------------------
    python code/csbj_common.py --check wheat_protein_xds
loads the dataset and its split files, checks them against split_summary.csv and split_membership.csv,
builds the CV folds of every split, runs all 12 preprocessings, and writes and reads back a test row of
every result file in results/_check/ (deleted afterwards). It stops at the first problem with a message
that says what to fix.
"""

import os
import sys
import json
import time
import gzip
import hashlib
import shutil
import platform
import argparse
import warnings
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

try:
    import fcntl                     # file locks: several processes may append to one file (Linux/WSL)
except ImportError:                  # Windows has no fcntl; appends are then not locked
    fcntl = None

# make_outer_splits.py must sit next to this file: the split files were written with it, and
# cv_folds() below uses its balanced_random_group_folds(), so that splitting and selection
# share ONE definition of "year-grouped".
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
try:
    import make_outer_splits as ms
except ImportError as err:
    raise ImportError(f"make_outer_splits.py was not found next to {Path(__file__).name} in {CODE_DIR}. "
                      "Copy it into the same folder.") from err


# =============================================================================
# SECTION A - paths, constants and the dataset registry
# =============================================================================
ROOT = CODE_DIR.parent                          # the project folder (the parent of code/)
DATA_DIR = ROOT / "data"                        # the six csv files
RESULTS_DIR = ROOT / "results"
SPLITS_DIR = RESULTS_DIR / "splits"             # written by make_outer_splits.py (frozen); configure() can point elsewhere
MAIN_DIR = RESULTS_DIR / "main"                 # E1, E2, E5, E9
LOG_DIR = ROOT / "logs"
ACTIVE_WL_MIN = None                            # set by configure(); None = WL_MIN below
DROP_YEARS = ()                                 # set by configure(); harvest years removed from every split part


def configure(splits_dir=None, wl_min=None, drop_years=None):
    """
    Settings of the sensitivity analyses, to be called by a model script
    BEFORE load_dataset():
        splits_dir : another split folder, e.g. 'splits_random' (E12) - relative names are
                     under results/; the folder must hold the same files as results/splits/
        wl_min     : lower wavelength limit in nm (E11: 400 for the XDS files, 1050 channels)
        drop_years : harvest years whose rows are removed from every split part (no1993: [1993])
    Returns a dict of the active settings, for the run configuration log.
    """
    global SPLITS_DIR, ACTIVE_WL_MIN, DROP_YEARS
    if splits_dir:
        p = Path(splits_dir)
        SPLITS_DIR = p if p.is_absolute() else RESULTS_DIR / p
        if not SPLITS_DIR.is_dir():
            raise FileNotFoundError(f"split folder {SPLITS_DIR} does not exist (make_random_splits.py writes splits_random)")
    if wl_min is not None:
        ACTIVE_WL_MIN = float(wl_min)
    if drop_years is not None:
        DROP_YEARS = tuple(int(v) for v in drop_years)
    return dict(splits_dir=str(SPLITS_DIR), wl_min=ACTIVE_WL_MIN if ACTIVE_WL_MIN is not None else WL_MIN,
                drop_years=list(DROP_YEARS))


def add_variant_args(parser):
    """The three sensitivity-analysis options every model script offers."""
    parser.add_argument("--splits-dir", default=None,
                        help="another split folder under results/, e.g. splits_random (E12); default: splits")
    parser.add_argument("--wl-min", type=float, default=None, help="lower wavelength limit in nm (E11: 400); default 1100")
    parser.add_argument("--drop-years", nargs="*", type=int, default=None,
                        help="harvest years removed from every split part (no1993: 1993)")
    return parser


def apply_variant_args(args):
    """configure() from parsed arguments; returns the active settings. EVERY option is set -
    to its default when not given - because within one Jupyter kernel the imported module
    keeps its state from the previous %run: without the reset, a %run after an E12 run would
    silently use the random splits."""
    return configure(splits_dir=getattr(args, "splits_dir", None) or "splits",
                     wl_min=getattr(args, "wl_min", None) or WL_MIN,
                     drop_years=getattr(args, "drop_years", None) or [])

WL_MIN = 1100.0           # every dataset uses 1100-2498 nm = 700 channels;
                          # E11 passes wl_min=400 for the two XDS files
MASTER_SEED = 42          # the master seed of make_outer_splits.py; the CV folds derive from it

CONDITIONS = ("raw", "preprocessed")            # the two input conditions of the main comparison
FITS = ("refit", "inner")                       # refit = refitted on the whole outer training part; inner = the inner-train fit
# fixed model names: compare_models_cv.py sorts them into families by these exact strings
MODEL_NAMES = ["PLSR", "SVR", "XGBoost", "CNN-Baseline", "CNN-RS", "DeepSpectra",
               "C1-NoConv", "C2-MLP", "C3-FrozenSG", "C3b-FrozenSmooth", "C4-MultiFilterGAP"]

# One entry per dataset (Table 1 of the paper).
#   name      : the label written into the `dataset` column of every result file
#   target    : the csv column with the reference values
#   csv       : the file in data/
#   split_tag : the sub-folder of results/splits/. make_outer_splits.py derives it from the csv
#               name (drops "_sensAIfood" and "_CRAW") unless --tag was given; change it here
#               if other folder names were used.
DATASETS = {
    "wheat_protein_nirs":   dict(name="Wheat protein (NIRS5000)",   target="Protein",
                                 csv="Wheat_sensAIfood_Protein_5046_NIRS5000_CRAW.csv"),
    "wheat_moisture_nirs":  dict(name="Wheat moisture (NIRS5000)",  target="Moisture",
                                 csv="Wheat_sensAIfood_Moist_3305_NIRS5000_CRAW.csv"),
    "barley_protein_nirs":  dict(name="Barley protein (NIRS5000)",  target="Protein",
                                 csv="Barley_sensAIfood_Protein_2096_NIRS5000_CRAW.csv"),
    "barley_moisture_nirs": dict(name="Barley moisture (NIRS5000)", target="Moisture",
                                 csv="Barley_sensAIfood_Moist_985_NIRS5000_CRAW.csv"),
    "wheat_protein_xds":    dict(name="Wheat protein (XDS)",        target="Protein",
                                 csv="Wheat_sensAIfood_Protein_500_XDS_CRAW.csv"),
    "wheat_moisture_xds":   dict(name="Wheat moisture (XDS)",       target="Moisture",
                                 csv="Wheat2_sensAIfood_Moist_500_XDS_CRAW.csv"),
}
for _d in DATASETS.values():
    _d.setdefault("split_tag", _d["csv"].replace("_sensAIfood", "").replace("_CRAW.csv", ""))


# =============================================================================
# SECTION B - loading one dataset and its frozen splits
# =============================================================================
@dataclass
class Dataset:
    """Everything a model script needs from one csv file. Rows are kept in the ORIGINAL csv
    order and nothing is dropped, so the `*_orig_row` positions of the split files index
    directly into X, y, ids, year and year_group."""
    key: str                  # registry key, e.g. "wheat_protein_xds"
    name: str                 # label for the result files, e.g. "Wheat protein (XDS)"
    target: str               # "Protein" or "Moisture"
    csv_path: Path
    split_dir: Path
    X: np.ndarray             # (n_rows, n_channels) raw spectra, cut to wl >= wl_min
    y: np.ndarray             # (n_rows,) reference values; NaN where missing or 0 (never used by a split)
    wl: np.ndarray            # (n_channels,) wavelengths in nm
    ids: np.ndarray           # (n_rows,) sample ID as text
    year: np.ndarray          # (n_rows,) harvest year as written in the csv (float, NaN if missing)
    year_group: np.ndarray    # (n_rows,) harvest year after the --merge-years of the splits (XDS: 2014 -> 2015)
    settings: dict            # split_settings.json of the frozen splits

    @property
    def n_channels(self):
        return self.X.shape[1]


def sha256_of(path):
    """SHA-256 checksum of a file (hex text), read in blocks so large csv files are fine."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(split_dir):
    """
    Checks every file listed in MANIFEST.sha256 of a split folder (written by
    freeze_splits.py --freeze). Returns the manifest path, or None (with a warning) when the
    folder is not frozen yet. Raises if a listed file is missing or has changed, so that no
    experiment can run on altered split files.
    """
    split_dir = Path(split_dir)
    manifest = split_dir / "MANIFEST.sha256"
    if not manifest.is_file():
        warnings.warn(f"{split_dir.name}: the split files are NOT frozen yet (no MANIFEST.sha256). "
                      "Run freeze_splits.py --freeze before the real experiments.")
        return None
    bad = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        f = split_dir / rel
        if not f.is_file():
            bad.append(f"missing: {rel}")
        elif sha256_of(f) != digest:
            bad.append(f"changed: {rel}")
    if bad:
        raise ValueError(f"{split_dir.name}: the split files differ from the frozen manifest - "
                         + "; ".join(bad) + ". Restore them from the zip archive (results/splits_frozen_*.zip).")
    return manifest


def load_dataset(key, wl_min=None, verify=True):
    """
    Reads data/<csv> and results/splits/<split_tag>/split_settings.json for one dataset.
    Raises a clear error (never continues silently) when a file is missing, when the split
    files belong to another csv or target, or (verify=True) when a frozen split file changed.
    wl_min defaults to the configure() setting (WL_MIN = 1100 nm unless changed for E11).
    """
    if key not in DATASETS:
        raise KeyError(f"Unknown dataset key '{key}'. Known keys: {list(DATASETS)}")
    if wl_min is None:
        wl_min = ACTIVE_WL_MIN if ACTIVE_WL_MIN is not None else WL_MIN
    d = DATASETS[key]
    if SPLITS_DIR != RESULTS_DIR / "splits" or wl_min != WL_MIN or DROP_YEARS:   # say so when not the main design
        print(f"csbj_common: {key} with splits from {SPLITS_DIR.name}, wavelengths >= {wl_min:.0f} nm"
              + (f", years {list(DROP_YEARS)} dropped" if DROP_YEARS else ""), flush=True)
    csv_path = DATA_DIR / d["csv"]
    if not csv_path.is_file():
        present = sorted(p.name for p in DATA_DIR.glob("*.csv")) if DATA_DIR.is_dir() else []
        raise FileNotFoundError(f"{csv_path} not found. csv files in {DATA_DIR}: {present or 'none'}. "
                                f"Copy the file there, or change DATASETS['{key}']['csv'] in csbj_common.py.")
    split_dir = SPLITS_DIR / d["split_tag"]
    settings_path = split_dir / "split_settings.json"
    if not settings_path.is_file():
        present = sorted(p.name for p in SPLITS_DIR.iterdir() if p.is_dir()) if SPLITS_DIR.is_dir() else []
        raise FileNotFoundError(f"No frozen splits in {split_dir} (no split_settings.json). Folders in "
                                f"{SPLITS_DIR}: {present or 'none'}. Run make_outer_splits.py for this file, "
                                f"or change DATASETS['{key}']['split_tag'] in csbj_common.py.")
    if verify:
        verify_manifest(split_dir)                # frozen? unchanged? (freeze_splits.py)
    settings = json.loads(settings_path.read_text())
    if settings.get("csv") != d["csv"] or settings.get("target") != d["target"]:
        raise ValueError(f"The splits in {split_dir} were made from csv={settings.get('csv')!r}, "
                         f"target={settings.get('target')!r}, but this dataset is csv={d['csv']!r}, "
                         f"target={d['target']!r}. The frozen splits must belong to the same file.")

    meta, X, wl = ms.load_sensaifood_csv(str(csv_path))
    keep = wl >= wl_min                           # 1100-2498 nm for every dataset (XDS: 1050 -> 700 channels)
    X, wl = X[:, keep], wl[keep]
    if wl_min == WL_MIN and X.shape[1] != 700:
        warnings.warn(f"{csv_path.name}: {X.shape[1]} channels at >= {wl_min:.0f} nm, expected 700.")

    # np.array(..., copy=True): newer pandas versions hand out read-only arrays
    y = np.array(pd.to_numeric(meta[d["target"]], errors="coerce"), dtype=float)
    y[y == 0] = np.nan                            # sensAIfood writes a missing reference value as 0
    year = np.array(pd.to_numeric(meta["Year"], errors="coerce"), dtype=float)
    year_group = year.copy()                      # the merged years used by the split files
    for old, new in ms.parse_merge_years(settings.get("merge_years", "")).items():
        year_group[year == old] = new
    ids = (np.array([str(v).strip() for v in meta["ID"]]) if "ID" in meta
           else np.arange(len(y)).astype(str))
    return Dataset(key, d["name"], d["target"], csv_path, split_dir, X, y, wl, ids, year, year_group, settings)


@dataclass
class Split:
    """One frozen outer split. All arrays hold positions in the ORIGINAL csv (0-based, header
    excluded), i.e. they index directly into Dataset.X / y / ids / year / year_group."""
    repeat: int
    fold: int
    train: np.ndarray         # inner-train
    val: np.ndarray           # inner-val (whole harvest years)
    test: np.ndarray          # outer test fold: used ONCE, for the final prediction
    outer_train: np.ndarray   # train + val, sorted = the outer training part (what the refit uses)
    scheme: str               # outer scheme, e.g. "leave-one-year-out (5 groups)"
    inner_scheme: str
    path: Path

    @property
    def tag(self):
        return f"r{self.repeat}_f{self.fold}"


def load_split(ds, path):
    """Reads one split_r*_f*.npz and checks it against the dataset (no leakage, no missing y)."""
    s = np.load(path)
    train, val, test = (np.asarray(s[k], dtype=int) for k in ("train_orig_row", "val_orig_row", "test_orig_row"))
    sp = Split(int(s["repeat"]), int(s["fold"]), train, val, test, np.sort(np.concatenate([train, val])),
               str(s["scheme"]), str(s["inner_scheme"]), Path(path))
    a, b, c = set(sp.train), set(sp.val), set(sp.test)
    if (a & b) or (a & c) or (b & c):
        raise ValueError(f"{path}: train / val / test overlap")
    for part, rows in (("train", sp.train), ("val", sp.val), ("test", sp.test)):
        if rows.max() >= len(ds.y):
            raise ValueError(f"{path}: {part} row {rows.max()} is beyond the {len(ds.y)} rows of {ds.csv_path.name}; "
                             "the split files do not belong to this csv.")
        if not np.isfinite(ds.y[rows]).all():
            raise ValueError(f"{path}: {part} contains rows without a {ds.target} value.")
        if not np.isfinite(ds.X[rows]).all():
            raise ValueError(f"{path}: {part} contains rows with non-finite spectra.")
    if ds.settings.get("group_by") == "Year":
        shared = set(ds.year_group[sp.test]) & set(ds.year_group[sp.outer_train])
        if shared:
            raise ValueError(f"{path}: year group(s) {sorted(shared)} occur in BOTH the test fold and the outer "
                             "training part - this is not a year-grouped split.")
    return sp


def drop_years_from_split(ds, sp, years):
    """The same split without the rows of the given harvest years (e.g. wheat protein
    without 1993): every part keeps its other rows, the outer training part is
    rebuilt from them. Raises if a part would become empty."""
    years = set(int(v) for v in years)
    keep = lambda rows: rows[~np.isin(ds.year[rows].astype(float), list(years))]
    train, val, test = keep(sp.train), keep(sp.val), keep(sp.test)
    for name, rows in (("train", train), ("val", val), ("test", test)):
        if len(rows) == 0:
            raise ValueError(f"{sp.path.name}: dropping years {sorted(years)} leaves the {name} part empty")
    note = f" minus years {sorted(years)}"
    return Split(sp.repeat, sp.fold, train, val, test, np.sort(np.concatenate([train, val])),
                 sp.scheme + note, sp.inner_scheme + note, sp.path)


def iter_splits(ds):
    """All frozen splits of a dataset, ordered by (repeat, fold): 10 for a NIRS5000 file
    (5-fold x 2 repeats), 5 for an XDS file (leave-one-year-out). With configure(drop_years=...)
    the rows of those years are removed from every part."""
    paths = sorted(ds.split_dir.glob("split_r*_f*.npz"))
    if not paths:
        raise FileNotFoundError(f"No split_r*_f*.npz files in {ds.split_dir}")
    splits = sorted((load_split(ds, p) for p in paths), key=lambda s: (s.repeat, s.fold))
    if DROP_YEARS:
        splits = [drop_years_from_split(ds, sp, DROP_YEARS) for sp in splits]
    return splits


def describe_split(ds, sp):
    """Sizes and harvest years of one split, for logs and the self-check."""
    yrs = lambda rows: " ".join(str(int(v)) for v in sorted(set(ds.year_group[rows])))
    return dict(split=sp.tag, n_train=len(sp.train), n_val=len(sp.val), n_test=len(sp.test),
                n_outer_train=len(sp.outer_train), train_years=yrs(sp.train), val_years=yrs(sp.val),
                test_years=yrs(sp.test), scheme=sp.scheme, inner_scheme=sp.inner_scheme)


# =============================================================================
# SECTION C - the 12 preprocessings and column standardization
# =============================================================================
# Settings are those of the manuscript. All but msc act on
# each spectrum alone, so they can be computed once for the whole file; msc needs a
# reference spectrum = mean of the CURRENT training rows, so it is recomputed per training set.
PREPROCESSINGS = ["none", "snv", "msc", "baseline", "detrend", "fd", "sd",
                  "snv-detrend", "snv-fd", "snv-sd", "fd-snv", "sd-snv"]
SG_WINDOW, SG_POLYORDER = 11, 2            # Savitzky-Golay: window 11 points, 2nd-order polynomial


def snv(A):
    """Standard normal variate: each spectrum minus its own mean, divided by its own SD."""
    return (A - A.mean(axis=1, keepdims=True)) / A.std(axis=1, keepdims=True)


def msc(A, ref):
    """Multiplicative scatter correction: fit x = a + b * ref for each spectrum x (least
    squares) and return (x - a) / b. `ref` must be the mean spectrum of the TRAINING rows."""
    rc = ref - ref.mean()
    b = (A - A.mean(axis=1, keepdims=True)) @ rc / (rc @ rc)      # slope of each spectrum on ref
    a = A.mean(axis=1) - b * ref.mean()                           # intercept of each spectrum
    return (A - a[:, None]) / b[:, None]


def baseline(A):
    """Baseline offset: each spectrum minus its own minimum."""
    return A - A.min(axis=1, keepdims=True)


def detrend(A):
    """Each spectrum minus the 2nd-order polynomial fitted to it (least squares)."""
    t = np.linspace(-1, 1, A.shape[1])
    V = np.vander(t, 3)                                           # columns t^2, t, 1
    coef, *_ = np.linalg.lstsq(V, A.T, rcond=None)
    return A - (V @ coef).T


def fd(A):
    """Savitzky-Golay first derivative (window 11, polyorder 2, delta 1, mode 'interp')."""
    return savgol_filter(A, SG_WINDOW, SG_POLYORDER, deriv=1, axis=1)


def sd(A):
    """Savitzky-Golay second derivative (same settings as fd)."""
    return savgol_filter(A, SG_WINDOW, SG_POLYORDER, deriv=2, axis=1)


def rowwise_preprocessings(X):
    """The 11 preprocessings that use no training statistics, computed once for the whole
    matrix X (n_rows x n_channels). Returns {name: array}. 'msc' is NOT here (see get_input)."""
    S = snv(X)
    return {"none": X, "snv": S, "baseline": baseline(X), "detrend": detrend(X), "fd": fd(X), "sd": sd(X),
            "snv-detrend": detrend(S), "snv-fd": fd(S), "snv-sd": sd(S), "fd-snv": snv(fd(X)), "sd-snv": snv(sd(X))}


def get_input(name, X, rowwise, train_rows):
    """The preprocessed matrix for one method. For 'msc' the reference is the mean spectrum of
    train_rows (a CV training fold, inner-train or the whole outer training part); every other
    method comes straight from `rowwise`."""
    if name == "msc":
        return msc(X, X[train_rows].mean(axis=0))
    if name not in rowwise:
        raise KeyError(f"Unknown preprocessing '{name}'. Choices: {PREPROCESSINGS}")
    return rowwise[name]


def fit_standardizer(Z_train):
    """Column-wise standardization statistics: mean and SD of every channel
    over the TRAINING rows only (sample SD, ddof=1)."""
    mu = Z_train.mean(axis=0)
    sdv = Z_train.std(axis=0, ddof=1)
    sdv[sdv == 0] = 1.0                                           # a constant channel is left as is
    return mu, sdv


def make_inputs(prep, ds, rowwise, fit_rows, *eval_rows, standardize=True, return_stats=False):
    """
    The one function every model calls to get its inputs:
        1. preprocess with method `prep` (msc reference from fit_rows),
        2. standardize every channel with the mean and SD of fit_rows.
    Returns [Z_fit, Z_eval_1, Z_eval_2, ...] - one array per row set, in the order given.
    Example: Z_fit, Z_val, Z_test = make_inputs("snv", ds, rowwise, sp.train, sp.val, sp.test)
    With return_stats=True it returns (parts, stats): stats holds the msc reference (or None)
    and the standardization mean and SD, which a saved model needs to predict new spectra.
    """
    Xp = get_input(prep, ds.X, rowwise, fit_rows)
    parts = [Xp[rows] for rows in (fit_rows, *eval_rows)]
    stats = {"prep": prep, "msc_reference": ds.X[fit_rows].mean(axis=0) if prep == "msc" else None,
             "x_mean": None, "x_sd": None}
    if standardize:
        mu, sdv = fit_standardizer(parts[0])
        parts = [(P - mu) / sdv for P in parts]
        stats.update(x_mean=mu, x_sd=sdv)
    return (parts, stats) if return_stats else parts


# =============================================================================
# SECTION D - year-grouped CV folds inside one outer training part
# =============================================================================
def cv_folds(ds, sp, n_folds=5, seed=MASTER_SEED):
    """
    Deals the harvest years of the outer training part into K = min(n_folds, number of years)
    size-balanced folds (whole years; XDS: 4 training years -> one year per fold).
    Returns (fold_of_row, K): fold_of_row[i] is the fold of sp.outer_train[i], so
        fit_rows = sp.outer_train[fold_of_row != j]      val_rows = sp.outer_train[fold_of_row == j]
    The seed is the one make_outer_splits.py uses for this split, so the folds are
    reproducible.
    Random splits (E12, split_settings group_by != 'Year'): the folds are random too, grouped
    only by physical sample (same ID and year), K = n_folds - the inner counterpart of the
    random outer splits.
    """
    rng = np.random.default_rng(seed + 1000 * sp.repeat + 17 * sp.fold + 1)
    if ds.settings.get("group_by", "Year") == "Year":
        g = ds.year_group[sp.outer_train]
        k = min(n_folds, len(np.unique(g)))
        return ms.balanced_random_group_folds(g, k, rng), k
    yr = ds.year[sp.outer_train]
    g = np.array([f"{i}|{int(v) if np.isfinite(v) else '?'}" for i, v in zip(ds.ids[sp.outer_train], yr)])
    k = min(n_folds, len(np.unique(g)))
    return ms.balanced_random_group_folds(g, k, rng), k


def cv_fold_table(ds, sp, fold_of_row):
    """Which years (and how many samples) each CV fold holds - one line per fold."""
    lines = []
    for j in range(fold_of_row.max() + 1):
        rows = sp.outer_train[fold_of_row == j]
        yrs = " ".join(str(int(v)) for v in sorted(set(ds.year_group[rows])))
        lines.append(f"fold {j}: years {yrs} (n = {len(rows)})")
    return "\n".join(lines)


# =============================================================================
# SECTION E - metrics
# =============================================================================
def metrics(y_true, y_pred):
    """RMSEP, R2, MAE and bias of one set of predictions (plain numpy)."""
    y_true, y_pred = np.asarray(y_true, float).ravel(), np.asarray(y_pred, float).ravel()
    e = y_pred - y_true
    sst = ((y_true - y_true.mean()) ** 2).sum()
    return {"rmsep": float(np.sqrt(np.mean(e ** 2))),
            "r2": float(1.0 - (e ** 2).sum() / sst) if sst > 0 else float("nan"),
            "mae": float(np.mean(np.abs(e))), "bias": float(e.mean())}


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_pred, float) - np.asarray(y_true, float)) ** 2)))


# =============================================================================
# SECTION F - append-only result files
# =============================================================================
# Every file carries the same keys, so the files can be joined on them. A stochastic model
# writes one row per seed (averaging is done in the analysis scripts); PLSR and SVR leave
# `seed` empty; XGBoost uses seed 42.
KEY_COLUMNS = ["experiment", "dataset", "condition", "model", "fit", "repeat", "fold", "seed"]
RESULT_COLUMNS = KEY_COLUMNS + [
    "rmsep", "r2", "mae", "bias", "n_train", "n_test", "val_rmsep",
    "select_seconds", "train_seconds", "predict_seconds", "preprocess_seconds", "peak_gpu_mb", "n_params",
    "prep", "config", "best_epoch", "n_channels", "scheme", "written_at"]
#   n_train    = size of the OUTER training part (inner-train + inner-val), for BOTH fits -
#                compare_models_cv.py needs it for the Nadeau-Bengio correction
#   val_rmsep  = selection score of the chosen configuration: CV RMSE (PLSR/SVR/XGBoost, refit)
#                or inner-val RMSEP (CNNs and the inner fits) -> selection optimism
#   select_seconds = wall-clock time of the selection procedure that led to this model (CV grid,
#                preprocessing screen, architecture search); train_seconds = the final fit only
#   prep       = chosen preprocessing ('none' under the raw condition)
#   config     = chosen LV / hyperparameters / architecture as a short JSON text
#   best_epoch = CNNs only (epoch replayed by the refit)
PRED_COLUMNS = KEY_COLUMNS + ["set", "sample_id", "ID", "Year", "year_group", "y_true", "y_pred"]
#   set = 'test' or 'inner_val'; sample_id = row in the original csv (test_orig_row)
SEL_COLUMNS = KEY_COLUMNS + ["stage", "candidate", "score", "score_type", "selected"]
#   stage     = e.g. 'cv_curve' (PLSR: every prep x LV), 'grid' (SVR/XGBoost), 'prep_screen',
#               'rs_candidate', 'rs_rescore' (CNN-RS), 'interval' (E10)
#   candidate = the configuration as a short JSON text; score = CV RMSE or inner-val RMSEP
HIST_COLUMNS = KEY_COLUMNS + ["stage", "candidate", "epoch", "train_loss", "val_rmsep", "learning_rate", "seconds"]
#   stage     = 'final' (the final inner fit or refit of a seed), 'rs_rescore', 'lr_screen', ...;
#   candidate = trial number of a CNN-RS candidate (empty for the final models)

FILE_NAMES = {"results": "results_long.csv", "predictions": "predictions.csv.gz",
              "selection": "selection.csv.gz", "histories": "histories.csv.gz"}
_LOCK_WARNED = False


def _append_frame(path, frame, columns, gz):
    """
    Appends `frame` to a csv (or csv.gz) file: header only when the file is new, fixed
    column order, never overwriting. The file is locked while writing, so parallel processes
    (CPU + GPU processes) can share one file. A .csv.gz file grows by one gzip "member" per
    call; gzip readers (pandas, gzip, zcat) read such files as one continuous stream.
    """
    global _LOCK_WARNED
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(frame).reindex(columns=columns)       # missing columns -> empty cells
    with open(path, "ab") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        elif not _LOCK_WARNED:
            warnings.warn("No file locking on this platform: do not append from several processes at once.")
            _LOCK_WARNED = True
        try:
            fh.seek(0, os.SEEK_END)
            header = fh.tell() == 0                              # new (empty) file -> write the header
            data = frame.to_csv(index=False, header=header).encode("utf-8")
            fh.write(gzip.compress(data) if gz else data)
            fh.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _check_keys(row, what):
    for k in ("experiment", "dataset", "condition", "model", "fit", "repeat", "fold"):
        if k not in row or row[k] is None or (isinstance(row[k], float) and np.isnan(row[k])):
            raise ValueError(f"{what}: key column '{k}' is missing or empty")
    if row["condition"] not in CONDITIONS and row["condition"] not in PREPROCESSINGS and row["condition"] != "transplant":
        warnings.warn(f"{what}: condition {row['condition']!r} is not one of {CONDITIONS}, a preprocessing name "
                      "(fixed-preprocessing conditions of E2b / E3) or 'transplant'")
    if row["fit"] not in FITS:
        warnings.warn(f"{what}: fit {row['fit']!r} is not one of {FITS}")
    if row["model"] not in MODEL_NAMES:
        warnings.warn(f"{what}: model {row['model']!r} is not one of the fixed names {MODEL_NAMES}")


def append_result(out_dir, row):
    """One row of results_long.csv (a dict with the KEY_COLUMNS and the metrics). Columns
    that are not given are left empty; `written_at` is filled in here."""
    row = dict(row)
    _check_keys(row, "append_result")
    row.setdefault("written_at", datetime.now().isoformat(timespec="seconds"))
    if "config" in row and not isinstance(row["config"], str):
        row["config"] = json.dumps(row["config"], default=str)
    _append_frame(Path(out_dir) / FILE_NAMES["results"], [row], RESULT_COLUMNS, gz=False)
    _DONE_CACHE.pop(str(Path(out_dir)), None)                   # the done index must re-read the file


def append_predictions(out_dir, frame):
    """Per-sample predictions (a DataFrame or list of dicts with PRED_COLUMNS)."""
    frame = pd.DataFrame(frame)
    _check_keys(frame.iloc[0].to_dict(), "append_predictions")
    _append_frame(Path(out_dir) / FILE_NAMES["predictions"], frame, PRED_COLUMNS, gz=True)


def append_selection(out_dir, frame):
    """All scores of a selection process (every candidate, not only the chosen one)."""
    frame = pd.DataFrame(frame)
    _check_keys(frame.iloc[0].to_dict(), "append_selection")
    if "candidate" in frame and len(frame) and not isinstance(frame["candidate"].iloc[0], str):
        frame["candidate"] = [json.dumps(c, default=str) for c in frame["candidate"]]
    _append_frame(Path(out_dir) / FILE_NAMES["selection"], frame, SEL_COLUMNS, gz=True)


def append_history(out_dir, frame):
    """CNN training curves: one row per epoch (inner fit and refit)."""
    frame = pd.DataFrame(frame)
    _check_keys(frame.iloc[0].to_dict(), "append_history")
    _append_frame(Path(out_dir) / FILE_NAMES["histories"], frame, HIST_COLUMNS, gz=True)


def read_table(out_dir, which):
    """Reads one of the result files back: which = 'results', 'predictions', 'selection', 'histories'."""
    path = Path(out_dir) / FILE_NAMES[which]
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _norm_key(v):
    """Key values as text, so that 42, 42.0 and '42' compare equal and None / NaN / '' are one value."""
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else (str(int(v)) if float(v).is_integer() else str(v))
    return str(v).strip()


_DONE_CACHE = {}


def already_done(out_dir, **key):
    """
    True if results_long.csv in out_dir already has a row with these keys (experiment, dataset,
    condition, model, fit, repeat, fold, seed; seed=None for a deterministic model). Model
    scripts call this before every fit, so an interrupted run continues where it stopped.
    The file is re-read only when it has changed.
    """
    out_dir = str(Path(out_dir))
    path = Path(out_dir) / FILE_NAMES["results"]
    if not path.is_file():
        return False
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    cached = _DONE_CACHE.get(out_dir)
    if cached is None or cached[0] != stamp:
        df = pd.read_csv(path, usecols=KEY_COLUMNS)
        done = {tuple(_norm_key(v) for v in rec) for rec in df.itertuples(index=False, name=None)}
        _DONE_CACHE[out_dir] = (stamp, done)
    done = _DONE_CACHE[out_dir][1]
    return tuple(_norm_key(key.get(k)) for k in KEY_COLUMNS) in done


# ----- run configuration, environment, timing, logging --------------------------------
def environment_info():
    """Software versions and GPU, for configs/*.json and the Methods section."""
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__}
    for mod in ("scipy", "sklearn", "xgboost", "torch"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:                 # not installed, or a broken installation: not our problem here
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return info


def write_run_config(out_dir, script, settings):
    """Writes configs/<script>_<time>.json with the settings of this run and the environment."""
    folder = Path(out_dir) / "configs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{script}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"script": script, "run_at": datetime.now().isoformat(timespec="seconds"),
                                "settings": settings, "environment": environment_info()}, indent=2, default=str))
    return path


class Timer:
    """with Timer() as t: ...;  t.seconds"""
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0


def peak_gpu_mb(reset=False):
    """Peak GPU memory (MB) since the last reset; NaN without PyTorch / CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            return float("nan")
        mb = torch.cuda.max_memory_allocated() / 2 ** 20
        if reset:
            torch.cuda.reset_peak_memory_stats()
        return float(mb)
    except Exception:
        return float("nan")


def log(message, name="run"):
    """Prints a time-stamped line and appends it to logs/<name>.log."""
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / f"{name}.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# =============================================================================
# SECTION G - self-check
# =============================================================================
def check(key, wl_min=WL_MIN):
    print(f"== csbj_common self-check: {key} ==")
    print(f"root folder : {ROOT}")
    env = environment_info()
    print("environment : " + ", ".join(f"{k} {v}" for k, v in env.items() if v is not None))

    # 1) dataset
    ds = load_dataset(key, wl_min)
    valid = np.isfinite(ds.y)
    print(f"\ncsv         : {ds.csv_path.name}")
    print(f"rows        : {len(ds.y)} in the file, {int(valid.sum())} with a {ds.target} value")
    print(f"channels    : {ds.n_channels} from {ds.wl.min():.0f} to {ds.wl.max():.0f} nm")
    print(f"{ds.target:<12}: mean {np.nanmean(ds.y):.2f}, SD {np.nanstd(ds.y, ddof=1):.2f}, "
          f"range {np.nanmin(ds.y):.2f}-{np.nanmax(ds.y):.2f}")
    merged = ms.parse_merge_years(ds.settings.get("merge_years", ""))
    counts = pd.Series(ds.year_group[valid]).value_counts().sort_index()
    print("year groups : " + ", ".join(f"{int(y)}: {n}" for y, n in counts.items())
          + (f"   (merged: {merged})" if merged else ""))

    # 2) splits, checked against split_summary.csv and split_membership.csv
    splits = iter_splits(ds)
    print(f"\nsplits      : {len(splits)} files in {ds.split_dir.name}  [{splits[0].scheme}]")
    summary_path = ds.split_dir / "split_summary.csv"
    summary = pd.read_csv(summary_path).set_index("split") if summary_path.is_file() else None
    membership_path = ds.split_dir / "split_membership.csv"
    if membership_path.is_file():
        mem = pd.read_csv(membership_path)
        m0 = mem[mem.split == f"split_{splits[0].tag}"]
        if not np.allclose(ds.year_group[m0.orig_row.to_numpy()], m0.Year.to_numpy()):
            raise ValueError("year_group differs from the Year column of split_membership.csv: "
                             "check the merge_years of the splits")
        if not np.allclose(ds.y[m0.orig_row.to_numpy()], m0[ds.target].to_numpy()):
            raise ValueError(f"{ds.target} values differ from split_membership.csv: wrong csv file?")
        print("membership  : orig_row, Year and reference values agree with split_membership.csv")
    for sp in splits:
        d = describe_split(ds, sp)
        if summary is not None:
            row = summary.loc[f"split_{sp.tag}"]
            if (d["n_train"], d["n_val"], d["n_test"]) != (int(row.n_train), int(row.n_val), int(row.n_test)):
                raise ValueError(f"{sp.tag}: sizes {d['n_train']}/{d['n_val']}/{d['n_test']} differ from "
                                 f"split_summary.csv {row.n_train}/{row.n_val}/{row.n_test}")
        fold_of_row, k = cv_folds(ds, sp)
        print(f"  {sp.tag}: outer train {d['n_outer_train']} (inner-train {d['n_train']} + inner-val {d['n_val']}), "
              f"test {d['n_test']} = year(s) {d['test_years']}; inner-val year(s) {d['val_years']}; "
              f"CV K = {k}")
        for line in cv_fold_table(ds, sp, fold_of_row).split("\n"):
            print("      " + line)
    if summary is not None:
        print("sizes       : every split agrees with split_summary.csv")

    # 3) preprocessing on the first split
    sp = splits[0]
    rowwise = rowwise_preprocessings(ds.X)
    for prep in PREPROCESSINGS:
        Z_fit, Z_val, Z_test = make_inputs(prep, ds, rowwise, sp.train, sp.val, sp.test)
        for name, Z, rows in (("fit", Z_fit, sp.train), ("val", Z_val, sp.val), ("test", Z_test, sp.test)):
            if Z.shape != (len(rows), ds.n_channels) or not np.isfinite(Z).all():
                raise ValueError(f"preprocessing {prep}: bad {name} matrix {Z.shape}")
        if not (np.allclose(Z_fit.mean(axis=0), 0, atol=1e-8) and np.allclose(Z_fit.std(axis=0, ddof=1), 1, atol=1e-6)):
            raise ValueError(f"preprocessing {prep}: the fit matrix is not standardized")
    print(f"\npreprocessing: all {len(PREPROCESSINGS)} methods give finite, standardized "
          f"{len(sp.train)} x {ds.n_channels} / {len(sp.val)} x {ds.n_channels} / {len(sp.test)} x {ds.n_channels} matrices")

    # 4) the result files (written to results/_check/, then deleted)
    tmp = RESULTS_DIR / "_check"
    shutil.rmtree(tmp, ignore_errors=True)
    base = dict(experiment="E1", dataset=ds.name, condition="raw", repeat=sp.repeat, fold=sp.fold)
    row = dict(base, model="PLSR", fit="refit", seed=None, rmsep=0.5, r2=0.7, mae=0.4, bias=0.0,
               n_train=len(sp.outer_train), n_test=len(sp.test), val_rmsep=0.45, train_seconds=1.0,
               predict_seconds=0.01, preprocess_seconds=0.02, prep="none", config={"LV": 7},
               n_channels=ds.n_channels, scheme=sp.scheme)
    assert not already_done(tmp, **{k: row[k] for k in KEY_COLUMNS})
    append_result(tmp, row)
    append_result(tmp, dict(row, model="CNN-Baseline", seed=42))
    assert already_done(tmp, **{k: row[k] for k in KEY_COLUMNS}), "done index did not find the PLSR row"
    assert already_done(tmp, **dict({k: row[k] for k in KEY_COLUMNS}, model="CNN-Baseline", seed=42))
    assert not already_done(tmp, **dict({k: row[k] for k in KEY_COLUMNS}, model="CNN-Baseline", seed=43))
    preds = pd.DataFrame(dict(base, model="PLSR", fit="refit", seed=None, set="test", sample_id=sp.test,
                              ID=ds.ids[sp.test], Year=ds.year[sp.test], year_group=ds.year_group[sp.test],
                              y_true=ds.y[sp.test], y_pred=ds.y[sp.test] + 0.1))
    append_predictions(tmp, preds)
    append_predictions(tmp, preds.assign(model="CNN-Baseline", seed=42))     # second gzip member
    append_selection(tmp, [dict(base, model="PLSR", fit="refit", seed=None, stage="cv_curve",
                                candidate={"prep": "none", "LV": lv}, score=1.0 / lv, score_type="cv_rmse",
                                selected=int(lv == 7)) for lv in range(1, 4)])
    append_history(tmp, [dict(base, model="CNN-Baseline", fit="inner", seed=42, epoch=e, train_loss=1.0 / e,
                              val_rmsep=0.9 / e, learning_rate=1e-3, seconds=0.5) for e in range(1, 4)])
    R, P, S, H = (read_table(tmp, w) for w in ("results", "predictions", "selection", "histories"))
    assert list(R.columns) == RESULT_COLUMNS and len(R) == 2 and R.seed.isna().iloc[0] and R.seed.iloc[1] == 42
    assert list(P.columns) == PRED_COLUMNS and len(P) == 2 * len(sp.test), "gzip append / read-back failed"
    assert np.allclose(P.y_pred - P.y_true, 0.1) and (P.sample_id.to_numpy()[:len(sp.test)] == sp.test).all()
    assert len(S) == 3 and json.loads(S.candidate.iloc[0]) == {"prep": "none", "LV": 1}
    assert len(H) == 3 and list(H.columns) == HIST_COLUMNS
    cfg = write_run_config(tmp, "selfcheck", {"dataset": key})
    assert cfg.is_file()
    shutil.rmtree(tmp, ignore_errors=True)
    print("result files: results_long.csv, predictions.csv.gz, selection.csv.gz, histories.csv.gz written, "
          "read back and removed (results/_check/)")
    print("\nAll checks passed.")
    return ds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Shared code of the benchmark; --check runs the self-check.")
    p.add_argument("--check", metavar="DATASET_KEY", help=f"one of {list(DATASETS)}")
    p.add_argument("--wl-min", type=float, default=WL_MIN, help="lowest wavelength kept (E11: 400 for XDS)")
    args, _ = p.parse_known_args()                                # Jupyter adds its own arguments
    if args.check:
        check(args.check, args.wl_min)
    else:
        p.print_help()
