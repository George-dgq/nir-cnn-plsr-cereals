#!/usr/bin/env python3
"""
freeze_splits.py
================
Generates the outer splits of the six datasets once, freezes them, and verifies them later.

    python code/freeze_splits.py --generate    # 1. make_outer_splits.py for the six files (master seed 42; the
                                               #    two XDS files with --merge-years 2014:2015), then a check of
                                               #    every dataset against the expected numbers (SECTION A)
    python code/freeze_splits.py --freeze      # 2. manifests with checksums, results/splits/FREEZE.json,
                                               #    files set read-only, a zip archive
    python code/freeze_splits.py --verify      # any time later: are the split files still the frozen ones?

FREEZE.json records the date, the checksums of the scripts and data files that produced the splits, the
settings of every dataset and a fingerprint of all split files. Every model script reads the frozen files;
none of them creates or changes a split.
"""

import os
import sys
import json
import stat
import zipfile
import hashlib
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc               # paths, dataset registry, checks of the split files
import make_outer_splits as ms         # the generator (unchanged project script)

# =============================================================================
# SECTION A - what the frozen splits must look like (Table 1 of the paper)
# =============================================================================
#   n         rows with a reference value (no row of any file is dropped)
#   years     harvest-year GROUPS after merging (XDS: 2014 merged into 2015 -> 5)
#   n_splits  outer splits: year-grouped 5-fold x 2 repeats = 10, leave-one-year-out = 5
EXPECTED = {
    "wheat_protein_nirs":   dict(n=5046, years=24, n_splits=10, merge_years=""),
    "wheat_moisture_nirs":  dict(n=3305, years=24, n_splits=10, merge_years=""),
    "barley_protein_nirs":  dict(n=2096, years=24, n_splits=10, merge_years=""),
    "barley_moisture_nirs": dict(n=985,  years=21, n_splits=10, merge_years=""),
    "wheat_protein_xds":    dict(n=500,  years=5,  n_splits=5,  merge_years="2014:2015"),
    "wheat_moisture_xds":   dict(n=500,  years=5,  n_splits=5,  merge_years="2014:2015"),
}
# settings every dataset must have been generated with (the defaults of make_outer_splits.py)
REQUIRED_SETTINGS = dict(group_by="Year", n_folds=5, n_repeats=2, val_frac=0.2, seed=42,
                         loyo_max_years=10, missing_year="drop", n_rows_dropped_no_year=0)
MANIFEST = "MANIFEST.sha256"
FREEZE_FILE = "FREEZE.json"
CODE_FILES = ["make_outer_splits.py", "freeze_splits.py", "csbj_common.py"]   # archived with the splits


# =============================================================================
# SECTION B - checks of one dataset folder
# =============================================================================
def check_dataset(key, allow_mismatch=False):
    """
    Reads split_settings.json, split_summary.csv, split_membership.csv and audit.md of one
    dataset, runs the structural checks of csbj_common (no overlap, test years absent from
    the training part, reference values present) and compares with EXPECTED.
    Returns a summary dict; raises if something does not match (unless allow_mismatch).
    """
    d, exp = cc.DATASETS[key], EXPECTED[key]
    folder = cc.SPLITS_DIR / d["split_tag"]
    settings = json.loads((folder / "split_settings.json").read_text())
    problems = []
    for k, v in REQUIRED_SETTINGS.items():
        if settings.get(k) != v:
            problems.append(f"setting {k} = {settings.get(k)!r}, expected {v!r}")
    if (settings.get("merge_years") or "") != exp["merge_years"]:
        problems.append(f"merge_years = {settings.get('merge_years')!r}, expected {exp['merge_years']!r}")

    ds = cc.load_dataset(key, verify=False)              # structural checks of every split file
    splits = cc.iter_splits(ds)
    summary = pd.read_csv(folder / "split_summary.csv")
    membership = pd.read_csv(folder / "split_membership.csv")
    n = int((membership.split == summary.split.iloc[0]).sum())      # every row appears once per split
    n_years = int(settings["n_years"])
    if n != exp["n"]:
        problems.append(f"{n} samples with a {d['target']} value, expected {exp['n']}")
    if n_years != exp["years"]:
        problems.append(f"{n_years} harvest-year groups, expected {exp['years']}")
    if len(splits) != exp["n_splits"] or len(summary) != exp["n_splits"]:
        problems.append(f"{len(splits)} split files / {len(summary)} summary rows, expected {exp['n_splits']}")
    # each sample must be in exactly one test fold per repeat (make_outer_splits asserts this too)
    for r, g in membership[membership.role == "test"].groupby(membership.split.str.extract(r"split_r(\d+)_")[0]):
        counts = g.orig_row.value_counts()
        if len(counts) != n or (counts != 1).any():
            problems.append(f"repeat {r}: not every sample is tested exactly once")
    warnings_found = [line.strip() for line in (folder / "audit.md").read_text(encoding="utf-8").splitlines()
                      if "WARNING" in line]
    row = dict(dataset=ds.name, folder=folder.name, n=n, year_groups=n_years, splits=len(splits),
               outer_scheme=settings.get("outer_scheme", ""), inner=", ".join(sorted(summary.inner_scheme.unique())),
               n_train_med=int(summary.n_train.median()), n_val_med=int(summary.n_val.median()),
               n_test_med=int(summary.n_test.median()), test_years=" | ".join(summary.test_years.astype(str)),
               audit_warnings=len(warnings_found), problems="; ".join(problems))
    for w in warnings_found:
        print(f"  audit.md of {folder.name}: {w}")
    if problems:
        msg = f"{key} ({folder.name}): " + "; ".join(problems)
        if not allow_mismatch:
            raise ValueError(msg + "\nCheck data/ and the generation settings; use --allow-mismatch only "
                             "if the difference is understood and documented.")
        print("  MISMATCH (allowed): " + msg)
    return row


def print_summary(rows):
    cols = ["dataset", "folder", "n", "year_groups", "splits", "outer_scheme", "n_train_med", "n_val_med",
            "n_test_med", "audit_warnings", "problems"]
    print("\n" + pd.DataFrame(rows)[cols].to_string(index=False))
    print("\ntest years per split:")
    for r in rows:
        print(f"  {r['dataset']}: {r['test_years']}")


# =============================================================================
# SECTION C - generate
# =============================================================================
def generate(force=False, allow_mismatch=False):
    rows = []
    for key, d in cc.DATASETS.items():
        exp = EXPECTED[key]
        csv_path = cc.DATA_DIR / d["csv"]
        if not csv_path.is_file():
            present = sorted(p.name for p in cc.DATA_DIR.glob("*.csv")) if cc.DATA_DIR.is_dir() else []
            raise FileNotFoundError(f"{csv_path} not found. csv files in {cc.DATA_DIR}: {present or 'none'}. "
                                    "Copy all six files into data/ (exact names in csbj_common.DATASETS).")
        folder = cc.SPLITS_DIR / d["split_tag"]
        if (folder / MANIFEST).is_file():
            print(f"\n=== {key}: already FROZEN in {folder.name} - left untouched ===")
        elif folder.is_dir() and any(folder.glob("split_r*_f*.npz")) and not force:
            print(f"\n=== {key}: split files already exist in {folder.name} - kept (--force regenerates) ===")
        else:
            print(f"\n=== {key}: generating splits from {d['csv']} ===")
            ms.make_splits(str(csv_path), d["target"], str(cc.SPLITS_DIR), merge_years=exp["merge_years"])
        print(f"--- checking {folder.name} ---")
        rows.append(check_dataset(key, allow_mismatch))
    print_summary(rows)
    print("\nAll six datasets generated and checked. Read the audit warnings above (if any) and the "
          "audit.md files; then run:  %run ../code/freeze_splits.py --freeze")
    return rows


# =============================================================================
# SECTION D - freeze
# =============================================================================
def _write_manifest(folder):
    """MANIFEST.sha256 in the standard 'checksum  path' format (sha256sum -c MANIFEST.sha256 works)."""
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != MANIFEST)
    lines = [f"{cc.sha256_of(p)}  {p.relative_to(folder).as_posix()}" for p in files]
    (folder / MANIFEST).write_text("\n".join(lines) + "\n")
    return lines


def _set_read_only(root):
    for p in sorted(root.rglob("*"), reverse=True):
        p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH if p.is_file()
                else stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    root.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def freeze(allow_mismatch=False):
    if (cc.SPLITS_DIR / FREEZE_FILE).is_file():
        info = json.loads((cc.SPLITS_DIR / FREEZE_FILE).read_text())
        print(f"Already frozen on {info['frozen_at']} (fingerprint {info['fingerprint']}). "
              "Running --verify instead.")
        return verify()
    rows = []
    for key in cc.DATASETS:                                   # the gate: nothing is frozen unless everything checks out
        folder = cc.SPLITS_DIR / cc.DATASETS[key]["split_tag"]
        if not any(folder.glob("split_r*_f*.npz")) if folder.is_dir() else True:
            raise FileNotFoundError(f"{key}: no split files in {folder}. Run --generate first.")
        rows.append(check_dataset(key, allow_mismatch))
    print_summary(rows)

    code_dir = Path(__file__).resolve().parent
    stamp = datetime.now()
    manifests = {}
    for key in cc.DATASETS:
        folder = cc.SPLITS_DIR / cc.DATASETS[key]["split_tag"]
        manifests[folder.name] = _write_manifest(folder)
    fingerprint = hashlib.sha256("\n".join("\n".join(manifests[k]) for k in sorted(manifests)).encode()).hexdigest()[:12]
    info = {
        "frozen_at": stamp.isoformat(timespec="seconds"), "fingerprint": fingerprint,
        "generator": {f: {"sha256": cc.sha256_of(code_dir / f), "bytes": (code_dir / f).stat().st_size}
                      for f in CODE_FILES if (code_dir / f).is_file()},
        "data_files": {cc.DATASETS[k]["csv"]: {"sha256": cc.sha256_of(cc.DATA_DIR / cc.DATASETS[k]["csv"]),
                                               "bytes": (cc.DATA_DIR / cc.DATASETS[k]["csv"]).stat().st_size}
                       for k in cc.DATASETS},
        "datasets": {k: {"folder": cc.DATASETS[k]["split_tag"], "expected": EXPECTED[k],
                         "settings": json.loads((cc.SPLITS_DIR / cc.DATASETS[k]["split_tag"] / "split_settings.json").read_text()),
                         "n_files": len(manifests[cc.DATASETS[k]["split_tag"]])} for k in cc.DATASETS},
        "summary": rows, "environment": cc.environment_info(),
    }
    (cc.SPLITS_DIR / FREEZE_FILE).write_text(json.dumps(info, indent=2, default=str))

    # zip archive: the whole splits folder plus the code that made it (deposit with the paper)
    zip_path = cc.RESULTS_DIR / f"splits_frozen_{stamp.strftime('%Y-%m-%d')}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(cc.SPLITS_DIR.rglob("*")):
            if p.is_file():
                z.write(p, Path("splits") / p.relative_to(cc.SPLITS_DIR))
        for f in CODE_FILES:
            if (code_dir / f).is_file():
                z.write(code_dir / f, Path("code") / f)
    _set_read_only(cc.SPLITS_DIR)                             # last: nothing can be written after this

    print(f"\nFROZEN at {info['frozen_at']}  fingerprint {fingerprint}")
    print(f"  manifests   : results/splits/<dataset>/{MANIFEST} ({sum(len(v) for v in manifests.values())} files)")
    print(f"  record      : results/splits/{FREEZE_FILE}")
    print(f"  permissions : read-only (files 444, folders 555)")
    print(f"  archive     : {zip_path}  ({zip_path.stat().st_size / 2**20:.1f} MB) - copy it to a second place")
    print("Keep the date and the fingerprint with the records of the study.")
    return info


# =============================================================================
# SECTION E - verify
# =============================================================================
def verify():
    """Recomputes every checksum and compares the generator and data files with FREEZE.json."""
    freeze_path = cc.SPLITS_DIR / FREEZE_FILE
    if not freeze_path.is_file():
        raise FileNotFoundError(f"{freeze_path} not found: the splits are not frozen yet (run --freeze).")
    info = json.loads(freeze_path.read_text())
    print(f"frozen at {info['frozen_at']}, fingerprint {info['fingerprint']}")
    ok = True
    for key in cc.DATASETS:
        folder = cc.SPLITS_DIR / cc.DATASETS[key]["split_tag"]
        try:
            cc.verify_manifest(folder)
            print(f"  {folder.name:32s} OK ({info['datasets'][key]['n_files']} files unchanged)")
        except (ValueError, FileNotFoundError) as err:
            ok = False
            print(f"  {folder.name:32s} FAILED: {err}")
    code_dir = Path(__file__).resolve().parent
    for f, rec in info["generator"].items():
        p = code_dir / f
        state = "unchanged" if p.is_file() and cc.sha256_of(p) == rec["sha256"] else "CHANGED since the freeze"
        print(f"  code/{f:24s} {state}")
    for f, rec in info["data_files"].items():
        p = cc.DATA_DIR / f
        state = "unchanged" if p.is_file() and cc.sha256_of(p) == rec["sha256"] else "CHANGED or missing"
        if state != "unchanged":
            ok = False
        print(f"  data/{f:48s} {state}")
    print("verify: " + ("all frozen files are intact" if ok else "PROBLEMS FOUND (see above)"))
    if not ok:
        raise ValueError("frozen split files or data files changed - do not run experiments on them")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate, check and freeze the split files of the benchmark.")
    p.add_argument("--generate", action="store_true", help="make the splits of all six datasets and check them")
    p.add_argument("--freeze", action="store_true", help="write manifests + FREEZE.json, make read-only, zip")
    p.add_argument("--verify", action="store_true", help="recompute all checksums")
    p.add_argument("--force", action="store_true", help="with --generate: regenerate folders that already exist (not frozen ones)")
    p.add_argument("--allow-mismatch", action="store_true", help="continue although a count differs from EXPECTED")
    args, _ = p.parse_known_args()                                # Jupyter adds its own arguments
    if args.generate:
        generate(args.force, args.allow_mismatch)
    elif args.freeze:
        freeze(args.allow_mismatch)
    elif args.verify:
        verify()
    else:
        p.print_help()
