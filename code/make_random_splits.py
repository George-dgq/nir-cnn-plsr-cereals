#!/usr/bin/env python3
"""
make_random_splits.py
=====================
Random splits for the sensitivity analysis on the validation design (experiment E12): the same samples as
in the year-grouped splits, but with outer folds formed at random - grouped by physical sample and
stratified on the reference value (NIRS5000 files: 5-fold x 2 repeats; XDS files: 5-fold x 1). The files
are written to results/splits_random/ in the format of make_outer_splits.py, checked, and listed in a
manifest with checksums.

    python code/make_random_splits.py
    python code/make_random_splits.py --force      # overwrite an existing folder

The model scripts use these splits with --splits-dir splits_random.
"""

import sys
import shutil
import argparse
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc
import make_outer_splits as ms
import freeze_splits as fs

OUT = cc.RESULTS_DIR / "splits_random"
REPEATS = {"xds": 1, "nirs": 2}


def main(force=False, datasets=None):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, d in cc.DATASETS.items():
        if datasets and key not in datasets:
            continue
        folder = OUT / d["split_tag"]
        if folder.is_dir() and not force:
            print(f"{key}: {folder.name} exists - kept (--force overwrites)")
        else:
            if folder.is_dir():
                shutil.rmtree(folder)
            n_rep = REPEATS["xds"] if key.endswith("_xds") else REPEATS["nirs"]
            print(f"\n=== {key}: random (physical-sample-grouped) splits, 5-fold x {n_rep} ===")
            ms.make_splits(str(cc.DATA_DIR / d["csv"]), d["target"], str(OUT), tag=d["split_tag"], group_by="ID",
                           n_folds=5, n_repeats=n_rep, seed=cc.MASTER_SEED, merge_years="")
            fs._write_manifest(folder)
        # check: readable by the model scripts, no overlap, sizes
        cc.configure(splits_dir=OUT)
        ds = cc.load_dataset(key)
        splits = cc.iter_splits(ds)
        S = pd.read_csv(folder / "split_summary.csv")
        years_mixed = all(len(set(ds.year_group[sp.test]) & set(ds.year_group[sp.outer_train])) > 0 for sp in splits)
        rows.append(dict(dataset=ds.name, splits=len(splits), n_train_med=int(S.n_train.median()), n_val_med=int(S.n_val.median()),
                         n_test_med=int(S.n_test.median()), group_by=ds.settings.get("group_by"),
                         test_years_shared_with_training=years_mixed, scheme=splits[0].scheme))
    cc.configure(splits_dir=cc.RESULTS_DIR / "splits")           # back to the frozen year-grouped splits
    T = pd.DataFrame(rows)
    print("\n" + T.to_string(index=False))
    assert T.test_years_shared_with_training.all(), "a random split with no year shared between test and training?"
    print(f"\nrandom splits in {OUT} (manifests written; use --splits-dir splits_random)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Random (physical-sample-grouped) splits for E12.")
    p.add_argument("--force", action="store_true")
    p.add_argument("--datasets", nargs="*", default=None, help="dataset keys; default: all six")
    args, _ = p.parse_known_args()
    main(args.force, args.datasets)
