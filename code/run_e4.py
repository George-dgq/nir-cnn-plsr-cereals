#!/usr/bin/env python3
"""
run_e4.py
=========
Architecture factorial (experiment E4): kernel width {5, 11, 21} x number of filters {1, 4, 16} x number
of convolutional layers {1, 2, 3} = 27 configurations (cnn_models.factorial_configs), on wheat protein
and barley protein (NIRS5000) with raw and preprocessed spectra, five seeds, inner fits only. Every
configuration screens its own preprocessing (one seed). The rows are named E4_k<k>_f<f>_L<L>; results go to
results/E4/.

    python code/run_e4.py                      # everything in one process
    python code/run_e4.py --part 1/3           # configurations 1, 4, 7, ... of 27 (for parallel processes)
    python code/run_e4.py --datasets wheat_protein_nirs --splits r0_f0 --configs k11_f1_L1    # = CNN-Baseline
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc
import cnn_models as cm
import cnn_train as ct
import run_cnn as rc

EXPERIMENT = "E4"
OUT = "E4"
DATASETS = ["wheat_protein_nirs", "barley_protein_nirs"]
SCREEN_SEEDS = [42]                              # one screening run per preprocessing
CONFIGS = cm.factorial_configs()                 # {'k5_f1_L1': config, ...} - 27 of them
NAMES = {cid: f"{EXPERIMENT}_{cid}" for cid in CONFIGS}


def run(datasets=None, splits=None, configs=None, conditions=None, out=OUT, part=None, quick=False,
        deterministic=True):
    datasets = datasets or DATASETS
    conditions = conditions or list(cc.CONDITIONS)
    ids = [c for c in CONFIGS if not configs or c in configs]
    if part:
        i, n = (int(v) for v in part.split("/"))
        ids = [c for j, c in enumerate(ids) if j % n == i - 1]
    if quick:
        out = "_quick_e4"
    out_dir = Path(out) if Path(out).is_absolute() else cc.RESULTS_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = ct.setup_device(deterministic)
    B = rc.budgets(quick)
    seeds = rc.QUICK["seeds"] if quick else rc.FINAL_SEEDS
    screen_seeds = rc.QUICK["screen_seeds"] if quick else SCREEN_SEEDS
    for name in NAMES.values():                                  # fixed-name check of csbj_common: no warnings;
        if name not in cc.MODEL_NAMES:                           # run_cnn's key maker needs the experiment label
            cc.MODEL_NAMES.append(name)
        rc.EXPERIMENT_OF[name] = EXPERIMENT
    cc.write_run_config(out_dir, "run_e4", dict(
        experiment=EXPERIMENT, datasets=datasets, splits=splits or "all", configs=ids, conditions=conditions,
        out=str(out_dir), part=part, quick=quick, levels=cm.E4_LEVELS, base=cm.BASELINE_CONFIG, final_seeds=seeds,
        screen_seeds=screen_seeds, budgets=B, refit=False, device=str(device), variant=cc.configure()))
    cc.log(f"start: {len(ids)} configurations {ids}, datasets {datasets}, out {out_dir.name}"
           + (" (QUICK)" if quick else ""), "run_e4")
    for key in datasets:
        ds = cc.load_dataset(key)
        rowwise = cc.rowwise_preprocessings(ds.X)
        for sp in cc.iter_splits(ds):
            if splits and sp.tag not in splits:
                continue
            for cid in ids:
                name = NAMES[cid]
                k, f, L = (int(v[1:]) for v in cid.split("_"))
                config = dict(CONFIGS[cid], config_id=cid, kernel=k, filters_per_layer=f)
                for condition in conditions:
                    if condition == "raw":
                        prep, secs = "none", 0.0
                    else:
                        sel = rc.load_selected(out_dir, name, ds, sp, condition)
                        if sel is None:
                            prep, scores, secs = rc.screen_preprocessing(out_dir, name, ds, sp, rowwise, condition, config,
                                                                         screen_seeds, B["screen"], device, "run_e4")
                            sel = rc.save_selected(out_dir, name, ds, sp, condition,
                                                   {"prep": prep, "screen_scores": scores, "select_seconds": secs})
                        prep, secs = sel["prep"], sel["select_seconds"]
                    rc.final_fits(out_dir, name, ds, sp, rowwise, condition, prep, config, seeds, B["final"], device,
                                  secs, refit=False, log_name="run_e4", experiment=EXPERIMENT)
    cc.log(f"done: {out_dir}", "run_e4")
    print(f"\nresults in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E4 factorial (kernel x filters x conv layers).")
    p.add_argument("--datasets", nargs="*", default=None, help=f"default: {DATASETS}")
    p.add_argument("--splits", nargs="*", default=None, help="split tags such as r0_f0; default: all")
    p.add_argument("--configs", nargs="*", default=None, choices=list(CONFIGS), help="config ids; default: all 27")
    p.add_argument("--conditions", nargs="*", default=None, choices=list(cc.CONDITIONS))
    p.add_argument("--part", default=None, help="i/n: configuration i, i+n, ... of the list (parallel processes)")
    p.add_argument("--out", default=OUT)
    p.add_argument("--no-deterministic", action="store_true")
    p.add_argument("--quick", action="store_true", help="tiny budgets, results in results/_quick_e4/")
    cc.add_variant_args(p)
    args, _ = p.parse_known_args()
    cc.apply_variant_args(args)
    run(args.datasets, args.splits, args.configs, args.conditions, args.out, args.part, args.quick,
        not args.no_deterministic)
