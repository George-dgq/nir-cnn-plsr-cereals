#!/usr/bin/env python3
"""
run_e6.py
=========
Learning curves (experiment E6): calibration subsets of increasing size (n_cal = 100 ... 2500, and all
samples) are drawn from the outer training part of the five outer folds of the first repeat, as nested
stratified samples, five times; wheat protein and wheat moisture (NIRS5000); PLSR, SVR, CNN-Baseline,
C1-NoConv and CNN-RS (50 candidates per subset, no re-scoring). Inside a subset, whole harvest years are
divided 80/20 into inner-training and inner-validation years. Results go to results/E6/ (the order of the
draws to draws/).

    python code/run_e6.py --models PLSR --fits inner
    python code/run_e6.py --models SVR --fits inner --n-jobs 8
    python code/run_e6.py --models CNN-Baseline C1-NoConv --part 1/2     # one of two parallel processes
    python code/run_e6.py --models CNN-RS --part 1/4
    python code/run_e6.py --status                                       # what is done

--fits (PLSR and SVR; default refit): inner = selected on the inner-validation years of the subset and
fitted on its inner-training years; refit = selected by year-grouped cross-validation inside the subset
and fitted on all of it. The networks always write both.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc
import make_outer_splits as ms
import run_plsr as rp
import run_svr_xgb as rsx

EXPERIMENT = "E6"
OUT = "E6"
DATASETS = ["wheat_protein_nirs", "wheat_moisture_nirs"]
MODELS = ["PLSR", "SVR", "CNN-Baseline", "C1-NoConv", "CNN-RS"]
CNNS = ["CNN-Baseline", "C1-NoConv", "CNN-RS"]
SIZES = [100, 200, 400, 600, 900, 1500, 2500, "all"]
N_DRAWS = 5
REPEAT = 0                                       # the first repeat's five outer folds
RS_TRIALS = 50                                   # CNN-RS candidates per cell (T = 50, no re-scoring)
SCREEN_SEEDS = [42]
VAL_SHARE_FOLDS = 5                              # 80 / 20 by whole years: K = min(5, years), fold 0 = inner-val
QUICK = dict(sizes=[100, 200], draws=2, rs_trials=4)


def label(n_cal, draw):
    return f"{EXPERIMENT}:n{n_cal}:d{draw}"


# =============================================================================
# SECTION A - nested stratified draws
# =============================================================================
def draw_seed(sp, draw):
    return cc.MASTER_SEED + 1000 * sp.repeat + 17 * sp.fold + 1 + 7919 * (draw + 1)


def nested_order(ds, sp, draw, n_bins=4):
    """One random order of the outer training part whose every prefix is stratified by harvest
    year and y quartile (see the docstring). Returns the original row indices in that order."""
    rows = sp.outer_train
    rng = np.random.default_rng(draw_seed(sp, draw))
    y = ds.y[rows]
    q = np.quantile(y, np.linspace(0, 1, n_bins + 1)[1:-1])
    ybin = np.searchsorted(q, y, side="right")
    strata = np.array([f"{int(g)}|{b}" for g, b in zip(ds.year_group[rows], ybin)])
    key = np.empty(len(rows))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        perm = rng.permutation(len(idx))
        u = rng.random()
        key[idx[perm]] = (np.arange(len(idx)) + u) / len(idx)
    return rows[np.argsort(key, kind="stable")]


def load_order(out_dir, ds, sp, draw):
    """The order of one (split, draw), written once to draws/ and read back afterwards."""
    folder = Path(out_dir) / "draws"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{ds.split_dir.name}__{sp.tag}__d{draw}.npz"
    if path.is_file():
        return np.load(path)["order"]
    order = nested_order(ds, sp, draw)
    np.savez(path, order=order, seed=draw_seed(sp, draw), repeat=sp.repeat, fold=sp.fold, draw=draw,
             note="original csv rows of the outer training part; the n_cal samples of a size are the first n_cal")
    return order


def cell_split(ds, sp, order, n_cal, draw):
    """A Split whose outer training part is the n_cal samples, with inner-train / inner-val
    = 80 / 20 by whole years inside them (the test fold is the real one)."""
    rows = np.sort(order if n_cal == "all" else order[:int(n_cal)])
    years = ds.year_group[rows]
    k = min(VAL_SHARE_FOLDS, len(np.unique(years)))
    rng = np.random.default_rng(draw_seed(sp, draw) + 31 + (0 if n_cal == "all" else int(n_cal)))
    fold_of = ms.balanced_random_group_folds(years, k, rng) if k > 1 else np.zeros(len(rows), dtype=int)
    if k == 1:                                                     # one year only: no year to hold out -> random 20 %
        fold_of = (rng.random(len(rows)) < 0.2).astype(int)
        val, train = rows[fold_of == 1], rows[fold_of == 0]
    else:
        val, train = rows[fold_of == 0], rows[fold_of != 0]
    scheme = f"E6 n_cal={n_cal} draw={draw} of {sp.scheme}"
    return cc.Split(sp.repeat, sp.fold, train, val, sp.test, rows, scheme,
                    f"inner-val = {len(np.unique(ds.year_group[val]))} whole years of the n_cal samples", sp.path)


def cell_info(ds, sp, vsp, n_cal, draw):
    return dict(n_cal=int(len(vsp.outer_train)), n_cal_requested=n_cal, draw=draw, n_outer_train=int(len(sp.outer_train)),
                n_years_in_cal=int(len(np.unique(ds.year_group[vsp.outer_train]))), n_inner_train=int(len(vsp.train)),
                n_inner_val=int(len(vsp.val)))


# =============================================================================
# SECTION B - lean writers and selections
# =============================================================================
def sel_path(out_dir, model, ds, sp, condition, n_cal, draw):
    return Path(out_dir) / "selected" / f"{model}__{ds.split_dir.name}__{condition}__{sp.tag}__n{n_cal}_d{draw}.json"


def load_sel(out_dir, model, ds, sp, condition, n_cal, draw):
    p = sel_path(out_dir, model, ds, sp, condition, n_cal, draw)
    return json.loads(p.read_text()) if p.is_file() else None


def save_sel(out_dir, model, ds, sp, condition, n_cal, draw, record):
    p = sel_path(out_dir, model, ds, sp, condition, n_cal, draw)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=1, default=str))
    return record


# =============================================================================
# SECTION C - the models of one cell
# =============================================================================
def run_plsr(out_dir, ds, vsp, rowwise, condition, exp, info, fit="refit"):
    """fit refit: year-grouped CV inside n_cal, then fitted on all n_cal; fit inner: selected on the
    cell's inner-val years, fitted on its inner-train years (run_plsr.inner_protocol)."""
    key = dict(experiment=exp, dataset=ds.name, condition=condition, model="PLSR", fit=fit,
               repeat=vsp.repeat, fold=vsp.fold, seed=None)
    if cc.already_done(out_dir, **key):
        return None
    protocol = rp.refit_protocol if fit == "refit" else rp.inner_protocol
    res = protocol(ds, vsp, rowwise, rp.preps_of(condition))
    m = cc.metrics(ds.y[vsp.test], res["y_pred"])
    res["val_score"] = float(res["curves"][res["prep"]][res["lv"] - 1])
    cc.append_result(out_dir, dict(
        key, **m, n_train=len(vsp.outer_train), n_test=len(vsp.test), val_rmsep=res["val_score"],
        select_seconds=res["select_seconds"], train_seconds=res["train_seconds"], predict_seconds=res["predict_seconds"],
        preprocess_seconds=res["preprocess_seconds"], peak_gpu_mb=np.nan, n_params=np.nan, prep=res["prep"],
        config=dict(res["config"], **info), best_epoch=np.nan, n_channels=ds.n_channels, scheme=vsp.scheme))
    return m


def run_svr(out_dir, ds, vsp, rowwise, condition, exp, info, n_jobs, quick, fit="refit"):
    """As run_plsr: fit refit = CV inside n_cal + fit on all n_cal; fit inner = inner-val selection, inner-train fit."""
    key = dict(experiment=exp, dataset=ds.name, condition=condition, model="SVR", fit=fit,
               repeat=vsp.repeat, fold=vsp.fold, seed=None)
    if cc.already_done(out_dir, **key):
        return None
    res = rsx.run_one(ds, vsp, rowwise, "SVR", condition, fit, "cpu", n_jobs, quick)
    m = cc.metrics(ds.y[vsp.test], res["y_pred"])
    cc.append_result(out_dir, dict(
        key, **m, n_train=len(vsp.outer_train), n_test=len(vsp.test), val_rmsep=res["val_score"],
        select_seconds=res["select_seconds"], train_seconds=res["train_seconds"], predict_seconds=res["predict_seconds"],
        preprocess_seconds=res["preprocess_seconds"], peak_gpu_mb=np.nan, n_params=np.nan, prep=res["prep"],
        config=dict(res["config"], **info), best_epoch=np.nan, n_channels=ds.n_channels, scheme=vsp.scheme))
    return m


def screen_prep(out_dir, model, ds, vsp, rowwise, condition, config, exp, budget, device, seeds):
    """12 preprocessings x seeds x 1/3 epochs on the cell's inner-val (lean: scores only)."""
    import run_cnn as rc
    import cnn_train as ct
    epochs, patience = budget
    make = rc.factory(model, ds.n_channels, config)
    tcfg = rc.train_cfg(model, config)
    t0, scores, rows = time.perf_counter(), {}, []
    for prep in cc.PREPROCESSINGS:
        Z_tr, Z_va, _, _ = rc.inputs_inner(ds, vsp, rowwise, prep)
        vals = []
        for seed in seeds:
            res = ct.train_inner(make, Z_tr, ds.y[vsp.train], Z_va, ds.y[vsp.val], tcfg, seed, epochs, patience,
                                 device, **rc.train_kwargs(model))
            vals.append(res["val_rmsep"])
            rows.append(dict(experiment=exp, dataset=ds.name, condition=condition, model=model, fit="inner",
                             repeat=vsp.repeat, fold=vsp.fold, seed=seed, stage="prep_screen",
                             candidate={"prep": prep, "best_epoch": res["best_epoch"]}, score=res["val_rmsep"],
                             score_type="inner_val_rmsep", selected=0))
        scores[prep] = rc._finite_mean(vals)
    chosen = min(scores, key=scores.get)
    for r in rows:
        r["selected"] = int(r["candidate"]["prep"] == chosen)
    cc.append_selection(out_dir, rows)
    return chosen, scores, time.perf_counter() - t0


def search_rs(out_dir, ds, vsp, rowwise, exp, n_trials, budget, device, seed_offset):
    """T candidates, one seed each, scored on the cell's inner-val; the best wins (no re-scoring)."""
    import run_cnn as rc
    import cnn_models as cm
    import cnn_train as ct
    cands = cm.rs_candidates(rc.search_seed(vsp) + seed_offset, n_trials)
    Z_tr, Z_va, _, _ = rc.inputs_inner(ds, vsp, rowwise, "none")
    ep, pat = budget
    t0, rows, scores = time.perf_counter(), [], {}
    for i, cfg in enumerate(cands):
        try:
            res = ct.train_inner(rc.factory("CNN-RS", ds.n_channels, cfg), Z_tr, ds.y[vsp.train], Z_va, ds.y[vsp.val],
                                 cfg, rc.RS_TRIAL_SEED, ep, pat, device)
            score, be, npar = res["val_rmsep"], res["best_epoch"], res["n_params"]
        except Exception as err:
            score, be, npar = float("nan"), 0, 0
            cc.log(f"{ds.name} {vsp.tag} {exp} CNN-RS trial {i} FAILED: {str(err)[:80]}", "run_e6")
        scores[i] = score
        rows.append(dict(experiment=exp, dataset=ds.name, condition="raw", model="CNN-RS", fit="inner",
                         repeat=vsp.repeat, fold=vsp.fold, seed=rc.RS_TRIAL_SEED, stage="rs_candidate",
                         candidate={"trial": i, "prep": "none", "best_epoch": be, "n_params": npar, **cfg},
                         score=score, score_type="inner_val_rmsep", selected=0))
    valid = [(v, i) for i, v in scores.items() if np.isfinite(v)]
    if not valid:
        raise RuntimeError(f"{ds.name} {vsp.tag} {exp}: no CNN-RS candidate trained successfully")
    best = min(valid)[1]
    for r in rows:
        r["selected"] = int(r["candidate"]["trial"] == best)
    cc.append_selection(out_dir, rows)
    return cands[best], best, scores[best], time.perf_counter() - t0


def run_cnn_models(out_dir, models, ds, sp, vsp, rowwise, exp, info, n_cal, draw, device, B, seeds, screen_seeds,
                   rs_trials):
    import run_cnn as rc
    import cnn_models as cm
    for condition in cc.CONDITIONS:
        base_prep, base_secs = "none", 0.0
        if "CNN-Baseline" in models or "C1-NoConv" in models:
            if condition == "preprocessed":
                sel = load_sel(out_dir, "CNN-Baseline", ds, sp, condition, n_cal, draw)
                if sel is None:
                    prep, scores, secs = screen_prep(out_dir, "CNN-Baseline", ds, vsp, rowwise, condition,
                                                     cm.baseline_config(), exp, B["screen"], device, screen_seeds)
                    sel = save_sel(out_dir, "CNN-Baseline", ds, sp, condition, n_cal, draw,
                                   {"prep": prep, "screen_scores": scores, "select_seconds": secs})
                base_prep, base_secs = sel["prep"], sel["select_seconds"]
        if "CNN-Baseline" in models:
            rc.final_fits(out_dir, "CNN-Baseline", ds, vsp, rowwise, condition, base_prep, dict(cm.baseline_config(), **info),
                          seeds, B["final"], device, base_secs, refit=True, log_name="run_e6", experiment=exp, lean=True)
        if "C1-NoConv" in models:
            cfg = dict(cm.control_configs(ds.n_channels)["C1-NoConv"], **info)
            rc.final_fits(out_dir, "C1-NoConv", ds, vsp, rowwise, condition, base_prep, cfg, seeds, B["final"], device,
                          0.0, refit=True, log_name="run_e6", experiment=exp, lean=True)
        if "CNN-RS" in models:
            sel_raw = load_sel(out_dir, "CNN-RS", ds, sp, "raw", n_cal, draw)
            if sel_raw is None:
                cfg, trial, score, secs = search_rs(out_dir, ds, vsp, rowwise, exp, rs_trials, B["search"], device,
                                                    100003 * (draw + 1) + (0 if n_cal == "all" else int(n_cal)))
                sel_raw = save_sel(out_dir, "CNN-RS", ds, sp, "raw", n_cal, draw,
                                   {"prep": "none", "config": cfg, "trial": trial, "score": score, "select_seconds": secs})
            if condition == "raw":
                prep, secs = "none", sel_raw["select_seconds"]
            else:
                sel = load_sel(out_dir, "CNN-RS", ds, sp, condition, n_cal, draw)
                if sel is None:
                    prep, scores, secs = screen_prep(out_dir, "CNN-RS", ds, vsp, rowwise, condition, sel_raw["config"],
                                                     exp, B["screen"], device, screen_seeds)
                    sel = save_sel(out_dir, "CNN-RS", ds, sp, condition, n_cal, draw,
                                   {"prep": prep, "screen_scores": scores, "select_seconds": secs + sel_raw["select_seconds"]})
                prep, secs = sel["prep"], sel["select_seconds"]
            cfg = dict(sel_raw["config"], trial=sel_raw["trial"], **info)
            rc.final_fits(out_dir, "CNN-RS", ds, vsp, rowwise, condition, prep, cfg, seeds, B["final"], device, secs,
                          refit=True, log_name="run_e6", experiment=exp, lean=True)


# =============================================================================
# SECTION D - main loop and status
# =============================================================================
def cells(datasets, sizes, n_draws, splits=None):
    out = []
    for key in datasets:
        for tag in (splits or [f"r{REPEAT}_f{f}" for f in range(5)]):
            for n_cal in sizes:
                for d in range(1 if n_cal == "all" else n_draws):
                    out.append((key, tag, n_cal, d))
    return out


def run(models=None, datasets=None, splits=None, sizes=None, n_draws=N_DRAWS, out=OUT, part=None, n_jobs=-1,
        quick=False, deterministic=True, rs_trials=RS_TRIALS, fits=("refit",)):
    models = models or MODELS
    fits = list(fits or ("refit",))
    datasets = datasets or DATASETS
    sizes = sizes or SIZES
    if quick:
        out, sizes, n_draws, rs_trials = "_quick_e6", QUICK["sizes"], QUICK["draws"], QUICK["rs_trials"]
    out_dir = Path(out) if Path(out).is_absolute() else cc.RESULTS_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = os.cpu_count() if n_jobs in (-1, None) else n_jobs
    todo = cells(datasets, sizes, n_draws, splits)
    if part:
        i, n = (int(v) for v in part.split("/"))
        todo = [c for j, c in enumerate(todo) if j % n == i - 1]
    need_torch = any(m in CNNS for m in models)
    device, B, seeds, screen_seeds = None, None, None, None
    if need_torch:
        import run_cnn as rc
        import cnn_train as ct
        device = ct.setup_device(deterministic)
        B = rc.budgets(quick)
        seeds = rc.QUICK["seeds"] if quick else rc.FINAL_SEEDS
        screen_seeds = rc.QUICK["screen_seeds"] if quick else SCREEN_SEEDS
    cc.write_run_config(out_dir, "run_e6", dict(
        experiment=EXPERIMENT, models=models, datasets=datasets, splits=splits or f"repeat {REPEAT}, 5 folds",
        sizes=sizes, draws=n_draws, part=part, out=str(out_dir), rs_trials=rs_trials, screen_seeds=screen_seeds,
        final_seeds=seeds, budgets=B, lean=True, nested_draws="stratified by year x y-quartile, prefixes",
        inner_val="80/20 by whole years inside n_cal", quick=quick, variant=cc.configure(), device=str(device),
        deterministic_fits=fits))
    cc.log(f"start: models {models}, fits of PLSR / SVR {fits}, {len(todo)} cells, out {out_dir.name}"
           + (" (QUICK)" if quick else ""), "run_e6")
    loaded = {}
    for key, tag, n_cal, draw in todo:
        if key not in loaded:
            ds = cc.load_dataset(key)
            loaded[key] = (ds, cc.rowwise_preprocessings(ds.X), {s.tag: s for s in cc.iter_splits(ds)})
        ds, rowwise, by_tag = loaded[key]
        sp = by_tag[tag]
        order = load_order(out_dir, ds, sp, draw)
        vsp = cell_split(ds, sp, order, n_cal, draw)
        exp = label(n_cal, draw)
        info = cell_info(ds, sp, vsp, n_cal, draw)
        t0 = time.perf_counter()
        for condition in cc.CONDITIONS:
            for fit in fits:
                if "PLSR" in models:
                    run_plsr(out_dir, ds, vsp, rowwise, condition, exp, info, fit)
                if "SVR" in models:
                    run_svr(out_dir, ds, vsp, rowwise, condition, exp, info, n_jobs, quick, fit)
        if need_torch:
            run_cnn_models(out_dir, [m for m in models if m in CNNS], ds, sp, vsp, rowwise, exp, info, n_cal, draw,
                           device, B, seeds, screen_seeds, rs_trials)
        cc.log(f"{ds.name} {tag} n_cal {info['n_cal']} draw {draw}: done ({info['n_years_in_cal']} years, inner-val "
               f"{info['n_inner_val']} rows; {time.perf_counter() - t0:.0f} s)", "run_e6")
    cc.log(f"done: {out_dir}", "run_e6")
    print(f"\nresults in {out_dir}")


def status(out=OUT):
    out_dir = Path(out) if Path(out).is_absolute() else cc.RESULTS_DIR / out
    path = out_dir / "results_long.csv"
    if not path.is_file():
        print(f"no results yet: {path}")
        return
    R = pd.read_csv(path)
    R = R[R.experiment.astype(str).str.startswith(EXPERIMENT + ":")].copy()
    R["n_cal"] = [e.split(":")[1][1:] for e in R.experiment]
    R["draw"] = [int(e.split(":")[2][1:]) for e in R.experiment]
    per_cell = {"PLSR": 2, "SVR": 2, "CNN-Baseline": 10, "C1-NoConv": 10, "CNN-RS": 10}    # per fit: conditions x seeds
    rows = []
    for (ds, m, fit, n), g in R.groupby(["dataset", "model", "fit", "n_cal"], sort=False):
        draws = 1 if n == "all" else N_DRAWS
        expected = 5 * draws * per_cell.get(m, 10)
        rows.append(dict(dataset=ds, model=m, fit=fit, n_cal=n, rows=f"{len(g)}/{expected}",
                         cells_done=f"{g.groupby(['fold', 'draw']).size().ge(per_cell.get(m, 10)).sum()}/{5 * draws}",
                         mean_rmsep=round(float(g.rmsep.mean()), 3)))
    T = pd.DataFrame(rows)
    T["_n"] = [10 ** 9 if v == "all" else int(v) for v in T.n_cal]
    print(T.sort_values(["dataset", "model", "fit", "_n"]).drop(columns="_n").to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E6 learning curves.")
    p.add_argument("--models", nargs="*", default=None, choices=MODELS, help="default: all five")
    p.add_argument("--datasets", nargs="*", default=None, help=f"default: {DATASETS}")
    p.add_argument("--splits", nargs="*", default=None, help="default: the five folds of repeat 0")
    p.add_argument("--sizes", nargs="*", default=None, help=f"default: {SIZES}")
    p.add_argument("--draws", type=int, default=N_DRAWS)
    p.add_argument("--rs-trials", type=int, default=RS_TRIALS)
    p.add_argument("--part", default=None, help="i/n: every n-th cell starting at i (parallel processes)")
    p.add_argument("--n-jobs", type=int, default=-1, help="SVR grid workers")
    p.add_argument("--out", default=OUT)
    p.add_argument("--status", action="store_true")
    p.add_argument("--no-deterministic", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--fits", nargs="*", default=["refit"], choices=["refit", "inner"],
                   help="fits of PLSR and SVR (default refit; the networks always write both)")
    cc.add_variant_args(p)
    args, _ = p.parse_known_args()
    cc.apply_variant_args(args)
    if args.status:
        status(args.out)
    else:
        sizes = [v if v == "all" else int(v) for v in args.sizes] if args.sizes else None
        run(args.models, args.datasets, args.splits, sizes, args.draws, args.out, args.part, args.n_jobs, args.quick,
            not args.no_deterministic, args.rs_trials, args.fits)
