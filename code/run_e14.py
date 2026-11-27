#!/usr/bin/env python3
"""
run_e14.py
==========
Sensitivity analysis E14 for the networks. In the main comparison (run_cnn.py) every selection of a network is
made on the one set of inner-validation years of an outer split. Here CNN-Baseline, CNN-RS and DeepSpectra
make the same selections by year-grouped K-fold cross-validation inside the outer training part, with the
folds of csbj_common.cv_folds (whole harvest years; K = min(5, number of training years)) - the folds that
run_plsr.py and run_svr_xgb.py use for their rows with fit = refit. The outer splits, the candidates, the
seeds and the training budgets are those of run_cnn.py.

    python code/run_e14.py --models CNN-Baseline --conditions raw preprocessed
    python code/run_e14.py --models CNN-RS --conditions raw preprocessed --part 1/4
    python code/run_e14.py --models DeepSpectra --conditions raw preprocessed
    python code/run_e14.py --quick --datasets wheat_protein_xds --splits r0_f0 --conditions raw preprocessed

Without options the script runs CNN-Baseline and CNN-RS on raw spectra for the two protein datasets of the
NIRS5000 instrument; --models, --conditions and --datasets (the dataset keys of csbj_common.DATASETS) choose
anything else.

WHAT THE CROSS-VALIDATION SELECTS
    number of epochs   all networks: for every seed, one fit per fold with early stopping on that fold; the
                       number of epochs is the median of the K best epochs
    preprocessing      condition preprocessed: each of the 12 preprocessings is trained with 3 seeds on
                       every fold at the screen budget; the lowest mean RMSEP over seeds and folds wins
    architecture       CNN-RS: the 100 candidates of run_cnn.py (same search seed), each scored by its mean
                       RMSEP over the K folds; the best 5 are re-scored with 3 seeds on every fold at the
                       full budget. Condition preprocessed: the preprocessing is screened with the
                       architecture selected for raw spectra in the same outer split, and the search is
                       then repeated on the chosen preprocessing
    learning rate      DeepSpectra: the values of cnn_models.DEEPSPECTRA_LR_GRID, each trained on every
                       fold with raw spectra (one seed, full budget); the chosen value is also used for
                       the condition preprocessed

For CNN-RS and DeepSpectra the condition preprocessed therefore needs the raw condition of the same outer
split: give both in this order (--conditions raw preprocessed), or run raw first.

ROWS (results/E14/ or --out; the files of the other model scripts, experiment 'E14', the model names of the
main comparison). Every final seed is written as two rows that differ in the column `fit`:

    inner   the model of the fold whose best epoch is closest to the median: trained on the other K - 1
            folds with early stopping, it predicts the outer test years; val_rmsep is the mean RMSEP of
            the K folds
    refit   the selected configuration trained for the median number of epochs on the whole outer
            training part (cnn_train.refit_replay)

selection.csv.gz has every score of the selection (stages cv_epochs, prep_screen, rs_candidate, rs_rescore
and lr_screen; the candidate column names the fold), and selected/ has the stored selections.

Every finished training is recorded, so an interrupted run continues where it stopped. Several processes
may write to the same folder: --part i/n gives a process every n-th (dataset, split) unit, or use
--datasets and --splits; do not start the same command twice. --quick runs tiny budgets into
results/_quick_e14/. run_e14_other.py is the counterpart for PLSR, SVR and XGBoost. The rows of both
scripts are compared with the rows of the main comparison outer split by outer split.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import sys
import time
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc
import cnn_models as cm
import cnn_train as ct
import run_cnn as rc

EXPERIMENT = "E14"
OUT = "E14"
DATASETS = ["wheat_protein_nirs", "barley_protein_nirs"]
MODELS = ["CNN-Baseline", "CNN-RS", "DeepSpectra"]        # the networks the script can run
DEFAULT_MODELS = ["CNN-Baseline", "CNN-RS"]               # the models run without --models
CONDITION = "raw"                                 # the default condition
PREP = "none"
CONDITIONS = ["raw", "preprocessed"]              # 'preprocessed' = the preprocessing is selected by CV too
N_FOLDS = 5                                       # K = min(5, training years), the folds of PLSR / SVR / XGBoost
QUICK = dict(final=(30, 10), search=(10, 5), rs_t=4, rs_top=2, seeds=[42, 43], rescore_seeds=[42, 43])


# =============================================================================
# SECTION A - the CV folds as Split objects
# =============================================================================
def cv_splits(ds, sp, n_folds=N_FOLDS):
    """One Split per CV fold: train = the other folds, val = this fold (whole harvest years),
    test = the real outer test fold, outer_train = the real outer training part."""
    fold_of, k = cc.cv_folds(ds, sp, n_folds)
    out = []
    for j in range(k):
        out.append(cc.Split(sp.repeat, sp.fold, np.sort(sp.outer_train[fold_of != j]), np.sort(sp.outer_train[fold_of == j]),
                            sp.test, sp.outer_train, sp.scheme, f"E14 CV fold {j + 1} of {k} (whole years) of {sp.inner_scheme}", sp.path))
    return out


def fold_inputs(ds, folds, rowwise, prep=PREP):
    """(Z_train, Z_val, Z_test, stats) of every CV fold for one preprocessing (fitted on the fold's training rows)."""
    return [rc.inputs_inner(ds, vsp, rowwise, prep) for vsp in folds]


def _median_fold(best_epochs, val_rmseps):
    """The median epoch count and the fold whose best epoch is closest to it (ties: the fold
    with the lower inner-val RMSEP)."""
    med = int(round(float(np.median(best_epochs))))
    order = sorted(range(len(best_epochs)), key=lambda j: (abs(best_epochs[j] - med), val_rmseps[j]))
    return med, order[0]


def _padded(schedule, n_epochs):
    """A learning-rate schedule of at least n_epochs entries (the last rate is repeated)."""
    s = list(schedule)
    return s + [s[-1]] * (n_epochs - len(s)) if len(s) < n_epochs else s


# =============================================================================
# SECTION B - the final models of one (model, split): CV inner fits -> median epochs -> refit
# =============================================================================
def final_cv(out_dir, model, ds, sp, rowwise, folds, inputs, config, seeds, budget, device, select_seconds, log_name,
             condition=CONDITION, prep=PREP):
    """`inputs` = fold_inputs(...) for `prep`; condition and prep are those of the rows to write."""
    epochs, patience = budget
    make = rc.factory(model, ds.n_channels, config)
    tcfg = rc.train_cfg(model, config)
    kw = rc.train_kwargs(model)
    for seed in seeds:
        k_in = rc.make_key(model, ds, sp, condition, "inner", seed, EXPERIMENT)
        k_re = rc.make_key(model, ds, sp, condition, "refit", seed, EXPERIMENT)
        if cc.already_done(out_dir, **k_in) and cc.already_done(out_dir, **k_re):
            cc.log(f"{ds.name} {sp.tag} {model:13s} {condition} seed {seed}: already done - skipped", log_name)
            continue
        # 1) one early-stopped fit per CV fold
        fits, t0 = [], time.perf_counter()
        for j, (vsp, (Z_tr, Z_va, Z_te, stats)) in enumerate(zip(folds, inputs)):
            res = ct.train_inner(make, Z_tr, ds.y[vsp.train], Z_va, ds.y[vsp.val], tcfg, seed, epochs, patience, device, **kw)
            fits.append(res)
            cc.append_selection(out_dir, [dict(k_in, stage="cv_epochs",
                                               candidate={"cv_fold": j, "n_folds": len(folds), "best_epoch": res["best_epoch"],
                                                          "stopped_epoch": res["stopped_epoch"], "n_val": int(len(vsp.val))},
                                               score=res["val_rmsep"], score_type="cv_fold_val_rmsep", selected=0)])
        best_epochs = [f["best_epoch"] for f in fits]
        val_rmseps = [f["val_rmsep"] for f in fits]
        med, j_med = _median_fold(best_epochs, val_rmseps)
        cv_val = float(np.nanmean(val_rmseps))
        cfg_out = dict(config, cv_best_epochs=best_epochs, cv_val_rmseps=[round(float(v), 5) for v in val_rmseps],
                       cv_fold_used=j_med, epochs_rule="median of the CV best epochs", epochs_used=med, n_cv_folds=len(folds))
        cc.log(f"{ds.name} {sp.tag} {model:13s} {condition} ({prep}) seed {seed}: CV best epochs {best_epochs} -> {med} (fold {j_med + 1}); "
               f"CV inner-val {cv_val:.4f}  ({time.perf_counter() - t0:.0f} s)", log_name)
        # 2) the inner row: the median fold's model on the outer test fold
        vsp, (Z_tr, Z_va, Z_te, stats) = folds[j_med], inputs[j_med]
        res_in = dict(fits[j_med], val_rmsep=cv_val)
        if not cc.already_done(out_dir, **k_in):
            m = rc.write_final(out_dir, k_in, res_in, ds, vsp, prep, stats, cfg_out, Z_te, Z_va, select_seconds,
                               res_in["best_epoch"], 0.0, device)
            cc.log(f"{ds.name} {sp.tag} {model:13s} {condition} inner seed {seed}: fold {j_med + 1} model, best epoch {res_in['best_epoch']}, "
                   f"test RMSEP {m['rmsep']:.4f}  R2 {m['r2']:.3f}", log_name)
        # 3) the refit: median epochs on the whole outer training part, the median fold's schedule
        if cc.already_done(out_dir, **k_re):
            continue
        ref_loss = ct.reference_loss(res_in["history"], min(med, len(res_in["history"])))
        with cc.Timer() as t_prep:
            Z_all, Z_te_re, stats_all = rc.inputs_refit(ds, sp, rowwise, prep)
        res_re = ct.refit_replay(make, Z_all, ds.y[sp.outer_train], tcfg, seed, med, _padded(res_in["lr_per_epoch"], med), device,
                                 target_loss=ref_loss, **{k: v for k, v in kw.items() if k != "plateau"})
        res_re["val_rmsep"] = cv_val
        m = rc.write_final(out_dir, k_re, res_re, ds, sp, prep, stats_all, cfg_out, Z_te_re, None, select_seconds, med,
                           t_prep.seconds, device)
        topup = f" (+{res_re['topup_epochs']} top-up)" if res_re["topup_epochs"] else ""
        flag = "" if res_re["converged"] else f"  NOT CONVERGED (loss {res_re['train_loss_end']:.4f} vs threshold {res_re['threshold']:.4f})"
        cc.log(f"{ds.name} {sp.tag} {model:13s} {condition} refit seed {seed}: {med}{topup} epochs on {len(sp.outer_train)} rows  "
               f"test RMSEP {m['rmsep']:.4f}  R2 {m['r2']:.3f}  ({res_re['seconds']:.0f} s){flag}", log_name)


# =============================================================================
# SECTION C - CNN-RS: the random search scored by CV
# =============================================================================
def random_search_cv(out_dir, ds, sp, folds, inputs, n_trials, top_k, budget_trial, budget_final, rescore_seeds, device, log_name,
                     condition=CONDITION, prep=PREP):
    """The same T candidates as in run_cnn.py (same search seed), each scored by the mean inner-val RMSEP
    over the CV folds (1 seed, search budget); the top_k re-scored with rescore_seeds x folds at
    the full budget. Resumable: finished (trial, fold[, seed]) pairs are read back."""
    model = "CNN-RS"
    cands = cm.rs_candidates(rc.search_seed(sp), n_trials)
    done = rc.selection_rows(out_dir, model, ds, sp, condition, "rs_candidate")
    # rows of another preprocessing are never reused: the search of a condition runs on ONE preprocessing
    have = {(int(r.cand["trial"]), int(r.cand.get("cv_fold", -1))): float(r.score)
            for r in done.itertuples() if r.cand.get("prep", prep) == prep} if len(done) else {}
    key = rc.make_key(model, ds, sp, condition, "inner", rc.RS_TRIAL_SEED, EXPERIMENT)
    ep, pat = budget_trial
    t0, rows, means = time.perf_counter(), [], {}
    for i, cfg in enumerate(cands):
        scores = []
        for j, (vsp, (Z_tr, Z_va, _, _)) in enumerate(zip(folds, inputs)):
            if (i, j) in have:
                scores.append(have[(i, j)])
                continue
            try:
                res = ct.train_inner(rc.factory(model, ds.n_channels, cfg), Z_tr, ds.y[vsp.train], Z_va, ds.y[vsp.val], cfg,
                                     rc.RS_TRIAL_SEED, ep, pat, device)
                score, best_epoch, n_params = res["val_rmsep"], res["best_epoch"], res["n_params"]
            except Exception as err:
                score, best_epoch, n_params = float("nan"), 0, 0
                cc.log(f"{ds.name} {sp.tag} CNN-RS {condition} candidate {i} fold {j + 1} FAILED: {str(err)[:80]}", log_name)
            scores.append(score)
            rows.append(dict(key, stage="rs_candidate",
                             candidate={"trial": i, "cv_fold": j, "n_folds": len(folds), "prep": prep, "best_epoch": best_epoch,
                                        "n_params": n_params, **cfg}, score=score, score_type="cv_fold_val_rmsep", selected=0))
            if len(rows) >= 10:
                cc.append_selection(out_dir, rows)
                rows = []
        means[i] = rc._finite_mean(scores) if any(np.isfinite(scores)) else float("inf")
        if (i + 1) % 5 == 0:
            finite = [v for v in means.values() if np.isfinite(v)]
            cc.log(f"{ds.name} {sp.tag} CNN-RS {condition} trial {i + 1}/{n_trials}: best CV mean so far "
                   + (f"{min(finite):.4f}" if finite else "none"), log_name)
    if rows:
        cc.append_selection(out_dir, rows)
    valid = sorted((v, i) for i, v in means.items() if np.isfinite(v))
    top = [i for _, i in valid[:top_k]]
    if not top:
        raise RuntimeError(f"CNN-RS {ds.name} {sp.tag}: no candidate trained successfully")
    # re-score the top candidates: rescore_seeds x folds at the full budget
    done_re = rc.selection_rows(out_dir, model, ds, sp, condition, "rs_rescore")
    have_re = {(int(r.cand["trial"]), int(r.seed), int(r.cand.get("cv_fold", -1))): float(r.score)
               for r in done_re.itertuples() if r.cand.get("prep", prep) == prep} if len(done_re) else {}
    ep, pat = budget_final
    re_means, rows = {}, []
    for i in top:
        vals = []
        for seed in rescore_seeds:
            for j, (vsp, (Z_tr, Z_va, _, _)) in enumerate(zip(folds, inputs)):
                if (i, seed, j) in have_re:
                    vals.append(have_re[(i, seed, j)])
                    continue
                res = ct.train_inner(rc.factory(model, ds.n_channels, cands[i]), Z_tr, ds.y[vsp.train], Z_va, ds.y[vsp.val],
                                     cands[i], seed, ep, pat, device)
                vals.append(res["val_rmsep"])
                rows.append(dict(rc.make_key(model, ds, sp, condition, "inner", seed, EXPERIMENT), stage="rs_rescore",
                                 candidate={"trial": i, "cv_fold": j, "n_folds": len(folds), "prep": prep, "best_epoch": res["best_epoch"],
                                            **cands[i]}, score=res["val_rmsep"], score_type="cv_fold_val_rmsep", selected=0))
        re_means[i] = rc._finite_mean(vals)
    best = min(re_means, key=re_means.get)
    for r in rows:
        r["selected"] = int(r["candidate"]["trial"] == best)
    if rows:
        cc.append_selection(out_dir, rows)
    cc.log(f"{ds.name} {sp.tag} CNN-RS {condition} ({prep}) CV search done: top {top} (CV means {[round(means[i], 4) for i in top]}) -> trial {best} "
           f"(re-score {re_means[best]:.4f}) {cm.config_summary(cands[best])}", log_name)
    return cands[best], best, re_means[best], {str(i): means[i] for i in top}, time.perf_counter() - t0


def screen_learning_rate_cv(out_dir, ds, sp, folds, inputs, budget, device, log_name):
    """
    DeepSpectra: the learning-rate screen of the main analysis (run_cnn.screen_learning_rate: the values of
    cnn_models.DEEPSPECTRA_LR_GRID on raw input, one seed each at the full budget), scored by cross-validation:
    every learning rate is trained once per CV fold, and the one with the lowest mean inner-val RMSEP over the
    folds is chosen (ties: the first of the grid). `inputs` = fold_inputs(...) of the raw condition.
    Returns (learning rate, {learning rate: mean score}, seconds). A row is written after every fit (stage
    'lr_screen', candidate with 'cv_fold'), so an interrupted screen continues where it stopped.
    """
    model, condition = "DeepSpectra", CONDITION
    done = rc.selection_rows(out_dir, model, ds, sp, condition, "lr_screen")
    have = {(float(r.cand["learning_rate"]), int(r.cand.get("cv_fold", -1))): float(r.score)
            for r in done.itertuples()} if len(done) else {}
    ep, pat = budget
    kw = rc.train_kwargs(model)
    seed = rc.FINAL_SEEDS[0]                                      # the seed of the main analysis' screen
    key = rc.make_key(model, ds, sp, condition, "inner", seed, EXPERIMENT)
    scores, t0 = {}, time.perf_counter()
    for n, lr in enumerate(cm.DEEPSPECTRA_LR_GRID):
        cfg = dict(cm.DEEPSPECTRA_CONFIG, learning_rate=lr)
        vals, new = [], 0
        for j, (vsp, (Z_tr, Z_va, _, _)) in enumerate(zip(folds, inputs)):
            if (lr, j) in have:
                vals.append(have[(lr, j)])
                continue
            res = ct.train_inner(rc.factory(model, ds.n_channels, cfg), Z_tr, ds.y[vsp.train], Z_va, ds.y[vsp.val], cfg,
                                 seed, ep, pat, device, **kw)
            vals.append(res["val_rmsep"])
            new += 1
            cc.append_selection(out_dir, [dict(key, stage="lr_screen",
                                               candidate={"learning_rate": lr, "cv_fold": j, "n_folds": len(folds),
                                                          "best_epoch": res["best_epoch"]},
                                               score=res["val_rmsep"], score_type="cv_fold_val_rmsep", selected=0)])
        scores[lr] = rc._finite_mean(vals)
        cc.log(f"{ds.name} {sp.tag} {model:13s} {condition} CV lr screen {n + 1}/{len(cm.DEEPSPECTRA_LR_GRID)}: lr {lr} "
               f"{scores[lr]:.4f}" + ("" if new else "  (read back)"), log_name)
    best = min(scores, key=scores.get)                            # ties -> the first of the grid
    if not np.isfinite(scores[best]):
        raise RuntimeError(f"{model} {ds.name} {sp.tag}: every run of the learning-rate screen diverged")
    cc.log(f"{ds.name} {sp.tag} {model:13s} {condition} CV lr screen done: lr {best} (mean CV inner-val RMSEP {scores[best]:.4f})  "
           f"({time.perf_counter() - t0:.0f} s)", log_name)
    return best, {str(k): v for k, v in scores.items()}, time.perf_counter() - t0


def screen_preprocessing_cv(out_dir, model, ds, sp, rowwise, folds, condition, config, seeds, budget, device, log_name):
    """
    The preprocessing screen of the main analysis (run_cnn.screen_preprocessing: 12 preprocessings x screen
    seeds at the screen budget with the given architecture), scored by cross-validation: every preprocessing
    and seed is trained once per CV fold, and the preprocessing with the lowest mean inner-val RMSEP over seeds
    and folds is chosen (ties: the first of the list, as in the main analysis).
    Returns (chosen preprocessing, {preprocessing: mean score}, seconds). The rows are written after every
    preprocessing (stage 'prep_screen', candidate with 'cv_fold'), so an interrupted screen continues where it
    stopped; the choice itself is stored by the caller in selected/.
    """
    done = rc.selection_rows(out_dir, model, ds, sp, condition, "prep_screen")
    have = {(r.cand["prep"], int(r.seed), int(r.cand.get("cv_fold", -1))): float(r.score)
            for r in done.itertuples()} if len(done) else {}
    epochs, patience = budget
    make = rc.factory(model, ds.n_channels, config)
    tcfg = rc.train_cfg(model, config)
    kw = rc.train_kwargs(model)
    scores, t0 = {}, time.perf_counter()
    for n, prep in enumerate(cc.PREPROCESSINGS):
        vals, rows = [], []
        for j, vsp in enumerate(folds):
            Z = None                                                      # the inputs of this fold, made when first needed
            for seed in seeds:
                if (prep, seed, j) in have:
                    vals.append(have[(prep, seed, j)])
                    continue
                if Z is None:                                             # preprocessing fitted on this fold's training rows
                    Z = rc.inputs_inner(ds, vsp, rowwise, prep)
                Z_tr, Z_va = Z[0], Z[1]
                res = ct.train_inner(make, Z_tr, ds.y[vsp.train], Z_va, ds.y[vsp.val], tcfg, seed, epochs, patience, device, **kw)
                vals.append(res["val_rmsep"])
                rows.append(dict(rc.make_key(model, ds, sp, condition, "inner", seed, EXPERIMENT), stage="prep_screen",
                                 candidate={"prep": prep, "cv_fold": j, "n_folds": len(folds), "best_epoch": res["best_epoch"]},
                                 score=res["val_rmsep"], score_type="cv_fold_val_rmsep", selected=0))
        if rows:
            cc.append_selection(out_dir, rows)
        scores[prep] = rc._finite_mean(vals)
        cc.log(f"{ds.name} {sp.tag} {model:13s} {condition} CV prep screen {n + 1}/{len(cc.PREPROCESSINGS)}: {prep} "
               f"{scores[prep]:.4f}" + ("" if rows else "  (read back)"), log_name)
    chosen = min(scores, key=scores.get)                         # ties -> the first in the order of the list
    if not np.isfinite(scores[chosen]):
        raise RuntimeError(f"{model} {ds.name} {sp.tag} {condition}: every screening run diverged")
    cc.log(f"{ds.name} {sp.tag} {model:13s} {condition} CV prep screen done: {chosen} (mean CV inner-val RMSEP {scores[chosen]:.4f}; "
           f"none {scores['none']:.4f})  ({time.perf_counter() - t0:.0f} s)", log_name)
    return chosen, scores, time.perf_counter() - t0


# =============================================================================
# SECTION D - main loop
# =============================================================================
def units(datasets, splits=None):
    out = []
    for key in datasets:
        ds = cc.load_dataset(key)
        for sp in cc.iter_splits(ds):
            if splits and sp.tag not in splits:
                continue
            out.append((key, sp.tag))
    return out


def run(models=None, datasets=None, splits=None, out=OUT, part=None, quick=False, deterministic=True,
        rs_trials=rc.RS_T, rs_top=rc.RS_TOP, conditions=None):
    models = models or DEFAULT_MODELS
    datasets = datasets or DATASETS
    conditions = conditions or [CONDITION]                       # the default condition
    if quick:
        out = "_quick_e14"
    out_dir = Path(out) if Path(out).is_absolute() else cc.RESULTS_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = ct.setup_device(deterministic)
    B = rc.budgets(quick)
    seeds = QUICK["seeds"] if quick else rc.FINAL_SEEDS
    rescore_seeds = QUICK["rescore_seeds"] if quick else rc.RS_RESCORE_SEEDS
    screen_seeds = rc.QUICK["screen_seeds"] if quick else rc.SCREEN_SEEDS
    if quick:
        rs_trials, rs_top = QUICK["rs_t"], QUICK["rs_top"]
    todo = units(datasets, splits)
    if part:
        i, n = (int(v) for v in part.split("/"))
        todo = [u for j, u in enumerate(todo) if j % n == i - 1]
    cc.write_run_config(out_dir, "run_e14", dict(
        experiment=EXPERIMENT, models=models, datasets=datasets, splits=splits or "all", units=todo, conditions=conditions, out=str(out_dir),
        part=part, quick=quick, n_folds=N_FOLDS, final_seeds=seeds, rescore_seeds=rescore_seeds, screen_seeds=screen_seeds,
        rs_trials=rs_trials, rs_top=rs_top,
        budgets=B, epochs_rule="median of the CV best epochs; schedule of the median fold", device=str(device), variant=cc.configure()))
    cc.log(f"start: {len(todo)} (dataset, split) units, models {models}, conditions {conditions}, out {out_dir.name}"
           + (" (QUICK)" if quick else ""), "run_e14")
    loaded = {}
    for key, tag in todo:
        if key not in loaded:
            ds = cc.load_dataset(key)
            loaded[key] = (ds, cc.rowwise_preprocessings(ds.X))
        ds, rowwise = loaded[key]
        sp = next(s for s in cc.iter_splits(ds) if s.tag == tag)
        folds = cv_splits(ds, sp)
        cc.log(f"{ds.name} {sp.tag}: {len(folds)} CV folds of {[int(len(f.val)) for f in folds]} rows "
               f"(years {[sorted(set(ds.year_group[f.val].astype(int).tolist())) for f in folds]})", "run_e14")
        for condition in conditions:
            for model in models:
                if model == "CNN-Baseline":
                    config = cm.baseline_config()
                    if condition == "raw":
                        prep, secs = PREP, 0.0                     # nothing to select but the epochs
                    else:
                        sel = rc.load_selected(out_dir, model, ds, sp, condition)
                        if sel is None:
                            prep, scores, secs = screen_preprocessing_cv(out_dir, model, ds, sp, rowwise, folds, condition, config,
                                                                         screen_seeds, B["screen"], device, "run_e14")
                            sel = rc.save_selected(out_dir, model, ds, sp, condition, {"prep": prep, "screen_scores": scores,
                                                                                       "select_seconds": secs, "selection": "E14 CV"})
                        prep, secs = sel["prep"], sel["select_seconds"]
                    final_cv(out_dir, model, ds, sp, rowwise, folds, fold_inputs(ds, folds, rowwise, prep), config, seeds, B["final"],
                             device, secs, "run_e14", condition, prep)
                elif model == "CNN-RS":
                    sel = rc.load_selected(out_dir, model, ds, sp, condition)
                    if sel is None:
                        secs_screen = 0.0
                        if condition == "raw":
                            prep = PREP
                        else:                                      # as in the main analysis: screen with the raw-condition architecture
                            raw_sel = rc.load_selected(out_dir, model, ds, sp, "raw")
                            if raw_sel is None:
                                raise RuntimeError(f"CNN-RS preprocessed needs the raw-condition CV search of {ds.name} {sp.tag} first "
                                                   "(run this split with --conditions raw preprocessed)")
                            prep, scores, secs_screen = screen_preprocessing_cv(out_dir, model, ds, sp, rowwise, folds, condition,
                                                                                raw_sel["config"], screen_seeds, B["screen"], device, "run_e14")
                        cfg, trial, score, cv_means, secs = random_search_cv(out_dir, ds, sp, folds, fold_inputs(ds, folds, rowwise, prep),
                                                                              rs_trials, rs_top, B["search"], B["final"], rescore_seeds,
                                                                              device, "run_e14", condition, prep)
                        sel = rc.save_selected(out_dir, model, ds, sp, condition, {"prep": prep, "config": cfg, "trial": trial,
                                                                                   "rescore": score, "cv_means_top": cv_means,
                                                                                   "select_seconds": secs + secs_screen, "selection": "E14 CV"})
                    config = dict(sel["config"], trial=sel["trial"])
                    final_cv(out_dir, model, ds, sp, rowwise, folds, fold_inputs(ds, folds, rowwise, sel["prep"]), config, seeds,
                             B["final"], device, sel["select_seconds"], "run_e14", condition, sel["prep"])
                elif model == "DeepSpectra":
                    sel = rc.load_selected(out_dir, model, ds, sp, condition)
                    if sel is None:
                        if condition == "raw":                      # the learning rate, chosen once on raw input
                            lr, lr_scores, secs = screen_learning_rate_cv(out_dir, ds, sp, folds, fold_inputs(ds, folds, rowwise, PREP),
                                                                          B["final"], device, "run_e14")
                            sel = rc.save_selected(out_dir, model, ds, sp, condition, {"prep": PREP, "learning_rate": lr,
                                                                                       "lr_scores": lr_scores, "select_seconds": secs,
                                                                                       "selection": "E14 CV"})
                        else:                                       # as in the main analysis: the raw-condition learning rate
                            raw_sel = rc.load_selected(out_dir, model, ds, sp, "raw")
                            if raw_sel is None:
                                raise RuntimeError(f"DeepSpectra preprocessed needs the raw-condition learning rate of {ds.name} {sp.tag} "
                                                   "first (run this split with --conditions raw preprocessed)")
                            cfg = dict(cm.DEEPSPECTRA_CONFIG, learning_rate=raw_sel["learning_rate"])
                            prep, scores, secs = screen_preprocessing_cv(out_dir, model, ds, sp, rowwise, folds, condition, cfg,
                                                                         screen_seeds, B["screen"], device, "run_e14")
                            sel = rc.save_selected(out_dir, model, ds, sp, condition, {"prep": prep, "learning_rate": raw_sel["learning_rate"],
                                                                                       "screen_scores": scores, "select_seconds": secs,
                                                                                       "selection": "E14 CV"})
                    config = dict(cm.DEEPSPECTRA_CONFIG, learning_rate=sel["learning_rate"])
                    final_cv(out_dir, model, ds, sp, rowwise, folds, fold_inputs(ds, folds, rowwise, sel["prep"]), config, seeds,
                             B["final"], device, sel["select_seconds"], "run_e14", condition, sel["prep"])
                else:
                    raise ValueError(f"E14 runs CNN-Baseline, CNN-RS and DeepSpectra only, not {model}")
    cc.log(f"done: {out_dir}", "run_e14")
    print(f"\nresults in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E14: cross-validated selection for CNN-Baseline, CNN-RS and DeepSpectra (sensitivity analysis).")
    p.add_argument("--models", nargs="*", default=None, choices=MODELS, help=f"default: {DEFAULT_MODELS}")
    p.add_argument("--datasets", nargs="*", default=None, help=f"default: {DATASETS}")
    p.add_argument("--splits", nargs="*", default=None, help="split tags such as r0_f0; default: all")
    p.add_argument("--part", default=None, help="i/n: (dataset, split) units i, i+n, ... (parallel processes)")
    p.add_argument("--out", default=OUT)
    p.add_argument("--rs-trials", type=int, default=rc.RS_T)
    p.add_argument("--rs-top", type=int, default=rc.RS_TOP)
    p.add_argument("--no-deterministic", action="store_true")
    p.add_argument("--quick", action="store_true", help="tiny budgets, results in results/_quick_e14/")
    p.add_argument("--conditions", nargs="*", default=None, choices=CONDITIONS,
                   help="default: raw. 'preprocessed' selects the preprocessing by CV as well (CNN-RS and DeepSpectra need the raw "
                        "condition of the split first)")
    cc.add_variant_args(p)
    args, _ = p.parse_known_args()
    cc.apply_variant_args(args)
    run(args.models, args.datasets, args.splits, args.out, args.part, args.quick, not args.no_deterministic,
        args.rs_trials, args.rs_top, args.conditions)
