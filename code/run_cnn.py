#!/usr/bin/env python3
"""
run_cnn.py
==========
The networks for every outer split: CNN-Baseline, CNN-RS (random search over architectures), DeepSpectra
and the five architecture controls, with five seeds for every final model.

    python code/run_cnn.py --models CNN-Baseline --datasets wheat_protein_xds --splits r0_f0     # one split
    python code/run_cnn.py --models CNN-Baseline C1-NoConv C2-MLP C3-FrozenSG C3b-FrozenSmooth C4-MultiFilterGAP \
                           --conditions raw preprocessed fd snv-fd
    python code/run_cnn.py --models CNN-RS
    python code/run_cnn.py --models DeepSpectra

For one model, outer split and input condition the script first makes the selections (the preprocessing
screen; for CNN-RS the random search with --rs-trials candidates, of which the best --rs-top are
re-scored), using the inner-training and inner-validation years only, and then trains the final seeds.
Every final seed of CNN-Baseline, CNN-RS and DeepSpectra is written as two rows that differ in the column
`fit`: the inner fit (inner-training years, early stopping on the inner-validation years) and the refit
on the whole outer training part (cnn_train.refit_replay). The architecture controls and the conditions
fd and snv-fd (fixed preprocessing) are trained as inner fits only. A control uses the preprocessing
selected for CNN-Baseline in the same outer split, so CNN-Baseline has to be run before the controls.
The outer test years are predicted once by each final model.

Selections are stored in results/<out>/selected/ and every finished training is recorded, so an
interrupted run continues where it stopped. Results go to results/main/ (or --out). --quick runs tiny
budgets into results/_quick/. The options --splits-dir, --wl-min and --drop-years (see
csbj_common.configure), together with --experiment and --out, run the sensitivity analyses.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")       # before the first CUDA call

import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc
import cnn_models as cm
import cnn_train as ct

# =============================================================================
# SECTION A - settings
# =============================================================================
OUT = "main"
FINAL_SEEDS = [42, 43, 44, 45, 46]          # seeds of the final models
SCREEN_SEEDS = [42, 43, 44]                 # preprocessing screen
RS_T, RS_TOP, RS_TRIAL_SEED = 100, 5, 42    # CNN-RS: candidates, re-scored top-k, seed of the trials
RS_RESCORE_SEEDS = [42, 43, 44]
CONTROLS = ["C1-NoConv", "C2-MLP", "C3-FrozenSG", "C3b-FrozenSmooth", "C4-MultiFilterGAP"]
MAIN_CNNS = ["CNN-Baseline", "CNN-RS", "DeepSpectra"]
EXPERIMENT_OF = {"CNN-Baseline": "E1", "CNN-RS": "E1", "DeepSpectra": "E9", **{c: "E2" for c in CONTROLS}}
E2B_CONDITIONS = ["fd", "snv-fd"]            # fixed preprocessings of the substitution test
E2B_MODELS = ["CNN-Baseline", "C1-NoConv"]
ALL_CONDITIONS = list(cc.CONDITIONS) + E2B_CONDITIONS


def keep_weights(model, condition, experiment):
    """Which final models are saved to models/*.pt:
    the main CNNs; C1 and C3 on raw input (perturbation test); everything of E2b (perturbation
    test with CNN-Baseline on snv-fd; the fd models for the filter analysis)."""
    if model in ("CNN-Baseline", "CNN-RS", "DeepSpectra") and experiment != "E2b":
        return True
    if experiment == "E2b":
        return True
    return model in ("C1-NoConv", "C3-FrozenSG") and condition == "raw"
QUICK = dict(final=(30, 10), screen=(10, 5), search=(10, 5), rs_t=4, rs_top=2, seeds=[42, 43], screen_seeds=[42])


def budgets(quick):
    if quick:
        return dict(final=QUICK["final"], screen=QUICK["screen"], search=QUICK["search"])
    return dict(final=(ct.FINAL_EPOCHS, ct.FINAL_PATIENCE), screen=(ct.SCREEN_EPOCHS, ct.SCREEN_PATIENCE),
                search=(ct.SEARCH_EPOCHS, ct.SEARCH_PATIENCE))


def search_seed(sp):
    return cc.MASTER_SEED + 1000 * sp.repeat + 17 * sp.fold + 1


# =============================================================================
# SECTION B - small helpers: keys, the 'selected' store, reading back selections
# =============================================================================
def _finite_mean(values):
    """Mean of the finite values; +inf when none is finite (a diverged configuration never wins)."""
    v = [x for x in values if np.isfinite(x)]
    return float(np.mean(v)) if v else float("inf")


def make_key(model, ds, sp, condition, fit, seed, experiment=None):
    return dict(experiment=experiment or EXPERIMENT_OF[model], dataset=ds.name, condition=condition, model=model,
                fit=fit, repeat=sp.repeat, fold=sp.fold, seed=seed)


def selected_path(out_dir, model, ds, sp, condition):
    return Path(out_dir) / "selected" / f"{model}__{ds.split_dir.name}__{condition}__{sp.tag}.json"


def load_selected(out_dir, model, ds, sp, condition):
    p = selected_path(out_dir, model, ds, sp, condition)
    return json.loads(p.read_text()) if p.is_file() else None


def save_selected(out_dir, model, ds, sp, condition, record):
    p = selected_path(out_dir, model, ds, sp, condition)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=1, default=str))
    return record


_SEL_CACHE = {}


def selection_rows(out_dir, model, ds, sp, condition, stage):
    """Rows of selection.csv.gz for this (model, dataset, split, condition, stage), as a DataFrame
    with the candidate JSON parsed into a 'cand' column (empty frame if none)."""
    path = Path(out_dir) / cc.FILE_NAMES["selection"]
    if not path.is_file():
        return pd.DataFrame()
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    if _SEL_CACHE.get("stamp") != stamp:
        _SEL_CACHE.update(stamp=stamp, df=pd.read_csv(path))
    S = _SEL_CACHE["df"]
    S = S[(S.model == model) & (S.dataset == ds.name) & (S.condition == condition) & (S["repeat"] == sp.repeat)
          & (S.fold == sp.fold) & (S.stage == stage)].copy()
    if len(S):
        S["cand"] = [json.loads(c) for c in S.candidate]
    return S


def load_inner_schedule(out_dir, key):
    """best_epoch, the learning rate per epoch and the training loss per epoch of a finished
    inner fit (for a refit that resumes after an interruption), from results_long.csv and
    histories.csv.gz."""
    R = cc.read_table(out_dir, "results")
    m = R[(R.model == key["model"]) & (R.dataset == key["dataset"]) & (R.condition == key["condition"])
          & (R.fit == "inner") & (R["repeat"] == key["repeat"]) & (R.fold == key["fold"]) & (R.seed == key["seed"])
          & (R.experiment == key["experiment"])]
    H = cc.read_table(out_dir, "histories")
    h = H[(H.model == key["model"]) & (H.dataset == key["dataset"]) & (H.condition == key["condition"])
          & (H.fit == "inner") & (H["repeat"] == key["repeat"]) & (H.fold == key["fold"]) & (H.seed == key["seed"])
          & (H.experiment == key["experiment"]) & (H.stage == "final")].sort_values("epoch").drop_duplicates("epoch")
    if len(m) < 1 or len(h) == 0:
        raise RuntimeError(f"cannot resume the refit of {key}: inner fit not found in results/histories")
    best_epoch = int(m.best_epoch.iloc[0])
    if len(h) < best_epoch or h.epoch.iloc[best_epoch - 1] != best_epoch:
        raise RuntimeError(f"cannot resume the refit of {key}: the inner history is incomplete ({len(h)} epochs, best {best_epoch})")
    return best_epoch, h.learning_rate.tolist(), h.train_loss.tolist()


# =============================================================================
# SECTION C - inputs and the model factory
# =============================================================================
def _masked(parts, mask):
    """E10: channels outside the selected intervals set to 0 AFTER standardization (0 = the
    training mean of that channel); mask = boolean / 0-1 array of length n_channels, or None."""
    if mask is None:
        return parts
    m = np.asarray(mask, dtype=np.float32)
    return [P * m for P in parts]


def inputs_inner(ds, sp, rowwise, prep, mask=None):
    (Z_tr, Z_va, Z_te), stats = cc.make_inputs(prep, ds, rowwise, sp.train, sp.val, sp.test, return_stats=True)
    Z_tr, Z_va, Z_te = _masked([Z_tr, Z_va, Z_te], mask)
    return Z_tr, Z_va, Z_te, stats


def inputs_refit(ds, sp, rowwise, prep, mask=None):
    (Z_all, Z_te), stats = cc.make_inputs(prep, ds, rowwise, sp.outer_train, sp.test, return_stats=True)
    Z_all, Z_te = _masked([Z_all, Z_te], mask)
    return Z_all, Z_te, stats


def factory(model, n_channels, config):
    """A zero-argument builder for cnn_train (the network is built AFTER seeding)."""
    return lambda: cm.build_model(model, n_channels, config)[0]


def train_kwargs(model):
    """DeepSpectra trains with its own loss and schedule (see cnn_train.py)."""
    if model == "DeepSpectra":
        return dict(clip_norm=None, l2=True, lr_decay=cm.DEEPSPECTRA_CONFIG["lr_decay"], plateau=False)
    return {}


def train_cfg(model, config):
    """The dict with learning_rate / weight_decay / batch_size that cnn_train reads."""
    return dict(cm.DEEPSPECTRA_CONFIG, **(config or {})) if model == "DeepSpectra" else config


# =============================================================================
# SECTION D - writing one final model (inner fit or refit)
# =============================================================================
def write_final(out_dir, key, res, ds, sp, prep, stats, config, Z_test, Z_val, select_seconds, best_epoch,
                preprocess_seconds, device, lean=False):
    """histories (stage final, or the row's own stage: 'refit_topup'), predictions, weights,
    and - last - the results row. lean=True (E6): the results row only."""
    if not lean:
        cc.append_history(out_dir, [dict(key, candidate="", **dict({"stage": "final"}, **h)) for h in res["history"]])
    with cc.Timer() as t_pred:
        y_test = ct.predict(res["model"], ct.as_tensor(Z_test, device))
    if not lean:
        P = pd.DataFrame(dict(key, set="test", sample_id=sp.test, ID=ds.ids[sp.test], Year=ds.year[sp.test],
                              year_group=ds.year_group[sp.test], y_true=ds.y[sp.test], y_pred=y_test))
        if Z_val is not None:                                    # inner fit: inner-val predictions too
            y_val = ct.predict(res["model"], ct.as_tensor(Z_val, device))
            P = pd.concat([P, pd.DataFrame(dict(key, set="inner_val", sample_id=sp.val, ID=ds.ids[sp.val],
                                                Year=ds.year[sp.val], year_group=ds.year_group[sp.val],
                                                y_true=ds.y[sp.val], y_pred=y_val))], ignore_index=True)
        cc.append_predictions(out_dir, P)
    if not lean and keep_weights(key["model"], key["condition"], key["experiment"]):
        mdir = Path(out_dir) / "models"
        mdir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": ct.state_to_cpu(res["model"]), "model": key["model"], "config": config, "prep": prep,
                    "x_mean": stats["x_mean"], "x_sd": stats["x_sd"], "msc_reference": stats["msc_reference"],
                    "n_channels": ds.n_channels, "best_epoch": best_epoch, "key": key},
                   mdir / f"{key['model']}__{ds.split_dir.name}__{key['condition']}__{key['fit']}__{sp.tag}__seed{key['seed']}.pt")
    m = cc.metrics(ds.y[sp.test], y_test)
    cc.append_result(out_dir, dict(
        key, **m, n_train=len(sp.outer_train), n_test=len(sp.test), val_rmsep=res.get("val_rmsep", np.nan),
        select_seconds=select_seconds, train_seconds=res["seconds"], predict_seconds=t_pred.seconds,
        preprocess_seconds=preprocess_seconds, peak_gpu_mb=res["peak_gpu_mb"], n_params=res["n_params"],
        prep=prep, config=config, best_epoch=best_epoch, n_channels=ds.n_channels, scheme=sp.scheme))
    return m


def final_fits(out_dir, model, ds, sp, rowwise, condition, prep, config, seeds, budget, device, select_seconds,
               refit=True, log_name="run_cnn", experiment=None, mask=None, lean=False):
    """The 5 final seeds of one (model, split, condition): inner fit (+ refit). mask (E10): the
    channels the network may see (the others are 0); None = all channels. lean (E6): results
    rows only - then an interrupted refit cannot be resumed from the files and the inner fit of
    that seed is simply repeated."""
    epochs, patience = budget
    with cc.Timer() as t_prep:
        Z_tr, Z_va, Z_te, stats_in = inputs_inner(ds, sp, rowwise, prep, mask)
    make = factory(model, ds.n_channels, config)
    tcfg = train_cfg(model, config)
    for seed in seeds:
        k_in = make_key(model, ds, sp, condition, "inner", seed, experiment)
        if not cc.already_done(out_dir, **k_in):
            res = ct.train_inner(make, Z_tr, ds.y[sp.train], Z_va, ds.y[sp.val], tcfg, seed, epochs, patience,
                                 device, **train_kwargs(model))
            m = write_final(out_dir, k_in, res, ds, sp, prep, stats_in, config, Z_te, Z_va, select_seconds,
                            res["best_epoch"], t_prep.seconds, device, lean)
            cc.log(f"{ds.name} {sp.tag} {model:17s} {condition:12s} inner seed {seed}: {prep:11s} best epoch "
                   f"{res['best_epoch']:4d}/{res['stopped_epoch']:4d}  val {res['val_rmsep']:.4f}  test RMSEP {m['rmsep']:.4f}  "
                   f"R2 {m['r2']:.3f}  ({res['seconds']:.0f} s)", log_name)
            best_epoch, lr_sched, val_rmsep = res["best_epoch"], res["lr_per_epoch"], res["val_rmsep"]
            ref_loss = ct.reference_loss(res["history"], best_epoch)   # inner training loss at the stopping point
        else:
            best_epoch = lr_sched = val_rmsep = ref_loss = None
            cc.log(f"{ds.name} {sp.tag} {model:17s} {condition:12s} inner seed {seed}: already done - skipped", log_name)
        if not refit:
            continue
        k_re = make_key(model, ds, sp, condition, "refit", seed, experiment)
        if cc.already_done(out_dir, **k_re):
            cc.log(f"{ds.name} {sp.tag} {model:17s} {condition:12s} refit seed {seed}: already done - skipped", log_name)
            continue
        if best_epoch is None and lean:                          # no histories in lean mode: redo the inner fit
            res = ct.train_inner(make, Z_tr, ds.y[sp.train], Z_va, ds.y[sp.val], tcfg, seed, epochs, patience,
                                 device, **train_kwargs(model))
            best_epoch, lr_sched, val_rmsep = res["best_epoch"], res["lr_per_epoch"], res["val_rmsep"]
            ref_loss = ct.reference_loss(res["history"], best_epoch)
        if best_epoch is None:                                   # the inner fit was done in an earlier run
            best_epoch, lr_sched, losses = load_inner_schedule(out_dir, k_in)
            ref_loss = ct.reference_loss([{"train_loss": v} for v in losses], best_epoch)
            R = cc.read_table(out_dir, "results")
            val_rmsep = float(R[(R.model == model) & (R.dataset == ds.name) & (R.condition == condition) & (R.fit == "inner")
                                & (R["repeat"] == sp.repeat) & (R.fold == sp.fold) & (R.seed == seed)
                                & (R.experiment == k_in["experiment"])].val_rmsep.iloc[0])
        with cc.Timer() as t_prep_re:
            Z_all, Z_te_re, stats_all = inputs_refit(ds, sp, rowwise, prep, mask)
        res = ct.refit_replay(make, Z_all, ds.y[sp.outer_train], tcfg, seed, best_epoch, lr_sched, device,
                              target_loss=ref_loss, **{k: v for k, v in train_kwargs(model).items() if k != "plateau"})
        res["val_rmsep"] = val_rmsep                             # selection score of this configuration
        m = write_final(out_dir, k_re, res, ds, sp, prep, stats_all, config, Z_te_re, None, select_seconds,
                        best_epoch, t_prep_re.seconds, device, lean)
        topup = f" (+{res['topup_epochs']} top-up)" if res["topup_epochs"] else ""
        flag = "" if res["converged"] else (f"  NOT CONVERGED (loss {res['train_loss_end']:.4f} vs threshold "
                                            f"{res['threshold']:.4f} = max(2 x {ref_loss:.4f}, floor {res['floor']:.4f}))")
        cc.log(f"{ds.name} {sp.tag} {model:17s} {condition:12s} refit seed {seed}: {best_epoch:4d}{topup} epochs on "
               f"{len(sp.outer_train)} rows  test RMSEP {m['rmsep']:.4f}  R2 {m['r2']:.3f}  ({res['seconds']:.0f} s){flag}", log_name)


# =============================================================================
# SECTION E - selection stages
# =============================================================================
def screen_preprocessing(out_dir, model, ds, sp, rowwise, condition, config, seeds, budget, device, log_name="run_cnn"):
    """12 preprocessings x seeds x (1/3 epochs) on inner-val with the given architecture.
    Returns (chosen prep, seconds spent). Finished (prep, seed) pairs are reused."""
    done = selection_rows(out_dir, model, ds, sp, condition, "prep_screen")
    have = {(r.cand["prep"], int(r.seed)): float(r.score) for r in done.itertuples()} if len(done) else {}
    epochs, patience = budget
    make = factory(model, ds.n_channels, config)
    tcfg = train_cfg(model, config)
    scores, rows, t0 = {}, [], time.perf_counter()
    for prep in cc.PREPROCESSINGS:
        Z_tr, Z_va, _, _ = inputs_inner(ds, sp, rowwise, prep)
        vals = []
        for seed in seeds:
            if (prep, seed) in have:
                vals.append(have[(prep, seed)])
                continue
            res = ct.train_inner(make, Z_tr, ds.y[sp.train], Z_va, ds.y[sp.val], tcfg, seed, epochs, patience,
                                 device, **train_kwargs(model))
            vals.append(res["val_rmsep"])
            rows.append(dict(make_key(model, ds, sp, condition, "inner", seed), stage="prep_screen",
                             candidate={"prep": prep, "best_epoch": res["best_epoch"]}, score=res["val_rmsep"],
                             score_type="inner_val_rmsep", selected=0))
        scores[prep] = _finite_mean(vals)
    chosen = min(scores, key=scores.get)                         # ties -> first in the order of the list
    if not np.isfinite(scores[chosen]):
        raise RuntimeError(f"{model} {ds.name} {sp.tag} {condition}: every screening run diverged")
    for r in rows:
        r["selected"] = int(r["candidate"]["prep"] == chosen)
    if rows:
        cc.append_selection(out_dir, rows)
    cc.log(f"{ds.name} {sp.tag} {model:17s} {condition:12s} prep screen: {chosen} "
           f"(mean inner-val RMSEP {scores[chosen]:.4f}; none {scores['none']:.4f})", log_name)
    return chosen, scores, time.perf_counter() - t0


def random_search(out_dir, ds, sp, rowwise, condition, prep, n_trials, top_k, budget_trial, budget_final, device,
                  log_name="run_cnn"):
    """CNN-RS: T candidates trained once each, top_k re-scored with 3 seeds at the full budget.
    Returns (best config, trial number, mean re-score, seconds). Finished trials are reused."""
    model = "CNN-RS"
    cands = cm.rs_candidates(search_seed(sp), n_trials)
    done = selection_rows(out_dir, model, ds, sp, condition, "rs_candidate")
    have = {int(r.cand["trial"]): float(r.score) for r in done.itertuples()} if len(done) else {}
    Z_tr, Z_va, _, _ = inputs_inner(ds, sp, rowwise, prep)
    t0, scores, rows = time.perf_counter(), {}, []
    ep, pat = budget_trial
    for i, cfg in enumerate(cands):
        if i in have:
            scores[i] = have[i]
            continue
        try:
            res = ct.train_inner(factory(model, ds.n_channels, cfg), Z_tr, ds.y[sp.train], Z_va, ds.y[sp.val], cfg,
                                 RS_TRIAL_SEED, ep, pat, device)
            score, best_epoch, n_params = res["val_rmsep"], res["best_epoch"], res["n_params"]
        except Exception as err:                                  # an impossible configuration: scored as failed
            score, best_epoch, n_params = float("nan"), 0, 0
            cc.log(f"{ds.name} {sp.tag} CNN-RS {condition} trial {i} FAILED: {str(err)[:80]}", log_name)
        scores[i] = score
        rows.append(dict(make_key(model, ds, sp, condition, "inner", RS_TRIAL_SEED), stage="rs_candidate",
                         candidate={"trial": i, "prep": prep, "best_epoch": best_epoch, "n_params": n_params, **cfg},
                         score=score, score_type="inner_val_rmsep", selected=0))
        if len(rows) >= 10:                                       # checkpoint every 10 trials
            cc.append_selection(out_dir, rows)
            rows = []
        if (i + 1) % 10 == 0:
            finite = [v for v in scores.values() if np.isfinite(v)]
            cc.log(f"{ds.name} {sp.tag} CNN-RS {condition:12s} trial {i + 1}/{n_trials}: best so far "
                   f"{min(finite):.4f}" if finite else "no valid trial yet", log_name)
    if rows:
        cc.append_selection(out_dir, rows)
    valid = sorted((v, i) for i, v in scores.items() if np.isfinite(v))
    top = [i for _, i in valid[:top_k]]
    if not top:
        raise RuntimeError(f"CNN-RS {ds.name} {sp.tag} {condition}: no candidate trained successfully")

    # re-score the top candidates with several seeds at the full budget
    done_re = selection_rows(out_dir, model, ds, sp, condition, "rs_rescore")
    have_re = {(int(r.cand["trial"]), int(r.seed)): float(r.score) for r in done_re.itertuples()} if len(done_re) else {}
    ep, pat = budget_final
    means, rows = {}, []
    for i in top:
        vals = []
        for seed in RS_RESCORE_SEEDS:
            if (i, seed) in have_re:
                vals.append(have_re[(i, seed)])
                continue
            res = ct.train_inner(factory(model, ds.n_channels, cands[i]), Z_tr, ds.y[sp.train], Z_va, ds.y[sp.val],
                                 cands[i], seed, ep, pat, device)
            vals.append(res["val_rmsep"])
            key = make_key(model, ds, sp, condition, "inner", seed)
            cc.append_history(out_dir, [dict(key, stage="rs_rescore", candidate=i, **h) for h in res["history"]])
            rows.append(dict(key, stage="rs_rescore", candidate={"trial": i, "prep": prep, "best_epoch": res["best_epoch"], **cands[i]},
                             score=res["val_rmsep"], score_type="inner_val_rmsep", selected=0))
        means[i] = _finite_mean(vals)
    best = min(means, key=means.get)
    for r in rows:
        r["selected"] = int(r["candidate"]["trial"] == best)
    if rows:
        cc.append_selection(out_dir, rows)
    cc.log(f"{ds.name} {sp.tag} CNN-RS {condition:12s} search done: top {top} -> trial {best} "
           f"(mean re-score {means[best]:.4f}) {cm.config_summary(cands[best])}", log_name)
    return cands[best], best, means[best], time.perf_counter() - t0


def screen_learning_rate(out_dir, ds, sp, rowwise, budget, device, log_name="run_cnn"):
    """DeepSpectra: learning rate chosen once on raw input, 1 seed each at the full budget."""
    model, condition, prep = "DeepSpectra", "raw", "none"
    done = selection_rows(out_dir, model, ds, sp, condition, "lr_screen")
    have = {float(r.cand["learning_rate"]): float(r.score) for r in done.itertuples()} if len(done) else {}
    Z_tr, Z_va, _, _ = inputs_inner(ds, sp, rowwise, prep)
    ep, pat = budget
    t0, scores, rows = time.perf_counter(), {}, []
    for lr in cm.DEEPSPECTRA_LR_GRID:
        if lr in have:
            scores[lr] = have[lr]
            continue
        cfg = dict(cm.DEEPSPECTRA_CONFIG, learning_rate=lr)
        res = ct.train_inner(factory(model, ds.n_channels, cfg), Z_tr, ds.y[sp.train], Z_va, ds.y[sp.val], cfg,
                             FINAL_SEEDS[0], ep, pat, device, **train_kwargs(model))
        scores[lr] = res["val_rmsep"] if np.isfinite(res["val_rmsep"]) else float("inf")
        key = make_key(model, ds, sp, condition, "inner", FINAL_SEEDS[0])
        cc.append_history(out_dir, [dict(key, stage="lr_screen", candidate=lr, **h) for h in res["history"]])
        rows.append(dict(key, stage="lr_screen", candidate={"learning_rate": lr, "best_epoch": res["best_epoch"]},
                         score=res["val_rmsep"], score_type="inner_val_rmsep", selected=0))
    best = min(scores, key=scores.get)
    for r in rows:
        r["selected"] = int(r["candidate"]["learning_rate"] == best)
    if rows:
        cc.append_selection(out_dir, rows)
    cc.log(f"{ds.name} {sp.tag} DeepSpectra lr screen: {scores} -> {best}", log_name)
    return best, time.perf_counter() - t0


# =============================================================================
# SECTION F - one (model, split, condition)
# =============================================================================
def run_model(out_dir, model, ds, sp, rowwise, condition, device, quick, rs_trials, rs_top, log_name="run_cnn"):
    B = budgets(quick)
    seeds = QUICK["seeds"] if quick else FINAL_SEEDS
    screen_seeds = QUICK["screen_seeds"] if quick else SCREEN_SEEDS

    if condition in E2B_CONDITIONS:                               # E2b: fixed preprocessing, inner fit only
        if model not in E2B_MODELS:
            return                                               # the other models have no E2b rows
        config = cm.baseline_config() if model == "CNN-Baseline" else cm.control_configs(ds.n_channels)[model]
        final_fits(out_dir, model, ds, sp, rowwise, condition, condition, config, seeds, B["final"], device,
                   0.0, refit=False, log_name=log_name, experiment="E2b")
        return
    sel = load_selected(out_dir, model, ds, sp, condition)

    if model == "CNN-Baseline":
        config = cm.baseline_config()
        if sel is None:
            if condition == "raw":
                sel = save_selected(out_dir, model, ds, sp, condition, {"prep": "none", "select_seconds": 0.0})
            else:
                prep, scores, secs = screen_preprocessing(out_dir, model, ds, sp, rowwise, condition, config,
                                                          screen_seeds, B["screen"], device, log_name)
                sel = save_selected(out_dir, model, ds, sp, condition, {"prep": prep, "screen_scores": scores, "select_seconds": secs})
        final_fits(out_dir, model, ds, sp, rowwise, condition, sel["prep"], config, seeds, B["final"], device,
                   sel["select_seconds"], refit=True, log_name=log_name)

    elif model == "CNN-RS":
        if sel is None:
            secs_screen = 0.0
            if condition == "raw":
                prep = "none"
            else:
                raw_sel = load_selected(out_dir, model, ds, sp, "raw")
                if raw_sel is None:
                    raise RuntimeError(f"CNN-RS preprocessed needs the raw-condition search of {ds.name} {sp.tag} first")
                prep, scores, secs_screen = screen_preprocessing(out_dir, model, ds, sp, rowwise, condition, raw_sel["config"],
                                                                 screen_seeds, B["screen"], device, log_name)
            cfg, trial, score, secs = random_search(out_dir, ds, sp, rowwise, condition, prep, rs_trials, rs_top,
                                                    B["search"], B["final"], device, log_name)
            sel = save_selected(out_dir, model, ds, sp, condition, {"prep": prep, "config": cfg, "trial": trial,
                                                                    "rescore": score, "select_seconds": secs + secs_screen})
        config = dict(sel["config"], trial=sel["trial"])
        final_fits(out_dir, model, ds, sp, rowwise, condition, sel["prep"], config, seeds, B["final"], device,
                   sel["select_seconds"], refit=True, log_name=log_name)

    elif model == "DeepSpectra":
        if sel is None:
            if condition == "raw":
                lr, secs = screen_learning_rate(out_dir, ds, sp, rowwise, B["final"], device, log_name)
                sel = save_selected(out_dir, model, ds, sp, condition, {"prep": "none", "learning_rate": lr, "select_seconds": secs})
            else:
                raw_sel = load_selected(out_dir, model, ds, sp, "raw")
                if raw_sel is None:
                    raise RuntimeError(f"DeepSpectra preprocessed needs the raw-condition learning rate of {ds.name} {sp.tag} first")
                cfg = dict(cm.DEEPSPECTRA_CONFIG, learning_rate=raw_sel["learning_rate"])
                prep, scores, secs = screen_preprocessing(out_dir, model, ds, sp, rowwise, condition, cfg,
                                                          screen_seeds, B["screen"], device, log_name)
                sel = save_selected(out_dir, model, ds, sp, condition, {"prep": prep, "learning_rate": raw_sel["learning_rate"],
                                                                        "screen_scores": scores, "select_seconds": secs})
        config = dict(cm.DEEPSPECTRA_CONFIG, learning_rate=sel["learning_rate"])
        final_fits(out_dir, model, ds, sp, rowwise, condition, sel["prep"], config, seeds, B["final"], device,
                   sel["select_seconds"], refit=True, log_name=log_name)

    elif model in CONTROLS:
        base_sel = load_selected(out_dir, "CNN-Baseline", ds, sp, condition)
        if base_sel is None:
            raise RuntimeError(f"{model} needs CNN-Baseline's preprocessing of {ds.name} {sp.tag} {condition} first "
                               "(run --models CNN-Baseline before the controls)")
        config = cm.control_configs(ds.n_channels)[model]
        final_fits(out_dir, model, ds, sp, rowwise, condition, base_sel["prep"], config, seeds, B["final"], device,
                   0.0, refit=False, log_name=log_name)
    else:
        raise ValueError(f"unknown model {model}")


# =============================================================================
# SECTION G - main
# =============================================================================
def run(models=None, datasets=None, splits=None, conditions=None, out=OUT, quick=False, rs_trials=RS_T, rs_top=RS_TOP,
        deterministic=True, experiment=None):
    models = models or (MAIN_CNNS + CONTROLS)
    datasets = datasets or list(cc.DATASETS)
    conditions = conditions or list(cc.CONDITIONS)
    if quick:
        out, rs_trials, rs_top = "_quick", QUICK["rs_t"], QUICK["rs_top"]
    if experiment:                                                 # sensitivity analyses: one label for every model
        EXPERIMENT_OF.update({m: experiment for m in EXPERIMENT_OF})
    out_dir = Path(out) if Path(out).is_absolute() else cc.RESULTS_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = ct.setup_device(deterministic)
    settings = dict(models=models, datasets=datasets, splits=splits or "all", conditions=conditions, out=str(out_dir),
                    experiment=experiment or dict(EXPERIMENT_OF), variant=cc.configure(),
                    quick=quick, final_seeds=FINAL_SEEDS, screen_seeds=SCREEN_SEEDS, budgets=budgets(quick),
                    e2b_conditions=E2B_CONDITIONS, e2b_models=E2B_MODELS,
                    rs_trials=rs_trials, rs_top=rs_top, rs_trial_seed=RS_TRIAL_SEED, rs_rescore_seeds=RS_RESCORE_SEEDS,
                    baseline=cm.BASELINE_CONFIG, rs_space=cm.RS_SPACE, deepspectra=cm.DEEPSPECTRA_CONFIG,
                    deepspectra_lr_grid=cm.DEEPSPECTRA_LR_GRID, c4_filters=cm.C4_FILTERS, deterministic=deterministic,
                    device=str(device))
    cc.write_run_config(out_dir, "run_cnn", settings)
    cc.log(f"start: models {models}, device {device}, out {out_dir.name}" + (" (QUICK)" if quick else ""), "run_cnn")
    # dependencies: CNN-Baseline before the controls, raw before preprocessed (handled per split)
    order = [m for m in MAIN_CNNS + CONTROLS if m in models]
    for key in datasets:
        ds = cc.load_dataset(key)
        rowwise = cc.rowwise_preprocessings(ds.X)
        for sp in cc.iter_splits(ds):
            if splits and sp.tag not in splits:
                continue
            for model in order:
                for condition in [c for c in ALL_CONDITIONS if c in conditions]:
                    run_model(out_dir, model, ds, sp, rowwise, condition, device, quick, rs_trials, rs_top)
    cc.log(f"done: {out_dir}", "run_cnn")
    print(f"\nresults in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CNN-Baseline, CNN-RS, DeepSpectra and the E2 controls.")
    p.add_argument("--models", nargs="*", default=None, choices=MAIN_CNNS + CONTROLS, help="default: all")
    p.add_argument("--datasets", nargs="*", default=None, help=f"dataset keys; default: all of {list(cc.DATASETS)}")
    p.add_argument("--splits", nargs="*", default=None, help="split tags such as r0_f0; default: all")
    p.add_argument("--conditions", nargs="*", default=None, choices=ALL_CONDITIONS,
                   help="raw preprocessed (default); fd snv-fd = the E2b substitution test")
    p.add_argument("--out", default=OUT, help="results sub-folder (main) or an absolute path")
    p.add_argument("--rs-trials", type=int, default=RS_T, help="number of CNN-RS candidates T")
    p.add_argument("--rs-top", type=int, default=RS_TOP)
    p.add_argument("--no-deterministic", action="store_true", help="faster, NOT reproducible; never for real results")
    p.add_argument("--quick", action="store_true", help="tiny budgets, results in results/_quick/")
    p.add_argument("--experiment", default=None,
                   help="label override for the sensitivity analyses (E11, E12, no1993); default E1 / E2 / E9 by model")
    cc.add_variant_args(p)                                         # --splits-dir / --wl-min / --drop-years (E12, E11, no1993)
    args, _ = p.parse_known_args()                                 # Jupyter adds its own arguments
    cc.apply_variant_args(args)
    run(args.models, args.datasets, args.splits, args.conditions, args.out, args.quick, args.rs_trials, args.rs_top,
        not args.no_deterministic, args.experiment)
