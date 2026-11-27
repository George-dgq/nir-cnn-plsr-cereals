#!/usr/bin/env python3
"""
run_e10.py
==========
Wavelength-interval selection (experiment E10): forward selection over 14 intervals of 100 nm for PLSR,
SVR, XGBoost, CNN-Baseline and CNN-RS on wheat protein (NIRS5000 and XDS). Each model keeps the
preprocessing and the hyperparameters or architecture that it selected in the main comparison (read from
results/main/). The selection stops when the best candidate interval improves the score by less than 1 %.
Results go to results/E10/.

    python code/run_e10.py --models PLSR --fits inner
    python code/run_e10.py --models SVR --fits inner --n-jobs 8
    python code/run_e10.py --models XGBoost --fits inner
    python code/run_e10.py --models CNN-Baseline
    python code/run_e10.py --models CNN-RS

--fits (PLSR, SVR and XGBoost; default refit): inner = the candidate intervals are scored on the
inner-validation years and the final model is fitted on the inner-training years; refit = scored by
year-grouped cross-validation, final model fitted on the whole outer training part. The networks select
once, on the inner-validation years, and write both final fits.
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
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc
import run_plsr as rp
import run_svr_xgb as rsx

# =============================================================================
# SECTION A - settings
# =============================================================================
EXPERIMENT = "E10"
OUT = "E10"
MAIN = "main"                                   # where the E1 selections are read from
CONDITION = "preprocessed"                      # each model's own E1-selected preprocessing
DATASETS = ["wheat_protein_nirs", "wheat_protein_xds"]
MODELS = ["PLSR", "SVR", "XGBoost", "CNN-Baseline", "CNN-RS"]
CNNS = ["CNN-Baseline", "CNN-RS"]
INTERVAL_NM = 100.0
MIN_GAIN = 0.01                                 # stop when the best candidate improves by less than 1 %
SELECTION_SEED = 42                             # the one seed of every CNN candidate training
HYPER_KEYS = {"SVR": ["C", "gamma", "epsilon"], "XGBoost": list(rsx.XGB_DIST)}
XGB_GPU_THREADS = 4                             # concurrent XGBoost fits on the one GPU (run_svr_xgb --xgb-jobs)
QUICK = dict(search=(10, 5), final=(30, 10), seeds=[42, 43])


# =============================================================================
# SECTION B - intervals and masks
# =============================================================================
def intervals_of(wl, width=INTERVAL_NM):
    """The 100-nm intervals covering the wavelength axis: list of (label, boolean mask)."""
    lo = np.floor(wl.min() / width) * width
    out = []
    while lo <= wl.max():
        m = (wl >= lo) & (wl < lo + width)
        if m.any():
            out.append((f"{int(lo)}-{int(wl[m].max())}", m))
        lo += width
    return out


def union_mask(masks, idx):
    m = np.zeros_like(masks[0], dtype=bool)
    for i in idx:
        m |= masks[i]
    return m


# =============================================================================
# SECTION C - what each model selected in E1 (preprocessing, hyperparameters, architecture)
# =============================================================================
def sel_path(out_dir, model, ds, sp, condition=CONDITION, fit=None):
    """The same file name pattern as run_cnn.selected_path (no torch import needed here); the inner
    selections of PLSR / SVR / XGBoost get the suffix __inner (the refit ones keep the old name)."""
    tail = "__inner" if fit == "inner" and model not in CNNS else ""
    return Path(out_dir) / "selected" / f"{model}__{ds.split_dir.name}__{condition}__{sp.tag}{tail}.json"


def load_sel(out_dir, model, ds, sp, condition=CONDITION, fit=None):
    p = sel_path(out_dir, model, ds, sp, condition, fit)
    return json.loads(p.read_text()) if p.is_file() else None


def save_sel(out_dir, model, ds, sp, record, condition=CONDITION, fit=None):
    p = sel_path(out_dir, model, ds, sp, condition, fit)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=1, default=str))
    return record


def e1_selection(main_dir, model, ds, sp, fit="refit"):
    """(prep, params_or_config) of the E1 'preprocessed' model of this split (PLSR / SVR / XGBoost of the
    given fit; the networks' selection is the same for both fits)."""
    if model in CNNS:
        sel = load_sel(main_dir, model, ds, sp)
        if sel is None:
            raise FileNotFoundError(f"{model} {ds.name} {sp.tag}: no E1 selection in {main_dir}/selected/")
        if model == "CNN-Baseline":
            import cnn_models as cm
            return sel["prep"], cm.baseline_config()
        return sel["prep"], dict(sel["config"], trial=sel.get("trial"))
    R = cc.read_table(main_dir, "results")
    r = R[(R.model == model) & (R.dataset == ds.name) & (R.condition == CONDITION) & (R.fit == fit)
          & (R["repeat"] == sp.repeat) & (R.fold == sp.fold)]
    if len(r) == 0:
        raise FileNotFoundError(f"{model} {ds.name} {sp.tag}: no E1 'preprocessed' {fit} row in {main_dir}/results_long.csv")
    r = r.iloc[-1]
    cfg = json.loads(r.config) if isinstance(r.config, str) else {}
    if model == "PLSR":
        return str(r.prep), {}
    params = {k: cfg[k] for k in HYPER_KEYS[model] if k in cfg}
    missing = [k for k in HYPER_KEYS[model] if k not in cfg]
    if missing:
        raise ValueError(f"{model} {ds.name} {sp.tag}: E1 config lacks {missing}")
    return str(r.prep), params


# =============================================================================
# SECTION D - scoring one candidate set of intervals
# =============================================================================
def cv_data(ds, sp, rowwise, prep, fit="refit"):
    """The K year-grouped CV folds of the outer training part on the full spectrum (computed
    once per split; candidates slice the columns). Fit inner: the one pair inner-train /
    inner-val instead (the scores below pool over whatever pairs they get)."""
    if fit == "inner":
        (Z_tr, Z_va), _ = cc.make_inputs(prep, ds, rowwise, sp.train, sp.val, return_stats=True)
        return [(Z_tr, ds.y[sp.train], Z_va, ds.y[sp.val])], 1
    fold_of_row, k = cc.cv_folds(ds, sp)
    folds = []
    for j in range(k):
        fit_rows, val_rows = sp.outer_train[fold_of_row != j], sp.outer_train[fold_of_row == j]
        Z_fit, Z_val = cc.make_inputs(prep, ds, rowwise, fit_rows, val_rows)
        folds.append((Z_fit, ds.y[fit_rows], Z_val, ds.y[val_rows]))
    return folds, k


def score_plsr(folds, mask, max_lv=rp.MAX_LV):
    """Pooled CV RMSE of the best LV <= max_lv on the masked channels. Returns (score, LV, curve)."""
    n = sum(len(y) for _, _, _, y in folds)
    cols = int(mask.sum())
    lmax = min(max_lv, cols)
    pred = np.full((n, lmax), np.nan)
    y_all = np.full(n, np.nan)
    at = 0
    for Z_fit, y_fit, Z_val, y_val in folds:
        B, y_mean = rp.pls_all_lv(Z_fit[:, mask], y_fit, lmax)
        pred[at:at + len(y_val), :B.shape[1]] = Z_val[:, mask] @ B + y_mean
        y_all[at:at + len(y_val)] = y_val
        at += len(y_val)
    curve = rp.rmse_per_lv(pred, y_all)
    lv = int(np.nanargmin(curve)) + 1
    return float(curve[lv - 1]), lv, curve


def score_sk(model, params, folds, mask, device, n_jobs=1):
    """Pooled CV RMSE of SVR / XGBoost with fixed hyperparameters on the masked channels."""
    sub = [(Z_fit[:, mask], y_fit, Z_val[:, mask], y_val) for Z_fit, y_fit, Z_val, y_val in folds]
    return rsx._pooled_rmse(sub, params, model, device, n_jobs)


def score_cnn(model, config, Z_tr, y_tr, Z_va, y_va, mask, device, budget, seed=SELECTION_SEED):
    """Inner-val RMSEP of one training on the masked (zeroed) channels."""
    import run_cnn as rc
    import cnn_train as ct
    epochs, patience = budget
    m = np.asarray(mask, dtype=np.float32)
    res = ct.train_inner(rc.factory(model, Z_tr.shape[1], config), Z_tr * m, y_tr, Z_va * m, y_va,
                         rc.train_cfg(model, config), seed, epochs, patience, device, **rc.train_kwargs(model))
    return float(res["val_rmsep"]), int(res["best_epoch"]), float(res["seconds"])


# =============================================================================
# SECTION E - the forward selection of one (model, split)
# =============================================================================
def forward_selection(out_dir, model, ds, sp, rowwise, prep, params, ivals, device, n_jobs, budget, min_gain,
                      log_name="run_e10", fit="refit"):
    """Returns dict(intervals=[labels], index=[...], scores=[per step], lv=... for PLSR, seconds).
    fit matters for PLSR / SVR / XGBoost only: refit = K-fold CV scores, inner = inner-val scores."""
    labels, masks = [v[0] for v in ivals], [v[1] for v in ivals]
    key = dict(experiment=EXPERIMENT, dataset=ds.name, condition=CONDITION, model=model,
               fit="inner" if model in CNNS else fit, repeat=sp.repeat, fold=sp.fold,
               seed=SELECTION_SEED if model in CNNS else (rsx.XGB_SEED if model == "XGBoost" else None))
    score_type = "inner_val_rmsep" if model in CNNS else ("cv_rmse" if fit == "refit" else "inner_val_rmse")
    t0 = time.perf_counter()
    if model in CNNS:
        (Z_tr, Z_va), _ = cc.make_inputs(prep, ds, rowwise, sp.train, sp.val, return_stats=True)
        y_tr, y_va = ds.y[sp.train], ds.y[sp.val]
    else:
        folds, k = cv_data(ds, sp, rowwise, prep, fit)
    selected, remaining, path, prev, lv_best = [], list(range(len(ivals))), [], float("inf"), None
    step = 0
    while remaining:
        step += 1
        cands = [selected + [i] for i in remaining]
        cand_masks = [union_mask(masks, c) for c in cands]
        extra = [{} for _ in cands]
        if model == "PLSR":
            out = [score_plsr(folds, m) for m in cand_masks]
            scores = [o[0] for o in out]
            extra = [{"LV": o[1]} for o in out]
        elif model in ("SVR", "XGBoost"):
            if model == "SVR" or device == "cpu":
                scores = Parallel(n_jobs=n_jobs, prefer="processes")(
                    delayed(score_sk)(model, params, folds, m, device, 1) for m in cand_masks)
            else:                                            # XGBoost on the GPU: a few fits at a time in threads
                scores = Parallel(n_jobs=min(n_jobs, XGB_GPU_THREADS), prefer="threads")(
                    delayed(score_sk)(model, params, folds, m, device, 1) for m in cand_masks)
        else:
            scores, extra = [], []
            for m in cand_masks:
                v, be, secs = score_cnn(model, params, Z_tr, y_tr, Z_va, y_va, m, device, budget)
                scores.append(v)
                extra.append({"best_epoch": be, "seconds": round(secs, 1)})
        scores = [float(s) if np.isfinite(s) else float("inf") for s in scores]
        best = int(np.argmin(scores))
        gain = (prev - scores[best]) / prev if np.isfinite(prev) else float("inf")
        accept = gain >= min_gain
        rows = []
        for c, s, e in zip(cands, scores, extra):
            rows.append(dict(key, stage="interval", candidate={"step": step, "add": labels[c[-1]],
                                                                "intervals": [labels[i] for i in c], **e},
                             score=s, score_type=score_type, selected=int(accept and c is cands[best])))
        cc.append_selection(out_dir, rows)
        cc.log(f"{ds.name} {sp.tag} {model:13s} step {step:2d}: best + {labels[cands[best][-1]]:9s} {score_type} "
               f"{scores[best]:.4f} (gain {100 * gain if np.isfinite(gain) else float('nan'):.1f} %) -> "
               f"{'added' if accept else 'stop'}", log_name)
        if not accept:
            break
        path.append(dict(step=step, added=labels[cands[best][-1]], score=scores[best], **extra[best]))
        prev = scores[best]
        lv_best = extra[best].get("LV")
        selected.append(remaining.pop(best))
    return dict(intervals=[labels[i] for i in selected], index=selected, path=path, score=prev, lv=lv_best,
                score_type=score_type, seconds=time.perf_counter() - t0, prep=prep)


# =============================================================================
# SECTION F - final models on the selected intervals
# =============================================================================
def final_deterministic(out_dir, model, ds, sp, rowwise, sel, params, device, n_jobs, fit="refit"):
    """PLSR / SVR / XGBoost: refit on the whole outer training part (fit refit) or fitted on the inner-train
    years (fit inner); the test fold predicted once."""
    seed = rsx.XGB_SEED if model == "XGBoost" else None
    key = dict(experiment=EXPERIMENT, dataset=ds.name, condition=CONDITION, model=model, fit=fit,
               repeat=sp.repeat, fold=sp.fold, seed=seed)
    if cc.already_done(out_dir, **key):
        cc.log(f"{ds.name} {sp.tag} {model}: final model already done - skipped", "run_e10")
        return None
    mask = np.asarray(sel["mask"], dtype=bool)
    fit_rows = sp.outer_train if fit == "refit" else sp.train
    with cc.Timer() as t_prep:
        (Z_fit, Z_test), stats = cc.make_inputs(sel["prep"], ds, rowwise, fit_rows, sp.test, return_stats=True)
        Z_fit, Z_test = Z_fit[:, mask], Z_test[:, mask]
    y_fit = ds.y[fit_rows]
    config = {"intervals": sel["intervals"], "n_channels_used": int(mask.sum()), "n_fit": len(fit_rows),
              "selection_score": sel["score"], "selection_path": sel["path"]}
    model_extra = {}
    if model == "PLSR":
        lv = int(sel["lv"])
        with cc.Timer() as t_fit:
            B, y_mean = rp.pls_all_lv(Z_fit, y_fit, lv)
        with cc.Timer() as t_pred:
            y_pred = Z_test @ B[:, lv - 1] + y_mean
        config.update(LV=lv, max_LV=rp.MAX_LV)
        coef_std = B[:, lv - 1]
        model_extra = dict(coef_std=coef_std, coef_prep=coef_std / stats["x_sd"][mask],
                           intercept=y_mean - (stats["x_mean"][mask] / stats["x_sd"][mask]) @ coef_std, LV=lv)
    else:
        with cc.Timer() as t_fit:
            (y_pred,), est = rsx.fit_predict(model, params, Z_fit, y_fit, [Z_test], device, n_jobs)
        with cc.Timer() as t_pred:
            est.predict(Z_test)
        config.update(params)
        if model == "SVR":
            config["n_support"] = int(est.n_support_[0])
        else:
            gain = est.get_booster().get_score(importance_type="gain")
            model_extra = dict(gain_importance=np.array([gain.get(f"f{i}", 0.0) for i in range(int(mask.sum()))]))
    P = pd.DataFrame(dict(key, set="test", sample_id=sp.test, ID=ds.ids[sp.test], Year=ds.year[sp.test],
                          year_group=ds.year_group[sp.test], y_true=ds.y[sp.test], y_pred=y_pred))
    cc.append_predictions(out_dir, P)
    mdir = Path(out_dir) / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    np.savez(mdir / f"{model}__{ds.split_dir.name}__{CONDITION}__{fit}__{sp.tag}.npz", prep=sel["prep"],
             intervals=np.array(sel["intervals"]), wavelengths=ds.wl[mask], mask=mask,
             x_mean=stats["x_mean"][mask], x_sd=stats["x_sd"][mask],
             msc_reference=stats["msc_reference"] if stats["msc_reference"] is not None else np.array([]),
             **model_extra)
    m = cc.metrics(ds.y[sp.test], y_pred)
    cc.append_result(out_dir, dict(
        key, **m, n_train=len(sp.outer_train), n_test=len(sp.test), val_rmsep=sel["score"],
        select_seconds=sel["seconds"], train_seconds=t_fit.seconds, predict_seconds=t_pred.seconds,
        preprocess_seconds=t_prep.seconds, peak_gpu_mb=np.nan, n_params=np.nan, prep=sel["prep"], config=config,
        best_epoch=np.nan, n_channels=ds.n_channels, scheme=sp.scheme))
    return m


def final_cnn(out_dir, model, ds, sp, rowwise, sel, config, device, seeds, budget):
    """CNN-Baseline / CNN-RS: the E1 final protocol (5 seeds x inner fit + refit) with the mask."""
    import run_cnn as rc
    cfg = dict(config, intervals=sel["intervals"], n_channels_used=int(np.sum(sel["mask"])),
               selection_score=sel["score"])
    rc.final_fits(out_dir, model, ds, sp, rowwise, CONDITION, sel["prep"], cfg, seeds, budget, device,
                  sel["seconds"], refit=True, log_name="run_e10", experiment=EXPERIMENT,
                  mask=np.asarray(sel["mask"], dtype=np.float32))


# =============================================================================
# SECTION G - main loop
# =============================================================================
def run(models=None, datasets=None, splits=None, out=OUT, main=MAIN, device="auto", n_jobs=-1, quick=False,
        min_gain=MIN_GAIN, deterministic=True, fits=("refit",)):
    models = models or MODELS
    fits = list(fits or ("refit",))
    datasets = datasets or DATASETS
    if quick:
        out = "_quick_e10"
    out_dir = Path(out) if Path(out).is_absolute() else cc.RESULTS_DIR / out
    main_dir = Path(main) if Path(main).is_absolute() else cc.RESULTS_DIR / main
    out_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = os.cpu_count() if n_jobs in (-1, None) else n_jobs
    need_torch = any(m in CNNS for m in models)
    torch_device = None
    if need_torch:
        import cnn_train as ct
        torch_device = ct.setup_device(deterministic)
    xgb_device = rsx.resolve_device(device) if "XGBoost" in models else "cpu"
    if quick:
        search, final, seeds = QUICK["search"], QUICK["final"], QUICK["seeds"]
    else:
        import run_cnn as rc
        B = rc.budgets(False)
        search, final, seeds = B["search"], B["final"], rc.FINAL_SEEDS
    cc.write_run_config(out_dir, "run_e10", dict(
        experiment=EXPERIMENT, models=models, datasets=datasets, splits=splits or "all", out=str(out_dir),
        main=str(main_dir), condition=CONDITION, interval_nm=INTERVAL_NM, min_gain=min_gain,
        selection_seed=SELECTION_SEED, cnn_search_budget=search, cnn_final_budget=final, final_seeds=seeds,
        hyperparameters="fixed to the E1 selection (SVR, XGBoost); PLSR re-selects LV 1-20 per step",
        xgb_device=xgb_device, n_jobs=n_jobs, quick=quick, variant=cc.configure(), deterministic_fits=fits))
    cc.log(f"start: models {models}, datasets {datasets}, out {out_dir.name}, E1 selections from {main_dir.name}"
           + (" (QUICK)" if quick else ""), "run_e10")
    for key in datasets:
        ds = cc.load_dataset(key)
        rowwise = cc.rowwise_preprocessings(ds.X)
        ivals = intervals_of(ds.wl)
        cc.log(f"{ds.name}: {len(ivals)} intervals of {INTERVAL_NM:g} nm: {', '.join(v[0] for v in ivals)}", "run_e10")
        for sp in cc.iter_splits(ds):
            if splits and sp.tag not in splits:
                continue
            for model in models:
                for fit in (["inner"] if model in CNNS else fits):      # the networks: one selection for both fits
                    tag = model if model in CNNS else f"{model} ({fit})"
                    prep, params = e1_selection(main_dir, model, ds, sp, fit)
                    # 1) the forward selection (reused from selected/*.json when it was finished earlier)
                    sel = load_sel(out_dir, model, ds, sp, fit=fit)
                    if sel is None:
                        fs = forward_selection(out_dir, model, ds, sp, rowwise, prep, params, ivals,
                                               torch_device if model in CNNS else xgb_device, n_jobs, search, min_gain,
                                               fit=fit)
                        mask = union_mask([v[1] for v in ivals], fs["index"])
                        sel = save_sel(out_dir, model, ds, sp, dict(
                            prep=prep, intervals=fs["intervals"], mask=mask.astype(int).tolist(), score=fs["score"],
                            score_type=fs["score_type"], lv=fs["lv"], path=fs["path"], seconds=fs["seconds"],
                            params=params if model not in CNNS else None, select_seconds=fs["seconds"]), fit=fit)
                        cc.log(f"{ds.name} {sp.tag} {tag:13s}: selected {len(fs['intervals'])} intervals "
                               f"{fs['intervals']} ({fs['score_type']} {fs['score']:.4f}; {fs['seconds']:.0f} s)", "run_e10")
                    else:
                        cc.log(f"{ds.name} {sp.tag} {tag:13s}: selection read back ({len(sel['intervals'])} intervals)", "run_e10")
                    # 2) the final models
                    if model in CNNS:
                        final_cnn(out_dir, model, ds, sp, rowwise, sel, params, torch_device, seeds, final)
                    else:
                        m = final_deterministic(out_dir, model, ds, sp, rowwise, sel, params, xgb_device, n_jobs, fit)
                        if m is not None:
                            cc.log(f"{ds.name} {sp.tag} {tag:13s} final model ({fit}) on {len(sel['intervals'])} intervals: "
                                   f"test RMSEP {m['rmsep']:.4f}  R2 {m['r2']:.3f}", "run_e10")
    cc.log(f"done: {out_dir}", "run_e10")
    print(f"\nresults in {out_dir}")


def selftest():
    """Intervals and masks on a synthetic axis; the forward-selection bookkeeping on a toy score."""
    wl = np.arange(1100, 2500, 2.0)
    iv = intervals_of(wl)
    assert len(iv) == 14 and iv[0][0] == "1100-1198" and iv[-1][0] == "2400-2498", [v[0] for v in iv]
    assert all(int(m.sum()) == 50 for _, m in iv) and union_mask([m for _, m in iv], range(14)).all()
    print("check 1 passed: 14 intervals of 50 channels cover 1100-2498 nm")
    wl_x = np.arange(1100, 2500, 2.0)                        # the XDS file cut to >= 1100 nm has the same axis
    assert len(intervals_of(wl_x)) == 14
    print("check 2 passed: XDS axis (cut to 1100 nm) gives the same 14 intervals")
    # toy forward selection: score = 1 / (number of 'good' intervals selected) + 0.001 * n
    good = {2, 5, 9}
    sel, rem, prev = [], list(range(14)), float("inf")
    for _ in range(14):
        cands = [sel + [i] for i in rem]
        sc = [1.0 / (1 + len(good & set(c))) + 0.001 * len(c) for c in cands]
        b = int(np.argmin(sc))
        if np.isfinite(prev) and (prev - sc[b]) / prev < MIN_GAIN:
            break
        prev = sc[b]
        sel.append(rem.pop(b))
    assert set(sel) == good, sel
    print(f"check 3 passed: the toy selection stops after the {len(good)} informative intervals ({MIN_GAIN:.0%} rule)")
    print("All self-test checks passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E10 forward interval selection.")
    p.add_argument("--models", nargs="*", default=None, choices=MODELS, help="default: all five")
    p.add_argument("--datasets", nargs="*", default=None, help=f"default: {DATASETS}")
    p.add_argument("--splits", nargs="*", default=None, help="split tags such as r0_f0; default: all")
    p.add_argument("--out", default=OUT)
    p.add_argument("--main", default=MAIN, help="results folder with the E1 selections (default main)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="XGBoost device")
    p.add_argument("--n-jobs", type=int, default=-1, help="parallel candidates of SVR / XGBoost-cpu (-1 = all cores)")
    p.add_argument("--min-gain", type=float, default=MIN_GAIN)
    p.add_argument("--no-deterministic", action="store_true")
    p.add_argument("--quick", action="store_true", help="tiny CNN budgets, results in results/_quick_e10/")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--fits", nargs="*", default=["refit"], choices=["refit", "inner"],
                   help="fits of PLSR / SVR / XGBoost (default refit; the networks are unaffected)")
    cc.add_variant_args(p)
    args, _ = p.parse_known_args()
    cc.apply_variant_args(args)
    if args.selftest:
        selftest()
    else:
        run(args.models, args.datasets, args.splits, args.out, args.main, args.device, args.n_jobs, args.quick,
            args.min_gain, not args.no_deterministic, args.fits)
