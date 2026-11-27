#!/usr/bin/env python3
"""
run_plsr.py
===========
PLSR for every outer split and the two input conditions (raw, preprocessed), and the PLSR runs of the
analysis of the convolutional layer.

    python code/run_plsr.py                                # all six datasets -> results/main/
    python code/run_plsr.py --datasets wheat_protein_xds --splits r0_f0      # one split, as a check
    python code/run_plsr.py --conditions fd snv            # PLSR with one fixed preprocessing
    python code/run_plsr.py --conditions transplant        # PLSR on spectra filtered with the kernel learned by
                                                           # CNN-Baseline (needs the models saved by run_cnn.py)
    python code/run_plsr.py --max-lv 40 --out plsr_lv40    # sensitivity analysis: up to 40 latent variables
    python code/run_plsr.py --selftest                     # the PLS routine against scikit-learn (no data needed)

One PLS fit per training set gives the models with 1 to 40 latent variables (LMAX); the number is selected
among 1 to 20 (MAX_LV). Each outer split and condition gets two final models, written as two rows that
differ in the column `fit`:

    inner   preprocessing and number of latent variables selected on the inner-validation years; the model
            is fitted on the inner-training years
    refit   selected by year-grouped cross-validation inside the outer training part; the model is fitted on
            the whole outer training part

The outer test years are predicted once by each final model. The options --splits-dir, --wl-min and
--drop-years (see csbj_common.configure), together with --experiment and --out, run the sensitivity
analyses into their own result folders.
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc

# =============================================================================
# SECTION A - settings
# =============================================================================
EXPERIMENT = "E1"
MODEL = "PLSR"
MAIN_CONDITIONS = ("raw", "preprocessed")
E3_EXPERIMENT = "E3"                     # fixed preprocessings and the kernel transplant
TRANSPLANT_SEEDS = [42, 43, 44, 45, 46]  # the final seeds of CNN-Baseline (run_cnn.py FINAL_SEEDS)
TRANSPLANT_SOURCE = "CNN-Baseline"       # whose raw-condition refit kernels are transplanted
LMAX = 40          # LVs fitted: one PLS fit per training set gives the models with 1..40 LVs
MAX_LV = 20        # selection limit of the main analysis; 40 = sensitivity analysis
OUT = "main"       # results/main/; a sensitivity analysis gets its own folder


# =============================================================================
# SECTION B - PLS1 on standardized inputs: all 1..K latent variables from one fit
# =============================================================================
def pls_all_lv(Z, y, max_lv):
    """
    PLS regression with one response on inputs that are already centred and scaled (Z, n x p)
    and a response y (n,). Returns (B, y_mean) where B is p x K, column k-1 holding the
    regression coefficients of the model with k latent variables, K = min(max_lv, n-1, p).
    Predictions of all K models at once:  Z_new @ B + y_mean.

    This is the "improved kernel PLS" of Dayal & MacGregor (1997, algorithm 1): it iterates
    on the small cross-product matrices X'X (p x p) and X'y (p) instead of the n x p data,
    which makes it fast when n >> p (wheat: 3,200 rows x 700 channels). For one response it
    gives the same models as the NIPALS algorithm of scikit-learn's
    PLSRegression(scale=False) - the self-test of this file checks that.
    """
    y = np.asarray(y, float)
    y_mean = y.mean()
    XtX = Z.T @ Z                                     # p x p
    Xty = Z.T @ (y - y_mean)                          # p
    K = min(max_lv, len(y) - 1, Z.shape[1])
    R = np.zeros((Z.shape[1], K))                     # rotations that act on the original Z
    P = np.zeros_like(R)                              # x-loadings
    q = np.zeros(K)                                   # y-loadings
    for a in range(K):
        w = Xty / np.linalg.norm(Xty)                 # weight vector = direction of X'y (PLS1)
        r = w - R[:, :a] @ (P[:, :a].T @ w)           # make it act on the ORIGINAL (undeflated) Z
        tt = r @ XtX @ r                              # squared norm of the score vector t = Z r
        P[:, a] = XtX @ r / tt
        q[a] = (r @ Xty) / tt
        Xty = Xty - tt * q[a] * P[:, a]               # deflate the cross-product only
        R[:, a] = r
    B = np.cumsum(R * q, axis=1)                      # coefficients of the 1..K-LV models
    return B, y_mean


def rmse_per_lv(pred, y):
    """RMSE of every column of pred (= of every number of LVs)."""
    return np.sqrt(np.mean((pred - np.asarray(y, float)[:, None]) ** 2, axis=0))


def choose(curves, max_lv):
    """The (preprocessing, LV) with the lowest selection RMSE among LV <= max_lv.
    Ties: the first preprocessing in the order of the list and the smaller LV."""
    best_prep = min(curves, key=lambda p: np.min(curves[p][:max_lv]))
    best_lv = int(np.argmin(curves[best_prep][:max_lv])) + 1
    return best_prep, best_lv


# =============================================================================
# SECTION C - the two protocols for one split and one input condition
# =============================================================================
def preps_of(condition):
    """The candidate preprocessings of a condition: 'raw' -> none only; 'preprocessed' -> the
    12 preprocessings; any preprocessing name -> that one, fixed."""
    if condition == "raw":
        return ["none"]
    if condition == "preprocessed":
        return list(cc.PREPROCESSINGS)
    if condition in cc.PREPROCESSINGS:
        return [condition]
    raise ValueError(f"unknown condition {condition!r}: use raw, preprocessed, transplant or one of {cc.PREPROCESSINGS}")


def refit_protocol(ds, sp, rowwise, preps, max_lv=MAX_LV, lmax=LMAX):
    """Year-grouped CV selection (over the given preprocessings x LV) on the whole outer
    training part, then refit on all of it."""
    fold_of_row, k = cc.cv_folds(ds, sp)
    y_outer = ds.y[sp.outer_train]
    curves = {}
    with cc.Timer() as t_sel:
        for prep in preps:
            cv_pred = np.full((len(sp.outer_train), lmax), np.nan)
            for j in range(k):
                fit_rows = sp.outer_train[fold_of_row != j]        # K-1 folds of whole years
                val_rows = sp.outer_train[fold_of_row == j]        # the held-out years
                Z_fit, Z_val = cc.make_inputs(prep, ds, rowwise, fit_rows, val_rows)
                B, y_mean = pls_all_lv(Z_fit, ds.y[fit_rows], lmax)
                cv_pred[fold_of_row == j, :B.shape[1]] = Z_val @ B + y_mean
            if np.isnan(cv_pred).any():
                raise RuntimeError(f"{ds.name} {sp.tag} {prep}: a CV fold has fewer than {lmax} LVs")
            curves[prep] = rmse_per_lv(cv_pred, y_outer)           # CV RMSE for LV = 1..lmax
    best_prep, best_lv = choose(curves, max_lv)

    # final model: the chosen (preprocessing, LV), fitted on the WHOLE outer training part
    with cc.Timer() as t_prep:
        (Z_fit, Z_test), stats = cc.make_inputs(best_prep, ds, rowwise, sp.outer_train, sp.test,
                                                return_stats=True)
    with cc.Timer() as t_fit:
        B, y_mean = pls_all_lv(Z_fit, y_outer, best_lv)
    with cc.Timer() as t_pred:
        y_pred = Z_test @ B[:, best_lv - 1] + y_mean                # the ONE use of the test fold
    config = {"LV": best_lv, "max_LV": max_lv, "LV_fitted": lmax, "K_cv_folds": k,
              "n_fit": len(sp.outer_train)}
    return dict(prep=best_prep, lv=best_lv, curves=curves, stage="cv_curve", score_type="cv_rmse",
                y_pred=y_pred, val_pred=None, coef=B[:, best_lv - 1], y_mean=y_mean, stats=stats, config=config,
                select_seconds=t_sel.seconds, train_seconds=t_fit.seconds, predict_seconds=t_pred.seconds,
                preprocess_seconds=t_prep.seconds)


def inner_protocol(ds, sp, rowwise, preps, max_lv=MAX_LV, lmax=LMAX):
    """Selection on the inner validation years, final model = the inner-train fit (no refit)."""
    curves, kept = {}, {}
    with cc.Timer() as t_sel:
        for prep in preps:
            with cc.Timer() as t_prep:
                (Z_tr, Z_va, Z_te), stats = cc.make_inputs(prep, ds, rowwise, sp.train, sp.val, sp.test,
                                                           return_stats=True)
            with cc.Timer() as t_fit:
                B, y_mean = pls_all_lv(Z_tr, ds.y[sp.train], lmax)
            val_pred = Z_va @ B + y_mean
            curves[prep] = rmse_per_lv(val_pred, ds.y[sp.val])     # inner-val RMSE for LV = 1..lmax
            kept[prep] = (B, y_mean, Z_te, val_pred, stats, t_prep.seconds, t_fit.seconds)
    best_prep, best_lv = choose(curves, max_lv)
    B, y_mean, Z_te, val_pred, stats, prep_s, fit_s = kept[best_prep]
    with cc.Timer() as t_pred:
        y_pred = Z_te @ B[:, best_lv - 1] + y_mean
    config = {"LV": best_lv, "max_LV": max_lv, "LV_fitted": lmax, "n_fit": len(sp.train), "n_val": len(sp.val)}
    return dict(prep=best_prep, lv=best_lv, curves=curves, stage="holdout_curve", score_type="inner_val_rmse",
                y_pred=y_pred, val_pred=val_pred[:, best_lv - 1], coef=B[:, best_lv - 1], y_mean=y_mean,
                stats=stats, config=config, select_seconds=t_sel.seconds, train_seconds=fit_s,
                predict_seconds=t_pred.seconds, preprocess_seconds=prep_s)


# =============================================================================
# SECTION D - writing everything of one final model
# =============================================================================
def write_outputs(out_dir, ds, sp, condition, fit, res, experiment=EXPERIMENT, seed=None, extra_model=None):
    key = dict(experiment=experiment, dataset=ds.name, condition=condition, model=MODEL, fit=fit,
               repeat=sp.repeat, fold=sp.fold, seed=seed)

    # 1) selection scores of every candidate (preprocessing x LV)
    rows = []
    for prep, curve in res["curves"].items():
        for i, score in enumerate(curve):
            rows.append(dict(key, stage=res["stage"], candidate={"prep": prep, "LV": i + 1}, score=float(score),
                             score_type=res["score_type"], selected=int(prep == res["prep"] and i + 1 == res["lv"])))
    cc.append_selection(out_dir, rows)

    # 2) per-sample predictions: test (both fits) and inner-val (inner fit only)
    def frame(rows_, y_pred, set_name):
        return pd.DataFrame(dict(key, set=set_name, sample_id=rows_, ID=ds.ids[rows_], Year=ds.year[rows_],
                                 year_group=ds.year_group[rows_], y_true=ds.y[rows_], y_pred=y_pred))
    P = frame(sp.test, res["y_pred"], "test")
    if res["val_pred"] is not None:
        P = pd.concat([P, frame(sp.val, res["val_pred"], "inner_val")], ignore_index=True)
    cc.append_predictions(out_dir, P)

    # 3) the model itself: regression coefficients (one per wavelength) and what is needed to
    #    apply them to new spectra (preprocessing, msc reference, standardization mean / SD)
    st = res["stats"]
    coef_std = res["coef"]                                            # on standardized inputs
    coef_prep = coef_std / st["x_sd"]                                 # on the preprocessed spectrum
    intercept = res["y_mean"] - (st["x_mean"] / st["x_sd"]) @ coef_std
    model_dir = Path(out_dir) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    seed_tag = f"__seed{seed}" if seed is not None else ""
    np.savez(model_dir / f"{MODEL}__{ds.split_dir.name}__{condition}__{fit}__{sp.tag}{seed_tag}.npz",
             prep=res["prep"], LV=res["lv"], wavelengths=ds.wl, coef_std=coef_std, coef_prep=coef_prep,
             intercept=intercept, x_mean=st["x_mean"], x_sd=st["x_sd"], y_mean=res["y_mean"],
             msc_reference=st["msc_reference"] if st["msc_reference"] is not None else np.array([]),
             note="prediction = preprocess(x) @ coef_prep + intercept  (msc uses msc_reference; "
                  "'transplant': preprocess = cnn_controls.transplant_features with the stored kernel)",
             **(extra_model or {}))

    # 4) the result row - written LAST, so that 'done' means everything above was written too
    m = cc.metrics(ds.y[sp.test], res["y_pred"])
    cc.append_result(out_dir, dict(
        key, **m, n_train=len(sp.outer_train), n_test=len(sp.test), val_rmsep=float(res["curves"][res["prep"]][res["lv"] - 1]),
        select_seconds=res["select_seconds"], train_seconds=res["train_seconds"], predict_seconds=res["predict_seconds"],
        preprocess_seconds=res["preprocess_seconds"], peak_gpu_mb=np.nan, n_params=np.nan,
        prep=res["prep"], config=res["config"], best_epoch=np.nan, n_channels=ds.n_channels, scheme=sp.scheme))
    return m


# =============================================================================
# SECTION E - main loop
# =============================================================================
def transplant_inputs(out_dir, ds, sp, seed, fit="refit"):
    """
    The transplanted preprocessing of one (split, seed, fit): the kernel and the standardization
    statistics of the raw-condition CNN-Baseline model of that fit (refit = the refitted network,
    inner = the early-stopped network), read from results/main/models/, applied to the raw
    spectra (cnn_controls.transplant_features). Returns (rowwise dict with the one entry
    'transplant', a dict for the config / model file), or None when the network has not been
    trained yet.
    """
    path = Path(out_dir) / "models" / f"{TRANSPLANT_SOURCE}__{ds.split_dir.name}__raw__{fit}__{sp.tag}__seed{seed}.pt"
    if not path.is_file():
        return None
    import torch                                                   # only needed here
    import cnn_controls as ctrl
    saved = torch.load(path, map_location="cpu", weights_only=False)
    w, b = ctrl.raw_kernel(saved["state_dict"])
    w_eff, _ = ctrl.effective_kernel(saved["state_dict"])
    F = ctrl.transplant_features(ds.X, saved["x_mean"], saved["x_sd"], w, b)
    info = dict(source_model=path.name, kernel=w.tolist(), kernel_bias=b, kernel_effective=w_eff.tolist(),
                diagnostics={k: v for k, v in ctrl.filter_diagnostics(w_eff).items() if not k.startswith("cos[")})
    model_extra = dict(kernel=w, kernel_bias=b, kernel_x_mean=saved["x_mean"], kernel_x_sd=saved["x_sd"],
                       source_model=path.name)
    return {"transplant": F}, info, model_extra


def run(datasets=None, splits=None, max_lv=MAX_LV, lmax=LMAX, out=OUT, experiment=None, conditions=None):
    out_dir = Path(out) if Path(out).is_absolute() else cc.RESULTS_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = datasets or list(cc.DATASETS)
    conditions = conditions or list(MAIN_CONDITIONS)
    cc.write_run_config(out_dir, "run_plsr", dict(experiment=experiment or "E1 / E3 by condition", model=MODEL,
                                                  datasets=datasets, splits=splits or "all", max_lv=max_lv,
                                                  lv_fitted=lmax, out=str(out_dir), preprocessings=cc.PREPROCESSINGS,
                                                  conditions=conditions, fits=cc.FITS, variant=cc.configure()))
    done_now = []
    for key in datasets:
        ds = cc.load_dataset(key)                                  # also verifies the frozen manifest
        rowwise = cc.rowwise_preprocessings(ds.X)                  # the 11 sample-wise preprocessings, once
        for sp in cc.iter_splits(ds):
            if splits and sp.tag not in splits:
                continue
            for condition in conditions:
                # which experiment label, which fits, which seeds, which inputs
                exp = experiment or (EXPERIMENT if condition in MAIN_CONDITIONS else E3_EXPERIMENT)
                if condition == "transplant":                     # both fits, each with its own kernels
                    jobs = [(fit, seed) for fit in cc.FITS for seed in TRANSPLANT_SEEDS]
                else:
                    jobs = [(fit, None) for fit in cc.FITS]
                for fit, seed in jobs:
                    k = dict(experiment=exp, dataset=ds.name, condition=condition, model=MODEL,
                             fit=fit, repeat=sp.repeat, fold=sp.fold, seed=seed)
                    if cc.already_done(out_dir, **k):
                        cc.log(f"{ds.name} {sp.tag} {condition} {fit}{'' if seed is None else f' seed {seed}'}: "
                               f"already in results_long.csv - skipped", "run_plsr")
                        continue
                    extra_model, info = None, None
                    if condition == "transplant":
                        got = transplant_inputs(out_dir, ds, sp, seed, fit)
                        if got is None:
                            cc.log(f"{ds.name} {sp.tag} transplant seed {seed}: no {TRANSPLANT_SOURCE} raw {fit} model "
                                   f"in {out_dir.name}/models/ yet - skipped (run run_cnn.py first)", "run_plsr")
                            continue
                        inputs, info, extra_model = got
                        preps = ["transplant"]
                    else:
                        inputs, preps = rowwise, preps_of(condition)
                    protocol = refit_protocol if fit == "refit" else inner_protocol
                    res = protocol(ds, sp, inputs, preps, max_lv, lmax)
                    if info:
                        res["config"].update(info)
                    m = write_outputs(out_dir, ds, sp, condition, fit, res, exp, seed, extra_model)
                    sel = res["curves"][res["prep"]][res["lv"] - 1]
                    cc.log(f"{ds.name} {sp.tag} {condition:12s} {fit:5s}{'' if seed is None else f' s{seed}'}: "
                           f"{res['prep']:11s} LV {res['lv']:2d}  {res['score_type']} {sel:.4f}  "
                           f"test RMSEP {m['rmsep']:.4f}  R2 {m['r2']:.3f}  ({res['select_seconds']:.1f} s selection)", "run_plsr")
                    done_now.append(dict(dataset=ds.name, split=sp.tag, condition=condition, fit=fit, seed=seed,
                                         prep=res["prep"], LV=res["lv"], sel_rmse=round(float(sel), 4),
                                         test_rmsep=round(m["rmsep"], 4), r2=round(m["r2"], 3), n_test=len(sp.test)))
    if done_now:
        print("\nfinished in this run:")
        print(pd.DataFrame(done_now).to_string(index=False))
    print(f"\nresults in {out_dir}")
    return pd.DataFrame(done_now)


# =============================================================================
# SECTION F - self-test of the PLS routine against scikit-learn (no data files needed)
# =============================================================================
def selftest():
    from sklearn.cross_decomposition import PLSRegression
    rng = np.random.default_rng(0)
    n, p = 300, 120
    Z = rng.normal(size=(n, p))
    y = Z[:, :5] @ rng.normal(size=5) + 0.3 * rng.normal(size=n)
    Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
    B, y_mean = pls_all_lv(Z, y, 12)
    worst = 0.0
    for k in (1, 3, 8, 12):
        ref = PLSRegression(n_components=k, scale=False).fit(Z, y)
        worst = max(worst, float(np.abs(ref.coef_.ravel() - B[:, k - 1]).max()))
    assert worst < 1e-8, f"kernel PLS and scikit-learn differ: max |difference| {worst}"
    print(f"self-test passed: kernel PLS = scikit-learn PLSRegression(scale=False), max |diff| {worst:.1e}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PLSR with year-grouped CV selection and refit (E1).")
    p.add_argument("--datasets", nargs="*", default=None, help=f"dataset keys; default: all of {list(cc.DATASETS)}")
    p.add_argument("--splits", nargs="*", default=None, help="split tags such as r0_f0; default: all")
    p.add_argument("--max-lv", type=int, default=MAX_LV, help="selection limit of the LVs (20 main, 40 sensitivity)")
    p.add_argument("--lmax", type=int, default=LMAX, help="LVs fitted (the selection curves run to this number)")
    p.add_argument("--out", default=OUT, help="results sub-folder (main) or an absolute path")
    p.add_argument("--conditions", nargs="*", default=None,
                   help="raw preprocessed (default, E1); fd / snv / snv-fd ... = one fixed preprocessing (E3); "
                        "transplant = E3 kernel transplant")
    p.add_argument("--experiment", default=None, help="label override; default E1 for raw/preprocessed, E3 otherwise")
    p.add_argument("--selftest", action="store_true", help="check the PLS routine against scikit-learn and exit")
    cc.add_variant_args(p)                                         # --splits-dir / --wl-min / --drop-years (E12, E11, no1993)
    args, _ = p.parse_known_args()                                 # Jupyter adds its own arguments
    if args.selftest:
        selftest()
    else:
        if args.max_lv > args.lmax:
            p.error("--max-lv cannot exceed --lmax")
        cc.apply_variant_args(args)
        run(args.datasets, args.splits, args.max_lv, args.lmax, args.out, args.experiment, args.conditions)
