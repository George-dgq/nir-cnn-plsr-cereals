#!/usr/bin/env python3
"""
run_svr_xgb.py
==============
SVR and XGBoost for every outer split and the two input conditions (raw, preprocessed).

    python code/run_svr_xgb.py --models SVR --fits inner --n-jobs 8
    python code/run_svr_xgb.py --models XGBoost --fits inner --device cuda
    python code/run_svr_xgb.py --models SVR --datasets wheat_protein_xds --splits r0_f0      # one split, as a check

--fits chooses the final models of each outer split (default: both); they are written as rows that differ
in the column `fit`:

    inner   the candidates are scored on the inner-validation years; the selected model is fitted on the
            inner-training years
    refit   the candidates are scored by year-grouped cross-validation inside the outer training part; the
            selected configuration is fitted on the whole outer training part

The search spaces (the SVR grid; the XGBoost random search, whose candidates are drawn with a fixed seed
per split) and the grids of the preprocessing screen are the settings of SECTION A; they are written to the
run-configuration log of every run. The outer test years are predicted once by each final model. Results
go to results/main/ (or --out). The options --splits-dir, --wl-min and --drop-years (see
csbj_common.configure), together with --experiment and --out, run the sensitivity analyses.
"""

import sys
import json
import time
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.svm import SVR
from sklearn.model_selection import ParameterGrid, ParameterSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc

try:
    import xgboost as xgb
except ImportError:                      # SVR still works without xgboost
    xgb = None

# =============================================================================
# SECTION A - settings
# =============================================================================
EXPERIMENT = "E1"
OUT = "main"
MODELS = ["SVR", "XGBoost"]

# --- SVR: full grid of the manuscript (8 x 8 x 6 = 384) and the 3 x 3 screening grid ---
SVR_FIXED = dict(kernel="rbf", cache_size=1000)                       # cache_size: 1 GB kernel cache
SVR_GRID = {"C": [0.1, 1, 10, 50, 100, 500, 1000, 5000],
            "gamma": ["scale", "auto", 0.0001, 0.001, 0.01, 0.1, 1, 10],
            "epsilon": [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]}
SVR_SCREEN_GRID = {"C": [10, 100, 1000], "gamma": [0.0001, 0.001, 0.01], "epsilon": [0.1]}

# --- XGBoost: the 9 distributions of the manuscript, 150 draws, and the screening config ---
XGB_FIXED = dict(objective="reg:squarederror", tree_method="hist", verbosity=0)
XGB_SEED = 42                                                         # XGBoost uses one seed
XGB_N_ITER = 150
XGB_DIST = {"n_estimators": [50, 100, 200, 300, 500, 800, 1000, 1500],
            "learning_rate": [0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3],
            "max_depth": [3, 4, 5, 6, 7, 8, 9, 10, 12, 15],
            "min_child_weight": [1, 2, 3, 5, 7, 10, 15],
            "subsample": [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
            "gamma": [0, 0.05, 0.1, 0.2, 0.5, 1, 2],
            "reg_alpha": [0, 0.001, 0.01, 0.05, 0.1, 0.5, 1, 2],
            "reg_lambda": [0.5, 1, 1.5, 2, 3, 5, 10, 20]}
XGB_SCREEN_GRID = {"n_estimators": [500], "max_depth": [6], "learning_rate": [0.05],
                   "subsample": [0.8], "colsample_bytree": [0.8]}
XGB_CANDIDATES_PER_SPLIT = True          # every split draws its own candidates

# --- a tiny search for --quick (pipeline check only) ---
QUICK_SVR_GRID = {"C": [10, 100], "gamma": [0.001, 0.01], "epsilon": [0.1]}
QUICK_SVR_SCREEN = {"C": [100], "gamma": [0.001], "epsilon": [0.1]}
QUICK_XGB_N_ITER = 4
QUICK_XGB_DIST = {**XGB_DIST, "n_estimators": [50, 100], "max_depth": [3, 4]}
QUICK_XGB_SCREEN = {"n_estimators": [100], "max_depth": [4], "learning_rate": [0.1]}


# =============================================================================
# SECTION B - candidates
# =============================================================================
def svr_candidates(grid=SVR_GRID):
    """All combinations of the grid, in a fixed order (384 for the full grid)."""
    return list(ParameterGrid(grid))


def xgb_candidates(seed, n_iter=XGB_N_ITER, dist=XGB_DIST):
    """n_iter random draws from the distributions - exactly what RandomizedSearchCV draws
    for the same random_state (ParameterSampler is its sampling engine). With lists, every
    value is equally likely; the same configuration can in principle be drawn twice."""
    return [dict(p) for p in ParameterSampler(dist, n_iter=n_iter, random_state=seed)]


def candidate_seed(sp):
    """Seed of the XGBoost candidate draw of one split."""
    return cc.MASTER_SEED + 1000 * sp.repeat + 17 * sp.fold + 1 if XGB_CANDIDATES_PER_SPLIT else XGB_SEED


# =============================================================================
# SECTION C - fitting one candidate and predicting (y standardized inside)
# =============================================================================
def make_model(model, params, device="cpu", n_jobs=1):
    if model == "SVR":
        return SVR(**SVR_FIXED, **params)
    if model == "XGBoost":
        if xgb is None:
            raise ImportError("xgboost is not installed in this environment")
        return xgb.XGBRegressor(**XGB_FIXED, random_state=XGB_SEED, device=device,
                                n_jobs=(1 if device == "cuda" else n_jobs), **params)
    raise ValueError(f"unknown model {model}")


def fit_predict(model, params, Z_fit, y_fit, Z_evals, device="cpu", n_jobs=1):
    """
    Fits one configuration on (Z_fit, y_fit) and predicts every matrix in Z_evals.
    y is standardized with the mean and SD of y_fit (the manuscript did the same: SVR's
    epsilon is defined on the y scale); predictions are returned in the original units.
    Returns (list of prediction arrays, fitted estimator).
    """
    y_mean, y_sd = float(np.mean(y_fit)), float(np.std(y_fit, ddof=1))
    est = make_model(model, params, device, n_jobs)
    est.fit(Z_fit, (np.asarray(y_fit, float) - y_mean) / y_sd)
    return [est.predict(Z) * y_sd + y_mean for Z in Z_evals], est


def _pooled_rmse(folds, params, model, device, n_jobs):
    """Pooled out-of-fold RMSE of one candidate over a list of (Z_fit, y_fit, Z_val, y_val)."""
    sq, n = 0.0, 0
    for Z_fit, y_fit, Z_val, y_val in folds:
        (pred,), _ = fit_predict(model, params, Z_fit, y_fit, [Z_val], device, n_jobs)
        sq += float(np.sum((pred - y_val) ** 2))
        n += len(y_val)
    return float(np.sqrt(sq / n))


def score_candidates(model, candidates, folds, device="cpu", n_jobs=1):
    """
    Scores every candidate on the same folds. folds = [(Z_fit, y_fit, Z_val, y_val), ...]:
    K year-grouped CV folds (refit protocol) or the single inner-train / inner-val pair
    (inner protocol). Returns an array of pooled RMSEs, one per candidate, in candidate order.
    How the candidates are spread over the hardware (the scores do not depend on it):
      SVR               n_jobs parallel processes (joblib), one candidate per task
      XGBoost on cpu    n_jobs parallel processes, each estimator single-threaded - on data of
                        this size (<= 5,000 rows x 700 channels) that is faster than one
                        multi-threaded estimator after the other
      XGBoost on cuda   n_jobs parallel THREADS sharing the one GPU (xgboost releases the GIL
                        while it trains); small data sets keep a GPU latency-bound, so a few
                        threads raise its utilisation. n_jobs = 1 -> one fit after the other.
    """
    if len(candidates) > 1 and n_jobs != 1:
        if model == "SVR" or device == "cpu":
            scores = Parallel(n_jobs=n_jobs, prefer="processes")(
                delayed(_pooled_rmse)(folds, p, model, device, 1) for p in candidates)
        else:
            scores = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_pooled_rmse)(folds, p, model, device, 1) for p in candidates)
        return np.asarray(scores, float)
    return np.asarray([_pooled_rmse(folds, p, model, device, n_jobs) for p in candidates], float)


def choose(candidates, scores):
    """Index of the best score; ties -> the first candidate in the grid / draw order."""
    return int(np.argmin(scores))


# =============================================================================
# SECTION D - the two protocols for one split, condition and model
# =============================================================================
def build_folds(ds, sp, rowwise, prep, fit):
    """The (Z_fit, y_fit, Z_val, y_val) pairs on which candidates are scored."""
    if fit == "refit":                               # K year-grouped CV folds of the outer training part
        fold_of_row, k = cc.cv_folds(ds, sp)
        folds = []
        for j in range(k):
            fit_rows, val_rows = sp.outer_train[fold_of_row != j], sp.outer_train[fold_of_row == j]
            Z_fit, Z_val = cc.make_inputs(prep, ds, rowwise, fit_rows, val_rows)
            folds.append((Z_fit, ds.y[fit_rows], Z_val, ds.y[val_rows]))
        return folds, k
    Z_tr, Z_va = cc.make_inputs(prep, ds, rowwise, sp.train, sp.val)   # the inner validation years
    return [(Z_tr, ds.y[sp.train], Z_va, ds.y[sp.val])], 1


def run_one(ds, sp, rowwise, model, condition, fit, device, n_jobs, quick=False):
    """n_jobs here is the parallelism of THIS model's search (see score_candidates)."""
    """Screening (preprocessed condition only) -> full search -> final fit -> test prediction."""
    screen_grid = (QUICK_SVR_SCREEN if quick else SVR_SCREEN_GRID) if model == "SVR" else \
                  (QUICK_XGB_SCREEN if quick else XGB_SCREEN_GRID)
    if model == "SVR":
        candidates = svr_candidates(QUICK_SVR_GRID if quick else SVR_GRID)
    else:
        candidates = (xgb_candidates(candidate_seed(sp), QUICK_XGB_N_ITER, QUICK_XGB_DIST) if quick
                      else xgb_candidates(candidate_seed(sp)))
    selection_rows = []
    t0 = time.perf_counter()

    # 1) preprocessing screen with the coarse grid (preprocessed condition only)
    if condition == "raw":
        prep, k = "none", None
    else:
        screen = list(ParameterGrid(screen_grid))
        best_per_prep = {}
        for p in cc.PREPROCESSINGS:
            folds, k = build_folds(ds, sp, rowwise, p, fit)
            scores = score_candidates(model, screen, folds, device, n_jobs)
            best_per_prep[p] = float(scores.min())
            for params, s in zip(screen, scores):
                selection_rows.append(dict(stage="prep_screen", candidate={"prep": p, **params}, score=s))
        prep = min(best_per_prep, key=best_per_prep.get)          # ties -> first in the order of the list
        for r in selection_rows:                                   # mark the winning (prep, coarse params)
            r["selected"] = int(r["candidate"]["prep"] == prep and r["score"] == best_per_prep[prep])

    # 2) full search on the chosen preprocessing
    folds, k = build_folds(ds, sp, rowwise, prep, fit)
    scores = score_candidates(model, candidates, folds, device, n_jobs)
    best = choose(candidates, scores)
    for i, (params, s) in enumerate(zip(candidates, scores)):
        selection_rows.append(dict(stage="grid", candidate={"prep": prep, **params}, score=s, selected=int(i == best)))
    select_seconds = time.perf_counter() - t0
    params = candidates[best]

    # 3) final model: refit on the whole outer training part, or the inner-train fit
    fit_rows = sp.outer_train if fit == "refit" else sp.train
    with cc.Timer() as t_prep:
        if fit == "refit":
            (Z_fit, Z_test), stats = cc.make_inputs(prep, ds, rowwise, fit_rows, sp.test, return_stats=True)
            evals = [Z_test]
        else:
            (Z_fit, Z_test, Z_val), stats = cc.make_inputs(prep, ds, rowwise, fit_rows, sp.test, sp.val,
                                                           return_stats=True)
            evals = [Z_test, Z_val]
    with cc.Timer() as t_fit:
        preds, est = fit_predict(model, params, Z_fit, ds.y[fit_rows], evals, device, n_jobs)
    with cc.Timer() as t_pred:                       # prediction time of the test fold alone
        est.predict(Z_test)
    config = {**params, "K_cv_folds": k, "n_fit": len(fit_rows), "prep_screen_grid": screen_grid if condition != "raw" else None}
    if model == "SVR":
        config["n_support"] = int(est.n_support_[0])
    else:
        config["candidate_seed"] = candidate_seed(sp)
    return dict(prep=prep, params=params, config=config, selection=selection_rows, score_type="cv_rmse" if fit == "refit" else "inner_val_rmse",
                val_score=float(scores[best]), y_pred=preds[0], val_pred=(preds[1] if fit == "inner" else None),
                est=est, select_seconds=select_seconds, train_seconds=t_fit.seconds,
                predict_seconds=t_pred.seconds, preprocess_seconds=t_prep.seconds)


# =============================================================================
# SECTION E - writing everything of one final model
# =============================================================================
def write_outputs(out_dir, ds, sp, model, condition, fit, res, experiment=EXPERIMENT):
    seed = XGB_SEED if model == "XGBoost" else None
    key = dict(experiment=experiment, dataset=ds.name, condition=condition, model=model, fit=fit,
               repeat=sp.repeat, fold=sp.fold, seed=seed)
    cc.append_selection(out_dir, [dict(key, **r, score_type=res["score_type"]) for r in res["selection"]])

    def frame(rows_, y_pred, set_name):
        return pd.DataFrame(dict(key, set=set_name, sample_id=rows_, ID=ds.ids[rows_], Year=ds.year[rows_],
                                 year_group=ds.year_group[rows_], y_true=ds.y[rows_], y_pred=y_pred))
    P = frame(sp.test, res["y_pred"], "test")
    if res["val_pred"] is not None:
        P = pd.concat([P, frame(sp.val, res["val_pred"], "inner_val")], ignore_index=True)
    cc.append_predictions(out_dir, P)

    if model == "XGBoost":                            # gain importance per wavelength
        booster = res["est"].get_booster()
        gain = booster.get_score(importance_type="gain")          # {'f12': gain, ...}, absent = never split on
        imp = np.array([gain.get(f"f{i}", 0.0) for i in range(ds.n_channels)])
        model_dir = Path(out_dir) / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        np.savez(model_dir / f"{model}__{ds.split_dir.name}__{condition}__{fit}__{sp.tag}.npz",
                 prep=res["prep"], wavelengths=ds.wl, gain_importance=imp, params=json.dumps(res["params"]))

    m = cc.metrics(ds.y[sp.test], res["y_pred"])
    cc.append_result(out_dir, dict(
        key, **m, n_train=len(sp.outer_train), n_test=len(sp.test), val_rmsep=res["val_score"],
        select_seconds=res["select_seconds"], train_seconds=res["train_seconds"], predict_seconds=res["predict_seconds"],
        preprocess_seconds=res["preprocess_seconds"], peak_gpu_mb=np.nan, n_params=np.nan,
        prep=res["prep"], config=res["config"], best_epoch=np.nan, n_channels=ds.n_channels, scheme=sp.scheme))
    return m


# =============================================================================
# SECTION F - device detection and main loop
# =============================================================================
def gpu_available():
    """True if XGBoost really trains on a GPU. XGBoost >= 2 does NOT raise when device='cuda'
    has no GPU - it silently falls back to the CPU (with a warning) - so the booster's own
    configuration is read back after a tiny fit."""
    if xgb is None:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = xgb.XGBRegressor(n_estimators=2, tree_method="hist", device="cuda", verbosity=0)
            m.fit(np.random.rand(20, 5), np.random.rand(20))
        cfg = json.loads(m.get_booster().save_config())
        return cfg["learner"]["generic_param"].get("device", "cpu").startswith("cuda")
    except Exception:
        return False


def resolve_device(device):
    """'auto' -> 'cuda' if XGBoost really trains on the GPU, else 'cpu'. An explicit 'cuda'
    without a usable GPU stops the run instead of silently training on the CPU."""
    if device == "cpu":
        return "cpu"
    has_gpu = gpu_available()
    if device == "cuda" and not has_gpu:
        raise RuntimeError("--device cuda was requested but XGBoost cannot use a GPU here "
                           "(no CUDA device, or a CPU-only xgboost build). Use --device cpu.")
    return "cuda" if has_gpu else "cpu"


def run(models=None, datasets=None, splits=None, fits=None, conditions=None, device="auto", n_jobs=-1,
        xgb_jobs=None, out=OUT, experiment=EXPERIMENT, quick=False):
    """
    n_jobs   : parallel workers of the SVR grid (-1 = all cores), and of the XGBoost search on
               the CPU unless xgb_jobs says otherwise
    xgb_jobs : parallelism of the XGBoost search. Default: n_jobs on the CPU, 1 on the GPU (one
               fit after the other). A small number such as 4 on the GPU runs that many fits
               in parallel threads on the one GPU - try it on one split and compare select_s.
    """
    models = models or MODELS
    datasets = datasets or list(cc.DATASETS)
    fits = fits or list(cc.FITS)
    conditions = conditions or list(cc.CONDITIONS)
    if quick:
        out = "_quick"
    out_dir = Path(out) if Path(out).is_absolute() else cc.RESULTS_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)
    if xgb_jobs is None:
        xgb_jobs = n_jobs if device == "cpu" else 1
    settings = dict(experiment=experiment, models=models, datasets=datasets, splits=splits or "all", fits=fits,
                    conditions=conditions, device=device, n_jobs=n_jobs, xgb_jobs=xgb_jobs, quick=quick, out=str(out_dir),
                    svr_fixed=SVR_FIXED, svr_grid=SVR_GRID, svr_screen_grid=SVR_SCREEN_GRID, xgb_fixed=XGB_FIXED,
                    xgb_seed=XGB_SEED, xgb_n_iter=XGB_N_ITER, xgb_dist=XGB_DIST, xgb_screen_grid=XGB_SCREEN_GRID,
                    xgb_candidates_per_split=XGB_CANDIDATES_PER_SPLIT, y_standardized=True,
                    cv_score="pooled out-of-fold RMSE", variant=cc.configure())
    cc.write_run_config(out_dir, "run_svr_xgb", settings)
    cc.log(f"start: models {models}, XGBoost device {device}, n_jobs {n_jobs} (SVR) / {xgb_jobs} (XGBoost), "
           f"out {out_dir.name}" + (" (QUICK)" if quick else ""), "run_svr_xgb")
    done_now = []
    for key in datasets:
        ds = cc.load_dataset(key)                                  # also verifies the frozen manifest
        rowwise = cc.rowwise_preprocessings(ds.X)
        for sp in cc.iter_splits(ds):
            if splits and sp.tag not in splits:
                continue
            for model in models:
                for condition in conditions:
                    for fit in fits:
                        k = dict(experiment=experiment, dataset=ds.name, condition=condition, model=model, fit=fit,
                                 repeat=sp.repeat, fold=sp.fold, seed=XGB_SEED if model == "XGBoost" else None)
                        if cc.already_done(out_dir, **k):
                            cc.log(f"{ds.name} {sp.tag} {model} {condition} {fit}: already done - skipped", "run_svr_xgb")
                            continue
                        res = run_one(ds, sp, rowwise, model, condition, fit, device,
                                      n_jobs if model == "SVR" else xgb_jobs, quick)
                        m = write_outputs(out_dir, ds, sp, model, condition, fit, res, experiment)
                        shown = ("C", "gamma", "epsilon") if model == "SVR" else ("n_estimators", "max_depth", "learning_rate")
                        short = {kk: v for kk, v in res["params"].items() if kk in shown}
                        cc.log(f"{ds.name} {sp.tag} {model:7s} {condition:12s} {fit:5s}: {res['prep']:11s} {short}  "
                               f"{res['score_type']} {res['val_score']:.4f}  test RMSEP {m['rmsep']:.4f}  R2 {m['r2']:.3f}  "
                               f"({res['select_seconds']:.0f} s selection, {res['train_seconds']:.1f} s final fit)", "run_svr_xgb")
                        done_now.append(dict(dataset=ds.name, split=sp.tag, model=model, condition=condition, fit=fit,
                                             prep=res["prep"], params=json.dumps(short), sel_rmse=round(res["val_score"], 4),
                                             test_rmsep=round(m["rmsep"], 4), r2=round(m["r2"], 3),
                                             select_s=round(res["select_seconds"]), fit_s=round(res["train_seconds"], 1)))
    if done_now:
        print("\nfinished in this run:")
        print(pd.DataFrame(done_now).to_string(index=False))
    print(f"\nresults in {out_dir}")
    return pd.DataFrame(done_now)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="SVR and XGBoost with year-grouped CV selection and refit (E1).")
    p.add_argument("--models", nargs="*", default=None, choices=MODELS, help="default: both")
    p.add_argument("--datasets", nargs="*", default=None, help=f"dataset keys; default: all of {list(cc.DATASETS)}")
    p.add_argument("--splits", nargs="*", default=None, help="split tags such as r0_f0; default: all")
    p.add_argument("--fits", nargs="*", default=None, choices=list(cc.FITS), help="default: refit and inner")
    p.add_argument("--conditions", nargs="*", default=None, choices=list(cc.CONDITIONS), help="default: raw and preprocessed")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="XGBoost device")
    p.add_argument("--n-jobs", type=int, default=-1,
                   help="parallel workers of the SVR grid, and of the XGBoost search on the CPU (-1 = all cores)")
    p.add_argument("--xgb-jobs", type=int, default=None,
                   help="parallelism of the XGBoost search: default = --n-jobs on the CPU, 1 on the GPU; "
                        "e.g. 4 on the GPU = 4 fits at a time in threads on the one GPU")
    p.add_argument("--out", default=OUT, help="results sub-folder (main) or an absolute path")
    p.add_argument("--experiment", default=EXPERIMENT)
    p.add_argument("--quick", action="store_true", help="tiny grids, results in results/_quick/ (pipeline check)")
    cc.add_variant_args(p)                                         # --splits-dir / --wl-min / --drop-years (E12, E11, no1993)
    args, _ = p.parse_known_args()                                 # Jupyter adds its own arguments
    cc.apply_variant_args(args)
    run(args.models, args.datasets, args.splits, args.fits, args.conditions, args.device, args.n_jobs,
        args.xgb_jobs, args.out, args.experiment, args.quick)
