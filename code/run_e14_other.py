#!/usr/bin/env python3
"""
run_e14_other.py
================
Sensitivity analysis E14 for PLSR, SVR and XGBoost: the counterpart of run_e14.py, so that all models of a
comparison are selected in the same way.

For every dataset, input condition (raw, preprocessed), model and outer split the script

  1. takes the configuration that the year-grouped K-fold cross-validation inside the outer training part
     selected: the preprocessing and the number of latent variables (PLSR) or the hyperparameters (SVR,
     XGBoost). These selections are read from the rows with fit = refit of results/main/results_long.csv
     (columns `prep` and `config`), which run_plsr.py and run_svr_xgb.py select with the folds of
     csbj_common.cv_folds - the folds that run_e14.py uses for the networks. Nothing is searched again, so
     the script takes minutes;
  2. fits that configuration on the inner-training years of the outer split - the years on which the
     models of the main comparison are fitted - and predicts the outer test years once;
  3. writes one row per model and outer split to results/E14/results_long.csv (experiment 'E14',
     fit = 'inner', the model names of the main comparison) and the predictions of the test years to
     results/E14/predictions.csv.gz.

A row of this script therefore differs from the row of the main comparison (results/main, fit = inner) of
the same model and outer split in one thing: the configuration was selected by cross-validation instead of
on the one set of inner-validation years. Where the two selections agree, the two rows have the same RMSEP;
the script counts these cases and checks them.

    python code/run_e14_other.py                                    # the three models, all datasets, both conditions
    python code/run_e14_other.py --models PLSR
    python code/run_e14_other.py --datasets wheat_protein_xds --splits r0_f0     # one outer split, as a check

The rows with fit = refit of the three models must exist in results/main/ (run_plsr.py always writes them;
run_svr_xgb.py writes them with --fits refit or without --fits). A row that is already in
results/E14/results_long.csv is skipped, so the command can be repeated. The rows are compared with those of
the main comparison outer split by outer split.
"""

import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc
import run_plsr as rp
import run_svr_xgb as rsx

# =============================================================================
# SECTION A - settings
# =============================================================================
EXPERIMENT = "E14"
OUT = "E14"                                   # results/E14/, the folder of run_e14.py
MAIN = "main"                                 # where the cross-validated selections are read from
MODELS = ["PLSR", "SVR", "XGBoost"]
CONDITIONS = ["raw", "preprocessed"]
FIT = "inner"                                 # the rows are fitted on the inner-training years
KEYS = ["dataset", "condition", "model", "repeat", "fold"]


# =============================================================================
# SECTION B - the selections of the cross-validation, and the main rows to compare with
# =============================================================================
def read_main(main_dir, models):
    """
    Two tables from results/main/results_long.csv, each with one row per dataset, condition, model and
    outer split:
        cv     the rows with fit = refit: their `prep` and `config` are what the K-fold CV selected,
               `val_rmsep` is the CV score of the selected configuration
        inner  the rows with fit = inner: what the one inner-validation set selected, and the RMSEP of
               the main analysis (used only for the check at the end)
    """
    path = Path(main_dir) / "results_long.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: the main analysis must be finished first")
    R = pd.read_csv(path, low_memory=False)
    R = R[R.model.isin(models) & R.condition.isin(CONDITIONS)]
    cv = R[R.fit == "refit"].drop_duplicates(KEYS, keep="last").set_index(KEYS)
    inner = R[R.fit == "inner"].drop_duplicates(KEYS, keep="last").set_index(KEYS)
    return cv, inner


def selected_parameters(model, config):
    """The part of a stored configuration that defines the model: the number of latent variables (PLSR)
    or the hyperparameters of the search space (SVR: C, gamma, epsilon; XGBoost: its nine parameters)."""
    if model == "PLSR":
        return {"LV": int(config["LV"])}
    space = rsx.SVR_GRID if model == "SVR" else rsx.XGB_DIST
    return {name: config[name] for name in space if name in config}


# =============================================================================
# SECTION C - one fit on the inner-training years
# =============================================================================
def fit_on_inner_train(ds, sp, rowwise, model, prep, params, device, n_jobs):
    """
    Fits one given configuration on the inner-training years (sp.train) and predicts the outer test years
    (sp.test). The preprocessing and the standardization are fitted on the inner-training rows only, as in
    the main analysis. Returns (predictions of the test years, seconds of the fit).
    """
    Z_fit, Z_test = cc.make_inputs(prep, ds, rowwise, sp.train, sp.test)
    y_fit = ds.y[sp.train]
    with cc.Timer() as t_fit:
        if model == "PLSR":
            lv = params["LV"]
            B, y_mean = rp.pls_all_lv(Z_fit, y_fit, lv)           # column i of B = coefficients of the model with i + 1 LVs
            y_pred = Z_test @ B[:, lv - 1] + y_mean
        else:
            (y_pred,), _ = rsx.fit_predict(model, params, Z_fit, y_fit, [Z_test], device, n_jobs)
    return np.asarray(y_pred, dtype=float), t_fit.seconds


# =============================================================================
# SECTION D - main loop
# =============================================================================
def run(models=None, datasets=None, splits=None, conditions=None, device="auto", n_jobs=-1, out=OUT, main=MAIN):
    models = models or list(MODELS)
    datasets = datasets or list(cc.DATASETS)
    conditions = conditions or list(CONDITIONS)
    out_dir = Path(out) if Path(out).is_absolute() else cc.RESULTS_DIR / out
    main_dir = Path(main) if Path(main).is_absolute() else cc.RESULTS_DIR / main
    out_dir.mkdir(parents=True, exist_ok=True)
    device = rsx.resolve_device(device) if "XGBoost" in models else "cpu"
    cv, inner = read_main(main_dir, models)
    cc.write_run_config(out_dir, "run_e14_other", dict(
        experiment=EXPERIMENT, models=models, datasets=datasets, splits=splits or "all", conditions=conditions,
        fit=FIT, device=device, n_jobs=n_jobs, out=str(out_dir), selections_from=str(main_dir / "results_long.csv"),
        what="configuration selected by year-grouped K-fold CV (rows fit = refit of the main result file), "
             "fitted on the inner-training years, outer test years predicted once"))
    cc.log(f"start: models {models}, datasets {datasets}, conditions {conditions}, XGBoost device {device}", "run_e14_other")

    done_now, missing, checks = [], [], []
    for key in datasets:
        ds = cc.load_dataset(key)                                  # the csv file and its frozen outer splits
        rowwise = cc.rowwise_preprocessings(ds.X)                  # the sample-wise preprocessings, computed once
        for sp in cc.iter_splits(ds):
            if splits and sp.tag not in splits:
                continue
            for condition in conditions:
                for model in models:
                    idx = (ds.name, condition, model, sp.repeat, sp.fold)
                    seed = rsx.XGB_SEED if model == "XGBoost" else None        # as in the main result file
                    row_key = dict(experiment=EXPERIMENT, dataset=ds.name, condition=condition, model=model,
                                   fit=FIT, repeat=sp.repeat, fold=sp.fold, seed=seed)
                    if cc.already_done(out_dir, **row_key):
                        continue
                    if idx not in cv.index:
                        missing.append(idx)                        # no cross-validated selection for this cell
                        continue
                    sel = cv.loc[idx]
                    prep = str(sel["prep"])
                    stored = json.loads(sel["config"])
                    params = selected_parameters(model, stored)
                    y_pred, seconds = fit_on_inner_train(ds, sp, rowwise, model, prep, params, device, n_jobs)

                    # the predictions of the outer test years, one row per sample
                    cc.append_predictions(out_dir, pd.DataFrame(dict(
                        row_key, set="test", sample_id=sp.test, ID=ds.ids[sp.test], Year=ds.year[sp.test],
                        year_group=ds.year_group[sp.test], y_true=ds.y[sp.test], y_pred=y_pred)))
                    # the result row - written last, so that a row means that its predictions are there too
                    m = cc.metrics(ds.y[sp.test], y_pred)
                    config = dict(params, selected_by="year-grouped K-fold CV inside the outer training part",
                                  K_cv_folds=stored.get("K_cv_folds"), fitted_on="inner-training years",
                                  n_fit=len(sp.train))
                    cc.append_result(out_dir, dict(
                        row_key, **m, n_train=len(sp.outer_train), n_test=len(sp.test), val_rmsep=float(sel["val_rmsep"]),
                        select_seconds=np.nan, train_seconds=seconds, predict_seconds=np.nan, preprocess_seconds=np.nan,
                        peak_gpu_mb=np.nan, n_params=np.nan, prep=prep, config=config, best_epoch=np.nan,
                        n_channels=ds.n_channels, scheme=sp.scheme))
                    done_now.append(idx)

                    # check: where the one inner-validation set selected the same configuration, this row must
                    # reproduce the RMSEP of the main analysis (same years, same configuration)
                    same, agrees = False, None
                    if idx in inner.index:
                        main_row = inner.loc[idx]
                        same = (str(main_row["prep"]) == prep and
                                selected_parameters(model, json.loads(main_row["config"])) == params)
                        if same:
                            # PLSR and SVR are deterministic; XGBoost on a GPU can differ in the last digits
                            tolerance = (1e-3 if model == "XGBoost" else 1e-6) * max(1.0, m["rmsep"])
                            agrees = bool(abs(float(main_row["rmsep"]) - m["rmsep"]) <= tolerance)
                        checks.append((idx, same, agrees, float(main_row["rmsep"]), m["rmsep"]))
                    cc.log(f"{ds.name} {sp.tag} {condition} {model}: {prep} {params} -> RMSEP {m['rmsep']:.4f}"
                           + (f" (main analysis {checks[-1][3]:.4f}; same selection: {'yes' if same else 'no'})" if idx in inner.index else ""),
                           "run_e14_other")

    # ---- summary ----------------------------------------------------------------------------------------------------
    print(f"\nrows written now: {len(done_now)} -> {out_dir / 'results_long.csv'}")
    if missing:
        print(f"no cross-validated selection in {main_dir.name}/results_long.csv for {len(missing)} cells (skipped), e.g. {missing[:3]}")
    if checks:
        C = pd.DataFrame([dict(model=i[2], same_selection=s, agrees=a) for i, s, a, _, _ in checks])
        for model, g in C.groupby("model"):
            n_same = int(g.same_selection.sum())
            n_ok = int(g[g.same_selection].agrees.sum())
            print(f"  {model:8s}: {len(g)} rows; cross-validation selected the configuration of the main analysis in {n_same}; "
                  f"of these, {n_ok} reproduce the RMSEP of the main analysis" + ("" if n_ok == n_same else "   <-- CHECK"))
        bad = [(i, a_, b_) for i, s, a, a_, b_ in checks if s and not a]
        for i, a_, b_ in bad[:10]:
            print(f"    differs: {i}: main analysis {a_:.6f}, this script {b_:.6f}")
    return done_now


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E14 for PLSR, SVR and XGBoost: the configuration selected by cross-validation, "
                                            "fitted on the inner-training years.")
    p.add_argument("--models", nargs="*", default=None, choices=MODELS)
    p.add_argument("--datasets", nargs="*", default=None, help=f"default: all of {list(cc.DATASETS)}")
    p.add_argument("--splits", nargs="*", default=None, help="outer splits such as r0_f0 (default: all)")
    p.add_argument("--conditions", nargs="*", default=None, choices=CONDITIONS)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="XGBoost device")
    p.add_argument("--n-jobs", type=int, default=-1, help="CPU threads of an XGBoost fit on the CPU")
    p.add_argument("--out", default=OUT)
    p.add_argument("--main", default=MAIN, help="results folder with the cross-validated selections")
    args, _ = p.parse_known_args()                                 # Jupyter adds its own arguments
    run(args.models, args.datasets, args.splits, args.conditions, args.device, args.n_jobs, args.out, args.main)
