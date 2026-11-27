#!/usr/bin/env python3
"""
e3_filters.py
=============
Analysis of the convolutional layer of CNN-Baseline (experiment E3), from the models saved by run_cnn.py
and run_plsr.py.

OUTPUT (results/stats/e3/ and results/arrays/e3/)
  1. e3_kernels.csv               one row per saved CNN-Baseline model (dataset, condition, fit, split,
                                  seed): the 11 effective taps (batch normalization folded in), the raw
                                  taps and bias, and cnn_controls.filter_diagnostics: dc_ratio (~0 = ignores
                                  offsets), m1_ratio (~1 = first-derivative shape), the closest
                                  Savitzky-Golay kernel and its cosine, peak frequency, low-pass share
  2. e3_kernel_summary.csv/.md    per dataset, condition and fit: mean |cosine| with the Savitzky-Golay
                                  first derivative, share of models whose closest kernel is the first
                                  derivative, mean dc and m1 ratios, and the consistency of the filters
                                  (mean |cosine| between all pairs; 1 = identical shapes)
  3. e3_perturbation.csv/.md, e3_perturbation_by_model.csv
                                  input-perturbation test: an additive offset, a linear tilt and a
                                  multiplicative scaling of realistic size (5th and 95th percentile of
                                  what the training spectra show, cnn_controls.suggest_perturbations;
                                  columns magnitude_lo, magnitude_hi) are applied to the raw test spectra
                                  of every outer split, and the mean absolute shift of the predictions is
                                  recorded for PLSR (raw, preprocessed), CNN-Baseline (raw, preprocessed,
                                  fd, snv-fd), C1-NoConv and C3-FrozenSG (raw); seeds averaged, also as %
                                  of the SD of the reference values
  4. e3_plsr_noise_<fit>.csv      one row per outer split and input condition of PLSR: the preprocessing,
                                  the number of latent variables and the high-frequency share of the
                                  regression coefficients
  arrays/e3/kernels_<dataset>.npz, plsr_coefficients_<dataset>_<fit>.npz

    python code/e3_filters.py --fit inner --no-perturbation      # kernels and PLSR coefficients
    python code/e3_filters.py --fit inner                        # with the perturbation test (reads every
                                                                 # saved model; the slowest part)

--fit selects the PLSR models whose coefficients are analysed. The kernel table lists every saved
CNN-Baseline model with its fit, and the perturbation test uses the models with fit = inner. The summary
csv files are written without rounding.
"""

import sys
import re
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csbj_common as cc
import cnn_controls as ctrl

MODEL = "CNN-Baseline"
PERTURBATION_MODELS = [("PLSR", "raw"), ("PLSR", "preprocessed"), ("CNN-Baseline", "raw"), ("CNN-Baseline", "preprocessed"),
                       ("CNN-Baseline", "fd"), ("CNN-Baseline", "snv-fd"), ("C1-NoConv", "raw"), ("C3-FrozenSG", "raw")]
PERTURBATION_FIT = "inner"
SG_FD = "SG 1st derivative (p=2)"
NM_PER_CHANNEL = 2.0
FILE_RE = re.compile(r"^(?P<model>[^_].*?)__(?P<split_dir>.+?)__(?P<condition>[^_]+)__(?P<fit>inner|refit)__(?P<tag>r\d+_f\d+)(?:__seed(?P<seed>\d+))?\.(?P<ext>pt|npz)$")


# -----------------------------------------------------------------------------
# reading the saved models
# -----------------------------------------------------------------------------
def model_files(main_dir):
    rows = []
    for p in sorted((Path(main_dir) / "models").glob("*")):
        m = FILE_RE.match(p.name)
        if m:
            d = m.groupdict()
            d["seed"] = int(d["seed"]) if d["seed"] is not None else -1
            d["path"] = p
            rows.append(d)
    if not rows:
        raise FileNotFoundError(f"no model files in {Path(main_dir) / 'models'}")
    return pd.DataFrame(rows)


def datasets_by_split_dir(keys=None):
    """{split_dir name: Dataset} for the datasets whose files exist (loads them once)."""
    out = {}
    for key in (keys or list(cc.DATASETS)):
        try:
            ds = cc.load_dataset(key)
        except Exception as e:                                  # a dataset that is not on this machine
            print(f"  {key}: not loaded ({type(e).__name__}: {str(e)[:60]})")
            continue
        out[ds.split_dir.name] = ds
    return out


def load_torch_model(path):
    import torch
    import cnn_models as cm
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model, _ = cm.build_model(saved["model"], int(saved["n_channels"]), saved.get("config"))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return saved, model


def preprocess(prep, X, msc_reference=None):
    """One preprocessing applied to raw spectra X, exactly as csbj_common does it."""
    if prep == "none":
        return np.asarray(X, float)
    if prep == "msc":
        return cc.msc(np.asarray(X, float), np.asarray(msc_reference, float))
    return cc.rowwise_preprocessings(np.asarray(X, float))[prep]


def cnn_predict_fn(saved, model):
    import torch
    import cnn_train as ct
    prep, mu, sdv, ref = saved["prep"], np.asarray(saved["x_mean"], float), np.asarray(saved["x_sd"], float), saved.get("msc_reference")

    def f(X_raw):
        Z = (preprocess(prep, X_raw, ref) - mu) / sdv
        with torch.no_grad():
            return ct.predict(model, torch.as_tensor(np.asarray(Z, np.float32)))
    return f


def plsr_predict_fn(npz):
    prep = str(npz["prep"])
    coef, b0 = np.asarray(npz["coef_prep"], float), float(npz["intercept"])
    ref = np.asarray(npz["msc_reference"], float) if npz["msc_reference"].size else None

    def f(X_raw):
        return preprocess(prep, X_raw, ref) @ coef + b0
    return f


# -----------------------------------------------------------------------------
# 1-2. kernels
# -----------------------------------------------------------------------------
def kernel_table(files, datasets):
    import torch
    rows, arrays = [], {}
    F = files[(files.model == MODEL) & (files.ext == "pt") & files.split_dir.isin(datasets)]
    for r in F.itertuples():
        saved = torch.load(r.path, map_location="cpu", weights_only=False)
        w_eff, info = ctrl.effective_kernel(saved["state_dict"])
        w_raw, bias = ctrl.raw_kernel(saved["state_dict"])
        d = ctrl.filter_diagnostics(w_eff)
        rows.append(dict(dataset=datasets[r.split_dir].name, split_dir=r.split_dir, condition=r.condition, fit=r.fit, split=r.tag,
                         seed=r.seed, prep=saved.get("prep"), best_epoch=saved.get("best_epoch"), bn_gamma=info.get("gamma", np.nan),
                         **{f"w{j}": float(v) for j, v in enumerate(w_eff)}, **{f"raw{j}": float(v) for j, v in enumerate(w_raw)},
                         bias=bias, **{k: v for k, v in d.items() if not k.startswith("cos[")},
                         cos_sg_fd=d.get(f"cos[{SG_FD}]", np.nan)))
        arrays.setdefault(r.split_dir, {}).setdefault((r.condition, r.fit), []).append(w_eff)
    K = pd.DataFrame(rows)
    return K, arrays


def kernel_summary(K):
    rows = []
    for (ds, cond, fit), g in K.groupby(["dataset", "condition", "fit"], sort=False):
        W = np.array([g[[f"w{j}" for j in range(11)]].to_numpy(float)][0])
        rows.append(dict(dataset=ds, condition=cond, fit=fit, n_models=len(g),
                         abs_cos_sg_fd_mean=float(np.abs(g.cos_sg_fd).mean()), abs_cos_sg_fd_min=float(np.abs(g.cos_sg_fd).min()),
                         share_best_match_sg_fd=float((g.best_match == SG_FD).mean()),
                         best_match_counts="; ".join(f"{k}: {v}" for k, v in g.best_match.value_counts().items()),
                         dc_ratio_mean=float(g.dc_ratio.mean()), m1_ratio_mean=float(g.m1_ratio.mean()),
                         lowpass_share_mean=float(g.lowpass_share.mean()), peak_frequency_median=float(g.peak_frequency.median()),
                         consistency=ctrl.kernel_consistency(W) if len(W) > 1 else np.nan))
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 3. perturbation test
# -----------------------------------------------------------------------------
def perturbation(files, datasets, fit=PERTURBATION_FIT, models=PERTURBATION_MODELS, verbose=True):
    rows = []
    F = files[(files.fit == fit) & files.split_dir.isin(datasets)]
    for sd, ds in datasets.items():
        splits = {s.tag: s for s in cc.iter_splits(ds)}
        mags_cache = {}
        for model, cond in models:
            G = F[(F.model == model) & (F.condition == cond) & (F.split_dir == sd)]
            if G.empty:
                continue
            for r in G.itertuples():
                sp = splits.get(r.tag)
                if sp is None:
                    continue
                if r.tag not in mags_cache:
                    mags_cache[r.tag] = ctrl.suggest_perturbations(ds.X[sp.outer_train], ds.wl)
                if r.ext == "npz":
                    fn = plsr_predict_fn(np.load(r.path, allow_pickle=False))
                else:
                    saved, mdl = load_torch_model(r.path)
                    fn = cnn_predict_fn(saved, mdl)
                T = ctrl.perturbation_test(fn, ds.X[sp.test], ds.wl, mags_cache[r.tag])
                sd_y = float(np.std(ds.y[sp.test], ddof=1))
                for t in T.itertuples():
                    rows.append(dict(dataset=ds.name, model=model, condition=cond, fit=fit, split=r.tag, seed=r.seed,
                                     perturbation=t.perturbation, magnitude=t.magnitude, mean_abs_shift=t.mean_abs_shift,
                                     mean_shift=t.mean_shift, shift_pct_of_sd_y=100 * t.mean_abs_shift / sd_y))
            if verbose:
                print(f"  perturbation: {ds.name} {model} {cond}: {len(G)} models", flush=True)
    P = pd.DataFrame(rows)
    if P.empty:
        return P, P
    return P, summarise_perturbation(P)


def summarise_perturbation(P):
    """e3_perturbation.csv from the per-model rows (e3_perturbation_by_model.csv): the two magnitudes of a
    kind (5th and 95th percentile) are averaged, then seeds, then splits.
    magnitude_lo and magnitude_hi are the two magnitudes themselves (the 5th and the 95th percentile of
    the training spectra of a split), each averaged over the splits. They are what a table note should quote:
    for the multiplicative scale the two values are factors on either side of 1 (about 0.87 and 1.15), so
    their mean, magnitude_abs, is about 1 and says nothing about the size of the perturbation."""
    per_split = P.groupby(["dataset", "model", "condition", "perturbation", "split"]).agg(
        mean_abs_shift=("mean_abs_shift", "mean"), shift_pct_of_sd_y=("shift_pct_of_sd_y", "mean"),
        magnitude_abs=("magnitude", lambda v: float(np.mean(np.abs(v)))), n_models=("seed", "size"),
        magnitude_lo=("magnitude", "min"), magnitude_hi=("magnitude", "max")).reset_index()
    S = per_split.groupby(["dataset", "model", "condition", "perturbation"], sort=False).agg(
        splits=("split", "size"), magnitude_abs=("magnitude_abs", "mean"), mean_abs_shift=("mean_abs_shift", "mean"),
        sd_between_splits=("mean_abs_shift", "std"), shift_pct_of_sd_y=("shift_pct_of_sd_y", "mean"),
        magnitude_lo=("magnitude_lo", "mean"), magnitude_hi=("magnitude_hi", "mean")).reset_index()
    return S


# -----------------------------------------------------------------------------
# 4. PLSR coefficients
# -----------------------------------------------------------------------------
def plsr_coefficients(files, datasets, fit="refit"):
    rows, arrays = [], {}
    F = files[(files.model == "PLSR") & (files.ext == "npz") & (files.fit == fit) & files.split_dir.isin(datasets)
              & files.condition.isin(list(cc.CONDITIONS))]
    for r in F.itertuples():
        z = np.load(r.path, allow_pickle=False)
        coef = np.asarray(z["coef_prep"], float)
        H = np.abs(np.fft.rfft(coef - coef.mean()))
        f = np.fft.rfftfreq(len(coef))
        noise = float((H[f > 0.3] ** 2).sum() / (H ** 2).sum())
        rows.append(dict(dataset=datasets[r.split_dir].name, condition=r.condition, fit=fit, split=r.tag, prep=str(z["prep"]),
                         LV=int(z["LV"]), high_frequency_share=noise))
        arrays.setdefault(r.split_dir, {}).setdefault(r.condition, []).append(coef)
        arrays[r.split_dir].setdefault(f"prep__{r.condition}", []).append(str(z["prep"]))     # stored with the arrays
    N = pd.DataFrame(rows)
    summ = (N.groupby(["dataset", "condition"], sort=False).agg(splits=("split", "size"), LV_median=("LV", "median"),
                                                                  high_frequency_share_mean=("high_frequency_share", "mean")).reset_index()
            if len(N) else N)
    return N, summ, arrays


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def _md(path, title, df):
    import compare_models_cv as cm
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# {title}\n\n" + cm._markdown(df) + "\n")


def main(main_folder="main", out=None, fit="refit", datasets=None, do_perturbation=True):
    main_dir = Path(main_folder) if Path(main_folder).is_absolute() else cc.RESULTS_DIR / main_folder
    out_dir = Path(out) if out else cc.RESULTS_DIR / "stats" / "e3"
    arr_dir = cc.RESULTS_DIR / "arrays" / "e3"
    out_dir.mkdir(parents=True, exist_ok=True)
    arr_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    files = model_files(main_dir)
    print(f"model files in {main_dir / 'models'}: {len(files)} ({files.model.value_counts().to_dict()})")
    dsets = datasets_by_split_dir(datasets)
    dsets = {sd: ds for sd, ds in dsets.items() if sd in set(files.split_dir)}
    print(f"datasets with saved models: {[ds.name for ds in dsets.values()]}")

    # kernels
    K, arrays = kernel_table(files, dsets)
    if len(K):
        K.round(6).to_csv(out_dir / "e3_kernels.csv", index=False)
        Ks = kernel_summary(K)
        Ks.to_csv(out_dir / "e3_kernel_summary.csv", index=False)           # the csv is not rounded
        _md(out_dir / "e3_kernel_summary.md", "E3: the learned first-layer filter of CNN-Baseline (effective kernel, BatchNorm folded in)", Ks.round(3))
        print(f"\n1) learned filters: {len(K)} CNN-Baseline models; summary per dataset x condition x fit:\n")
        print(Ks.round(3).drop(columns=["best_match_counts"]).to_string(index=False))
        print("\n   closest Savitzky-Golay kernel, counts:")
        print(Ks[["dataset", "condition", "fit", "best_match_counts"]].to_string(index=False))
        for sd, d in arrays.items():
            np.savez(arr_dir / f"kernels_{sd}.npz", **{f"{c}__{f}": np.array(v) for (c, f), v in d.items()},
                     offsets_nm=(np.arange(11) - 5) * NM_PER_CHANNEL)
    else:
        print("no CNN-Baseline models found: kernel analysis skipped")

    # PLSR coefficients
    N, Ns, carr = plsr_coefficients(files, dsets, fit)
    if len(N):
        N.to_csv(out_dir / f"e3_plsr_noise_{fit}.csv", index=False)
        print(f"\n2) PLSR coefficients ({fit}): high-frequency share (|FFT| above 0.3 cycles per channel; Cui & Fearn's noise level):\n")
        print(Ns.round(3).to_string(index=False))
        for sd, d in carr.items():
            np.savez(arr_dir / f"plsr_coefficients_{sd}_{fit}.npz", **{c: np.array(v) for c, v in d.items()}, wavelengths=dsets[sd].wl)
            # (the lists prep__<condition> hold the preprocessing of every split, in the order of the coefficient rows)

    # perturbation test
    if do_perturbation:
        print(f"\n3) input-perturbation test ({PERTURBATION_FIT} models; offset / tilt / scale at the 5th and 95th percentile of the training spectra):")
        P, S = perturbation(files, dsets)
        if len(S):
            P.round(6).to_csv(out_dir / "e3_perturbation_by_model.csv", index=False)
            S.to_csv(out_dir / "e3_perturbation.csv", index=False)          # the csv is not rounded
            _md(out_dir / "e3_perturbation.md", "E3: mean absolute shift of the predictions under realistic input perturbations "
                "(inner-fit models, seeds and splits averaged; % of the SD of the reference values)", S.round(3))
            print()
            print(S.pivot_table(index=["dataset", "model", "condition"], columns="perturbation", values="shift_pct_of_sd_y", sort=False)
                   .round(1).to_string())
        else:
            print("  no models for the perturbation test")
    print(f"tables in {out_dir}; arrays in {arr_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E3: learned-filter analysis and perturbation test (reads saved models).")
    p.add_argument("--main", default="main")
    p.add_argument("--out", default=None)
    p.add_argument("--fit", default="refit", choices=["refit", "inner"], help="fit of the PLSR models whose coefficients are analysed (the kernel table lists every saved model)")
    p.add_argument("--datasets", nargs="*", default=None, help=f"dataset keys; default: all of {list(cc.DATASETS)}")
    p.add_argument("--no-perturbation", action="store_true")
    args, _ = p.parse_known_args()
    main(args.main, args.out, args.fit, args.datasets, not args.no_perturbation)
