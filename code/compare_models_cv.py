#!/usr/bin/env python3
"""
compare_models_cv.py
====================
Fold-level statistics. Reads results_long.csv (one row per final model: dataset, condition, model,
repeat, fold, seed, fit, rmsep, n_train, n_test, ...), averages the seeds of a model within each outer
split, and compares models by the paired differences of their fold-wise RMSEP:

    - corrected resampled t-test (Nadeau and Bengio, 2003): the variance of the mean difference over J
      outer splits is (1/J + n_test/n_train) x s_d^2, with J - 1 degrees of freedom
    - equivalence test (two one-sided tests) with a margin of +/-10 % of the RMSEP of the reference model
    - Holm adjustment within each family of comparisons and dataset

Families of comparisons (SECTION A):

    A   SVR, XGBoost, CNN-Baseline, CNN-RS and DeepSpectra versus PLSR, raw and preprocessed spectra
    B   CNN-RS and DeepSpectra versus CNN-Baseline
    C   preprocessed versus raw spectra, within each model
    D   the architecture controls versus CNN-Baseline
    E   difference-of-differences contrasts between CNN-Baseline and C1-NoConv over the input
        conditions raw, fd, snv-fd and preprocessed

It also writes the table of the kernel transplant (PLSR on the transplanted kernel versus PLSR with raw
and with first-derivative spectra), summary tables per model, a descriptive count of failed runs (a
seed-run with an RMSEP above 3 x the RMSEP of PLSR in the same outer split; the tests are not changed by
it), and metrics of the pooled out-of-fold predictions when --predictions is given.

    python code/compare_models_cv.py --results results/main/results_long.csv \
        --predictions results/main/predictions.csv.gz --fit inner --out results/stats/main_inner
    python code/compare_models_cv.py --demo        # synthetic example, writes ./stats_demo

--fit selects the rows to analyse (column `fit` of results_long.csv); rows of different fits are never
averaged together.
"""

import os
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# SECTION A - settings (also available on the command line)
# =============================================================================
REFERENCE_MODEL = "PLSR"                         # family A: every main model versus this one
PAIRS = [("CNN-RS", "CNN-Baseline"),             # family B: extra pre-specified pairs (A, B)
         ("DeepSpectra", "CNN-Baseline")]
RAW, PRE = "raw", "preprocessed"                 # family C: PRE minus RAW within each main model
MAIN_CONDITIONS = (RAW, PRE)                     # the only conditions of families A, B and D
# family D: architecture controls, each versus CONTROL_REFERENCE.
# Use exactly these names in the 'model' column (or change them here / with --controls).
CONTROLS = ["C1-NoConv", "C2-MLP", "C3-FrozenSG", "C3b-FrozenSmooth", "C4-MultiFilterGAP"]
CONTROL_REFERENCE = "CNN-Baseline"
OPTIMISM_REFERENCE = (RAW, "CNN-Baseline")       # (condition, model) with no configuration selection
# family E: the two networks and the three input conditions of the E2b design
E_CONV, E_NOCONV = "CNN-Baseline", "C1-NoConv"
E_FD, E_SNVFD = "fd", "snv-fd"
E_CONTRASTS = {"I_fd": (RAW, E_FD), "I_scatter": (E_FD, E_SNVFD), "I_sel": (RAW, PRE)}   # name: (x1, x2)
TRANSPLANT, FIXED_FD = "transplant", "fd"        # E3 conditions of PLSR
EQUIV_FRAC = 0.10                                # delta = 10 % of the reference RMSEP
FAILURE_FACTOR = 3.0                             # post hoc: seed-run RMSEP > 3 x PLSR on the same
                                                 # fold = 'failed run'; descriptive count only, tests unchanged
ALPHA = 0.05
RMSEP_DP, R2_DP, DELTA_DP = 2, 3, 3              # decimals in the tables

REQUIRED = ["dataset", "condition", "model", "repeat", "fold", "rmsep", "n_train", "n_test"]


# =============================================================================
# SECTION B - reading and averaging over seeds
# =============================================================================
def load_results(path, fit="refit"):
    """
    Reads results_long.csv. The optional column 'fit' says how the final model was fitted:
        refit : refitted on the whole outer training part
        inner : fitted on inner-train only
    A file without the column counts as 'refit'. Only the rows of the requested fit are kept,
    so the two protocols are never averaged together: run the script once for each fit.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}. Present: {list(df.columns)}")
    for c in ("seed", "r2", "mae", "val_rmsep", "train_seconds"):
        if c not in df.columns:
            df[c] = np.nan
    if "fit" not in df.columns:
        df["fit"] = "refit"
    df = df[df["fit"].astype(str).str.strip() == fit]
    if df.empty:
        raise ValueError(f"{path} has no rows with fit == '{fit}'.")
    # safety: a row written twice - e.g. two processes appending to one folder -
    # must not count twice in the seed averages; the keys identify one trained model
    keys = [c for c in ("experiment", "dataset", "condition", "model", "fit", "repeat", "fold", "seed") if c in df.columns]
    n0 = len(df)
    df = df.drop_duplicates(keys)
    if len(df) < n0:
        print(f"note: {n0 - len(df)} duplicate result rows ignored (same {', '.join(keys)})")
    return df


def average_over_seeds(df):
    """
    One row per (dataset, condition, model, repeat, fold). For stochastic models the fold's
    score is the MEAN over its seeds (the expected performance of one trained network), and
    the SD over seeds is kept separately as 'initialisation variability'.
    """
    keys = ["dataset", "condition", "model", "repeat", "fold"]
    g = df.groupby(keys, sort=False)
    out = g.agg(rmsep=("rmsep", "mean"), r2=("r2", "mean"), mae=("mae", "mean"),
                val_rmsep=("val_rmsep", "mean"), n_train=("n_train", "first"), n_test=("n_test", "first"),
                seed_sd_rmsep=("rmsep", "std"), n_seeds=("rmsep", "size"),
                train_seconds=("train_seconds", "mean")).reset_index()
    return out


# =============================================================================
# SECTION C - the corrected paired comparison and Holm adjustment
# =============================================================================
def corrected_paired_t(d, test_train_ratio, alpha=ALPHA):
    """Nadeau-Bengio corrected resampled t interval for the mean of paired fold differences."""
    d = np.asarray(d, dtype=float)
    J = len(d)
    mean, s2 = d.mean(), d.var(ddof=1)
    tcrit = stats.t.ppf(1 - alpha / 2, J - 1)
    se_corr = np.sqrt((1.0 / J + test_train_ratio) * s2)
    se_naive = np.sqrt(s2 / J)
    if se_corr > 0:
        t = mean / se_corr
    else:
        # every fold gave the same difference: no difference at all -> t = 0, p = 1
        # (e.g. both conditions selected "no preprocessing" in every fold);
        # a constant non-zero difference -> t = +/- infinity, p = 0
        t = 0.0 if mean == 0 else np.inf * np.sign(mean)
    p = 2 * stats.t.sf(abs(t), J - 1) if np.isfinite(t) else 0.0
    return {"J": J, "mean_diff": mean, "se_corr": se_corr, "t": t, "df": J - 1, "p": p,
            "ci_lo": mean - tcrit * se_corr, "ci_hi": mean + tcrit * se_corr,
            "ci_lo_naive": mean - tcrit * se_naive, "ci_hi_naive": mean + tcrit * se_naive}


def holm(pvalues):
    """Holm step-down adjustment: sort p ascending, multiply the i-th smallest by (m - i),
    keep the running maximum, cap at 1."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def tost_p(mean, se, df, delta):
    """
    Equivalence test (TOST, two one-sided tests) for the mean paired difference.
      lower test : H0 difference <= -delta  ->  p_lower = P(T >= (mean + delta) / se)
      upper test : H0 difference >= +delta  ->  p_upper = P(T <= (mean - delta) / se)
    p_TOST = max(p_lower, p_upper): equivalence is shown only if BOTH nulls are rejected.
    (TOST at level alpha is the same as the (1 - 2 alpha) CI lying inside +/- delta.)
    """
    if se > 0:
        p_lower = stats.t.sf((mean + delta) / se, df)
        p_upper = stats.t.cdf((mean - delta) / se, df)
        return float(max(p_lower, p_upper))
    # every fold gave the same difference: equivalent if it lies inside the margin
    return 0.0 if abs(mean) < delta else 1.0


def verdict(mean_diff, p_holm, p_tost_holm, alpha=ALPHA):
    """
    'differs'    : Holm-adjusted p of the difference test < alpha
    'equivalent' : Holm-adjusted p of the equivalence test (TOST) < alpha
    Both are family-wise error controlled within the comparison's family.
    """
    differs = p_holm < alpha
    equivalent = p_tost_holm < alpha
    if differs and equivalent:
        return "different but negligible"
    if differs:
        return "A lower RMSEP" if mean_diff < 0 else "A higher RMSEP"
    if equivalent:
        return "equivalent"
    return "inconclusive"


def _test_from_folds(d, ratio, delta, ref_rmsep):
    """The corrected test + TOST + relative numbers for one vector of fold differences."""
    res = corrected_paired_t(d, ratio)
    res.update({"delta": delta, "rel_diff_pct": 100 * res["mean_diff"] / ref_rmsep,
                "rel_ci_lo_pct": 100 * res["ci_lo"] / ref_rmsep, "rel_ci_hi_pct": 100 * res["ci_hi"] / ref_rmsep,
                "p_tost": tost_p(res["mean_diff"], res["se_corr"], res["df"], delta),
                "ci_within_delta": bool(res["ci_lo"] >= -delta and res["ci_hi"] <= delta)})
    return res


def compare(per_fold, dataset, a, b, delta, ref_rmsep):
    """a, b = (condition, model). Pairs the folds by (repeat, fold) and runs the test."""
    A = per_fold[(per_fold.dataset == dataset) & (per_fold.condition == a[0]) & (per_fold.model == a[1])]
    B = per_fold[(per_fold.dataset == dataset) & (per_fold.condition == b[0]) & (per_fold.model == b[1])]
    m = A.merge(B, on=["repeat", "fold"], suffixes=("_a", "_b"))
    if len(m) < 2:
        return None
    if len(m) < max(len(A), len(B)):
        warnings.warn(f"{dataset}: {a} vs {b}: only {len(m)} folds in common")
    ratio = float(np.mean(m.n_test_a / m.n_train_a))
    res = _test_from_folds(m.rmsep_a - m.rmsep_b, ratio, delta, ref_rmsep)
    res.update({"dataset": dataset, "A_condition": a[0], "A_model": a[1], "B_condition": b[0], "B_model": b[1],
                "A_rmsep": m.rmsep_a.mean(), "B_rmsep": m.rmsep_b.mean(), "n_test/n_train": ratio})
    return res


def _add_family(rows, fam, name):
    """Holm-adjust one family - separately for the difference tests and for the
    equivalence tests - and attach the verdicts."""
    fam = [r for r in fam if r is not None]
    if not fam:
        return
    p_adj = holm([r["p"] for r in fam])
    p_tost_adj = holm([r["p_tost"] for r in fam])
    for r, padj, ptadj in zip(fam, p_adj, p_tost_adj):
        v = verdict(r["mean_diff"], padj, ptadj)
        if name.startswith("E"):                 # a contrast is not an RMSEP: say its sign instead
            v = {"A lower RMSEP": "negative (< 0)", "A higher RMSEP": "positive (> 0)"}.get(v, v)
        rows.append({**r, "family": name, "p_holm": padj, "p_tost_holm": ptadj, "verdict": v})


# =============================================================================
# SECTION D - family E: difference-of-differences contrasts (E2b), and the E3 transplant
# =============================================================================
def _wide(per_fold, dataset, cells):
    """One row per (repeat, fold) with a column 'R(model, condition)' for every requested
    (condition, model) cell, plus n_train and n_test. Folds that miss a cell are dropped."""
    D = per_fold[per_fold.dataset == dataset]
    W = None
    for cond, model in cells:
        c = D[(D.condition == cond) & (D.model == model)][["repeat", "fold", "rmsep", "n_train", "n_test"]]
        c = c.rename(columns={"rmsep": f"R({model}, {cond})"})
        if W is None:
            W = c
        else:
            W = W.merge(c.drop(columns=["n_train", "n_test"]), on=["repeat", "fold"])
    return W if W is not None else pd.DataFrame()


def family_e(per_fold, dataset, equiv_frac=EQUIV_FRAC, reference=REFERENCE_MODEL):
    """
    The three contrasts of family E for one dataset (--fit inner rows). Returns (rows for
    comparisons.csv, per-fold contrast table, descriptive rows); empty when the E2b rows of
    the dataset are not there yet.
    """
    needed = [(x, m) for x in (RAW, E_FD, E_SNVFD, PRE) for m in (E_CONV, E_NOCONV)]
    present = {(c, m) for c, m in zip(per_fold[per_fold.dataset == dataset].condition,
                                      per_fold[per_fold.dataset == dataset].model)}
    cells = [cm for cm in needed if cm in present]
    if not {(RAW, E_CONV), (RAW, E_NOCONV)} <= present or len(cells) < 4:
        return [], pd.DataFrame(), []
    W = _wide(per_fold, dataset, cells)
    if len(W) < 2:
        return [], pd.DataFrame(), []
    ref = per_fold[(per_fold.dataset == dataset) & (per_fold.condition == RAW) & (per_fold.model == reference)].rmsep
    base = float(ref.mean()) if len(ref) else float(W[f"R({E_CONV}, {RAW})"].mean())
    delta = equiv_frac * base
    ratio = float(np.mean(W.n_test / W.n_train))

    def gap(x):                                   # C1 minus CNN-Baseline on input x, per fold
        return W[f"R({E_NOCONV}, {x})"] - W[f"R({E_CONV}, {x})"]

    fam, per = [], W[["repeat", "fold"]].copy()
    for name, (x1, x2) in E_CONTRASTS.items():
        if (x1, E_CONV) not in present or (x2, E_CONV) not in present or (x1, E_NOCONV) not in present \
                or (x2, E_NOCONV) not in present:
            continue
        d = gap(x1) - gap(x2)
        per[name] = d.to_numpy()
        res = _test_from_folds(d, ratio, delta, base)
        res.update({"dataset": dataset, "A_condition": "contrast", "A_model": name,
                    "B_condition": f"{x1} vs {x2}", "B_model": f"{E_NOCONV} - {E_CONV}",
                    "A_rmsep": float(gap(x1).mean()), "B_rmsep": float(gap(x2).mean()), "n_test/n_train": ratio})
        fam.append(res)
    per.insert(0, "dataset", dataset)

    desc = []
    def describe(label, d):
        r = _test_from_folds(d, ratio, delta, base)
        desc.append({"dataset": dataset, "quantity": label, "J": r["J"], "mean_diff": r["mean_diff"],
                     "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "rel_diff_pct": r["rel_diff_pct"],
                     "rel_ci_lo_pct": r["rel_ci_lo_pct"], "rel_ci_hi_pct": r["rel_ci_hi_pct"], "p": r["p"]})
    if (E_FD, E_NOCONV) in present:
        describe(f"R({E_CONV}, raw) - R({E_NOCONV}, fd): learned filter vs explicit first derivative",
                 W[f"R({E_CONV}, {RAW})"] - W[f"R({E_NOCONV}, {E_FD})"])
    for m in (E_CONV, E_NOCONV):
        if (E_FD, m) in present and (E_SNVFD, m) in present:
            describe(f"R({m}, fd) - R({m}, snv-fd): SNV gain on top of the derivative",
                     W[f"R({m}, {E_FD})"] - W[f"R({m}, {E_SNVFD})"])
    for m in (E_CONV, E_NOCONV):
        if (E_FD, m) in present:
            describe(f"R({m}, raw) - R({m}, fd): first-derivative gain", W[f"R({m}, {RAW})"] - W[f"R({m}, {E_FD})"])
    return fam, per, desc


def transplant_table(per_fold, dataset, equiv_frac=EQUIV_FRAC, reference=REFERENCE_MODEL):
    """E3 (descriptive): PLSR on the transplanted kernel versus PLSR raw, PLSR + fd
    and PLSR preprocessed. Seeds (= kernels) are already averaged within the fold."""
    D = per_fold[(per_fold.dataset == dataset) & (per_fold.model == reference)]
    if TRANSPLANT not in set(D.condition):
        return []
    ref = D[D.condition == RAW].rmsep
    base = float(ref.mean()) if len(ref) else float(D.rmsep.mean())
    rows = []
    for other, label in ((RAW, "PLSR raw"), (FIXED_FD, "PLSR + fd (fixed)"), (PRE, "PLSR selected preprocessing")):
        if other not in set(D.condition):
            continue
        r = compare(per_fold, dataset, (TRANSPLANT, reference), (other, reference), equiv_frac * base, base)
        if r is None:
            continue
        rows.append({"dataset": dataset, "comparison": f"PLSR transplant - {label}", "J": r["J"],
                     "transplant_rmsep": r["A_rmsep"], "other_rmsep": r["B_rmsep"], "mean_diff": r["mean_diff"],
                     "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "rel_diff_pct": r["rel_diff_pct"],
                     "rel_ci_lo_pct": r["rel_ci_lo_pct"], "rel_ci_hi_pct": r["rel_ci_hi_pct"], "p": r["p"]})
    return rows


# =============================================================================
# SECTION E - all families
# =============================================================================
def run_comparisons(per_fold, reference=REFERENCE_MODEL, pairs=PAIRS, raw=RAW, pre=PRE, equiv_frac=EQUIV_FRAC,
                    controls=CONTROLS, control_reference=CONTROL_REFERENCE):
    """
    Five pre-specified families per dataset; Holm adjustment within each family:
      A  main models vs PLSR (per main condition)   B  CNN-RS, DeepSpectra vs CNN-Baseline (per main condition)
      C  preprocessed vs raw, main models            D  each control vs CNN-Baseline (per main condition)
      E  convolution x preprocessing contrasts (one family of up to 3 per dataset; needs the E2b rows)
    Architecture controls are kept OUT of families A and C, and the fixed-preprocessing
    conditions (fd, snv, snv-fd, transplant) out of A, B, C and D, so adding their rows to
    results_long.csv never changes the number of comparisons of the main analysis.
    Returns (comparisons DataFrame, family E per-fold table, family E descriptive table,
    transplant descriptive table).
    """
    controls = set(controls or [])
    rows, e_per, e_desc, t_desc = [], [], [], []
    for ds in per_fold.dataset.unique():
        D = per_fold[per_fold.dataset == ds]

        def ref_rmsep(cond):
            r = D[(D.condition == cond) & (D.model == reference)].rmsep
            return float(r.mean()) if len(r) else float(D[D.condition == cond].rmsep.mean())

        for cond in [c for c in (raw, pre) if c in set(D.condition)]:
            base = ref_rmsep(cond)
            models_here = D[D.condition == cond].model.unique()
            fam_a = [compare(per_fold, ds, (cond, m), (cond, reference), equiv_frac * base, base)
                     for m in models_here if m != reference and m not in controls]
            fam_b = [compare(per_fold, ds, (cond, x), (cond, y), equiv_frac * base, base) for x, y in pairs]
            fam_d = [compare(per_fold, ds, (cond, m), (cond, control_reference), equiv_frac * base, base)
                     for m in models_here if m in controls]
            _add_family(rows, fam_a, "A: model vs " + reference)
            _add_family(rows, fam_b, "B: pre-specified pairs")
            _add_family(rows, fam_d, "D: control vs " + control_reference)
        if {raw, pre} <= set(D.condition):
            base = ref_rmsep(raw)
            fam_c = [compare(per_fold, ds, (pre, m), (raw, m), equiv_frac * base, base)
                     for m in D[D.condition == pre].model.unique() if m not in controls]
            _add_family(rows, fam_c, f"C: {pre} vs {raw}")
        fam_e, per, desc = family_e(per_fold, ds, equiv_frac, reference)
        _add_family(rows, fam_e, "E: convolution x preprocessing")
        if len(per):
            e_per.append(per)
        e_desc += desc
        t_desc += transplant_table(per_fold, ds, equiv_frac, reference)
    cols = ["dataset", "family", "A_condition", "A_model", "B_condition", "B_model", "J", "A_rmsep", "B_rmsep",
            "mean_diff", "ci_lo", "ci_hi", "rel_diff_pct", "rel_ci_lo_pct", "rel_ci_hi_pct", "delta", "t", "df",
            "p", "p_holm", "p_tost", "p_tost_holm", "verdict", "ci_within_delta", "n_test/n_train",
            "ci_lo_naive", "ci_hi_naive"]
    comps = pd.DataFrame(rows)[cols] if rows else pd.DataFrame(columns=cols)
    e_per = pd.concat(e_per, ignore_index=True) if e_per else pd.DataFrame()
    return comps, e_per, pd.DataFrame(e_desc), pd.DataFrame(t_desc)


# =============================================================================
# SECTION F - summary tables
# =============================================================================
def summarise(per_fold, optimism_reference=OPTIMISM_REFERENCE):
    """
    Per dataset x condition x model: fold mean, between-fold SD, range, seed SD, time, and
      test_minus_val      mean over folds of (outer-test RMSEP - inner-val RMSEP)
      selection_optimism  the same gap minus the gap of raw-input CNN-Baseline on the same
                          fold (removes the 'test year is harder than validation year' part)
    """
    keys = ["dataset", "condition", "model"]
    g = per_fold.groupby(keys, sort=False)
    s = g.agg(folds=("rmsep", "size"), RMSEP_mean=("rmsep", "mean"), RMSEP_sd_between_folds=("rmsep", "std"),
              RMSEP_min=("rmsep", "min"), RMSEP_max=("rmsep", "max"), R2_mean=("r2", "mean"),
              MAE_mean=("mae", "mean"), seed_sd_RMSEP=("seed_sd_rmsep", "mean"),
              train_seconds_per_fit=("train_seconds", "mean")).reset_index()
    pf = per_fold.assign(gap=per_fold.rmsep - per_fold.val_rmsep)
    ref_cond, ref_model = optimism_reference
    ref = pf[(pf.condition == ref_cond) & (pf.model == ref_model)][["dataset", "repeat", "fold", "gap"]]
    if ref.gap.notna().any():
        pf = pf.merge(ref.rename(columns={"gap": "ref_gap"}), on=["dataset", "repeat", "fold"], how="left")
        pf["optimism"] = pf.gap - pf.ref_gap
    else:
        if pf.gap.notna().any():
            warnings.warn(f"No val_rmsep for {ref_model} ({ref_cond}): selection_optimism is NOT corrected "
                          "for the difficulty gap between validation and test years.")
        pf["optimism"] = pf.gap
    opt = pf.groupby(keys, sort=False).agg(test_minus_val=("gap", "mean"),
                                           selection_optimism=("optimism", "mean")).reset_index()
    return s.merge(opt, on=keys)


def failed_runs(df, reference=REFERENCE_MODEL, factor=FAILURE_FACTOR, raw=RAW):
    """
    Post hoc, descriptive: how often did a single training run fail?
    Works on the SEED-LEVEL table (the output of load_results, one row per trained model),
    not on per_fold, because a failure is a property of one run and disappears in the seed
    mean. A run is 'failed' when rmsep > factor x the reference model's RMSEP of the same
    dataset, condition, repeat and fold (the reference's own seed rows, e.g. the 5 transplant
    kernels, are averaged first). A condition without a reference row (snv-fd) falls back to
    the reference on raw input of the same fold. The reference itself can never fail (ratio 1).
    Two kinds of failure look the same in a count and mean different things, so the fold
    columns separate them: ONE seed of five far above the other four on a fold the model
    otherwise handles (a training failure - initialisation, a divergent refit) versus ALL
    seeds of a fold failing (the fold itself: a test year the model cannot extrapolate to).
    Returns  per_group : dataset x condition x model with runs, failed_runs, failure_rate_pct,
                         RMSEP_max_run (the worst single run), folds_affected (folds with at
                         least one failed seed) and folds_all_seeds_failed
             flagged   : the failed runs themselves, worst first
             by_fold   : one row per fold with at least one failed seed: seeds, failed seeds,
                         the reference, and min / median / max RMSEP over the fold's seeds
    """
    keys = ["dataset", "condition", "model"]
    fold_keys = ["dataset", "condition", "repeat", "fold"]
    ref = df[df.model == reference].groupby(fold_keys, sort=False)["rmsep"].mean().rename("ref_rmsep").reset_index()
    ref_raw = (ref[ref.condition == raw].drop(columns="condition")
               .rename(columns={"ref_rmsep": "ref_raw"}))             # fallback for conditions without PLSR
    d = (df.merge(ref, on=fold_keys, how="left")
           .merge(ref_raw, on=["dataset", "repeat", "fold"], how="left"))
    d["reference_used"] = np.where(d.ref_rmsep.notna(), reference + " same condition", reference + " " + raw)
    d["ref_rmsep"] = d.ref_rmsep.fillna(d.ref_raw)
    d["ratio_to_reference"] = d.rmsep / d.ref_rmsep
    d["failed"] = d.ratio_to_reference > factor                       # NaN ratio (no reference at all) -> False
    per_group = d.groupby(keys, sort=False).agg(runs=("rmsep", "size"), judged=("ref_rmsep", "count"),
                                                 failed_runs=("failed", "sum"),
                                                 RMSEP_max_run=("rmsep", "max")).reset_index()
    per_group["failed_runs"] = per_group.failed_runs.where(per_group.judged > 0).astype("Int64")   # NaN if unjudged
    per_group["failure_rate_pct"] = 100 * per_group.failed_runs.astype(float) / per_group.judged.where(per_group.judged > 0)
    unjudged = per_group[per_group.judged < per_group.runs]
    if len(unjudged):
        warnings.warn(f"failed_runs: no {reference} reference on some folds of "
                      f"{sorted(unjudged.dataset.unique())}; those runs are not judged.")
    # per fold: how many of the fold's seeds failed (1 of 5 = a training failure; 5 of 5 = the fold)
    fk = keys + ["repeat", "fold"]
    by_fold = d.groupby(fk, sort=False).agg(seeds=("rmsep", "size"), failed_seeds=("failed", "sum"),
                                            ref_rmsep=("ref_rmsep", "first"), rmsep_min=("rmsep", "min"),
                                            rmsep_median=("rmsep", "median"), rmsep_max=("rmsep", "max")).reset_index()
    by_fold["all_seeds_failed"] = by_fold.failed_seeds == by_fold.seeds
    fold_counts = by_fold.groupby(keys, sort=False).agg(
        folds_affected=("failed_seeds", lambda s: int((s > 0).sum())),
        folds_all_seeds_failed=("all_seeds_failed", "sum")).reset_index()
    per_group = per_group.merge(fold_counts, on=keys, how="left")
    per_group.loc[per_group.failed_runs.isna(), ["folds_affected", "folds_all_seeds_failed"]] = np.nan
    for c in ("folds_affected", "folds_all_seeds_failed"):
        per_group[c] = per_group[c].astype("Int64")
    per_group = per_group.drop(columns="judged")[keys + ["runs", "failed_runs", "failure_rate_pct", "RMSEP_max_run",
                                                         "folds_affected", "folds_all_seeds_failed"]]
    by_fold = by_fold[by_fold.failed_seeds > 0].sort_values(fk).reset_index(drop=True)
    cols = [c for c in ("experiment", "dataset", "condition", "model", "fit", "repeat", "fold", "seed") if c in d.columns]
    flagged = (d[d.failed][cols + ["rmsep", "ref_rmsep", "ratio_to_reference", "reference_used"]]
               .sort_values("ratio_to_reference", ascending=False).reset_index(drop=True))
    return per_group, flagged, by_fold


def pooled_oof_metrics(pred_path, fit="refit"):
    """
    Pooled out-of-fold metrics: within each repeat every sample is predicted exactly once,
    so all test folds of a repeat together cover the whole dataset. Metrics are computed
    for each (repeat, seed) over all samples and then averaged over seeds and repeats.
    Predictions are NOT averaged over seeds first: that would score an ensemble of five
    networks instead of one trained network and make the CNNs look better than they are.
    """
    P = pd.read_csv(pred_path)                            # .csv and .csv.gz are both read directly
    if "fit" in P.columns:                                # same filter as load_results
        P = P[P["fit"].astype(str).str.strip() == fit]
    if "set" in P.columns:                                # test predictions only (the file can
        P = P[P["set"].astype(str).str.strip() == "test"]  # also hold inner-val predictions)
    P = P.copy()
    if "seed" not in P.columns:
        P["seed"] = np.nan
    P["seed"] = P["seed"].fillna(-1)                      # deterministic models: one "seed"
    # safety: a prediction written twice for the same model and sample (a run
    # interrupted between its partial writes and redone) must not count twice in the pooling
    dup_keys = [c for c in ("experiment", "dataset", "condition", "model", "fit", "repeat", "fold", "seed", "sample_id")
                if c in P.columns]
    n0 = len(P)
    P = P.drop_duplicates(dup_keys)
    if len(P) < n0:
        print(f"note: {n0 - len(P)} duplicate prediction rows ignored")
    keys = ["dataset", "condition", "model", "repeat", "seed"]

    def metrics(df):
        e = df.y_pred - df.y_true
        sst = ((df.y_true - df.y_true.mean()) ** 2).sum()
        return pd.Series({"n": len(df), "RMSEP": np.sqrt((e ** 2).mean()), "MAE": e.abs().mean(),
                          "R2": 1 - (e ** 2).sum() / sst, "bias": e.mean()})

    per_run = P.groupby(keys, sort=False)[["y_true", "y_pred"]].apply(metrics).reset_index()
    return per_run.groupby(keys[:3], sort=False)[["n", "RMSEP", "MAE", "R2", "bias"]].mean().reset_index()


def _markdown(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:                       # 'tabulate' not installed
        return "```\n" + df.to_string(index=False) + "\n```"


def formatted(summary, comps):
    """Copies of the tables rounded for the paper: R2 3 dp, RMSEP/MAE 2 dp."""
    s = summary.copy()
    for c in ("RMSEP_mean", "RMSEP_sd_between_folds", "RMSEP_min", "RMSEP_max", "MAE_mean", "seed_sd_RMSEP",
              "test_minus_val", "selection_optimism", "RMSEP_max_run"):
        if c in s:
            s[c] = s[c].round(RMSEP_DP)
    s["R2_mean"] = s["R2_mean"].round(R2_DP)
    s["train_seconds_per_fit"] = s["train_seconds_per_fit"].round(1)
    if "failure_rate_pct" in s:
        s["failure_rate_pct"] = s["failure_rate_pct"].round(1)
    for c in ("folds_affected", "folds_all_seeds_failed"):
        if c in s:
            s[c] = s[c].astype("Int64")
    c = comps.copy()
    for col in ("A_rmsep", "B_rmsep"):
        c[col] = c[col].round(RMSEP_DP)
    for col in ("mean_diff", "ci_lo", "ci_hi", "delta", "ci_lo_naive", "ci_hi_naive"):
        c[col] = c[col].round(DELTA_DP)
    for col in ("rel_diff_pct", "rel_ci_lo_pct", "rel_ci_hi_pct"):
        c[col] = c[col].round(1)
    c["t"] = c["t"].round(2)
    for col in ("p", "p_holm", "p_tost", "p_tost_holm"):
        c[col] = c[col].map(lambda v: f"{v:.3g}")
    c["n_test/n_train"] = c["n_test/n_train"].round(3)
    return s, c


# =============================================================================
# SECTION G - synthetic demo
# =============================================================================
def write_demo(folder, seed=1):
    """Two datasets x two conditions x five models + three architecture controls x 10 outer
    folds (5-fold x 2 repeats), plus the E2b rows (fd, snv-fd for CNN-Baseline and C1) and
    PLSR fd / transplant rows. Fold difficulty is shared by all models (that is what makes
    the pairing useful); each fold also has a 'year gap' (test year harder or easier than
    the validation year) that every model shares, which the optimism correction removes."""
    rng = np.random.default_rng(seed)
    true = {"PLSR": 1.00, "SVR": 0.98, "XGBoost": 1.25, "CNN-Baseline": 0.97, "CNN-RS": 0.94,
            "C1-NoConv": 0.97, "C2-MLP": 1.04, "C3-FrozenSG": 0.98}
    gains = {PRE: {"PLSR": 0.0, "SVR": -0.06, "XGBoost": -0.30, "CNN-Baseline": -0.01, "CNN-RS": -0.01,
                   "C1-NoConv": -0.03, "C2-MLP": -0.04, "C3-FrozenSG": 0.0},
             "fd": {"PLSR": -0.03, "CNN-Baseline": -0.01, "C1-NoConv": -0.05},        # the derivative helps C1 more
             "snv-fd": {"CNN-Baseline": -0.03, "C1-NoConv": -0.07},                    # SNV helps both alike
             TRANSPLANT: {"PLSR": -0.02}}
    stochastic = {"XGBoost", "CNN-Baseline", "CNN-RS", "C1-NoConv", "C2-MLP", "C3-FrozenSG"}
    no_selection = {"CNN-Baseline", "C1-NoConv", "C2-MLP", "C3-FrozenSG"}    # on raw input
    rows, preds = [], []
    for ds, n, base in (("Wheat protein (NIRS5000)", 5046, 0.33), ("Maize moisture (NIRS5000)", 585, 0.55)):
        y_all = rng.normal(12, 1.4, n)
        for r in range(2):
            folds = rng.permutation(np.arange(n) % 5)
            for f in range(5):
                n_test = int((folds == f).sum())
                difficulty = rng.normal(0, 0.08 if n > 1000 else 0.15)
                year_gap = base * rng.normal(0.03, 0.05)        # shared by every model on this fold
                for cond in (RAW, PRE, "fd", "snv-fd", TRANSPLANT):
                    models = true if cond in (RAW, PRE) else list(gains[cond])
                    for m in models:
                        mult = true[m]
                        level = base * (mult + (gains[cond].get(m, 0.0) if cond != RAW else 0)) * np.exp(difficulty)
                        seeds = range(5) if (m in stochastic or cond == TRANSPLANT) else [np.nan]
                        for s in seeds:
                            noise = rng.normal(0, 0.02 if m in stochastic else 0.0)
                            rmsep = level * np.exp(rng.normal(0, 0.03) + noise)
                            if (m, cond, r, f, s) == ("CNN-RS", RAW, 1, 3, 4):
                                rmsep *= 12.0                      # one deliberate failed run (failed_runs test)
                            if cond == RAW and m in no_selection:
                                optimism = 0.0
                            else:
                                optimism = 0.08 if m == "CNN-RS" else 0.03
                            fit = "inner" if (m in CONTROLS or cond in ("fd", "snv-fd")) else "refit"
                            fits = [fit] if fit == "inner" else ["refit", "inner"]
                            for ft in fits:
                                rows.append({"experiment": "demo", "dataset": ds, "condition": cond, "model": m, "fit": ft,
                                             "repeat": r, "fold": f, "seed": s, "rmsep": rmsep * (1.05 if ft == "inner" else 1.0),
                                             "r2": 1 - (rmsep / 1.4) ** 2, "mae": 0.8 * rmsep,
                                             # n_train = OUTER training size (inner-train + inner-val)
                                             "n_train": n - n_test, "n_test": n_test,
                                             "val_rmsep": rmsep * (1 - optimism) - year_gap,
                                             "train_seconds": 30 if m.startswith(("CNN", "C1", "C2", "C3")) else 2})
                            if ds.startswith("Maize") and cond == RAW:
                                idx = np.flatnonzero(folds == f)
                                for i in idx:
                                    preds.append({"dataset": ds, "condition": cond, "model": m, "repeat": r, "fold": f,
                                                  "seed": s, "sample_id": f"M{i:04d}", "y_true": y_all[i],
                                                  "y_pred": y_all[i] + rng.normal(0, rmsep)})
    os.makedirs(folder, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(folder, "results_long.csv"), index=False)
    pd.DataFrame(preds).to_csv(os.path.join(folder, "predictions_long.csv"), index=False)
    return os.path.join(folder, "results_long.csv"), os.path.join(folder, "predictions_long.csv")


# =============================================================================
# SECTION H - main
# =============================================================================
def main():
    p = argparse.ArgumentParser(description="Fold-level model comparison with corrected CIs.")
    p.add_argument("--results", help="results_long.csv")
    p.add_argument("--predictions", help="optional predictions_long.csv for pooled out-of-fold metrics")
    p.add_argument("--out", default="stats")
    p.add_argument("--reference", default=REFERENCE_MODEL)
    p.add_argument("--equiv-frac", type=float, default=EQUIV_FRAC)
    p.add_argument("--raw-name", default=RAW)
    p.add_argument("--pre-name", default=PRE)
    p.add_argument("--controls", default=",".join(CONTROLS),
                   help="comma-separated model names of the architecture controls (family D)")
    p.add_argument("--fit", default="refit", choices=["refit", "inner"],
                   help="which rows to analyse when results_long.csv has a 'fit' column: refit = final models "
                        "refitted on the whole outer training part; inner = final models fitted on the "
                        "inner-training years")
    p.add_argument("--demo", action="store_true")
    args, _ = p.parse_known_args()
    if args.demo:
        args.out = args.out if args.out != "stats" else "stats_demo"
        args.results, args.predictions = write_demo(args.out)
        args.fit = "inner"
    if not args.results:
        p.error("--results is required (or use --demo)")
    os.makedirs(args.out, exist_ok=True)

    R = load_results(args.results, args.fit)                      # seed level: one row per trained model
    per_fold = average_over_seeds(R)
    per_fold.to_csv(os.path.join(args.out, "per_fold.csv"), index=False)
    summary = summarise(per_fold)
    fails, flagged, by_fold = failed_runs(R, args.reference)      # post hoc, descriptive
    summary = summary.merge(fails, on=["dataset", "condition", "model"], how="left")
    flagged.to_csv(os.path.join(args.out, "failed_runs.csv"), index=False)
    by_fold.to_csv(os.path.join(args.out, "failed_runs_by_fold.csv"), index=False)       # not rounded
    controls = [c.strip() for c in args.controls.split(",") if c.strip()]
    comps, e_per, e_desc, t_desc = run_comparisons(per_fold, args.reference, PAIRS, args.raw_name, args.pre_name,
                                                   args.equiv_frac, controls, CONTROL_REFERENCE)
    summary.to_csv(os.path.join(args.out, "summary_by_model.csv"), index=False)
    comps.to_csv(os.path.join(args.out, "comparisons.csv"), index=False)
    s_fmt, c_fmt = formatted(summary, comps)
    with open(os.path.join(args.out, "summary_by_model.md"), "w") as fh:
        fh.write(_markdown(s_fmt) + "\n")
    with open(os.path.join(args.out, "comparisons.md"), "w") as fh:
        fh.write(_markdown(c_fmt.drop(columns=["ci_lo_naive", "ci_hi_naive"])) + "\n")
    if len(e_per):
        e_per.to_csv(os.path.join(args.out, "family_E_per_fold.csv"), index=False)
    if len(e_desc):
        e_desc.to_csv(os.path.join(args.out, "family_E_descriptive.csv"), index=False)         # not rounded
    if len(t_desc):
        t_desc.to_csv(os.path.join(args.out, "transplant_descriptive.csv"), index=False)       # not rounded
    if args.predictions:
        pooled_oof_metrics(args.predictions, args.fit).to_csv(                                   # not rounded
            os.path.join(args.out, "pooled_oof_metrics.csv"), index=False)

    show = ["dataset", "family", "A_condition", "A_model", "B_model", "mean_diff", "ci_lo", "ci_hi", "p_holm",
            "p_tost_holm", "verdict"]
    print(c_fmt[show].to_string(index=False))
    if len(e_desc):
        print("\nFamily E, descriptive (corrected 95% CI, no Holm):")
        print(e_desc[["dataset", "quantity", "mean_diff", "ci_lo", "ci_hi", "rel_diff_pct"]].round(3).to_string(index=False))
    if len(t_desc):
        print("\nKernel transplant (E3), descriptive (corrected 95% CI, no Holm):")
        print(t_desc[["dataset", "comparison", "transplant_rmsep", "other_rmsep", "mean_diff", "ci_lo", "ci_hi"]].round(3).to_string(index=False))
    if len(comps):
        w_corr = (comps.ci_hi - comps.ci_lo).mean()
        w_naive = (comps.ci_hi_naive - comps.ci_lo_naive).mean()
        print(f"\nMean CI width: corrected {w_corr:.4f} vs naive paired t {w_naive:.4f} "
              f"(naive = {w_naive / w_corr:.0%} of corrected)")
    n_fail, n_runs = int(fails.failed_runs.sum()), int(fails.runs.sum())
    print(f"\nFailed runs (post hoc, descriptive): {n_fail} of {n_runs} seed-runs with RMSEP > "
          f"{FAILURE_FACTOR:g} x {args.reference} on the same fold (fit = {args.fit})")
    if n_fail:
        hit = fails[fails.failed_runs > 0].sort_values(["dataset", "condition", "model"])
        print(hit.assign(failure_rate_pct=hit.failure_rate_pct.round(1), RMSEP_max_run=hit.RMSEP_max_run.round(RMSEP_DP))
                 .to_string(index=False))
        print("folds_affected = folds with at least one failed seed; folds_all_seeds_failed = folds where every seed "
              "failed (the fold, not the training). Details: failed_runs.csv (every run), failed_runs_by_fold.csv "
              "(seeds per fold). The runs stay in the fold means (the value of an outer split is the mean over seeds).")
    print(f"Outputs in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
