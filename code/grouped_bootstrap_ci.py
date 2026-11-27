#!/usr/bin/env python3
"""
grouped_bootstrap_ci.py
=======================
Supplementary analysis at the level of samples (experiment E13): RMSEP and MAE of the pooled out-of-fold
predictions are compared between models with a paired bootstrap that resamples samples within harvest
years (10,000 resamples), for the same families of comparisons, equivalence margin and Holm adjustment
as compare_models_cv.py.

    python code/grouped_bootstrap_ci.py --predictions results/main/predictions.csv.gz --fit inner \
        --out results/stats/boot_inner
    python code/grouped_bootstrap_ci.py --demo         # synthetic data, writes ./boot_demo
    python code/grouped_bootstrap_ci.py --selftest     # checks the arithmetic (a few seconds)

--fit selects the rows to analyse (column `fit` of the prediction file); predictions of different fits
are never pooled. The harvest years are fixed in this bootstrap, so its intervals describe the sampling of
samples within the observed years, not the variation between years.
"""

import os
import json
import zlib
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

# =============================================================================
# SECTION A - settings (each can also be changed on the command line)
# =============================================================================
N_BOOT = 10_000                  # bootstrap resamples B; 10,000 keeps the 2.5 % tails stable
BOOT_SEED = 20261019             # master seed: the same seed reproduces the same intervals
ALPHA = 0.05                     # 95 % intervals
CLUSTER_COLS = ["ID", "Year"]    # one physical sample = same ID within the same year
STRATA_COL = "year_group"        # each year group keeps its number of samples (falls back to Year)
REFERENCE_MODEL = "PLSR"         # family A: every main model versus this one
PAIRS = [("CNN-RS", "CNN-Baseline"),                 # family B
         ("DeepSpectra", "CNN-Baseline")]
RAW, PRE = "raw", "preprocessed"                     # family C: PRE minus RAW per model
MAIN_CONDITIONS = (RAW, PRE)                         # families A, B, D are formed only here
CONTROLS = ["C1-NoConv", "C2-MLP", "C3-FrozenSG", "C3b-FrozenSmooth", "C4-MultiFilterGAP"]   # family D
CONTROL_REFERENCE = "CNN-Baseline"
KNOWN_MAIN_MODELS = ["PLSR", "SVR", "XGBoost", "CNN-Baseline", "CNN-RS", "DeepSpectra"]
E_CONTRASTS = {"I_fd": (RAW, "fd"), "I_scatter": ("fd", "snv-fd"), "I_sel": (RAW, PRE)}   # family E (a, b)
E_MODELS = ("C1-NoConv", "CNN-Baseline")             # family E: no-convolution control minus CNN-Baseline
KNOWN_CONDITIONS = {RAW, PRE, "fd", "snv-fd", "snv", "transplant"}   # others trigger a warning
EQUIV_FRAC = 0.10                # delta = 10 % of the pooled PLSR value (same metric)
FIT = "refit"                    # which fitting protocol to analyse (column 'fit'): refit or inner
TEST_SET = "test"                # only these rows of the column 'set' are used
CHUNK = 500                      # resamples computed at once (memory: CHUNK x clusters)
VALUE_DP, DIFF_DP, R2_DP = 3, 3, 3                   # decimals in the .md tables
MIN_CLUSTERS_PER_STRATUM = 5     # warn below this: such a year adds almost no variation
MIN_CLUSTERS_TOTAL = 20          # warn below this: too few clusters for a bootstrap

METRICS = ["RMSEP", "MAE", "bias", "R2"]
COMPARED_METRICS = ["RMSEP", "MAE"]                  # differences are tested for these two
REQUIRED = ["dataset", "condition", "model", "repeat", "fold", "sample_id", "y_true", "y_pred"]
RUN_KEYS = ["condition", "model", "repeat"]


# =============================================================================
# SECTION B - reading the predictions and checking them
# =============================================================================
def _where(df, rows, cols=("dataset", "condition", "model", "repeat", "fold", "seed")):
    """A few example rows, to show WHERE a problem is."""
    cols = [c for c in cols if c in df.columns]
    return df.loc[rows, cols].drop_duplicates().head(6).to_string(index=False)


def resolve_strata(path, strata_col):
    """'year_group' when the file has it (the merged years of the split files), else 'Year'."""
    if strata_col == "year_group":
        header = pd.read_csv(path, nrows=0).columns
        if "year_group" not in header:
            if "Year" in header:
                warnings.warn("no year_group column: harvest years (Year) are the strata.")
                return "Year"
    return strata_col


def load_predictions(path, cluster_cols, strata_col, fit=FIT):
    """
    Reads the predictions file and stops with a clear message if anything is unusable:
    a missing column, an empty cell in a required column, a reference value or prediction
    that is not a finite number, or a seed that is not a number. One NaN prediction would
    otherwise turn every interval of its dataset into NaN.
    Only the rows of the requested fitting protocol (column 'fit', default 'refit') and
    only test predictions (column 'set' == 'test') are kept.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    P = pd.read_csv(path)                                # .csv and .csv.gz are both read directly
    # one fitting protocol only: refit and inner predictions are never pooled together
    if "fit" not in P.columns:
        P["fit"] = "refit"
    P = P[P["fit"].astype(str).str.strip() == fit]
    # test predictions only: the file can also hold the inner-validation predictions
    if "set" in P.columns:
        P = P[P["set"].astype(str).str.strip() == TEST_SET]
    if P.empty:
        raise ValueError(f"{path} has no test-set rows with fit == '{fit}'.")
    P = P.reset_index(drop=True)
    need = REQUIRED + [c for c in cluster_cols if c != "sample_id"] + ([strata_col] if strata_col else [])
    missing = [c for c in dict.fromkeys(need) if c not in P.columns]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}. Present: {list(P.columns)}.\n"
                         "Write ID and Year of every test spectrum into the predictions file, or choose\n"
                         "other columns with --cluster-cols / --strata-col (see the docstring).")
    empty = {c: int(P[c].isna().sum()) for c in REQUIRED if P[c].isna().any()}
    if empty:
        first_bad = P[REQUIRED].isna().any(axis=1)
        raise ValueError(f"Empty cells in required columns {empty} (a failed fit can leave empty predictions). "
                         f"Fix these rows first, e.g.:\n{_where(P, first_bad)}")
    for c in ("y_true", "y_pred"):
        v = pd.to_numeric(P[c], errors="coerce")
        bad = ~np.isfinite(v.to_numpy(dtype=float))
        if bad.any():
            raise ValueError(f"{int(bad.sum())} values of {c} are not finite numbers (NaN, inf or text). "
                             f"A failed fit can leave such predictions. Rows, e.g.:\n{_where(P, bad)}")
        P[c] = v.astype(float)
    if "seed" not in P.columns:
        P["seed"] = np.nan
    seed_num = pd.to_numeric(P["seed"], errors="coerce")
    text_seed = seed_num.isna() & P["seed"].notna() & (P["seed"].astype(str).str.strip() != "")
    if text_seed.any():
        raise ValueError(f"seed must be a number (or empty for PLSR/SVR); found values such as "
                         f"{P.loc[text_seed, 'seed'].astype(str).unique()[:3].tolist()}.")
    P["seed"] = seed_num.fillna(-1)                    # deterministic models: one "seed", -1
    P["sample_id"] = P["sample_id"].astype(str).str.strip()
    # safety: a prediction written twice for the same model and spectrum
    # (an interrupted run redone) is kept once - the trainings are deterministic
    dup_keys = [c for c in ("dataset", "condition", "model", "fit", "repeat", "fold", "seed", "sample_id") if c in P.columns]
    n0 = len(P)
    P = P.drop_duplicates(dup_keys).reset_index(drop=True)
    if len(P) < n0:
        warnings.warn(f"{n0 - len(P)} duplicate prediction rows ignored (same model, fold, seed and spectrum).")
    return P


def _labels(values):
    """Clean text labels: 2014.0 -> '2014', ' S01 ' -> 'S01', missing -> ''."""
    out = []
    for v in values:
        if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
            out.append("")
        elif isinstance(v, (float, np.floating)) and float(v).is_integer():
            out.append(str(int(v)))
        else:
            out.append(str(v).strip())
    return np.array(out, dtype=object)


def match_seeds(D):
    """
    Adds the column 'run_seed', which tells which predictions of different folds belong to
    one run. Normally the same seed numbers (42-46) are used in every fold, and seeds are
    matched by number; a seed that crashed in one fold then makes only ITS run incomplete.
    If every fold used its own numbers (e.g. 42-46 in fold 0, 142-146 in fold 1), seeds are
    matched by their order within the fold instead. Returns (D, list of groups matched by order).
    """
    D = D.copy()
    rank = D.groupby(RUN_KEYS + ["fold"])["seed"].rank(method="dense").astype(int) - 1
    D["run_seed"] = D["seed"].astype(float)
    by_order = []
    for key, g in D.groupby(RUN_KEYS, sort=False):
        per_fold = g.groupby("fold")["seed"].unique()
        union = set(np.concatenate(per_fold.to_numpy()))
        if len(union) > max(len(s) for s in per_fold):        # different numbers in different folds
            D.loc[g.index, "run_seed"] = rank.loc[g.index].astype(float)
            by_order.append(key)
    return D, by_order


def prepare_dataset(name, D, cluster_cols, strata_col, drop_incomplete=False):
    """
    Checks the predictions of ONE dataset and turns them into arrays.

    A run = one complete set of out-of-fold predictions: one condition x model x repeat x
    seed. Returns a dict with
      samples            (N,)   the spectra (their sample_id)
      y                  (N,)   reference values
      errors             (K, N) y_pred - y_true of the K complete runs
      run_labels         K tuples (condition, model, repeat, run_seed)
      labels             the (condition, model) pairs, in file order
      cluster_idx        (N,)   cluster number of every spectrum (0 .. G-1)
      stratum_of_cluster (G,)   stratum label of every cluster
      info               facts for the report and the settings file
    """
    tag = f"[{name}] "
    info = {}
    D, by_order = match_seeds(D)
    if by_order:
        warnings.warn(tag + f"seed numbers differ between folds for {len(by_order)} model(s); "
                      "their seeds were matched by order within each fold.")
    run_cols = RUN_KEYS + ["run_seed"]

    # 1) a spectrum may be predicted only once per run (else: overlapping test folds,
    #    or a resumed run whose rows were appended twice)
    dup = D.duplicated(run_cols + ["sample_id"], keep=False)
    if dup.any():
        raise ValueError(tag + f"{int(dup.sum())} rows predict the same spectrum twice within one run "
                         f"(overlapping test folds, or rows appended twice by a resumed run). E.g.:\n"
                         f"{_where(D, dup, ('condition', 'model', 'repeat', 'fold', 'seed', 'sample_id'))}")

    # 2) the same sample_id must carry the same reference value in every run. If not,
    #    sample_id does not point at the same spectrum everywhere (for instance row
    #    positions of the cleaned table in one script and of the original csv in another).
    rng_y = D.groupby("sample_id")["y_true"].agg(["min", "max"])
    tol = 1e-6 * max(1.0, float(D["y_true"].abs().max()))
    bad = rng_y[(rng_y["max"] - rng_y["min"]) > tol]
    if len(bad):
        raise ValueError(tag + f"{len(bad)} sample_ids have different y_true in different runs, e.g. "
                         f"{list(bad.index[:5])}. sample_id must identify the same spectrum in every run.")

    # 3) cluster and stratum labels must not change between runs for the same spectrum
    for c in dict.fromkeys([c for c in cluster_cols if c != "sample_id"] + ([strata_col] if strata_col else [])):
        n_lab = D.groupby("sample_id")[c].nunique(dropna=False)
        if (n_lab > 1).any():
            raise ValueError(tag + f"column {c} differs between runs for {int((n_lab > 1).sum())} sample_ids.")

    # 4) completeness: every model-condition must predict every spectrum in every repeat
    universe = set(D["sample_id"])
    repeats = set(D["repeat"])
    labels = list(dict.fromkeys(zip(D["condition"], D["model"])))      # file order
    incomplete = {}
    for (cond, model) in labels:
        g = D[(D["condition"] == cond) & (D["model"] == model)]
        problems = []
        lacking_repeats = repeats - set(g["repeat"])
        if lacking_repeats:
            problems.append(f"repeat(s) {sorted(lacking_repeats)} missing")
        for r, gr in g.groupby("repeat"):
            n_miss = len(universe - set(gr["sample_id"]))
            if n_miss:
                problems.append(f"repeat {r}: {n_miss} of {len(universe)} spectra never predicted")
        if problems:
            incomplete[(cond, model)] = "; ".join(problems)
    if incomplete:
        text = "\n".join(f"  {c} / {m}: {p}" for (c, m), p in incomplete.items())
        if not drop_incomplete:
            raise ValueError(tag + "some models did not predict every spectrum in every repeat, so they cannot be "
                             f"paired with the others:\n{text}\nComplete those runs, or rerun with "
                             "--drop-incomplete to leave these models out of this dataset.")
        warnings.warn(tag + "left out because incomplete (--drop-incomplete):\n" + text)
        keep = np.array([(c, m) not in incomplete for c, m in zip(D["condition"], D["model"])])
        D = D[keep]
        labels = [lab for lab in labels if lab not in incomplete]
    info["models_left_out"] = {f"{c} / {m}": p for (c, m), p in incomplete.items()}
    if not labels:
        raise ValueError(tag + "no model is complete.")

    # 5) runs: a seed that crashed in one fold makes its run incomplete -> that run is left out
    samples = np.array(sorted(universe))
    pos = pd.Series(np.arange(len(samples)), index=samples)
    errors, run_labels, dropped = [], [], []
    for key, g in D.groupby(run_cols, sort=True):
        if len(g) != len(samples):
            folds_all = set(D[(D["condition"] == key[0]) & (D["model"] == key[1]) & (D["repeat"] == key[2])]["fold"])
            seed_txt = "deterministic" if key[3] == -1 else f"seed {key[3]:g}"
            dropped.append(f"{key[0]} / {key[1]} / repeat {key[2]} / {seed_txt}: missing in fold(s) "
                           f"{sorted(folds_all - set(g['fold']))}")
            continue
        e = np.empty(len(samples))
        e[pos[g["sample_id"]].to_numpy()] = (g["y_pred"] - g["y_true"]).to_numpy(float)
        errors.append(e)
        run_labels.append(key)
    if dropped:
        warnings.warn(tag + "incomplete runs left out (the other seeds of these models are used):\n  "
                      + "\n  ".join(dropped))
    info["runs_dropped"] = dropped
    for cond, model in labels:
        for r in repeats:
            if not any(k[0] == cond and k[1] == model and k[2] == r for k in run_labels):
                raise ValueError(tag + f"{cond} / {model} / repeat {r}: no complete run (every seed misses a fold).")

    # 6) one row per spectrum -> reference values, clusters, strata
    first = D.drop_duplicates("sample_id").set_index("sample_id").loc[samples]
    y = first["y_true"].to_numpy(float)
    if cluster_cols == ["sample_id"]:
        keys = samples.astype(object)                       # every spectrum its own cluster
    else:
        parts = [_labels(first[c].to_numpy()) for c in cluster_cols]
        keys = np.array(["|".join(p) for p in zip(*parts)], dtype=object)
        no_label = np.array([any(x == "" for x in p) for p in zip(*parts)])
        if no_label.any():                                  # no ID or no year: its own cluster
            keys[no_label] = np.array(["spectrum:" + s for s in samples[no_label]], dtype=object)
            warnings.warn(tag + f"{int(no_label.sum())} spectra lack {cluster_cols}; each is its own cluster.")
    cluster_keys, cluster_idx = np.unique(keys, return_inverse=True)
    cluster_idx = cluster_idx.ravel()

    if strata_col:
        strata = _labels(first[strata_col].to_numpy())
        if (strata == "").any():
            warnings.warn(tag + f"{int((strata == '').sum())} spectra have no {strata_col}; "
                          "they form a stratum 'missing'.")
            strata[strata == ""] = "missing"
    else:
        strata = np.array(["all"] * len(samples), dtype=object)
    # every cluster must lie inside one stratum (one physical sample = one harvest year)
    cs = pd.DataFrame({"cluster": cluster_idx, "stratum": strata})
    n_strata_per_cluster = cs.groupby("cluster")["stratum"].nunique()
    if (n_strata_per_cluster > 1).any():
        g = int(n_strata_per_cluster.idxmax())
        raise ValueError(tag + f"cluster {cluster_keys[g]} spans several strata "
                         f"{sorted(cs.loc[cs.cluster == g, 'stratum'].unique())}: a cluster must lie in one "
                         f"stratum (put the stratum column among --cluster-cols, e.g. ID,Year).")
    stratum_of_cluster = cs.groupby("cluster")["stratum"].first().sort_index().to_numpy(dtype=object)

    per_stratum = pd.Series(stratum_of_cluster).value_counts()
    info.update({"n_spectra": int(len(samples)), "n_clusters": int(len(cluster_keys)),
                 "n_strata": int(len(per_stratum)), "clusters_per_stratum": per_stratum.sort_index().to_dict(),
                 "n_runs": len(run_labels), "max_spectra_per_cluster": int(np.bincount(cluster_idx).max())})
    small = per_stratum[per_stratum < MIN_CLUSTERS_PER_STRATUM]
    if len(small):
        warnings.warn(tag + f"strata with fewer than {MIN_CLUSTERS_PER_STRATUM} physical samples {small.to_dict()}: "
                      "they add almost no variation, so the intervals are a little too narrow "
                      "(the standard error by about sqrt((G-1)/G), e.g. 11 % at G = 5).")
    if len(cluster_keys) < MIN_CLUSTERS_TOTAL:
        warnings.warn(tag + f"only {len(cluster_keys)} clusters: a cluster bootstrap with so few clusters gives "
                      "intervals that are too narrow. Use the fold-level analysis for this question.")
    return {"samples": samples, "y": y, "errors": np.vstack(errors), "run_labels": run_labels, "labels": labels,
            "cluster_idx": cluster_idx, "stratum_of_cluster": stratum_of_cluster, "info": info}


# =============================================================================
# SECTION C - the bootstrap engine
# =============================================================================
# Every metric here is built from SUMS over spectra (sum of squared errors, sum of
# absolute errors, ...). A sum over a resample is just "each cluster's sum, times the
# number of times the cluster was drawn". So instead of copying rows thousands of times,
# we compute each cluster's sums once and then multiply by a matrix of draw counts W.
# The result is identical to building every resampled dataset (the self-test checks it).

def cluster_sums(errors, y, cluster_idx, n_clusters):
    """Per-cluster sums: spectra count n; sum of y and y^2 (centred, for R2); and per run
    the sum of squared errors (sse), of absolute errors (sae) and of errors (se, bias)."""
    def per_cluster(w):
        return np.bincount(cluster_idx, weights=w, minlength=n_clusters)
    yc = y - y.mean()                          # centring avoids rounding loss in the R2 sums
    return {"n": per_cluster(np.ones_like(y)), "sy": per_cluster(yc), "syy": per_cluster(yc * yc),
            "sse": np.column_stack([per_cluster(e * e) for e in errors]),
            "sae": np.column_stack([per_cluster(np.abs(e)) for e in errors]),
            "se": np.column_stack([per_cluster(e) for e in errors])}


def run_weights(run_labels, labels):
    """
    For every (condition, model): the indices of its runs and their weights, so that the
    model's value = mean over repeats of (mean over the seeds of that repeat).
    """
    out = []
    for cond, model in labels:
        idx = [k for k, r in enumerate(run_labels) if r[0] == cond and r[1] == model]
        reps = pd.Series([run_labels[k][2] for k in idx])
        n_per_rep = reps.map(reps.value_counts()).to_numpy(float)
        out.append((np.array(idx), 1.0 / (reps.nunique() * n_per_rep)))
    return out


def metrics_from_counts(W, sums, weights):
    """
    W        (b, G) number of times each of the G clusters is drawn in each of b resamples
                    (a single row of ones = the original data)
    weights  output of run_weights(): which runs belong to which model, with what weight
    Returns {metric: (b, M)}: metrics are computed per RUN first, then averaged.
    """
    n = W @ sums["n"]                                       # spectra in each resample, (b,)
    sse = W @ sums["sse"]                                   # (b, K) one column per run
    per_run = {"RMSEP": np.sqrt(sse / n[:, None]),
               "MAE": (W @ sums["sae"]) / n[:, None],
               "bias": (W @ sums["se"]) / n[:, None]}
    sst = W @ sums["syy"] - (W @ sums["sy"]) ** 2 / n       # total sum of squares of y, (b,)
    per_run["R2"] = 1.0 - sse / sst[:, None]
    # each model averages ONLY its own runs (a weighted mean over those columns)
    return {m: np.column_stack([v[:, idx] @ w for idx, w in weights]) for m, v in per_run.items()}


def stratified_cluster_counts(stratum_of_cluster, b, rng):
    """
    Draw counts for b resamples, shape (b, G). Within each stratum (year) with G_h
    clusters, G_h clusters are drawn with replacement, so every year keeps its size.
    A multinomial draw gives exactly these counts: how often each cluster was picked.
    """
    W = np.zeros((b, len(stratum_of_cluster)))
    for h in pd.unique(stratum_of_cluster):
        members = np.flatnonzero(stratum_of_cluster == h)
        g_h = len(members)
        W[:, members] = rng.multinomial(g_h, np.full(g_h, 1.0 / g_h), size=b)
    return W


def run_bootstrap(sums, weights, stratum_of_cluster, n_boot, rng, chunk=CHUNK, keep_counts=False):
    """B resamples in chunks (to keep memory small). Returns {metric: (B, M)}."""
    out = {m: [] for m in METRICS}
    counts = []
    for start in range(0, n_boot, chunk):
        W = stratified_cluster_counts(stratum_of_cluster, min(chunk, n_boot - start), rng)
        res = metrics_from_counts(W, sums, weights)
        for m in METRICS:
            out[m].append(res[m])
        if keep_counts:
            counts.append(W)
    out = {m: np.vstack(v) for m, v in out.items()}
    return (out, np.vstack(counts)) if keep_counts else out


def dataset_rng(seed, name):
    """One reproducible random stream per dataset: adding or reordering datasets does not
    change the intervals of the others."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(str(name).encode())]))


def worst_share(errors, weights, frac=0.01):
    """Share of the squared error that comes from the worst 1 % of spectra (per model,
    averaged over its runs). Large values = a few outliers dominate RMSEP."""
    sq = errors ** 2
    k = max(1, int(np.ceil(frac * sq.shape[1])))
    share = np.sort(sq, axis=1)[:, -k:].sum(axis=1) / sq.sum(axis=1)
    return np.array([share[idx] @ w for idx, w in weights])


def analyse_dataset(name, D, cluster_cols, strata_col, n_boot, seed, keep_counts=False, drop_incomplete=False):
    """Everything for one dataset: checks, cluster sums, original estimates, bootstrap."""
    prep = prepare_dataset(name, D, cluster_cols, strata_col, drop_incomplete)
    G = len(prep["stratum_of_cluster"])
    labels = prep["labels"]                                  # (condition, model), file order
    col = {lab: j for j, lab in enumerate(labels)}
    weights = run_weights(prep["run_labels"], labels)
    sums = cluster_sums(prep["errors"], prep["y"], prep["cluster_idx"], G)
    est = {m: v.ravel() for m, v in metrics_from_counts(np.ones((1, G)), sums, weights).items()}
    rng = dataset_rng(seed, name)
    boot = run_bootstrap(sums, weights, prep["stratum_of_cluster"], n_boot, rng, keep_counts=keep_counts)
    counts = None
    if keep_counts:
        boot, counts = boot
    runs_per_label = {lab: len(idx) for lab, (idx, _) in zip(labels, weights)}
    return {"name": name, "labels": labels, "col": col, "est": est, "boot": boot, "counts": counts,
            "prep": prep, "sums": sums, "weights": weights, "runs_per_label": runs_per_label,
            "worst_share": worst_share(prep["errors"], weights)}


# =============================================================================
# SECTION D - model roles, per-model table, paired comparisons, Holm
# =============================================================================
def check_roles(res, reference, pairs, raw, pre, controls, control_reference):
    """
    Prints which models are treated as main models and as controls, and warns when a
    pre-specified comparison cannot be formed (usually a spelling difference such as
    'CNN_RS' or 'Raw'), because such a comparison would otherwise vanish silently.
    """
    tag = f"[{res['name']}] "
    models = list(dict.fromkeys(m for _, m in res["labels"]))
    conds = list(dict.fromkeys(c for c, _ in res["labels"]))
    main = [m for m in models if m not in controls]
    ctrl = [m for m in models if m in controls]
    print(f"{tag}main models: {', '.join(main)}" + (f" | controls: {', '.join(ctrl)}" if ctrl else "")
          + f" | conditions: {', '.join(conds)}")
    unknown = [m for m in models if m not in KNOWN_MAIN_MODELS and m not in controls]
    if unknown:
        warnings.warn(tag + f"model name(s) {unknown} are not among the expected names; they are treated as main "
                      "models (families A and C). If one is a control, add it to --controls; if it is a "
                      "spelling variant, fix the predictions file.")
    for cond in conds:
        if cond not in (raw, pre):
            continue                                        # families A, B, D: main conditions only
        if (cond, reference) not in res["col"]:
            warnings.warn(tag + f"no '{reference}' in condition '{cond}': family A cannot be formed there.")
        for a, b in pairs:
            if (cond, a) not in res["col"] or (cond, b) not in res["col"]:
                warnings.warn(tag + f"family B ({a} vs {b}) cannot be formed in condition '{cond}'.")
        if ctrl and (cond, control_reference) not in res["col"]:
            warnings.warn(tag + f"no '{control_reference}' in condition '{cond}': family D cannot be formed there.")
    odd = [c for c in conds if c not in KNOWN_CONDITIONS and c not in (raw, pre)]
    if odd:
        warnings.warn(tag + f"unexpected condition name(s) {odd}: they appear in the metrics table only.")
    if not {raw, pre} <= set(conds):
        warnings.warn(tag + f"conditions found: {conds}; family C needs both '{raw}' and '{pre}'. "
                      "Rename the conditions or use --raw-name / --pre-name.")


def percentile_ci(x, alpha=ALPHA):
    lo, hi = np.percentile(x, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def boot_p(diff):
    """Two-sided bootstrap p-value: twice the share of resamples on the far side of zero
    (the +1 terms keep p above 0 with a finite B). It is the smallest alpha at which the
    percentile interval would still exclude zero. NaN if any difference is not finite."""
    if not np.all(np.isfinite(diff)):
        return float("nan")
    B = len(diff)
    below = (np.sum(diff <= 0) + 1) / (B + 1)
    above = (np.sum(diff >= 0) + 1) / (B + 1)
    return float(min(1.0, 2 * min(below, above)))


def boot_tost_p(diff, delta):
    """Bootstrap equivalence test (TOST) for the paired difference.
      lower test : H0 difference <= -delta  ->  p_lower = share of resamples <= -delta
      upper test : H0 difference >= +delta  ->  p_upper = share of resamples >= +delta
    p_TOST = max(p_lower, p_upper) (the +1 terms keep p above 0 with a finite B). p_TOST <
    alpha is the percentile-interval version of "the (1 - 2 alpha) interval lies inside
    +/- delta". NaN if any difference is not finite."""
    if not np.all(np.isfinite(diff)):
        return float("nan")
    B = len(diff)
    p_lower = (np.sum(diff <= -delta) + 1) / (B + 1)
    p_upper = (np.sum(diff >= delta) + 1) / (B + 1)
    return float(min(1.0, max(p_lower, p_upper)))


def holm(pvalues):
    """Holm step-down adjustment (same function as in compare_models_cv.py)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def test_sample_verdict(diff, p_holm, p_tost_holm, metric="RMSEP", alpha=ALPHA, contrast=False):
    """
    The four verdicts of compare_models_cv.py, applied to the Holm-adjusted bootstrap
    p-values of the difference test and of the equivalence test (TOST). They describe
    test-sample uncertainty only; the verdicts in the paper come from the fold-level analysis.
    For a family-E contrast the words are 'positive (> 0)' / 'negative (< 0)'.
    """
    if not (np.isfinite(p_holm) and np.isfinite(p_tost_holm)):
        return "not computable"
    differs = p_holm < alpha
    equivalent = p_tost_holm < alpha
    if differs and equivalent:
        return "different but negligible"
    if differs:
        if contrast:
            return "negative (< 0)" if diff < 0 else "positive (> 0)"
        return f"A lower {metric}" if diff < 0 else f"A higher {metric}"
    if equivalent:
        return "equivalent"
    return "inconclusive"


def model_table(res, controls, alpha=ALPHA):
    """Pooled metrics with 95 % CIs; P(best) and mean rank (RMSEP) among the main models."""
    est, boot, labels = res["est"], res["boot"], res["labels"]
    p_best, mean_rank = {}, {}
    for cond in dict.fromkeys(c for c, _ in labels):
        idx = [j for j, (c, m) in enumerate(labels) if c == cond and m not in controls]
        if not idx:
            continue
        R = boot["RMSEP"][:, idx]
        best = R.argmin(axis=1)
        ranks = R.argsort(axis=1).argsort(axis=1) + 1
        for pos_, j in enumerate(idx):
            p_best[j] = float(np.mean(best == pos_))
            mean_rank[j] = float(ranks[:, pos_].mean())
    info = res["prep"]["info"]
    rows = []
    for j, (cond, model) in enumerate(labels):
        row = {"dataset": res["name"], "condition": cond, "model": model, "n_spectra": info["n_spectra"],
               "n_clusters": info["n_clusters"], "n_strata": info["n_strata"],
               "n_runs": res["runs_per_label"][(cond, model)]}
        for m in METRICS:
            lo, hi = percentile_ci(boot[m][:, j], alpha)
            row.update({m: est[m][j], f"{m}_lo": lo, f"{m}_hi": hi})
        row.update({"P_best": p_best.get(j, np.nan), "mean_rank": mean_rank.get(j, np.nan),
                    "SSE_share_worst_1pct": float(res["worst_share"][j])})
        rows.append(row)
    return pd.DataFrame(rows)


def _finish_comparison(res, d_hat, d, ref, delta, metric, alpha, a, b):
    """CI, p-values and the relative difference of a paired bootstrap difference d."""
    col, est, boot = res["col"], res["est"][metric], res["boot"][metric]
    # identical predictions (e.g. 'no preprocessing' chosen in every fold for both input
    # conditions) differ only by rounding noise of ~1e-17; that noise must not create a
    # "significant" difference, so differences below 1e-12 of the scale count as zero
    tol = 1e-12 * max(1.0, float(np.nanmax(np.abs(est))))
    d = np.where(np.abs(d) < tol, 0.0, d)
    d_hat = 0.0 if abs(d_hat) < tol else d_hat
    lo, hi = percentile_ci(d, alpha) if np.all(np.isfinite(d)) else (np.nan, np.nan)
    out = {"dataset": res["name"], "metric": metric, "A_condition": a[0], "A_model": a[1],
           "B_condition": b[0], "B_model": b[1], "diff": d_hat, "ci_lo": lo, "ci_hi": hi, "delta": delta,
           "p_boot": boot_p(d), "p_tost": boot_tost_p(d, delta)}
    if ref in col and np.all(np.isfinite(d)):
        ir = col[ref]
        rel = 100 * d / boot[:, ir]
        out["rel_diff_pct"] = 100 * d_hat / float(est[ir])
        out["rel_ci_lo_pct"], out["rel_ci_hi_pct"] = percentile_ci(rel, alpha)
    else:
        out["rel_diff_pct"] = out["rel_ci_lo_pct"] = out["rel_ci_hi_pct"] = np.nan
    return out


def compare(res, a, b, ref, delta, metric, alpha=ALPHA):
    """Paired difference a - b (each a (condition, model) tuple) on the same resamples.
    The relative difference is expressed as % of the reference model's value (ref),
    computed inside every resample."""
    col = res["col"]
    if a not in col or b not in col:
        return None
    est, boot = res["est"][metric], res["boot"][metric]
    ia, ib = col[a], col[b]
    out = _finish_comparison(res, float(est[ia] - est[ib]), boot[:, ia] - boot[:, ib], ref, delta, metric, alpha, a, b)
    out.update({"A_value": float(est[ia]), "B_value": float(est[ib])})
    return out


def compare_contrast(res, name, cond_a, cond_b, models, ref, delta, metric, alpha=ALPHA):
    """Family E: I = [R(m1, a) - R(m1, b)] - [R(m2, a) - R(m2, b)] with (m1, m2) = E_MODELS,
    the gain of input b over input a for the no-convolution control minus the same gain for
    CNN-Baseline (difference of differences, on the same resamples)."""
    col = res["col"]
    m1, m2 = models
    need = [(cond_a, m1), (cond_b, m1), (cond_a, m2), (cond_b, m2)]
    if any(k not in col for k in need):
        return None
    est, boot = res["est"][metric], res["boot"][metric]
    j = [col[k] for k in need]
    d_hat = float((est[j[0]] - est[j[1]]) - (est[j[2]] - est[j[3]]))
    d = (boot[:, j[0]] - boot[:, j[1]]) - (boot[:, j[2]] - boot[:, j[3]])
    out = _finish_comparison(res, d_hat, d, ref, delta, metric, alpha, ("contrast", name), ("", f"{m1} - {m2}"))
    out.update({"A_value": float(est[j[0]] - est[j[1]]), "B_value": float(est[j[2]] - est[j[3]])})
    return out


def _add_family(rows, fam, name, alpha, contrast=False):
    fam = [r for r in fam if r is not None]
    if not fam:
        return
    def adjusted(key):                         # Holm over the finite p-values of this family
        p = np.array([r[key] for r in fam])
        out = np.full(len(fam), np.nan)
        ok = np.isfinite(p)
        if ok.any():
            out[ok] = holm(p[ok])
        return out

    p_adj, p_tost_adj = adjusted("p_boot"), adjusted("p_tost")      # difference and equivalence, separately
    for r, padj, ptadj in zip(fam, p_adj, p_tost_adj):
        # within_delta: the 95 % CI lies inside +/- delta (for information; the verdict uses TOST)
        within = (r["ci_lo"] >= -r["delta"]) and (r["ci_hi"] <= r["delta"]) if np.isfinite(padj) else False
        rows.append({**r, "family": name, "p_holm": float(padj), "p_tost_holm": float(ptadj),
                     "within_delta": bool(within),
                     "test_sample_verdict": test_sample_verdict(r["diff"], padj, ptadj, r["metric"], alpha, contrast)})


def comparisons(res, metric, reference=REFERENCE_MODEL, pairs=PAIRS, raw=RAW, pre=PRE, equiv_frac=EQUIV_FRAC,
                controls=CONTROLS, control_reference=CONTROL_REFERENCE, alpha=ALPHA):
    """
    The five pre-specified families of compare_models_cv.py, Holm within each family:
      A  main models vs PLSR (raw, preprocessed)     B  CNN-RS, DeepSpectra vs CNN-Baseline (same)
      C  preprocessed vs raw, main models            D  each control vs CNN-Baseline (raw, preprocessed)
      E  convolution x preprocessing contrasts I_fd, I_scatter, I_sel (when the fixed conditions exist)
    delta = equiv_frac x the pooled PLSR value of this metric (families C and E: PLSR on raw input).
    """
    controls = set(controls or [])
    labels, col, est = res["labels"], res["col"], res["est"][metric]
    rows = []

    def base_value(cond):
        ref = (cond, reference)
        if ref in col:
            return float(est[col[ref]])
        return float(np.mean([est[j] for j, (c, _) in enumerate(labels) if c == cond]))

    for cond in [c for c in dict.fromkeys(c for c, _ in labels) if c in (raw, pre)]:
        models_here = [m for c, m in labels if c == cond]
        ref, delta = (cond, reference), equiv_frac * base_value(cond)
        fam_a = [compare(res, (cond, m), ref, ref, delta, metric, alpha)
                 for m in models_here if m != reference and m not in controls]
        fam_b = [compare(res, (cond, x), (cond, y), ref, delta, metric, alpha) for x, y in pairs]
        fam_d = [compare(res, (cond, m), (cond, control_reference), ref, delta, metric, alpha)
                 for m in models_here if m in controls]
        _add_family(rows, fam_a, f"A: model vs {reference}", alpha)
        _add_family(rows, fam_b, "B: pre-specified pairs", alpha)
        _add_family(rows, fam_d, f"D: control vs {control_reference}", alpha)
    conds = {c for c, _ in labels}
    if {raw, pre} <= conds:
        ref, delta = (raw, reference), equiv_frac * base_value(raw)
        fam_c = [compare(res, (pre, m), (raw, m), ref, delta, metric, alpha)
                 for c, m in labels if c == pre and m not in controls]
        _add_family(rows, fam_c, f"C: {pre} vs {raw}", alpha)
    if raw in conds:
        ref, delta = (raw, reference), equiv_frac * base_value(raw)
        fam_e = [compare_contrast(res, name, a, b, E_MODELS, ref, delta, metric, alpha)
                 for name, (a, b) in E_CONTRASTS.items()]
        _add_family(rows, fam_e, "E: convolution x preprocessing", alpha, contrast=True)
    return rows


# =============================================================================
# SECTION E - writing the tables
# =============================================================================
COMP_COLS = ["dataset", "metric", "family", "A_condition", "A_model", "B_condition", "B_model", "A_value",
             "B_value", "diff", "ci_lo", "ci_hi", "rel_diff_pct", "rel_ci_lo_pct", "rel_ci_hi_pct", "delta",
             "p_boot", "p_holm", "p_tost", "p_tost_holm", "within_delta", "test_sample_verdict"]


def _markdown(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:                       # 'tabulate' is not installed
        return "```\n" + df.to_string(index=False) + "\n```"


def _fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def readable_tables(metrics, comps):
    """Rounded copies for the supplement (3 decimals; % with 1 decimal). The verdict words
    are left out on purpose: in the paper, verdicts come from the fold-level analysis."""
    m = metrics.copy()
    for k in ("RMSEP", "MAE", "bias"):
        m[k] = [f"{v:.{VALUE_DP}f} [{lo:.{VALUE_DP}f}, {hi:.{VALUE_DP}f}]"
                for v, lo, hi in zip(m[k], m[k + "_lo"], m[k + "_hi"])]
    m["R2"] = [f"{v:.{R2_DP}f} [{lo:.{R2_DP}f}, {hi:.{R2_DP}f}]" for v, lo, hi in zip(m.R2, m.R2_lo, m.R2_hi)]
    m["P_best"] = ["" if np.isnan(v) else f"{v:.2f}" for v in m["P_best"]]      # controls: not ranked
    m["mean_rank"] = ["" if np.isnan(v) else f"{v:.2f}" for v in m["mean_rank"]]
    m["worst 1% share of SSE"] = [f"{100 * v:.0f}%" for v in m["SSE_share_worst_1pct"]]
    m = m[["dataset", "condition", "model", "n_spectra", "n_clusters", "n_runs", "RMSEP", "MAE", "bias", "R2",
           "P_best", "mean_rank", "worst 1% share of SSE"]]
    c = comps.copy()
    c["A - B [95% CI]"] = [f"{d:+.{DIFF_DP}f} [{lo:+.{DIFF_DP}f}, {hi:+.{DIFF_DP}f}]"
                           for d, lo, hi in zip(c["diff"], c.ci_lo, c.ci_hi)]
    c["% of PLSR [95% CI]"] = [f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]" if np.isfinite(d) else ""
                               for d, lo, hi in zip(c.rel_diff_pct, c.rel_ci_lo_pct, c.rel_ci_hi_pct)]
    c["delta"] = c["delta"].round(DIFF_DP)
    c["p"] = c["p_boot"].map(_fmt_p)
    c["p_Holm"] = c["p_holm"].map(_fmt_p)
    c["p_TOST_Holm"] = c["p_tost_holm"].map(_fmt_p)
    c = c[["dataset", "metric", "family", "A_condition", "A_model", "B_condition", "B_model",
           "A - B [95% CI]", "% of PLSR [95% CI]", "delta", "p", "p_Holm", "p_TOST_Holm"]]
    return m, c


# =============================================================================
# SECTION F - synthetic demo
# =============================================================================
def write_demo(folder, seed=7):
    """
    Two fake datasets in the format of predictions_long.csv:
      A: 8 harvest years, leave-one-year-out (1 repeat)
      B: 12 harvest years, year-grouped 5-fold x 2 repeats
    About 20 % of the physical samples are scanned twice. The two scans share most of
    their error (a sample effect), which is why they must be resampled together.
    Much of the error is shared by ALL models (reference-method error, unusual samples,
    an unusual year), as in real calibrations; that is what pairing exploits.
    Every model also has a bias in each held-out year, as models do on a new harvest.
    Besides raw and preprocessed, the fixed conditions fd and snv-fd are written for
    CNN-Baseline and C1-NoConv (the E2b design), so family E can be demonstrated.
    """
    rng = np.random.default_rng(seed)
    models = {"PLSR": (1.00, False), "SVR": (0.98, False), "CNN-Baseline": (0.96, True),
              "CNN-RS": (0.93, True), "C1-NoConv": (0.97, True)}
    gain = {RAW: 0.0, PRE: {"PLSR": 0.0, "SVR": -0.04, "CNN-Baseline": -0.01, "CNN-RS": -0.01, "C1-NoConv": -0.02},
            "fd": {"CNN-Baseline": 0.0, "C1-NoConv": -0.03}, "snv-fd": {"CNN-Baseline": -0.01, "C1-NoConv": -0.04}}
    rows = []
    for name, n_years, n_phys, n_rep, scale in (("Demo A (8 years, LOYO)", 8, 900, 1, 0.30),
                                                 ("Demo B (12 years, 5-fold x 2)", 12, 600, 2, 0.55)):
        share = rng.dirichlet(np.full(n_years, 4.0))
        year_of = rng.choice(2006 + np.arange(n_years), size=n_phys, p=share)
        y_phys = 12 + 0.25 * (year_of - year_of.mean()) + rng.normal(0, 1.3, n_phys)
        u_phys = rng.normal(0, 1, n_phys)                       # sample effect, shared by all models
        v_phys = rng.normal(0, 1, (len(models), n_phys))        # sample effect, model-specific
        n_scans = 1 + (rng.random(n_phys) < 0.2)
        phys = np.repeat(np.arange(n_phys), n_scans)            # one entry per spectrum
        n_spec = len(phys)
        years = np.unique(year_of)
        for r in range(n_rep):
            if n_rep == 1:                                      # leave-one-year-out
                fold_of_year = {yr: k for k, yr in enumerate(years)}
            else:                                               # years dealt into 5 folds
                order = rng.permutation(years)
                fold_of_year = {yr: k % 5 for k, yr in enumerate(order)}
            fold = np.array([fold_of_year[year_of[p]] for p in phys])
            shared_year = {yr: rng.normal(0, 1) for yr in years}     # an unusual year, for every model
            for cond in (RAW, PRE, "fd", "snv-fd"):
                for mi, (model, (mult, stochastic)) in enumerate(models.items()):
                    g = gain[cond]
                    if cond != RAW and model not in g:
                        continue
                    level = scale * mult * (1 + (0.0 if cond == RAW else g[model]))
                    year_bias = {yr: level * (0.25 * shared_year[yr] + 0.15 * rng.normal(0, 1)) for yr in years}
                    for s in (range(42, 47) if stochastic else [np.nan]):
                        e = (np.array([year_bias[year_of[p]] for p in phys])
                             + 0.70 * level * u_phys[phys] + 0.35 * level * v_phys[mi, phys]
                             + 0.25 * level * rng.normal(0, 1, n_spec)
                             + (0.10 * level * rng.normal(0, 1, n_spec) if stochastic else 0.0))
                        rows.append(pd.DataFrame({
                            "dataset": name, "condition": cond, "model": model, "repeat": r, "fold": fold,
                            "seed": s, "sample_id": np.arange(n_spec), "ID": [f"S{p:04d}" for p in phys],
                            "Year": year_of[phys], "y_true": y_phys[phys], "y_pred": y_phys[phys] + e}))
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "predictions_long.csv")
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    return path


def demo_contrasts(P, seed, controls):
    """
    Demo only. Shows on the synthetic data why the bootstrap is GROUPED and PAIRED:
      grouped - the same data resampled as if every spectrum were independent (no
                clusters, no strata): the intervals of the differences get narrower than
                they should, because replicate scans share their errors;
      paired  - the interval of a difference from the paired resamples, against the
                interval one would get by combining the two models' separate intervals.
    """
    print("\nWhy grouped and paired (demo data, RMSEP differences of family A):")
    for name in pd.unique(P["dataset"]):
        D = P[P["dataset"] == name]
        grouped = analyse_dataset(name, D, CLUSTER_COLS, "Year", 4000, seed)
        naive = analyse_dataset(name, D, ["sample_id"], None, 4000, seed)
        cg = [r for r in comparisons(grouped, "RMSEP", controls=controls) if r["family"].startswith("A")]
        cn = [r for r in comparisons(naive, "RMSEP", controls=controls) if r["family"].startswith("A")]
        w_grouped = np.array([r["ci_hi"] - r["ci_lo"] for r in cg])
        w_naive = np.array([r["ci_hi"] - r["ci_lo"] for r in cn])
        # unpaired: combine the two separate intervals as if the models were independent
        b = grouped["boot"]["RMSEP"]
        w_unpaired = []
        for r in cg:
            wa = np.subtract(*percentile_ci(b[:, grouped["col"][(r["A_condition"], r["A_model"])]])[::-1])
            wb = np.subtract(*percentile_ci(b[:, grouped["col"][(r["B_condition"], r["B_model"])]])[::-1])
            w_unpaired.append(np.hypot(wa, wb))
        print(f"  {name}: ignoring the clusters gives intervals {np.median(w_naive / w_grouped):.0%} as wide "
              f"(too narrow); unpaired intervals would be {np.median(np.array(w_unpaired) / w_grouped):.1f} "
              f"times as wide (needlessly wide)")


# =============================================================================
# SECTION G - self-test: checks the arithmetic against brute force
# =============================================================================
def selftest():
    """
    1. The count-matrix shortcut equals building every resampled dataset row by row.
    2. Every year keeps its number of clusters in every resample.
    3. The pooled metric is the mean of per-run metrics (not the RMSEP of averaged predictions).
    4. Replicate scans of one sample are always drawn together.
    5. Unusable input (a NaN prediction) is stopped with a message instead of giving NaN results.
    6. Only the requested fit and only test rows are used (inner-fit and inner-val rows are ignored).
    7. The bootstrap TOST agrees with "the 90 % percentile interval lies inside +/- delta".
    8. Families A, B and D are formed only in raw / preprocessed; family E equals the
       difference of differences of the per-model bootstrap values.
    """
    folder = "boot_selftest"
    path = write_demo(folder, seed=3)
    P = load_predictions(path, CLUSTER_COLS, "Year")
    D = P[P.dataset == P.dataset.iloc[0]]
    res = analyse_dataset("selftest", D, CLUSTER_COLS, "Year", n_boot=60, seed=1, keep_counts=True)
    prep, W = res["prep"], res["counts"]
    cluster_idx = prep["cluster_idx"]

    # 1) brute force for 15 resamples: build each resampled dataset row by row
    sizes = np.bincount(cluster_idx)
    for b in range(15):
        rows = np.concatenate([np.flatnonzero(cluster_idx == g) for g in np.flatnonzero(W[b])
                               for _ in range(int(W[b, g]))])
        # (check 4) both scans of a physical sample appear equally often
        times = np.bincount(rows, minlength=len(cluster_idx))
        for g in np.flatnonzero(sizes > 1):
            assert len(set(times[cluster_idx == g])) == 1, "replicate scans were separated"
        for j, lab in enumerate(res["labels"]):
            ks = [k for k, r in enumerate(prep["run_labels"]) if (r[0], r[1]) == lab]
            e = prep["errors"][ks][:, rows]
            yb = prep["y"][rows]
            direct = {"RMSEP": np.sqrt((e ** 2).mean(axis=1)).mean(), "MAE": np.abs(e).mean(axis=1).mean(),
                      "bias": e.mean(axis=1).mean(),
                      "R2": (1 - (e ** 2).sum(axis=1) / ((yb - yb.mean()) ** 2).sum()).mean()}
            for m in METRICS:
                assert np.isclose(direct[m], res["boot"][m][b, j], rtol=1e-9, atol=1e-12), (m, b, lab)
    print("check 1 passed: shortcut = brute-force resampling (15 resamples x every model x 4 metrics)")

    # 2) strata sizes
    soc = prep["stratum_of_cluster"]
    for h in pd.unique(soc):
        members = soc == h
        assert np.all(W[:, members].sum(axis=1) == members.sum())
    print(f"check 2 passed: each of {len(pd.unique(soc))} years keeps its number of clusters in every resample")

    # 3) pooled = mean over runs of per-run RMSEP; differs from the ensemble RMSEP
    j = res["col"][(RAW, "CNN-RS")]
    ks = [k for k, r in enumerate(prep["run_labels"]) if (r[0], r[1]) == (RAW, "CNN-RS")]
    per_run = np.sqrt((prep["errors"][ks] ** 2).mean(axis=1))
    ensemble = np.sqrt((prep["errors"][ks].mean(axis=0) ** 2).mean())
    assert np.isclose(res["est"]["RMSEP"][j], per_run.mean())
    print(f"check 3 passed: pooled RMSEP of CNN-RS = mean of its {len(ks)} runs = {per_run.mean():.4f} "
          f"(the RMSEP of seed-averaged predictions would be {ensemble:.4f}: an ensemble, not used)")
    print(f"check 4 passed: the {int((sizes > 1).sum())} physical samples with 2 scans were always drawn as "
          f"one unit (both scans equally often)")

    # 5) one NaN prediction must stop the run with a message
    bad = pd.read_csv(path)
    bad.loc[5, "y_pred"] = np.nan
    bad_path = os.path.join(folder, "predictions_with_nan.csv")
    bad.to_csv(bad_path, index=False)
    try:
        load_predictions(bad_path, CLUSTER_COLS, "Year")
        raise AssertionError("a NaN prediction was not caught")
    except ValueError as err:
        assert "y_pred" in str(err)
    print("check 5 passed: an empty (NaN) prediction stops the run with a message")

    # 6) a file that also holds inner-fit rows and inner-val rows gives the same result
    full = pd.read_csv(path).assign(fit="refit", set="test")
    noise = np.random.default_rng(0).normal(0, 1, len(full))
    extra_fit = full.assign(fit="inner", y_pred=full["y_pred"] + noise)            # other protocol
    extra_val = full.assign(set="inner_val", y_pred=full["y_pred"] - noise)        # validation rows
    mixed_path = os.path.join(folder, "predictions_mixed.csv.gz")
    pd.concat([full, extra_fit, extra_val], ignore_index=True).to_csv(mixed_path, index=False)
    Pm = load_predictions(mixed_path, CLUSTER_COLS, "Year", fit="refit")
    Dm = Pm[Pm.dataset == Pm.dataset.iloc[0]]
    res_m = analyse_dataset("selftest", Dm, CLUSTER_COLS, "Year", n_boot=60, seed=1)
    for m in METRICS:
        assert np.allclose(res_m["est"][m], res["est"][m]), m
    Pi = load_predictions(mixed_path, CLUSTER_COLS, "Year", fit="inner")
    assert len(Pi) == len(full) and np.allclose(Pi["y_pred"].to_numpy(), extra_fit["y_pred"].to_numpy())
    print("check 6 passed: --fit picks one protocol and inner-val rows are ignored")

    # 7) TOST p < 0.05  <=>  the 5th-95th percentile interval lies inside +/- delta
    #    (up to ties at the interval ends, which the +1 terms and interpolation can shift)
    rng7 = np.random.default_rng(7)
    disagree = 0
    for _ in range(300):
        d = rng7.normal(rng7.normal(0, 0.6), rng7.uniform(0.1, 0.8), 4000)
        lo, hi = percentile_ci(d, alpha=0.10)
        disagree += (boot_tost_p(d, 1.0) < 0.05) != (lo > -1.0 and hi < 1.0)
    assert disagree <= 3, f"bootstrap TOST disagrees with the 90 % interval in {disagree} of 300 cases"
    assert boot_tost_p(np.zeros(100), 1.0) < 0.05 and boot_tost_p(np.full(100, 1.0), 1.0) == 1.0
    print(f"check 7 passed: bootstrap TOST matches the 90 % percentile interval ({disagree} of 300 edge cases differ)")

    # 8) families A/B/D only in the main conditions; family E = difference of differences
    comps = comparisons(res, "RMSEP", controls=CONTROLS)
    fam_cond = {(r["family"][0], r["A_condition"]) for r in comps if r["family"][0] in "ABD"}
    assert all(c in (RAW, PRE) for _, c in fam_cond), fam_cond
    e_rows = {r["A_model"]: r for r in comps if r["family"].startswith("E")}
    assert set(e_rows) == set(E_CONTRASTS), set(e_rows)
    col, b = res["col"], res["boot"]["RMSEP"]
    for name, (a, bb) in E_CONTRASTS.items():
        direct = (b[:, col[(a, "C1-NoConv")]] - b[:, col[(bb, "C1-NoConv")]]) \
                 - (b[:, col[(a, "CNN-Baseline")]] - b[:, col[(bb, "CNN-Baseline")]])
        lo, hi = percentile_ci(direct)
        assert np.isclose(lo, e_rows[name]["ci_lo"]) and np.isclose(hi, e_rows[name]["ci_hi"]), name
    print(f"check 8 passed: families A/B/D use only {RAW} / {PRE}; family E = difference of differences "
          f"({', '.join(E_CONTRASTS)})")
    print("All self-test checks passed.")


# =============================================================================
# SECTION H - main
# =============================================================================
def main(argv=None):
    p = argparse.ArgumentParser(description="Grouped, paired bootstrap CIs for pooled out-of-fold predictions.")
    p.add_argument("--predictions", help="predictions.csv.gz or predictions_long.csv")
    p.add_argument("--out", default="boot")
    p.add_argument("--fit", default=FIT, choices=["refit", "inner"],
                   help="which rows to analyse when the file has a 'fit' column: refit = final models refitted on the "
                        "whole outer training part; inner = final models fitted on the inner-training years")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=BOOT_SEED)
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--cluster-cols", default=",".join(CLUSTER_COLS),
                   help="columns that identify one physical sample; 'sample_id' = every spectrum alone")
    p.add_argument("--strata-col", default=STRATA_COL, help="stratum column (default year_group, else Year), or 'none'")
    p.add_argument("--reference", default=REFERENCE_MODEL)
    p.add_argument("--equiv-frac", type=float, default=EQUIV_FRAC)
    p.add_argument("--raw-name", default=RAW)
    p.add_argument("--pre-name", default=PRE)
    p.add_argument("--controls", default=",".join(CONTROLS))
    p.add_argument("--drop-incomplete", action="store_true",
                   help="leave out models that did not predict every spectrum (default: stop with a message)")
    p.add_argument("--demo", action="store_true", help="run on synthetic data (writes boot_demo/)")
    p.add_argument("--selftest", action="store_true", help="check the arithmetic and exit")
    # parse_known_args tolerates the extra arguments Jupyter adds (-f kernel.json), but a
    # mistyped option such as --n_boot must not be ignored silently
    args, unknown = p.parse_known_args(argv)
    typos = [u for u in unknown if u.startswith("--")]
    if typos:
        p.error(f"unknown option(s) {typos}. Options use hyphens, e.g. --n-boot, --strata-col, --cluster-cols.")

    if args.selftest:
        selftest()
        return None
    if args.demo:
        args.out = "boot_demo" if args.out == "boot" else args.out
        args.predictions = write_demo(args.out)
    if not args.predictions:
        p.error("--predictions is required (or use --demo / --selftest)")
    cluster_cols = [c.strip() for c in args.cluster_cols.split(",") if c.strip()]
    strata_col = None if args.strata_col.lower() == "none" else resolve_strata(args.predictions, args.strata_col)
    controls = [c.strip() for c in args.controls.split(",") if c.strip()]
    os.makedirs(args.out, exist_ok=True)

    P = load_predictions(args.predictions, cluster_cols, strata_col, args.fit)
    metric_tables, comp_rows, settings = [], [], {
        "script": "grouped_bootstrap_ci.py", "run_at": datetime.now().isoformat(timespec="seconds"),
        "predictions": os.path.abspath(args.predictions), "fit": args.fit, "set": TEST_SET,
        "n_boot": args.n_boot, "seed": args.seed,
        "alpha": args.alpha, "cluster_cols": cluster_cols, "strata_col": strata_col,
        "reference": args.reference, "equiv_frac": args.equiv_frac, "interval": "percentile",
        "main_conditions": list(MAIN_CONDITIONS), "family_E": {k: list(v) for k, v in E_CONTRASTS.items()},
        "averaging": "per run, then mean over seeds within a repeat, then mean over repeats",
        "numpy": np.__version__, "pandas": pd.__version__, "datasets": {}}
    for name in pd.unique(P["dataset"]):
        res = analyse_dataset(name, P[P["dataset"] == name], cluster_cols, strata_col, args.n_boot, args.seed,
                              drop_incomplete=args.drop_incomplete)
        check_roles(res, args.reference, PAIRS, args.raw_name, args.pre_name, controls, CONTROL_REFERENCE)
        metric_tables.append(model_table(res, controls, args.alpha))
        for metric in COMPARED_METRICS:
            comp_rows += comparisons(res, metric, args.reference, PAIRS, args.raw_name, args.pre_name,
                                     args.equiv_frac, controls, CONTROL_REFERENCE, args.alpha)
        info = res["prep"]["info"]
        settings["datasets"][str(name)] = {k: ({str(a): (int(b) if isinstance(b, (int, np.integer)) else b)
                                                for a, b in v.items()} if isinstance(v, dict) else v)
                                           for k, v in info.items()}
        print(f"[{name}] {info['n_spectra']} spectra in {info['n_clusters']} physical samples, "
              f"{info['n_strata']} strata, {info['n_runs']} runs; B = {args.n_boot}")

    metrics = pd.concat(metric_tables, ignore_index=True)
    comps = pd.DataFrame(comp_rows)[COMP_COLS] if comp_rows else pd.DataFrame(columns=COMP_COLS)
    metrics.to_csv(os.path.join(args.out, "bootstrap_metrics.csv"), index=False)
    comps.to_csv(os.path.join(args.out, "bootstrap_comparisons.csv"), index=False)
    m_fmt, c_fmt = readable_tables(metrics, comps)
    with open(os.path.join(args.out, "bootstrap_metrics.md"), "w", encoding="utf-8") as fh:
        fh.write(_markdown(m_fmt) + "\n")
    with open(os.path.join(args.out, "bootstrap_comparisons.md"), "w", encoding="utf-8") as fh:
        fh.write(_markdown(c_fmt) + "\n")
    with open(os.path.join(args.out, "bootstrap_settings.json"), "w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=2, default=str)

    show = c_fmt[(c_fmt.metric == "RMSEP") & c_fmt.family.str.startswith(("A", "B", "E"))]
    print("\nRMSEP differences, families A, B and E (bootstrap 95 % CI; Holm within each family):")
    print(show.drop(columns=["metric"]).to_string(index=False))
    heavy = metrics[metrics["SSE_share_worst_1pct"] > 0.20]
    if len(heavy):
        print("\nNOTE: for these models the worst 1 % of spectra carry more than 20 % of the squared error, so "
              "their RMSEP intervals may be too narrow; check the MAE intervals too:")
        print(heavy[["dataset", "condition", "model", "SSE_share_worst_1pct"]].round(2).to_string(index=False))
    if args.demo:
        demo_contrasts(P, args.seed, controls)
    print(f"\nOutputs in {os.path.abspath(args.out)}")
    return metrics, comps


if __name__ == "__main__":
    main()
