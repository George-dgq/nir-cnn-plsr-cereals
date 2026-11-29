# One-dimensional CNNs and PLSR for near-infrared prediction of protein and moisture in cereal grains

Code for the paper

> Deng, G., Chi, W., Yu, P., Wu, F.-X. *One-dimensional CNNs as an alternative to PLSR for near-infrared
> prediction of protein and moisture in cereal grains: a benchmark on unseen harvest years.*
> Manuscript under review. The full reference will be added here.

The code compares partial least squares regression (PLSR), support vector regression (SVR), XGBoost and
three one-dimensional convolutional neural networks (CNN-Baseline, CNN-RS and DeepSpectra) on six public
near-infrared datasets of wheat and barley. Every model is evaluated on harvest years that were used
neither for fitting nor for any choice (preprocessing, hyperparameters, architecture, early stopping).

The repository contains the code of the experiments and of the statistical tests: the data splits, the
preprocessing, the models with their selection and training, every model run, and the comparisons
between models.

## Contents

| Path | What it is |
| --- | --- |
| `code/` | all scripts (Python); each script starts with a description and its commands |
| `requirements.txt` | the Python packages and the versions used for the results in the paper |
| `data/` | not in the repository: the six csv files of the public data record go here (see *Data*) |
| `results/`, `logs/` | not in the repository: created by the scripts |

The scripts find the project folder from their own location (the parent folder of `code/`), so they can
be run from any working directory.

| Scripts | Purpose |
| --- | --- |
| `csbj_common.py` | shared module: reading the data and the frozen splits, the 12 preprocessings, year-grouped cross-validation folds, the result files |
| `make_outer_splits.py`, `freeze_splits.py`, `make_random_splits.py` | the outer and inner splits (year-grouped), freezing and verifying them; random splits for one sensitivity analysis |
| `run_plsr.py`, `run_svr_xgb.py` | PLSR, SVR and XGBoost |
| `cnn_models.py`, `cnn_train.py`, `run_cnn.py` | the networks: architectures, training loop, and the runs of CNN-Baseline, CNN-RS, DeepSpectra and the architecture controls |
| `cnn_controls.py`, `e3_filters.py` | analysis of the convolutional layer: learned kernels, kernel transplant, input-perturbation test |
| `run_e4.py`, `run_e6.py`, `run_e10.py` | architecture factorial, learning curves, wavelength-interval selection |
| `run_e14.py`, `run_e14_other.py` | sensitivity analysis: every selection made by year-grouped cross-validation instead of on one set of inner-validation years (the networks; PLSR, SVR and XGBoost) |
| `compare_models_cv.py`, `grouped_bootstrap_ci.py` | statistics: corrected resampled *t*-test, equivalence test and Holm adjustment on the outer splits; grouped bootstrap of the pooled predictions |

## Requirements

The results in the paper were produced with Python 3.12.3, NumPy 2.1.2, pandas 2.3.0, SciPy 1.15.3,
scikit-learn 1.7.0, XGBoost 3.0.2 and PyTorch 2.7.0 (CUDA 12.8) on Linux (WSL2) with one NVIDIA GeForce
RTX 5090. XGBoost and the networks were run on the GPU.

```bash
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version (see pytorch.org).

## Data

The spectra and reference values are publicly available: sensAIfood (IG19145), 2025,
<https://doi.org/10.5281/zenodo.16108496>. Download these six files and put them in `data/`:

```
Wheat_sensAIfood_Protein_5046_NIRS5000_CRAW.csv
Wheat_sensAIfood_Moist_3305_NIRS5000_CRAW.csv
Barley_sensAIfood_Protein_2096_NIRS5000_CRAW.csv
Barley_sensAIfood_Moist_985_NIRS5000_CRAW.csv
Wheat_sensAIfood_Protein_500_XDS_CRAW.csv
Wheat2_sensAIfood_Moist_500_XDS_CRAW.csv
```

All datasets are used in the range 1100-2498 nm (700 wavelengths).

## Design in brief

- **Outer splits.** Harvest years are never divided between the calibration and the test part. NIRS5000
  datasets: year-grouped five-fold cross-validation, repeated twice (10 outer splits). XDS datasets:
  leave-one-year-out (5 outer splits; the few samples of 2014 are merged into 2015).
- **Inner split.** Inside the calibration part of every outer split, whole harvest years are set aside as
  inner-validation years; the other years are the inner-training years.
- **Fitting and selection.** Every model is fitted on the inner-training years. Every choice (preprocessing,
  number of latent variables, hyperparameters, architecture search, early stopping) is made on the
  inner-validation years. The outer test years are predicted once.
- **Input conditions.** Raw spectra, and preprocessed spectra with the preprocessing selected for each
  model among 12 candidates.
- **Statistics.** Differences between models are tested on the outer splits with the corrected resampled
  *t*-test of Nadeau and Bengio (2003), an equivalence test with a margin of +/-10 % of the RMSEP of the reference model,
  and Holm adjustment within families of comparisons.

**The column `fit`.** The model scripts can write two final models for an outer split; the result files
tell them apart in the column `fit`:

- `inner`: the model fitted on the inner-training years, as described above;
- `refit`: a model fitted on all calibration years of the outer split (inner-training and
  inner-validation years together). PLSR, SVR and XGBoost select the configuration of this fit by
  year-grouped cross-validation inside the calibration years; the networks keep the selection and the
  number of epochs of the inner fit.

All results in the paper are those of `fit = inner`; the statistics commands below select these rows with
`--fit inner`. The `refit` option is part of the code; its results are not reported in the paper. The
sensitivity analysis E14 takes from the `refit` rows of PLSR, SVR and XGBoost only the configurations that
their cross-validation selected, and fits these on the inner-training years.

## Reproducing the results

Run the commands from the project folder (the folder that contains `code/` and `data/`). Every model
script appends to its result files and skips what is already there, so an interrupted run can simply be
started again. `--datasets` and `--splits` restrict a run (for example
`--datasets wheat_protein_xds --splits r0_f0` for one outer split), and `--quick`, where a script has it,
runs tiny budgets into a separate folder as a test.

**1. Splits**

```bash
python code/freeze_splits.py --generate     # the outer and inner splits of the six datasets (seed 42)
python code/freeze_splits.py --freeze       # checksums, read-only files, a zip archive
python code/freeze_splits.py --verify       # any time later: are the files still the frozen ones?
python code/make_random_splits.py           # random splits for the sensitivity analysis E12
```

**2. Main comparison and architecture controls** (results in `results/main/`)

```bash
python code/run_plsr.py
python code/run_svr_xgb.py --models SVR --fits inner --n-jobs 8
python code/run_svr_xgb.py --models XGBoost --fits inner --device cuda
python code/run_cnn.py --models CNN-Baseline C1-NoConv C2-MLP C3-FrozenSG C3b-FrozenSmooth C4-MultiFilterGAP \
                       --conditions raw preprocessed fd snv-fd
python code/run_cnn.py --models CNN-RS
python code/run_cnn.py --models DeepSpectra
python code/run_plsr.py --conditions fd snv           # PLSR with a fixed preprocessing
python code/run_plsr.py --conditions transplant       # PLSR on the kernel learned by CNN-Baseline
```

**3. Architecture factorial, learning curves, wavelength-interval selection**

```bash
python code/run_e4.py                                 # results/E4/
python code/run_e6.py --models PLSR --fits inner      # results/E6/
python code/run_e6.py --models SVR --fits inner --n-jobs 8
python code/run_e6.py --models CNN-Baseline C1-NoConv
python code/run_e6.py --models CNN-RS
python code/run_e10.py --models PLSR --fits inner     # results/E10/
python code/run_e10.py --models SVR --fits inner --n-jobs 8
python code/run_e10.py --models XGBoost --fits inner
python code/run_e10.py --models CNN-Baseline
python code/run_e10.py --models CNN-RS
```

`run_e4.py` and `run_e6.py` accept `--part i/n` to divide the work between parallel processes.

**4. Sensitivity analyses**

```bash
# PLSR with up to 40 latent variables
python code/run_plsr.py --max-lv 40 --out plsr_lv40

# E12: random instead of year-grouped splits (raw spectra)
python code/run_plsr.py --splits-dir splits_random --conditions raw --experiment E12 --out E12
python code/run_svr_xgb.py --models SVR --splits-dir splits_random --conditions raw --fits inner --experiment E12 --out E12 --n-jobs 8
python code/run_cnn.py --models CNN-Baseline --conditions raw --splits-dir splits_random --experiment E12 --out E12

# E11: the XDS datasets with the full range from 400 nm
python code/run_plsr.py --wl-min 400 --datasets wheat_protein_xds wheat_moisture_xds --experiment E11 --out E11
python code/run_svr_xgb.py --models SVR --wl-min 400 --datasets wheat_protein_xds wheat_moisture_xds --fits inner --experiment E11 --out E11 --n-jobs 8
python code/run_svr_xgb.py --models XGBoost --wl-min 400 --datasets wheat_protein_xds wheat_moisture_xds --fits inner --experiment E11 --out E11
python code/run_cnn.py --models CNN-Baseline --wl-min 400 --datasets wheat_protein_xds wheat_moisture_xds --experiment E11 --out E11

# no1993: wheat protein (NIRS5000) without the harvest year 1993
python code/run_plsr.py --drop-years 1993 --datasets wheat_protein_nirs --experiment no1993 --out no1993
python code/run_svr_xgb.py --models SVR --drop-years 1993 --datasets wheat_protein_nirs --fits inner --experiment no1993 --out no1993 --n-jobs 8
python code/run_svr_xgb.py --models XGBoost --drop-years 1993 --datasets wheat_protein_nirs --fits inner --experiment no1993 --out no1993
# CNN-RS and DeepSpectra reuse the configurations selected on the complete data; CNN-Baseline selects its preprocessing again
mkdir -p results/no1993/selected
cp results/main/selected/CNN-RS__Wheat_Protein_5046_NIRS5000__* results/main/selected/DeepSpectra__Wheat_Protein_5046_NIRS5000__* results/no1993/selected/
python code/run_cnn.py --models CNN-Baseline CNN-RS DeepSpectra --drop-years 1993 --datasets wheat_protein_nirs --experiment no1993 --out no1993

# E14: every selection by year-grouped cross-validation inside the outer training part, instead of on the
# one set of inner-validation years (results/E14/)
# PLSR, SVR, XGBoost: the cross-validated selections are those of the rows with fit = refit (PLSR: written above)
python code/run_svr_xgb.py --models SVR --fits refit --n-jobs 8
python code/run_svr_xgb.py --models XGBoost --fits refit --device cuda
python code/run_e14_other.py
# the networks, all six datasets, raw and then preprocessed spectra in every outer split
ALL="wheat_protein_nirs wheat_moisture_nirs barley_protein_nirs barley_moisture_nirs wheat_protein_xds wheat_moisture_xds"
python code/run_e14.py --models CNN-Baseline DeepSpectra --datasets $ALL --conditions raw preprocessed
python code/run_e14.py --models CNN-RS --datasets $ALL --conditions raw preprocessed
```

`run_e14.py` accepts `--part i/n` like `run_e4.py` and `run_e6.py`; the search of CNN-RS is by far the longest
part of this analysis.

**5. Statistics and analysis of the convolutional layer**

```bash
# comparisons between models on the outer splits (families A-E), summaries per model, failed runs
python code/compare_models_cv.py --results results/main/results_long.csv \
    --predictions results/main/predictions.csv.gz --fit inner --out results/stats/main_inner
# grouped bootstrap of the pooled out-of-fold predictions
python code/grouped_bootstrap_ci.py --predictions results/main/predictions.csv.gz --fit inner --out results/stats/boot_inner
# learned kernels and the input-perturbation test (reads every saved model)
python code/e3_filters.py --fit inner
# the comparisons with PLSR without the harvest year 1993
python code/compare_models_cv.py --results results/no1993/results_long.csv \
    --predictions results/no1993/predictions.csv.gz --fit inner --out results/stats/no1993_inner
```

`compare_models_cv.py` writes `comparisons.csv` (every comparison with its corrected 95 % confidence
interval, the Holm-adjusted *p* values of the difference test and of the equivalence test, and the
verdict), `per_fold.csv` (the RMSEP of every model in every outer split, seeds averaged),
`summary_by_model.csv`, `failed_runs.csv` and, when `--predictions` is given, `pooled_oof_metrics.csv`.

The comparisons of the other experiments in the paper (architecture factorial, learning curves,
wavelength-interval selection, sensitivity analyses) are paired differences between rows of the
corresponding `results_long.csv` files, outer split by outer split, with the same corrected standard
error (`corrected_paired_t` in `compare_models_cv.py`).

## Result files

Every experiment folder in `results/` has the same files:

| File | Content |
| --- | --- |
| `results_long.csv` | one row per final model: dataset, input condition, model, repeat, fold, seed, `fit`, RMSEP and other metrics, the selected preprocessing and configuration, times |
| `predictions.csv.gz` | the predictions of every final model for the outer test years (and for the inner-validation years), one row per sample |
| `selection.csv.gz` | the scores of all candidates during selection |
| `histories.csv.gz` | training curves of the networks, one row per epoch |
| `models/`, `selected/`, `configs/` | saved networks, the stored selections, and the configuration log of every run (settings, software versions, GPU) |

The split files are in `results/splits/<dataset>/`: one `split_r<repeat>_f<fold>.npz` per outer split
(row positions and sample identifiers of the inner-training, inner-validation and test parts),
`split_membership.csv`, `split_summary.csv`, `split_settings.json` and `audit.md`.

## Experiment codes used in the scripts

| Code | Experiment | Scripts |
| --- | --- | --- |
| E1 | main comparison of PLSR, SVR, XGBoost and CNN-Baseline (raw and preprocessed spectra) | `run_plsr.py`, `run_svr_xgb.py`, `run_cnn.py`; `compare_models_cv.py` |
| E2 | architecture controls C1-C4, and CNN-Baseline and C1 with fixed preprocessing (fd, snv-fd) | `run_cnn.py`; `compare_models_cv.py` (families D and E) |
| E3 | learned kernels, kernel transplant, input-perturbation test | `run_plsr.py --conditions fd snv` and `transplant`; `e3_filters.py`; `compare_models_cv.py` (table of the transplant) |
| E4 | architecture factorial | `run_e4.py` |
| E5 | random search of CNN-RS | `run_cnn.py --models CNN-RS` (the scores of all candidates are in `selection.csv.gz`) |
| E6 | learning curves | `run_e6.py` |
| E9 | DeepSpectra | `run_cnn.py --models DeepSpectra`; `compare_models_cv.py` |
| E10 | wavelength-interval selection | `run_e10.py` |
| E11 | XDS datasets with the range from 400 nm | model scripts with `--wl-min 400` |
| E12 | random instead of year-grouped splits | model scripts with `--splits-dir splits_random` |
| E13 | grouped bootstrap of the pooled predictions | `grouped_bootstrap_ci.py` |
| E14 | every selection by year-grouped cross-validation instead of on one set of inner-validation years | `run_e14.py`, `run_e14_other.py` |
| no1993 | wheat protein (NIRS5000) without the harvest year 1993 | model scripts with `--drop-years 1993`; `compare_models_cv.py` |

## Notes

- The complete set of runs takes many days on one GPU. The model scripts record the time of every final
  model in `results_long.csv` (columns `preprocess_seconds`, `select_seconds`, `train_seconds` and
  `predict_seconds`); the computing times of every model are reported in the paper.
- The networks are trained with fixed seeds and deterministic CUDA settings. Small numerical differences
  between GPU models and library versions are still possible.
- Self-tests that need no data: `python code/cnn_models.py --selftest`, `python code/cnn_train.py`,
  `python code/run_plsr.py --selftest`, `python code/cnn_controls.py --selftest`,
  `python code/grouped_bootstrap_ci.py --selftest`, `python code/compare_models_cv.py --demo`,
  `python code/make_outer_splits.py --demo`.

## Split files

`splits/` holds one file per dataset with the role of every sample (inner_train, inner_val or outer_test)
in every outer split; see `splits/README.md`. These are the frozen splits used by every model and experiment.

## Contact

Ganqi Deng, University of Saskatchewan.
