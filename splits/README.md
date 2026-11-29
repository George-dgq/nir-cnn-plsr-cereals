# Split files

One file per dataset. Every row is one sample of the public data record
(sensAIfood CRA-W, https://doi.org/10.5281/zenodo.16108496).

| Column | Meaning |
| --- | --- |
| `orig_row` | row of the sample in the csv file of the data record (0 = first row below the header) |
| `ID` | sample identifier of the data record |
| `Year` | harvest-year group used for splitting (XDS: the six samples of 2014 belong to the 2015 group) |
| `split01_r1f1`, ... | one column per outer split: number of the split as in Table S1 of the paper, repeat and fold |

Values of a split column:

- `inner_train`: the sample is used to fit the models of this outer split;
- `inner_val`: the sample is used for every selection in this outer split (preprocessing, hyperparameters,
  architecture, early stopping);
- `outer_test`: the sample is predicted once, by the selected model, and is used for nothing else.

All splits of the main analysis keep whole harvest years together. The files were written by
`code/make_outer_splits.py` (master seed 42) and are the frozen splits used by every model and experiment.

## random/

The random splits of the sensitivity analysis "random against year-grouped splits" (written by
`code/make_random_splits.py`), in the same format. They are grouped by physical sample only, not by harvest year.
