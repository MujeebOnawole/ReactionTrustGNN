# Analysis outputs and scripts

This folder holds the numerical outputs of the post hoc screening, calibration, attribution and
baseline analyses reported in the paper and its Supporting Information, together with the scripts
that produced them.

## Results (`results/`)

Plain CSV and JSON files. Each table and figure value in the paper and the Supporting Information
can be traced to one of these files.

| Folder | Contents |
| --- | --- |
| `gnn_grouped_evaluations/` | GNN performance by evaluation, calibration and scenario counts, zero baselines, applicability domain, component contributions, and `decisions/` (screening libraries, fixed-budget policies, matched pairs, permutation null) |
| `catboost_controls/` | Tuned CatBoost comparisons: paired errors, five-candidate screening, magnitude controls, calibration eligibility |
| `decision_followup/` | Library overlap, productive-loss and precision-recall curves, spread within yield bins, matched-pair audit |
| `policy_followup/` | Conservative calibration rule, removal sweeps, regression of error on spread |
| `minimum_count_sensitivity/` | Eligibility of productive cutoffs at calibration-count minima of 30, 50 and 100 |
| `library_success_and_catalyst_family/` | Library-level success and catalyst-family summaries |

`PROTOCOL.json` and `AUDIT.json` files record the analysis settings and the input checks.

## Scripts (`scripts/`)

These are the analysis scripts as they were run. They read the archived outputs returned by the
compute cluster (member predictions, cached tensors and model files) and import helper modules from the
original working tree. Those inputs and helpers are not distributed here, so **the scripts cannot be
run from this repository as it stands.** They are provided so that every definition (library
identity, candidate averaging, policy grids, bootstrap resampling, matched pairs, permutation null)
can be inspected.

## What can be regenerated from the repository

- The data splits, the trained GNN members and their calibration and test predictions (`results/gnn/`
  in the top-level folder) are enough to recompute pooled error metrics and the consensus gates.
- The tuned CatBoost predictions in `results/catboost/` allow the paired error comparisons.
- Decision-level results (screening libraries, matched pairs, deprioritisation, permutation null)
  are provided as outputs only.
