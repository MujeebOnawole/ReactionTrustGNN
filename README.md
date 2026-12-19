# ReactionTrustGNN

Datasets and model-building code for **AI-Guided Catalytic Reaction Selection Beyond Prediction
Accuracy** .

## Question

Experimental screening capacity is limited, so a yield model is useful when it improves the choice of
which reaction conditions to run and which to skip. The study asks how far yield predictions,
agreement between ensemble members and component contributions support those choices on
high-throughput experimentation data from four catalytic reaction classes.

This repository covers the data, the grouped splits, the models and their training. The numerical
outputs of the post hoc screening, calibration and attribution analyses are in `analysis/results/`,
with the scripts that produced them in `analysis/scripts/` (see `analysis/README.md` for what can and
cannot be rerun from this repository).

## Models

**ReactionTrustGNN** is a relational graph convolutional network. One shared encoder reads each
precursor and the product. Six precursor slots (one catalyst/ligand, three reactants and two reagents)
each add a contribution to the predicted yield. The product and the reaction conditions enter every
contribution through a shared context, so a contribution is not an isolated or causal effect of one
component. Each ensemble has five members.

**CatBoost controls** use 2048-bit Morgan fingerprints of the same components. One variant uses the
same condition inputs as the GNN. The other adds recorded catalyst, reagent and solvent names and
equivalents. Each is tuned over 12 settings on validation data only, then fitted as five members.

## Predictive performance on the held-out test sets

Each evaluation holds out 1,010 reactions. Whole combinations of precursors and product are kept in a
single role. MAE is in yield percentage points.

| Evaluation | GNN MAE | GNN R² | CatBoost molecular MAE | CatBoost molecular R² | CatBoost metadata MAE | CatBoost metadata R² |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.11 | 0.693 | 8.60 | 0.680 | 9.26 | 0.652 |
| 2 | 9.22 | 0.732 | 10.59 | 0.700 | 10.67 | 0.695 |
| 3 | 9.35 | 0.615 | 10.21 | 0.621 | 10.77 | 0.610 |
| 4 | 7.59 | 0.648 | 8.53 | 0.674 | 9.40 | 0.636 |

How to read these numbers:

- The GNN has the lower pooled MAE in all four evaluations. It does not lead on every measure.
  Molecular CatBoost has a higher R² and a lower MAE on nonzero-yield reactions in Evaluations 3 and 4.
- Many yields are exactly zero. Full results, including nonzero-yield and per-class rows and constant
  baselines, are in `results/`.
- The four test sets overlap. They are repeated checks on one dataset, not independent external tests.
- Substrates, products and screening libraries recur between training and test. The splits measure
  prediction for new component combinations in familiar chemistry, not for unseen libraries or scaffolds.
- The GNN hyperparameters were fixed from an earlier coupling-only study. Model inputs, loss and tuning
  effort differ between the GNN and CatBoost, so the table is not a general ranking of the two methods.

## Layout

| Path | Contents |
| --- | --- |
| `config.py`, `graph_utils.py`, `donor_utils.py`, `build_data.py`, `data_module.py` | Parsing, name-to-SMILES lookups and graph construction |
| `model.py`, `loss.py`, `train_utils.py` | Network, loss and training loop |
| `pipeline/` | Grouped splits, GNN training with log-domain variance, CatBoost controls, inference and the reproduction check |
| `coupling_study/` | Coupling-only hyperparameter search, cross-validation and evaluation |
| `configs/` | Hyperparameters used by the grouped GNN |
| `data/` | HiTEA reaction files and the split of every reaction in each evaluation |
| `models/gnn/` | 20 trained GNN members (four evaluations, five members each) |
| `results/` | Calibration and test predictions, member outputs and performance tables |
| `analysis/` | Outputs of the screening, calibration, attribution and baseline analyses (`results/`) and the scripts that produced them (`scripts/`, for inspection) |
| `output/cv_results/`, `output/final_eval/` | Coupling-only checkpoints, cross-validation summaries and the stress-test predictions |
| `download_coupling_cache.py` | Fetches the cached coupling-study inputs from the release |
| `tests/` | Checks of the numerical form of the loss |

## Installation

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The models were trained with Python 3.9.5, NumPy 1.26.4, PyTorch 2.3.1 (CUDA 11.8), PyTorch
Geometric 2.5.3, RDKit 2024.03.3 and CatBoost 1.2.8. Run all commands from the repository root.

## Check the released results

```
python -m pipeline.verify
```

This rebuilds the graphs from `data/raw`, compares the four rebuilt splits with `data/splits`, loads
the released GNN weights and compares test predictions with `results/gnn`. It runs on a CPU and trains
nothing. In a CPU test with Python 3.11 and PyTorch 2.3.1, all four splits matched exactly and
predictions differed by less than 0.0001 yield percentage points.

The check needs the versions pinned in `requirements.txt`. A newer RDKit can change canonical SMILES
and therefore the group identifiers, so the rebuilt splits may differ from `data/splits`; the released
split files and predictions are the reference. The graph catalog in `runs/verify` is cached against
the input files, not the library versions, so delete `runs/verify` when changing environment.

## Retrain the models

**GNN.** Training 20 members is practical on a GPU.

```
python -m pipeline.train_gnn prepare
python -m pipeline.train_gnn train --task 0       # repeat for tasks 0 to 19
python -m pipeline.train_gnn evaluate --task 0    # repeat for tasks 0 to 3
```

Training uses at most 300 epochs, with early stopping on validation MAE (patience 25). Retrained
weights can differ slightly between hardware and library versions.

**CatBoost controls** (CPU). Run these after `train_gnn prepare`, which builds the shared datasets.

```
python -m pipeline.train_catboost prepare
python -m pipeline.train_catboost run --task 0    # repeat for tasks 0 to 7
```

CatBoost model files are not stored here. In the same CPU test, refitting the five members with the
selected settings for Evaluation 1 matched the released test predictions of both variants to three
decimal places.

**Coupling-only study**, the source of the fixed hyperparameters.

```
python build_data.py
python -m coupling_study.hyper --n_trials 25
python -m coupling_study.stat_val --n_repeats 3 --n_folds 5
python -m coupling_study.final_eval --top_k 5
```

**Coupling-to-hydrogenation stress test.** The test uses cached graph inputs from the original build,
and rebuilding them with `build_data.py` may not give identical tensors. The cached inputs
(`train_pool.pt`, `tune_holdout.pt`, `internal_test.pt`, `ood_test.pt`, about 480 MB) are therefore
released as assets of the GitHub release `coupling-cache-v1`. The 15 cross-validation checkpoints of
the coupling-only model and their summary tables are in `output/cv_results/`.

```
python download_coupling_cache.py                 # downloads the four files and checks SHA-256 hashes
python -m coupling_study.final_eval --top_k 5     # five-model ensemble on the internal and hydrogenation tests
```

On a CPU this takes about four minutes. The ensemble predictions match `output/final_eval/` to within
0.0005 yield points. The ensemble MAE on the 5,473 hydrogenation reactions is 27.96 (R² −0.298) and
2.95 on the 463-reaction internal test (R² 0.828).

## Data and representation limits

The reaction data come from HiTEA (King-Smith et al., 2024) and are redistributed under its MIT
licence. See `data/README.md`. Yields are UV-area percentages, not isolated yields. Catalyst names
are mapped to the metal or oxide identity where needed, so supports and metal loadings are not
represented. For example, 5% and 10% Pd/C have the same graph. Some catalysts and ligands without a
verified structure are left unmapped.




## Authors

- Kazeem O. Sulaiman, Department of Chemistry, University of Saskatchewan, Saskatoon, Canada
  (corresponding author)
- Abdulmujeeb T. Onawole, Institute for Molecular Bioscience, The University of Queensland, Brisbane,
  Australia
- Kazeem Taye, School of Chemical Engineering, University of New South Wales, Sydney, Australia

## Citation

A citation and archive DOI will be added when the paper is released.

## Licence

Code is released under the MIT licence (see `LICENSE`). 
