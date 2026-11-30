# ReactionTrustGNN

Datasets and model-building code for **AI-Guided Catalytic Reaction Selection Beyond Prediction
Accuracy** (Sulaiman, Onawole and Taye, manuscript in preparation).

## Question

Experimental screening capacity is limited, so a yield model is useful when it improves the choice of
which reaction conditions to run and which to skip. The study asks how far yield predictions,
agreement between ensemble members and component contributions support those choices on
high-throughput experimentation data from four catalytic reaction classes.

This repository covers the data, the grouped splits, the models and their training. The post hoc
screening analyses are described in the paper and are not part of this code.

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

The paper also reports a coupling-to-hydrogenation stress test that used cached graph inputs from an
earlier build. Those cached inputs and the coupling-only weights are not included. Rebuilding with the
commands above may not reproduce those numbers exactly.

## Data and representation limits

The reaction data come from HiTEA (King-Smith et al., 2024) and are redistributed under its MIT
licence. See `data/README.md`. Yields are UV-area percentages, not isolated yields. Catalyst names
are mapped to the metal or oxide identity where needed, so supports and metal loadings are not
represented. For example, 5% and 10% Pd/C have the same graph. Some catalysts and ligands without a
verified structure are left unmapped.

## Acknowledgements

This work was supported by computational resources provided by the University of Queensland Research
Computing Centre through the Bunya high-performance computing cluster.

## References

King-Smith, E., Berritt, S., Bernier, L., Hou, X., Klug-McLeod, J. L., Mustakis, J., Sach, N. W.,
Tucker, J. W., Yang, Q., Howard, R. M. and Lee, A. A. (2024). Probing the chemical 'reactome' with
high-throughput experimentation data. *Nature Chemistry*, 16, 633-643.
https://doi.org/10.1038/s41557-023-01393-w

Kwon, Y., Jung, Y., Choi, Y.-S. and Kang, S. (2025). Interpretation of chemical reaction yields with
graph neural additive network. *Machine Learning: Science and Technology*, 6, 025054.
https://doi.org/10.1088/2632-2153/addfaa

## Citation

A citation and archive DOI will be added when the paper is released.

## Licence

Code is released under the MIT licence (see `LICENSE`). The HiTEA files keep their own MIT licence.
