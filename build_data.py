#!/usr/bin/env python
"""
build_data.py - Turn the four HiTEA reaction-class CSVs into multi-component
reaction graph sets ready for training.

Each reaction becomes a fixed-length list of component slots
(config.COMPONENT_SLOTS: catalyst_ligand, reactant_1, reactant_2,
reactant_3, reagent_1, reagent_2) plus a product slot. Slots the source row
does not populate (e.g. no reagent_2) are filled with a placeholder graph
and marked False in a slot_mask, so every reaction has the same shape for
batching while the model still learns nothing from, and is never attributed
importance for, a slot that was never actually present in that reaction.
This is a necessary extension beyond the reference GNAN architecture, whose
benchmark datasets have a fixed component shape across the whole dataset;
here the shape genuinely varies row to row (coupling vs. hydrogenation,
missing reagent_2, etc).

Preprocessing statistics (temperature/time imputation values, solvent
vocabulary) are computed from the training pool (Buchwald-Hartwig +
Ullmann) ONLY and then applied unchanged to the external OOD set
(hetero + homo hydrogenation), so nothing about the OOD distribution
leaks into how features are built. This mirrors XtalTrust's calibration
methodology.

Usage:
    python build_data.py
"""

import os
import json
import logging
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from config import (
    get_config, RAW_DIR, SPLIT_DIR, HITEA_FILES,
    TRAIN_POOL_CLASSES, OOD_TEST_CLASSES,
    COL_YIELD, COL_PRODUCT, COL_TEMPERATURE, COL_TIME, COL_SOLVENT,
    COL_CATALYST, COL_LIGAND, COL_CATALYST_2_SHORTHAND, COL_HALIDE, COL_NUC,
    COL_REACTANT_1, COL_REACTANT_2, COL_REACTANT_3,
    COL_REAGENT_1_NAME, COL_REAGENT_2_NAME, COL_REACTION_CLASS,
    COMPONENT_SLOTS, TOP_N_SOLVENTS, REAGENT_SMILES, CATALYST_SMILES,
    LIGAND_SMILES, LIGAND_BLANK_TOKENS,
)
from graph_utils import construct_component_graph
from donor_utils import build_catalyst_ligand_smiles

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

_PLACEHOLDER_SMILES = '[He]'  # inert single-atom stand-in for an absent slot


def _placeholder_graph():
    return construct_component_graph(_PLACEHOLDER_SMILES)


def _resolve_reagent(name):
    if not isinstance(name, str) or not name.strip():
        return None, None
    name = name.strip()
    smi = REAGENT_SMILES.get(name)
    if smi is None:
        return None, name  # unresolved, return the name for logging
    return smi, None


def _resolve_catalyst(cat_smi):
    """HiTEA's own 'catalyst' column is real SMILES for most coupling rows
    but is the Catalyst_1_Short_Hand NAME copied in verbatim for a large
    fraction of hydrogenation rows (e.g. '10% Pd/C', 'PtO2') — RDKit can't
    parse those. Substitute a real structure via config.CATALYST_SMILES
    when the raw text is a known short-hand name; otherwise pass it through
    unchanged, exactly as before (still caught downstream by
    construct_component_graph's parse-failure handling and logged to
    parse_errors.csv, not silently guessed). Returns (smiles, unresolved_name).
    """
    if not isinstance(cat_smi, str) or not cat_smi.strip():
        return cat_smi, None
    resolved = CATALYST_SMILES.get(cat_smi.strip())
    if resolved is not None:
        return resolved, None
    # Not in the lookup table — check whether it's actually parseable
    # chemistry (a real SMILES this table doesn't need to touch) or genuine
    # short-hand text (needs logging so coverage can be extended later).
    # A cheap substring heuristic isn't reliable here: many genuine catalyst
    # names contain no space or '%' at all (e.g. 'Ir-93', 'Rh2(5S-MEPY)4',
    # 'C1-358' — a Pfizer-internal code) yet still fail to parse.
    with Chem.rdBase.BlockLogs():  # this validity-only check runs per-row over
        parses = Chem.MolFromSmiles(cat_smi.strip(), sanitize=False) is not None  # thousands of rows; don't flood stderr with RDKit's own parse-error prints
    if not parses:
        return cat_smi, cat_smi.strip()
    return cat_smi, None


def _resolve_ligand_shorthand(row):
    """Fallback ligand source used only when COL_LIGAND (HiTEA's own
    pre-merged 'ligand' column) is empty. Reads 'Catalyst_2_Short_Hand'
    instead.
    Returns (smiles_or_None, unresolved_name_or_None). The literal 'Blank'
    token means a genuine ligand-free reaction (returns (None, None), not
    logged as unmapped); any other name not in LIGAND_SMILES is returned as
    unresolved for logging, same discipline as _resolve_catalyst.
    """
    name = row.get(COL_CATALYST_2_SHORTHAND)
    if not isinstance(name, str) or not name.strip():
        return None, None
    name = name.strip()
    if name.lower() in LIGAND_BLANK_TOKENS:
        return None, None
    smi = LIGAND_SMILES.get(name)
    if smi is not None:
        return smi, None
    return None, name  # unresolved, return the name for logging


def _get_slot_smiles(row, reaction_class, unmapped_catalysts_log, unmapped_ligands_log):
    """Return {slot_name: smiles_or_None} for the six fixed component slots."""
    slots = {}

    cat_smi, unresolved_cat_name = _resolve_catalyst(row.get(COL_CATALYST))
    if unresolved_cat_name:
        unmapped_catalysts_log.append(unresolved_cat_name)
    lig_smi = row.get(COL_LIGAND)
    if not isinstance(lig_smi, str) or not lig_smi.strip():
        lig_smi, unresolved_lig_name = _resolve_ligand_shorthand(row)
        if unresolved_lig_name:
            unmapped_ligands_log.append(unresolved_lig_name)
    if isinstance(cat_smi, str) or isinstance(lig_smi, str):
        slots['catalyst_ligand'] = build_catalyst_ligand_smiles(cat_smi, lig_smi)
    else:
        slots['catalyst_ligand'] = None

    if reaction_class in TRAIN_POOL_CLASSES:
        r1 = row.get(COL_HALIDE) if isinstance(row.get(COL_HALIDE), str) else row.get(COL_REACTANT_1)
        r2 = row.get(COL_NUC) if isinstance(row.get(COL_NUC), str) else row.get(COL_REACTANT_2)
        r3 = row.get(COL_REACTANT_3)
    else:
        r1 = row.get(COL_REACTANT_1)
        r2 = row.get(COL_REACTANT_2)
        r3 = row.get(COL_REACTANT_3)

    slots['reactant_1'] = r1 if isinstance(r1, str) and r1.strip() else None
    slots['reactant_2'] = r2 if isinstance(r2, str) and r2.strip() else None
    slots['reactant_3'] = r3 if isinstance(r3, str) and r3.strip() else None

    return slots


def _build_reagent_slots(row, unresolved_log):
    reagent_smiles = {}
    for slot, col in [('reagent_1', COL_REAGENT_1_NAME), ('reagent_2', COL_REAGENT_2_NAME)]:
        smi, unresolved_name = _resolve_reagent(row.get(col))
        reagent_smiles[slot] = smi
        if unresolved_name:
            unresolved_log.append(unresolved_name)
    return reagent_smiles


def _fit_solvent_vocab(df):
    counts = Counter(df[COL_SOLVENT].dropna().astype(str))
    top = [name for name, _ in counts.most_common(TOP_N_SOLVENTS)]
    return top


def _solvent_onehot(name, vocab):
    vec = [0.0] * (len(vocab) + 1)
    if isinstance(name, str) and name in vocab:
        vec[vocab.index(name)] = 1.0
    else:
        vec[-1] = 1.0  # 'other' bucket (also covers genuinely missing solvent)
    return vec


def _fit_scalar_stats(df):
    temp = pd.to_numeric(df[COL_TEMPERATURE], errors='coerce')
    time = pd.to_numeric(df[COL_TIME], errors='coerce')
    return {
        'temp_mean': float(temp.mean()), 'temp_std': float(temp.std() or 1.0),
        'time_mean': float(time.mean()), 'time_std': float(time.std() or 1.0),
    }


def _scalar_features(row, stats, solvent_vocab):
    temp = pd.to_numeric(pd.Series([row.get(COL_TEMPERATURE)]), errors='coerce').iloc[0]
    time = pd.to_numeric(pd.Series([row.get(COL_TIME)]), errors='coerce').iloc[0]

    temp_missing = float(pd.isna(temp))
    time_missing = float(pd.isna(time))
    temp_val = (stats['temp_mean'] if pd.isna(temp) else temp - stats['temp_mean']) / stats['temp_std'] \
        if not pd.isna(temp) else 0.0
    time_val = (time - stats['time_mean']) / stats['time_std'] if not pd.isna(time) else 0.0

    solvent_vec = _solvent_onehot(row.get(COL_SOLVENT), solvent_vocab)

    return [temp_val, temp_missing, time_val, time_missing] + solvent_vec


def build_reaction_record(row, reaction_class, scalar_stats, solvent_vocab, unresolved_log, parse_errors,
                           unmapped_catalysts_log, unmapped_ligands_log):
    y = pd.to_numeric(pd.Series([row.get(COL_YIELD)]), errors='coerce').iloc[0]
    if pd.isna(y):
        return None

    slot_smiles = _get_slot_smiles(row, reaction_class, unmapped_catalysts_log, unmapped_ligands_log)
    slot_smiles.update(_build_reagent_slots(row, unresolved_log))

    product_smiles = row.get(COL_PRODUCT)
    if not isinstance(product_smiles, str) or not product_smiles.strip():
        return None
    if not slot_smiles.get('catalyst_ligand'):
        return None  # every reaction here is metal-catalyzed; no catalyst = unusable row

    graphs = {}
    slot_mask = []
    for slot in COMPONENT_SLOTS:
        smi = slot_smiles.get(slot)
        if smi is None:
            graphs[slot] = _placeholder_graph()
            slot_mask.append(0.0)
            continue
        try:
            graphs[slot] = construct_component_graph(smi)
            slot_mask.append(1.0)
        except Exception as e:
            parse_errors.append((slot, smi[:80] if isinstance(smi, str) else smi, str(e)))
            graphs[slot] = _placeholder_graph()
            slot_mask.append(0.0)

    try:
        product_graph = construct_component_graph(product_smiles)
    except Exception as e:
        parse_errors.append(('product', product_smiles[:80], str(e)))
        return None

    scalars = _scalar_features(row, scalar_stats, solvent_vocab)

    return {
        'slots': [graphs[s] for s in COMPONENT_SLOTS],
        'slot_mask': torch.tensor(slot_mask, dtype=torch.float32),
        'product': product_graph,
        'scalars': torch.tensor(scalars, dtype=torch.float32),
        'y': float(y),
        'reaction_class': reaction_class,
        # Component identity strings (SMILES/resolved short-hand), kept only
        # long enough to be written out by _write_component_metadata() below
        # and then stripped before torch.save — see that function's
        # docstring. Not read by collate_reactions() or any training/eval
        # code, so carrying it here is inert until it's popped.
        'slot_smiles': slot_smiles,
    }


def _write_component_metadata(records, split_name):
    """Save the per-slot SMILES or name for every reaction in a split, one row per
    reaction. `idx` is the position of the reaction in the saved list."""
    rows = []
    for i, r in enumerate(records):
        row = {'idx': i, 'reaction_class': r['reaction_class']}
        for slot in COMPONENT_SLOTS:
            row[slot] = r['slot_smiles'].get(slot)
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        os.path.join(SPLIT_DIR, f'{split_name}_component_smiles.csv'), index=False)
    logger.info(f"Saved {split_name}_component_smiles.csv: {len(rows)} rows")


def main():
    config = get_config()
    os.makedirs(SPLIT_DIR, exist_ok=True)

    dfs = {}
    for key, filename in HITEA_FILES.items():
        path = os.path.join(RAW_DIR, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing — run download_hitea.py first.")
        dfs[key] = pd.read_csv(path)
        logger.info(f"{key}: {len(dfs[key])} rows loaded from {path}")

    train_pool_df = pd.concat([dfs[k] for k in TRAIN_POOL_CLASSES], keys=TRAIN_POOL_CLASSES)
    scalar_stats = _fit_scalar_stats(train_pool_df)
    solvent_vocab = _fit_solvent_vocab(train_pool_df)
    logger.info(f"Scalar stats (fit on training pool only): {scalar_stats}")
    logger.info(f"Solvent vocabulary (top {TOP_N_SOLVENTS}, training pool only): {solvent_vocab}")

    with open(os.path.join(SPLIT_DIR, 'preprocessing_stats.json'), 'w') as f:
        json.dump({'scalar_stats': scalar_stats, 'solvent_vocab': solvent_vocab}, f, indent=2)

    unresolved_log = []
    unmapped_catalysts_log = []
    unmapped_ligands_log = []
    parse_errors = []
    all_records = defaultdict(list)

    for reaction_class, df in dfs.items():
        n_ok = 0
        for _, row in df.iterrows():
            record = build_reaction_record(row, reaction_class, scalar_stats, solvent_vocab,
                                            unresolved_log, parse_errors, unmapped_catalysts_log,
                                            unmapped_ligands_log)
            if record is not None:
                all_records[reaction_class].append(record)
                n_ok += 1
        logger.info(f"{reaction_class}: {n_ok}/{len(df)} reactions built successfully "
                    f"({n_ok/len(df)*100:.1f}%)")

    unresolved_counts = Counter(unresolved_log)
    if unresolved_counts:
        logger.warning(f"{len(unresolved_counts)} distinct unmapped reagent names "
                        f"(dropped from their reaction's inputs, not crashed): "
                        f"{unresolved_counts.most_common(15)}")
        pd.DataFrame(unresolved_counts.most_common(), columns=['reagent_name', 'count']) \
            .to_csv(os.path.join(SPLIT_DIR, 'unmapped_reagents.csv'), index=False)

    unmapped_catalyst_counts = Counter(unmapped_catalysts_log)
    if unmapped_catalyst_counts:
        logger.warning(f"{len(unmapped_catalyst_counts)} distinct unmapped catalyst short-hand "
                        f"names (catalyst_ligand slot masked absent for these rows, not crashed): "
                        f"{unmapped_catalyst_counts.most_common(15)}")
        pd.DataFrame(unmapped_catalyst_counts.most_common(), columns=['catalyst_name', 'count']) \
            .to_csv(os.path.join(SPLIT_DIR, 'unmapped_catalysts.csv'), index=False)

    unmapped_ligand_counts = Counter(unmapped_ligands_log)
    if unmapped_ligand_counts:
        logger.warning(f"{len(unmapped_ligand_counts)} distinct unmapped co-ligand short-hand "
                        f"names from Catalyst_2_Short_Hand (ligand dropped, catalyst-only structure "
                        f"used for these rows, not crashed): {unmapped_ligand_counts.most_common(15)}")
        pd.DataFrame(unmapped_ligand_counts.most_common(), columns=['ligand_name', 'count']) \
            .to_csv(os.path.join(SPLIT_DIR, 'unmapped_ligands.csv'), index=False)

    if parse_errors:
        logger.warning(f"{len(parse_errors)} component SMILES failed to parse (row dropped or "
                        f"slot masked out); see parse_errors.csv")
        pd.DataFrame(parse_errors, columns=['slot', 'smiles', 'error']) \
            .to_csv(os.path.join(SPLIT_DIR, 'parse_errors.csv'), index=False)

    train_pool_records = []
    for k in TRAIN_POOL_CLASSES:
        train_pool_records.extend(all_records[k])

    ood_records = []
    for k in OOD_TEST_CLASSES:
        ood_records.extend(all_records[k])

    # Carve out a held-out internal test split (10%, stratified by
    # reaction_class) BEFORE any cross-validation touches the pool, the
    # so the internal test rows take no part in model fitting or selection.
    # held out untouched). Without this, stat_val.py's CV folds would be
    # the only internal evaluation available, and the ensemble-selection
    # process in final_eval.py would be validated against data it had a
    # chance to be selected on — not a clean number.
    from sklearn.model_selection import train_test_split
    labels_for_split = [r['reaction_class'] for r in train_pool_records]
    cv_and_tune_records, internal_test_records = train_test_split(
        train_pool_records, test_size=0.10, random_state=42, stratify=labels_for_split,
    )
    logger.info(f"Internal split: {len(cv_and_tune_records)} for CV+tuning, "
                f"{len(internal_test_records)} held out as internal test (never seen by CV or tuning)")

    # Carve out a dedicated hyperparameter-tuning validation set, disjoint from
    # the cross-validation pool by construction and checked by assertion.
    cv_labels_for_split = [r['reaction_class'] for r in cv_and_tune_records]
    cv_pool_records, tune_holdout_records = train_test_split(
        cv_and_tune_records, test_size=0.15, random_state=43, stratify=cv_labels_for_split,
    )
    logger.info(f"CV/tuning split: {len(cv_pool_records)} for CV (stat_val.py), "
                f"{len(tune_holdout_records)} held out for hyperparameter tuning only (hyper.py)")

    # Assert disjointness explicitly rather than trust the split call,
    # exactly the "enforced by an assertion rather than a convention" fix
    # the prior incident called for. Reactions don't carry a stable unique
    # ID field, so identity is checked by object identity (train_test_split
    # partitions references from the same input list without copying).
    tune_ids = {id(r) for r in tune_holdout_records}
    cv_ids = {id(r) for r in cv_pool_records}
    test_ids = {id(r) for r in internal_test_records}
    assert tune_ids.isdisjoint(cv_ids), "tune_holdout overlaps the CV pool — this must never happen"
    assert tune_ids.isdisjoint(test_ids), "tune_holdout overlaps the internal test set — this must never happen"
    assert cv_ids.isdisjoint(test_ids), "CV pool overlaps the internal test set — this must never happen"

    yields = np.array([r['y'] for r in cv_pool_records])
    yield_stats = {'mean': float(yields.mean()), 'std': float(yields.std() or 1.0), 'unit': 'percent'}
    logger.info(f"Yield statistics (fit on the CV pool only, not tuning, test, or OOD): {yield_stats}")
    with open(os.path.join(SPLIT_DIR, 'yield_stats.json'), 'w') as f:
        json.dump(yield_stats, f, indent=2)

    _write_component_metadata(cv_pool_records, 'train_pool')
    _write_component_metadata(tune_holdout_records, 'tune_holdout')
    _write_component_metadata(internal_test_records, 'internal_test')
    _write_component_metadata(ood_records, 'ood_test')

    for split_records in (cv_pool_records, tune_holdout_records, internal_test_records, ood_records):
        for r in split_records:
            r.pop('slot_smiles', None)

    torch.save(cv_pool_records, os.path.join(SPLIT_DIR, 'train_pool.pt'))
    torch.save(tune_holdout_records, os.path.join(SPLIT_DIR, 'tune_holdout.pt'))
    torch.save(internal_test_records, os.path.join(SPLIT_DIR, 'internal_test.pt'))
    torch.save(ood_records, os.path.join(SPLIT_DIR, 'ood_test.pt'))

    logger.info(f"Saved train_pool.pt: {len(cv_pool_records)} reactions (CV pool, used by stat_val.py)")
    logger.info(f"Saved tune_holdout.pt: {len(tune_holdout_records)} reactions "
                f"(hyperparameter-tuning validation only, used by hyper.py, disjoint from train_pool.pt)")
    logger.info(f"Saved internal_test.pt: {len(internal_test_records)} reactions "
                f"(held out, same distribution as training)")
    logger.info(f"Saved ood_test.pt: {len(ood_records)} reactions "
                f"(hetero + homo hydrogenation, external out-of-distribution set)")

    summary = {
        'cv_pool_size': len(cv_pool_records),
        'tune_holdout_size': len(tune_holdout_records),
        'internal_test_size': len(internal_test_records),
        'ood_test_size': len(ood_records),
        'per_class': {k: len(v) for k, v in all_records.items()},
        'yield_stats': yield_stats,
    }
    with open(os.path.join(SPLIT_DIR, 'build_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Build summary: {summary}")


if __name__ == '__main__':
    main()
