#!/usr/bin/env python
"""
stat_val.py - Repeated stratified k-fold ensemble training on the training
pool (Buchwald-Hartwig + Ullmann), stratified by reaction_class so both
coupling chemistries are represented in every fold. 
Default: 3 repeats x 5 folds = 15 checkpoints.

Usage:
    python -m coupling_study.stat_val --n_repeats 3 --n_folds 5
"""

import os
import json
import argparse
import logging

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import RepeatedStratifiedKFold, RepeatedKFold
from torch.utils.data import DataLoader

from config import get_config, SPLIT_DIR
from model import create_model
from data_module import load_records, collate_reactions
from train_utils import train_fold

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_statistical_validation(config, n_repeats=3, n_folds=5):
    records = load_records(os.path.join(SPLIT_DIR, 'train_pool.pt'))
    with open(os.path.join(SPLIT_DIR, 'yield_stats.json')) as f:
        yield_stats = json.load(f)
    yield_mean, yield_std = yield_stats['mean'], yield_stats['std']

    node_feature_dim = records[0]['slots'][0].x.shape[1]
    # Read the scalar width from the built records.
    n_scalar_feats = records[0]['scalars'].shape[0]
    logger.info(f"Loaded {len(records)} reactions from training pool")
    logger.info(f"Node feature dimension: {node_feature_dim}")

    reaction_classes = np.array([r['reaction_class'] for r in records])
    logger.info(f"Reaction class distribution: {pd.Series(reaction_classes).value_counts().to_dict()}")

    hp_path = os.path.join(config.output_dir, 'best_hyperparameters.json')
    if os.path.exists(hp_path):
        with open(hp_path) as f:
            hp = json.load(f)
        logger.info(f"Loaded hyperparameters from {hp_path}")
    else:
        hp = {
            'hidden_dim': config.hidden_dim, 'num_conv_layers': config.num_conv_layers,
            'dropout': config.dropout, 'learning_rate': config.learning_rate,
            'weight_decay': config.weight_decay, 'batch_size': config.batch_size,
        }
        logger.info("Using default hyperparameters (no best_hyperparameters.json found)")

    device = torch.device(config.device)
    logger.info(f"Using device: {device}")

    checkpoints_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')
    os.makedirs(checkpoints_dir, exist_ok=True)

    try:
        rskf = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=42)
        fold_iterator = list(rskf.split(records, reaction_classes))
        logger.info("Using RepeatedStratifiedKFold (stratified by reaction_class)")
    except ValueError:
        logger.warning("Stratification failed; falling back to RepeatedKFold")
        rkf = RepeatedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=42)
        fold_iterator = list(rkf.split(records))

    results = []
    for fold_idx, (train_idx, val_idx) in enumerate(fold_iterator):
        repeat_num = fold_idx // n_folds
        fold_num = fold_idx % n_folds
        logger.info(f"\n--- Repeat {repeat_num+1}/{n_repeats}, Fold {fold_num+1}/{n_folds} ---")

        train_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]

        train_loader = DataLoader(train_records, batch_size=hp.get('batch_size', 32), shuffle=True,
                                   collate_fn=collate_reactions)
        val_loader = DataLoader(val_records, batch_size=hp.get('batch_size', 32), shuffle=False,
                                 collate_fn=collate_reactions)

        model = create_model(
            node_feature_dim=node_feature_dim, hidden_dim=hp.get('hidden_dim', config.hidden_dim),
            num_conv_layers=hp.get('num_conv_layers', config.num_conv_layers),
            num_edge_types=config.num_edge_types, dropout=hp.get('dropout', config.dropout),
            n_scalar_feats=n_scalar_feats, predict_hidden_feats=config.predict_hidden_feats,
        )

        val_mae, best_state = train_fold(
            model, train_loader, val_loader, device, yield_mean, yield_std,
            learning_rate=hp.get('learning_rate', config.learning_rate),
            weight_decay=hp.get('weight_decay', config.weight_decay),
            max_epochs=config.max_epochs, patience=config.patience,
            warmup_epochs=config.warmup_epochs, nll_weight=config.loss_nll_weight,
            alpha=config.loss_alpha, beta=config.loss_beta, gamma=config.loss_gamma,
        )
        logger.info(f"  Yield MAE = {val_mae:.3f} (percentage points)")

        ckpt_path = os.path.join(checkpoints_dir, f"repeat{repeat_num}_fold{fold_num}_best.pt")
        torch.save({
            'model_state_dict': best_state, 'val_mae': val_mae,
            'repeat': repeat_num, 'fold': fold_num, 'hyperparameters': hp,
            'node_feature_dim': node_feature_dim,
        }, ckpt_path)

        results.append({'repeat': repeat_num, 'fold': fold_num, 'yield_mae': val_mae})

    results_df = pd.DataFrame(results)
    maes = results_df['yield_mae'].values

    summary = {
        'n_repeats': n_repeats, 'n_folds': n_folds, 'total_folds': len(results),
        'node_feature_dim': node_feature_dim,
        'yield_mae': {
            'mean': float(np.mean(maes)), 'std': float(np.std(maes)),
            'min': float(np.min(maes)), 'max': float(np.max(maes)), 'unit': 'percentage_points',
        },
        'hyperparameters': hp,
    }

    results_dir = os.path.join(config.output_dir, 'cv_results')
    os.makedirs(results_dir, exist_ok=True)
    results_df.to_csv(os.path.join(results_dir, 'cv_fold_results.csv'), index=False)
    with open(os.path.join(results_dir, 'cv_statistics.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(config.output_dir, 'cv_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("CROSS-VALIDATION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Yield MAE: {np.mean(maes):.3f} +/- {np.std(maes):.3f} percentage points")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_repeats', type=int, default=3)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config()
    if args.output_dir:
        config.output_dir = args.output_dir
        os.makedirs(config.output_dir, exist_ok=True)

    run_statistical_validation(config, args.n_repeats, args.n_folds)


if __name__ == '__main__':
    main()
