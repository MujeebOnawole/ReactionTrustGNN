#!/usr/bin/env python
"""Optuna hyperparameter search for the original coupling study. Each trial trains
on train_pool and is scored on a disjoint tuning holdout.

Usage:
    python -m coupling_study.hyper --n_trials 25
"""

import os
import json
import argparse
import logging

import optuna
import torch
from torch.utils.data import DataLoader

from config import get_config, SEARCH_SPACE, SPLIT_DIR
from model import create_model
from data_module import load_records, collate_reactions
from train_utils import train_fold

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def sample_hyperparameters(trial):
    hp = {}
    hp['hidden_dim'] = trial.suggest_categorical('hidden_dim', SEARCH_SPACE['hidden_dim'])
    hp['num_conv_layers'] = trial.suggest_int('num_conv_layers', *SEARCH_SPACE['num_conv_layers'])
    hp['dropout'] = trial.suggest_float('dropout', *SEARCH_SPACE['dropout'])
    hp['learning_rate'] = trial.suggest_float('learning_rate', *SEARCH_SPACE['learning_rate'], log=True)
    hp['weight_decay'] = trial.suggest_float('weight_decay', *SEARCH_SPACE['weight_decay'], log=True)
    hp['batch_size'] = trial.suggest_categorical('batch_size', SEARCH_SPACE['batch_size'])
    return hp


def run_search(config, n_trials=25, epochs_per_trial=100, patience=15):
    train_records = load_records(os.path.join(SPLIT_DIR, 'train_pool.pt'))
    tune_records = load_records(os.path.join(SPLIT_DIR, 'tune_holdout.pt'))
    with open(os.path.join(SPLIT_DIR, 'yield_stats.json')) as f:
        yield_stats = json.load(f)
    yield_mean, yield_std = yield_stats['mean'], yield_stats['std']

    node_feature_dim = train_records[0]['slots'][0].x.shape[1]
    # Read the scalar width from the built records, because the solvent
    # vocabulary does not always fill TOP_N_SOLVENTS.
    n_scalar_feats = train_records[0]['scalars'].shape[0]
    device = torch.device(config.device)
    logger.info(f"Tuning on {len(train_records)} training reactions, "
                f"validating against {len(tune_records)} held-out tuning reactions "
                f"(disjoint from train_pool.pt by construction — see build_data.py)")

    def objective(trial):
        hp = sample_hyperparameters(trial)

        train_loader = DataLoader(train_records, batch_size=hp['batch_size'], shuffle=True,
                                   collate_fn=collate_reactions)
        val_loader = DataLoader(tune_records, batch_size=hp['batch_size'], shuffle=False,
                                 collate_fn=collate_reactions)

        model = create_model(
            node_feature_dim=node_feature_dim, hidden_dim=hp['hidden_dim'],
            num_conv_layers=hp['num_conv_layers'], num_edge_types=config.num_edge_types,
            dropout=hp['dropout'],
            n_scalar_feats=n_scalar_feats, predict_hidden_feats=config.predict_hidden_feats,
        )

        val_mae, _ = train_fold(
            model, train_loader, val_loader, device, yield_mean, yield_std,
            learning_rate=hp['learning_rate'], weight_decay=hp['weight_decay'],
            max_epochs=epochs_per_trial, patience=patience, warmup_epochs=5,
            nll_weight=config.loss_nll_weight, alpha=config.loss_alpha,
            beta=config.loss_beta, gamma=config.loss_gamma, log_every=1000,
        )

        logger.info(f"Trial {trial.number}: hp={hp} val_MAE={val_mae:.3f}")
        return val_mae

    study = optuna.create_study(direction='minimize',
                                 pruner=optuna.pruners.MedianPruner(n_warmup_steps=1))
    study.optimize(objective, n_trials=n_trials)

    best_hp = study.best_params
    logger.info(f"Best hyperparameters: {best_hp} (val MAE {study.best_value:.3f})")

    with open(os.path.join(config.output_dir, 'best_hyperparameters.json'), 'w') as f:
        json.dump(best_hp, f, indent=2)

    return best_hp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_trials', type=int, default=25)
    parser.add_argument('--epochs_per_trial', type=int, default=100)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config()
    if args.output_dir:
        config.output_dir = args.output_dir
        os.makedirs(config.output_dir, exist_ok=True)

    run_search(config, args.n_trials, args.epochs_per_trial, args.patience)


if __name__ == '__main__':
    main()
