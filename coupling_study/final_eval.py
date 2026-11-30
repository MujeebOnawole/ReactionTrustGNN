#!/usr/bin/env python
"""
final_eval.py - Ensemble evaluation on the held-out internal test split
(same distribution as training, never touched by CV) and the external
out-of-distribution set (hetero + homo hydrogenation).

Ensemble selection: take the single
best checkpoint per repeat first (guarantees all repeats represented), then
fill remaining slots up to top_k by lowest val_mae among uncovered folds.

Usage:
    python -m coupling_study.final_eval --top_k 5
"""

import os
import glob
import json
import argparse
import logging

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

from config import get_config, SPLIT_DIR
from model import create_model
from data_module import load_records, collate_reactions

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_ensemble(checkpoints_dir, config, node_feature_dim, n_scalar_feats, device, top_k=5):
    ckpt_files = glob.glob(os.path.join(checkpoints_dir, '*.pt'))
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoints in {checkpoints_dir}. Run stat_val.py first.")

    checkpoints = []
    for f in ckpt_files:
        ckpt = torch.load(f, map_location='cpu', weights_only=False)
        checkpoints.append((f, ckpt.get('val_mae', float('inf')), ckpt, ckpt.get('repeat')))

    by_repeat = {}
    for f, mae, ckpt, repeat in checkpoints:
        if repeat not in by_repeat or mae < by_repeat[repeat][1]:
            by_repeat[repeat] = (f, mae, ckpt)

    selected = list(by_repeat.values())
    remaining = sorted(
        [c for c in checkpoints if c[0] not in {s[0] for s in selected}],
        key=lambda x: x[1],
    )
    for f, mae, ckpt, _ in remaining:
        if len(selected) >= top_k:
            break
        selected.append((f, mae, ckpt))
    selected = sorted(selected, key=lambda x: x[1])[:top_k]

    logger.info(f"Ensemble ({len(selected)} models):")
    models = []
    for f, mae, ckpt in selected:
        hp = ckpt.get('hyperparameters', {})
        model = create_model(
            node_feature_dim=node_feature_dim, hidden_dim=hp.get('hidden_dim', config.hidden_dim),
            num_conv_layers=hp.get('num_conv_layers', config.num_conv_layers),
            num_edge_types=config.num_edge_types, dropout=0.0,
            n_scalar_feats=n_scalar_feats, predict_hidden_feats=config.predict_hidden_feats,
        )
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(device)
        model.eval()
        models.append(model)
        logger.info(f"  {os.path.basename(f)}: val MAE = {mae:.3f}")

    return models


@torch.no_grad()
def ensemble_predict(models, loader, device, yield_mean, yield_std):
    """Returns per-reaction ensemble mean prediction, std across models
    (epistemic/consensus spread), mean predictive std (aleatoric, from
    each model's own variance head), and true labels."""
    all_model_preds = [[] for _ in models]
    all_model_stds = [[] for _ in models]
    targets = []

    for slot_batches, slot_mask, product_batch, scalars, y in loader:
        slot_batches = [sb.to(device) for sb in slot_batches]
        slot_mask = slot_mask.to(device)
        product_batch = product_batch.to(device)
        scalars = scalars.to(device)

        for mi, model in enumerate(models):
            pred_std, var_std, _ = model(slot_batches, slot_mask, product_batch, scalars)
            pred = (pred_std.cpu() * yield_std + yield_mean).numpy()
            std = (torch.sqrt(var_std.cpu()) * yield_std).numpy()
            all_model_preds[mi].append(pred)
            all_model_stds[mi].append(std)

        targets.append(y.numpy())

    all_model_preds = np.array([np.concatenate(p) for p in all_model_preds])  # [n_models, n_samples]
    all_model_stds = np.array([np.concatenate(s) for s in all_model_stds])
    targets = np.concatenate(targets)

    ensemble_mean = all_model_preds.mean(axis=0)
    ensemble_consensus_std = all_model_preds.std(axis=0)
    aleatoric_std = all_model_stds.mean(axis=0)

    return ensemble_mean, ensemble_consensus_std, aleatoric_std, targets


def report_metrics(name, pred, target):
    mae = mean_absolute_error(target, pred)
    rmse = mean_squared_error(target, pred) ** 0.5
    r2 = r2_score(target, pred)
    r, _ = pearsonr(target, pred)
    logger.info(f"[{name}] MAE={mae:.2f} RMSE={rmse:.2f} R2={r2:.3f} Pearson r={r:.3f} (n={len(target)})")
    return {'mae': float(mae), 'rmse': float(rmse), 'r2': float(r2), 'pearson_r': float(r), 'n': len(target)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config()
    if args.output_dir:
        config.output_dir = args.output_dir

    with open(os.path.join(SPLIT_DIR, 'yield_stats.json')) as f:
        yield_stats = json.load(f)
    yield_mean, yield_std = yield_stats['mean'], yield_stats['std']

    internal_test = load_records(os.path.join(SPLIT_DIR, 'internal_test.pt'))
    ood_test = load_records(os.path.join(SPLIT_DIR, 'ood_test.pt'))
    node_feature_dim = internal_test[0]['slots'][0].x.shape[1]
    # Read the scalar width from the built records.
    n_scalar_feats = internal_test[0]['scalars'].shape[0]

    device = torch.device(config.device)
    checkpoints_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')
    models = load_ensemble(checkpoints_dir, config, node_feature_dim, n_scalar_feats, device, args.top_k)

    internal_loader = DataLoader(internal_test, batch_size=32, shuffle=False, collate_fn=collate_reactions)
    ood_loader = DataLoader(ood_test, batch_size=32, shuffle=False, collate_fn=collate_reactions)

    logger.info("\n=== Internal held-out test (same distribution, never seen by CV) ===")
    pred_int, cons_std_int, aleat_int, target_int = ensemble_predict(
        models, internal_loader, device, yield_mean, yield_std)
    metrics_internal = report_metrics('internal_test', pred_int, target_int)

    logger.info("\n=== External OOD test (hetero + homo hydrogenation) ===")
    pred_ood, cons_std_ood, aleat_ood, target_ood = ensemble_predict(
        models, ood_loader, device, yield_mean, yield_std)
    metrics_ood = report_metrics('ood_test', pred_ood, target_ood)

    results_dir = os.path.join(config.output_dir, 'final_eval')
    os.makedirs(results_dir, exist_ok=True)

    pd.DataFrame({
        'true_yield': target_int, 'pred_yield': pred_int,
        'consensus_std': cons_std_int, 'aleatoric_std': aleat_int,
    }).to_csv(os.path.join(results_dir, 'internal_test_predictions.csv'), index=False)

    pd.DataFrame({
        'true_yield': target_ood, 'pred_yield': pred_ood,
        'consensus_std': cons_std_ood, 'aleatoric_std': aleat_ood,
    }).to_csv(os.path.join(results_dir, 'ood_test_predictions.csv'), index=False)

    summary = {
        'ensemble_size': len(models),
        'internal_test': metrics_internal,
        'ood_test': metrics_ood,
    }
    with open(os.path.join(results_dir, 'ensemble_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\nSaved results to {results_dir}")


if __name__ == '__main__':
    main()
