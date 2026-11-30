"""Training and ensemble evaluation shared by the grouped evaluations. Use
pipeline/train_gnn.py as the entry point; it installs the log-domain variance
objective before calling these functions.
"""
import argparse
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import get_config
from data_module import collate_reactions
from model import create_model
from loss import total_loss
from train_utils import evaluate_mae
from pipeline.common import (DEFAULT_OUT, ROOT, EXPERIMENTS, SEEDS, SCHEMA, source_hashes,
                             digest, require_manifest, write_json)
from pipeline.data import atomic_torch_save

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
LOG = logging.getLogger(__name__)


def runtime_provenance():
    import platform
    import rdkit
    import torch_geometric
    return {'python': platform.python_version(), 'torch': torch.__version__,
            'torch_geometric': torch_geometric.__version__, 'rdkit': rdkit.__version__,
            'numpy': np.__version__}


def configuration(dataset, epochs):
    record = dataset['splits'][next(iter(dataset['splits']))][0]
    hp = dataset['manifest'].get('hyperparameters')
    if hp is None:
        hp = json.loads((ROOT / 'configs/best_hyperparameters.json').read_text())
    return {'hp': hp, 'node_feature_dim': int(record['slots'][0].x.shape[1]),
            'n_scalar_feats': int(record['scalars'].shape[0]), 'num_edge_types': 6,
            'predict_hidden_feats': 256, 'epochs': epochs, 'patience': 25,
            'loss_weights': {'nll': .1, 'alpha': 1., 'beta': .01, 'gamma': .01}}


def construct(cfg, device):
    hp = cfg['hp']
    model = create_model(node_feature_dim=cfg['node_feature_dim'], hidden_dim=hp['hidden_dim'],
                         num_conv_layers=hp['num_conv_layers'], num_edge_types=cfg['num_edge_types'],
                         dropout=hp['dropout'], n_scalar_feats=cfg['n_scalar_feats'],
                         predict_hidden_feats=cfg['predict_hidden_feats'])
    return model.to(device)


def train_seed(directory, dataset_path, seed, device, max_epochs=300):
    from pipeline.inference import move
    data = torch.load(dataset_path, map_location='cpu', weights_only=False)
    cfg = configuration(data, max_epochs)
    identity = {'schema': SCHEMA, 'seed': seed, 'dataset_manifest_sha256': digest(directory / 'dataset_manifest.json'),
                'dataset_sha256': digest(dataset_path), 'configuration': cfg,
                'sources': source_hashes(), 'runtime': runtime_provenance()}
    checkpoint_dir = directory / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    require_manifest(checkpoint_dir / f'seed{seed}_manifest.json', identity)
    final = checkpoint_dir / f'seed{seed}_best.pt'
    progress = checkpoint_dir / f'seed{seed}_progress.pt'
    if final.exists():
        saved = torch.load(final, map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise RuntimeError('Completed checkpoint identity mismatch')
        LOG.info('Seed %s already complete; skipping', seed)
        return final
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = construct(cfg, device)
    hp = cfg['hp']
    train_loader = DataLoader(data['splits']['train'], batch_size=hp['batch_size'], shuffle=True,
                              collate_fn=collate_reactions, num_workers=0)
    val_loader = DataLoader(data['splits']['validation'], batch_size=hp['batch_size'], shuffle=False,
                            collate_fn=collate_reactions, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp['learning_rate'], weight_decay=hp['weight_decay'])
    steps = len(train_loader)
    warmup = min(10, max(1, max_epochs // 5)) * steps
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [
        torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=.01, end_factor=1., total_iters=warmup),
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs * steps - warmup), eta_min=1e-5)
    ], [warmup])
    epoch_start, best, best_state, best_epoch, stalled, elapsed = 0, float('inf'), None, -1, 0, 0.
    if progress.exists():
        state = torch.load(progress, map_location=device, weights_only=False)
        if state['identity'] != identity:
            raise RuntimeError('Partial checkpoint identity mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        epoch_start, best, best_epoch, stalled = state['epoch'] + 1, state['best'], state['best_epoch'], state['stalled']
        best_state = {k: v.cpu() for k, v in state['best_state'].items()}
        elapsed = state['elapsed_seconds']
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if torch.cuda.is_available() and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
        LOG.info('Resuming seed %s at epoch %s', seed, epoch_start + 1)
    ystats = data['manifest']['preprocessing']['yield_stats']
    epoch = epoch_start - 1
    for epoch in range(epoch_start, max_epochs):
        if stalled >= cfg['patience']:
            break
        started = time.monotonic()
        model.train()
        losses = []
        for batch in train_loader:
            slots, mask, product, scalars, y = move(batch, device)
            labels = (y.to(device) - ystats['mean']) / ystats['std']
            pred, var, contrib = model(slots, mask, product, scalars)
            loss = total_loss(pred, var, contrib, mask, labels, .1, 1., .01, .01)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at seed {seed}, epoch {epoch + 1}')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        val = evaluate_mae(model, val_loader, device, ystats['mean'], ystats['std'])
        if not np.isfinite(val):
            raise RuntimeError('Nonfinite validation error')
        if val < best:
            best, best_epoch, stalled = val, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stalled += 1
        elapsed += time.monotonic() - started
        state = {'identity': identity, 'epoch': epoch, 'best': best, 'best_epoch': best_epoch,
                 'best_state': best_state, 'stalled': stalled, 'model': model.state_dict(),
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 'elapsed_seconds': elapsed}
        atomic_torch_save(state, progress)
        LOG.info('seed=%s epoch=%s loss=%.4f val_MAE=%.3f best=%.3f total_minutes=%.1f',
                 seed, epoch + 1, np.mean(losses), val, best, elapsed / 60.)
    if best_state is None:
        raise RuntimeError('Training produced no valid checkpoint')
    result = {'identity': identity, 'model_state_dict': best_state, 'configuration': cfg,
              'seed': seed, 'val_mae': best, 'best_epoch': best_epoch + 1,
              'epochs_completed': epoch + 1, 'elapsed_seconds': elapsed}
    atomic_torch_save(result, final)
    write_json(checkpoint_dir / f'seed{seed}_summary.json', {k: v for k, v in result.items()
                                                         if k not in ('model_state_dict', 'identity')})
    return final


def load_new_models(directory, dataset_path, device):
    models, paths = [], []
    for seed in SEEDS:
        path = directory / 'checkpoints' / f'seed{seed}_best.pt'
        if not path.exists():
            raise FileNotFoundError(f'Missing ensemble member: {path}; evaluation requires all five')
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        identity = checkpoint['identity']
        if (identity['dataset_sha256'] != digest(dataset_path) or identity['sources'] != source_hashes()
                or identity['runtime'] != runtime_provenance()):
            raise RuntimeError('Checkpoint data/source/runtime differs from current inference')
        paths.append((path, checkpoint))
    paths.sort(key=lambda pair: (pair[1]['val_mae'], pair[1]['seed']))
    for path, checkpoint in paths:
        model = construct(checkpoint['configuration'], device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        models.append(model)
    return models, [path for path, _ in paths]


def export_design_rules(directory, splits):
    """Save the component identities that go with each prediction file."""
    from config import COMPONENT_SLOTS
    for role, records in splits.items():
        frame = pd.read_csv(directory / f'{role}_raw_predictions.csv')
        assert frame.row_id.tolist() == [r['row_id'] for r in records]
        rows = [dict(idx=i, reaction_class=r['reaction_class'],
                     **{s: r['slot_smiles'].get(s) if r['slot_mask'][j] > .5 else None
                        for j, s in enumerate(COMPONENT_SLOTS)}) for i, r in enumerate(records)]
        pd.DataFrame(rows).to_csv(directory / f'{role}_component_smiles.csv', index=False)


def evaluate_new(out, experiment, device, bootstrap):
    from pipeline.inference import ad_reference, infer_split, analyze_directory, constant_baselines
    directory = out / experiment
    dataset_path = directory / 'dataset.pt'
    data = torch.load(dataset_path, map_location='cpu', weights_only=False)
    models, paths = load_new_models(directory, dataset_path, device)
    provenance = {'sources': source_hashes(), 'runtime': runtime_provenance(),
                  'dataset_sha256': digest(dataset_path),
                  'checkpoints': {p.name: digest(p) for p in paths},
                  'member_order': [p.name for p in paths],
                  'agreement': 'pairwise present-component sign agreement; no prediction-sign OR fallback'}
    require_manifest(directory / 'inference_manifest.json', provenance)
    references = ad_reference(models[0], data['splits']['train'], device, directory, provenance)
    for prefix, records in data['splits'].items():
        infer_split(models, records, data['manifest']['preprocessing']['yield_stats'], device,
                    directory, prefix, provenance, references)
    analyze_directory(directory, 'calibration', ['test'], bootstrap)
    constant_baselines(directory, data['splits'], 'train', ['test'])
    export_design_rules(directory, data['splits'])
    write_json(directory / 'COMPLETE.json', {'experiment': experiment, 'provenance': provenance})
