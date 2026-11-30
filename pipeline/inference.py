"""Batched all-member attribution and refreshed applicability-domain distances."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data_module import collate_reactions
from pipeline.common import digest, require_manifest, write_json
from pipeline.metrics import pairwise_sign_agreement, calibrate_std, reliability_report


def loader(records):
    return DataLoader(records, batch_size=32, shuffle=False, collate_fn=collate_reactions, num_workers=0)


def move(batch, device):
    slots, mask, product, scalars, y = batch
    return [g.to(device) for g in slots], mask.to(device), product.to(device), scalars.to(device), y


@torch.no_grad()
def extract_embeddings(model, records, device):
    reaction, catalyst = [], []
    model.eval()
    for batch in loader(records):
        slots, mask, product, scalars, _ = move(batch, device)
        reaction.append(model.embed(slots, mask, product, scalars).cpu().numpy())
        cat = model.embed_catalyst_only(slots[0]).cpu().numpy()
        cat[mask[:, 0].cpu().numpy() < .5] = np.nan
        catalyst.append(cat)
    return {'reaction': np.concatenate(reaction), 'catalyst': np.concatenate(catalyst)}


@torch.no_grad()
def predict_members(models, records, yield_stats, device):
    if len(models) < 2:
        raise ValueError('Pairwise attribution requires at least two ensemble models')
    predictions, contributions, variances = [[] for _ in models], [[] for _ in models], [[] for _ in models]
    masks = []
    mean, std = yield_stats['mean'], yield_stats['std']
    for batch in loader(records):
        slots, mask, product, scalars, _ = move(batch, device)
        masks.append(mask.cpu().numpy())
        for i, model in enumerate(models):
            model.eval()
            pred, var, contrib = model(slots, mask, product, scalars)
            predictions[i].append(pred.cpu().numpy() * std + mean)
            contributions[i].append(contrib.cpu().numpy() * std)
            variances[i].append(var.cpu().numpy() * std ** 2)
    pred = np.stack([np.concatenate(x) for x in predictions])
    contrib = np.stack([np.concatenate(x) for x in contributions])
    var = np.stack([np.concatenate(x) for x in variances])
    mask = np.concatenate(masks)
    if not (np.isfinite(pred).all() and np.isfinite(var).all() and np.isfinite(contrib).all()):
        raise RuntimeError('Nonfinite predictions/contributions; refusing to publish metrics')
    if not np.allclose(contrib.sum(axis=2) + mean, pred, atol=5e-4, rtol=1e-5):
        raise RuntimeError('Additive decomposition does not reconstruct member predictions')
    agreement = pairwise_sign_agreement(contrib, mask)
    frame = pd.DataFrame({
        'idx': np.arange(len(records)), 'row_id': [r['row_id'] for r in records],
        'group_id': [r['group_id'] for r in records],
        'reaction_class': [r['reaction_class'] for r in records],
        'true_yield': [r['y'] for r in records], 'pred_yield': pred.mean(axis=0),
        'ensemble_std': pred.std(axis=0), 'aleatoric_std': np.sqrt(var).mean(axis=0),
        'pairwise_agreement': agreement,
        'is_alkene': [r['is_alkene'] for r in records],
        'catalyst_present': mask[:, 0].astype(bool),
    })
    if 'is_ood' in records[0]:
        frame['is_ood'] = [r['is_ood'] for r in records]
    raw = {'predictions_pp': pred, 'contributions_pp': contrib, 'variances_pp2': var, 'slot_mask': mask}
    return frame, raw


def _normalized(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or (norm <= 1e-15).any():
        raise ValueError('Invalid or zero embedding vector')
    return x / norm


def nearest_distances(query, reference, leave_one_out=False):
    ref = _normalized(reference)
    q = _normalized(query)
    if leave_one_out and (len(q) != len(ref) or not np.allclose(q, ref)):
        raise ValueError('Leave-one-out requires the identical reference/query order')
    values = []
    for start in range(0, len(q), 256):
        distances = 1. - np.clip(q[start:start + 256] @ ref.T, -1., 1.)
        if leave_one_out:
            ii = np.arange(len(distances))
            distances[ii, start + ii] = np.inf
        values.append(distances.min(axis=1))
    return np.concatenate(values)


def ad_reference(model, train_records, device, directory, provenance):
    rng = np.random.default_rng(42)
    indices = np.sort(rng.choice(len(train_records), size=min(2000, len(train_records)), replace=False))
    selected = [train_records[i] for i in indices]
    embeds = extract_embeddings(model, selected, device)
    references, summary = {}, {'provenance': provenance, 'sampling_seed': 42,
                                'numeric_precision': 'float64 cosine, clipped to [0,2]'}
    for mode, emb in embeds.items():
        valid = np.isfinite(emb).all(axis=1)
        ref = emb[valid]
        if len(ref) < 2:
            raise RuntimeError(f'Fewer than two usable {mode} reference embeddings')
        cutoff = float(np.percentile(nearest_distances(ref, ref, leave_one_out=True), 95))
        references[mode] = (ref, cutoff)
        summary[mode] = {'n_reference': len(ref), 'cutoff': cutoff,
                         'degenerate_cutoff': cutoff < 1e-6,
                         'reference_row_ids': [r['row_id'] for r, ok in zip(selected, valid) if ok]}
    np.savez_compressed(directory / 'ad_reference.npz', **{m: r[0] for m, r in references.items()})
    write_json(directory / 'ad_reference.json', summary)
    return references


def infer_split(models, records, stats, device, directory, prefix, provenance, references=None):
    manifest = {**provenance, 'split': prefix, 'row_ids': [r['row_id'] for r in records]}
    require_manifest(directory / f'{prefix}_inference_manifest.json', manifest)
    csv_path = directory / f'{prefix}_raw_predictions.csv'
    npz_path = directory / f'{prefix}_member_outputs.npz'
    complete = directory / f'{prefix}_inference_complete.json'
    if complete.exists():
        saved = json.loads(complete.read_text())
        if saved != {'csv_sha256': digest(csv_path), 'npz_sha256': digest(npz_path)}:
            raise RuntimeError('Inference output checksum mismatch')
        return pd.read_csv(csv_path)
    frame, raw = predict_members(models, records, stats, device)
    if references:
        embeddings = extract_embeddings(models[0], records, device)
        for mode, query in embeddings.items():
            ref, cutoff = references[mode]
            valid = np.isfinite(query).all(axis=1)
            distances = np.full(len(query), np.nan)
            if valid.any():
                distances[valid] = nearest_distances(query[valid], ref)
            frame[f'ad_distance_{mode}'] = distances
            frame[f'in_ad_{mode}'] = valid & (distances <= cutoff)
            frame[f'ad_available_{mode}'] = valid
    frame.to_csv(csv_path, index=False)
    np.savez_compressed(npz_path, **raw)
    write_json(complete, {'csv_sha256': digest(csv_path), 'npz_sha256': digest(npz_path)})
    return frame


def analyze_directory(directory, calibration_prefix, test_prefixes, bootstrap=1000):
    calibration_frame = pd.read_csv(directory / f'{calibration_prefix}_raw_predictions.csv')
    calibration = calibrate_std(calibration_frame)
    calibration['calibration_prefix'] = calibration_prefix
    calibration['prediction_sha256'] = digest(directory / f'{calibration_prefix}_raw_predictions.csv')
    write_json(directory / 'calibration.json', calibration)
    for prefix in test_prefixes:
        frame = pd.read_csv(directory / f'{prefix}_raw_predictions.csv')
        reliability_report(frame, calibration, directory / 'analysis' / prefix, bootstrap)
        ad = {}
        from scipy.stats import pearsonr, spearmanr
        for mode in ('reaction', 'catalyst'):
            col = 'ad_distance_' + mode
            if col not in frame:
                continue
            for c in ['all'] + sorted(frame.reaction_class.unique()):
                for scope in ('pooled', 'nonzero', 'zero'):
                    sub = frame if c == 'all' else frame[frame.reaction_class == c]
                    if scope != 'pooled':
                        sub = sub[(sub.true_yield != 0) if scope == 'nonzero' else (sub.true_yield == 0)]
                    sub = sub[np.isfinite(sub[col])]
                    key = f'{mode}/{c}/{scope}'
                    if len(sub) >= 3 and sub[col].nunique() > 1:
                        error = np.abs(sub.true_yield - sub.pred_yield)
                        if error.nunique() > 1:
                            p, s = pearsonr(sub[col], error), spearmanr(sub[col], error)
                            ad[key] = {'n': len(sub), 'pearson_r': p.statistic, 'pearson_p': p.pvalue,
                                       'spearman_r': s.statistic, 'spearman_p': s.pvalue,
                                       'inside_ad': int(sub['in_ad_' + mode].sum())}
                            continue
                    ad[key] = {'n': len(sub), 'note': 'Insufficient variation'}
        write_json(directory / 'analysis' / prefix / 'ad_correlations.json', ad)
        print(f'Analysis written: {directory / "analysis" / prefix}', flush=True)


def constant_baselines(directory, splits, train_prefix, test_prefixes):
    from pipeline.metrics import point_metrics
    train_y = np.array([r['y'] for r in splits[train_prefix]])
    rows = []
    for prefix in test_prefixes:
        records = splits[prefix]
        classes = ['all'] + sorted({r['reaction_class'] for r in records})
        for c in classes:
            sub = records if c == 'all' else [r for r in records if r['reaction_class'] == c]
            y = np.array([r['y'] for r in sub])
            for name, value in [('predict_zero', 0.), ('training_mean', train_y.mean()),
                                ('training_median', np.median(train_y))]:
                rows.append({'split': prefix, 'reaction_class': c, 'baseline': name,
                             **point_metrics(y, np.full(len(y), value), np.ones(len(y), bool))})
    pd.DataFrame(rows).to_csv(directory / 'constant_baselines.csv', index=False)
