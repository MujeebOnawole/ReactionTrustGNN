"""Small provenance and partition helpers; no torch dependency."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'runs' / 'gnn'
CLASSES = ('buchwald', 'ullmann', 'hetero_hydrogenation', 'homo_hydrogenation')
EXPERIMENTS = ('all_classes',)
SEEDS = (1042, 2042, 3042, 4042, 5042)
SCHEMA = 'reactiontrust-v1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def object_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_hashes():
    paths = list((ROOT / 'pipeline').glob('*.py'))
    paths += [ROOT / n for n in ('model.py', 'loss.py', 'graph_utils.py', 'donor_utils.py',
                                'config.py', 'build_data.py', 'data_module.py', 'train_utils.py')]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(json_safe(value), indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def require_manifest(path, expected):
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != json_safe(expected):
        raise RuntimeError(f'Provenance changed: {path}. Use a NEW --out directory; do not mix runs.')
    write_json(path, expected)


def checked_merge(left, right, keys=('idx',)):
    keys = list(keys)
    if left[keys].isna().any().any() or right[keys].isna().any().any():
        raise ValueError('Null identity in merge')
    if left.duplicated(keys).any() or right.duplicated(keys).any():
        raise ValueError('Duplicate identity in merge')
    if set(map(tuple, left[keys].values)) != set(map(tuple, right[keys].values)):
        raise ValueError('Identity sets do not match; refusing a partial or misaligned merge')
    return left.merge(right, on=keys, how='left', validate='one_to_one')


def grouped_partitions(metadata, seed=71342):
    """Assign whole chemical-component combinations; balance row counts by class.

    No yield values are consulted. A group spanning classes has ONE role.
    Conditions are deliberately excluded from group identity so repeats of
    the same component combination cannot leak through condition changes.
    """
    fractions = np.array([.70, .10, .10, .10])
    names = ('train', 'validation', 'calibration', 'test')
    counts = np.zeros((4, len(CLASSES)), dtype=int)
    totals = np.array([(metadata.reaction_class == c).sum() for c in CLASSES])
    targets = fractions[:, None] * totals[None, :]
    grouped = list(metadata.groupby('group_id', sort=True))
    rng = np.random.default_rng(seed)
    rng.shuffle(grouped)
    grouped.sort(key=lambda pair: len(pair[1]), reverse=True)
    assignment = {}
    for group_id, group in grouped:
        size = np.array([(group.reaction_class == c).sum() for c in CLASSES])
        # Increment in squared deviation / target size; ties remain deterministic.
        score = ((2 * counts * size + size ** 2) / np.maximum(targets, 1) - 2 * size).sum(axis=1)
        role = int(np.argmin(score))
        counts[role] += size
        assignment[group_id] = names[role]
    roles = metadata.group_id.map(assignment)
    for c in CLASSES:
        if set(roles[metadata.reaction_class == c]) != set(names):
            raise ValueError(f'{c} cannot populate all four partitions with whole groups')
    return roles


def included_classes(experiment):
    if experiment not in EXPERIMENTS:
        raise ValueError(experiment)
    return list(CLASSES)
