import itertools
import json
from pathlib import Path

import numpy as np

from pipeline.common import ROOT, SEEDS, digest, require_manifest, write_json

OUT = ROOT / 'runs' / 'catboost'
GNN = ROOT / 'runs' / 'gnn'
SPLITS = (71342, 71343, 71344, 71345)
VARIANTS = ('molecular_inputs', 'recorded_metadata')
FP_SIZE = 2048
TUNING_SEED = 39173
ITERATIONS = 2000
PATIENCE = 75
GRID = [dict(depth=depth, learning_rate=rate, l2_leaf_reg=l2)
        for depth, rate, l2 in itertools.product((4, 6, 8), (.03, .1), (3., 10.))]
FIXED = dict(iterations=ITERATIONS, loss_function='RMSE', eval_metric='MAE',
             task_type='CPU', grow_policy='SymmetricTree', border_count=254,
             bootstrap_type='Bayesian', bagging_temperature=1., random_strength=1.)


def sources():
    paths = list((ROOT / 'pipeline').glob('*.py'))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def runtime():
    import catboost
    from pipeline.train import runtime_provenance
    if catboost.__version__ != '1.2.8':
        raise RuntimeError('This protocol uses CatBoost 1.2.8.')
    return {**runtime_provenance(), 'catboost':catboost.__version__}


def task_identity(task):
    if task not in range(8):
        raise ValueError('Task must be 0–7')
    return SPLITS[task//2], VARIANTS[task%2]


def directory(out, task):
    split, variant = task_identity(task)
    return Path(out)/f'split_{split}'/variant


def accepted_dataset(split):
    """The grouped dataset prepared by pipeline.train_gnn, shared with the GNN."""
    path = GNN / f'split_{split}/all_classes/dataset.pt'
    return path, digest(path)


def protocol():
    from pipeline.data import catalog_provenance
    return dict(schema='reactiontrust-catboost-tuned-v1', sources=sources(),
        runtime=runtime(), splits=list(SPLITS), variants=list(VARIANTS),
        fingerprint=dict(radius=2, bits=FP_SIZE, chirality=True),
        fixed_parameters=FIXED, search_grid=GRID, tuning_seed=TUNING_SEED,
        final_initialization_seeds=list(SEEDS), patience=PATIENCE,
        selection='Minimum pooled validation MAE; ties use lowest candidate index. No calibration/test outcomes choose features, parameters, iterations or members.',
        fitting='Every candidate fits training only, early stopping on validation. Five final members refit training with the chosen parameters and their own validation early stopping.',
        raw_catalog=catalog_provenance(ROOT/'data/raw'),
        datasets={str(s):accepted_dataset(s)[1] for s in SPLITS},
        scope='Four unchanged all-class grouped evaluations. Two information variants. Prespecified 12-configuration search per split and variant, not exhaustive optimization or equal HPO budget across architectures.',
        caveat='Prior test results have been inspected; stronger exploratory controls on unchanged partitions, not independent confirmatory validation. Recorded names/percentage tokens are not measured catalyst characterization.')


def verify(out):
    path = Path(out)/'PROTOCOL.json'
    saved = json.loads(path.read_text())
    if saved != protocol():
        raise RuntimeError('Source/runtime/data/protocol changed. Restore submitted files or use a new output directory.')
    if json.loads((Path(out)/'PREPARED.json').read_text())['protocol_sha256'] != digest(path):
        raise RuntimeError('Preparation marker differs')
    return saved


def best_trial(trials):
    if not trials or any(not np.isfinite(t['validation_mae']) for t in trials):
        raise ValueError('Missing or nonfinite tuning results')
    return min(trials,key=lambda t:(t['validation_mae'],t['candidate']))
