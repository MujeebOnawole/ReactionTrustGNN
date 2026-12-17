"""Explicit archive readers. No archived code or pickled model is executed."""
import io
import json
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from manuscript.revision_20261031 import decision_data as original
from manuscript.revision_20261031.analyze_explanations import load, SLOTS
from revision.metrics import pairwise_sign_agreement

ROOT = original.ROOT
WORK = ROOT / 'manuscript/revision_stable_31191556'
OUT = ROOT / 'reports/stable_analysis_31191556'
DECISIONS = OUT / 'decisions'
ARCHIVE = ROOT / 'output/reactiontrust_stable_results_31191556.zip'
SPLITS = tuple(range(71342, 71346))
SEEDS = (1042, 2042, 3042, 4042, 5042)
materials = original.materials


def root(seed):
    return f'output/revision_stable_v1/split_{seed}/all_classes/'


def prefix(z):
    return z.namelist()[0].split('/')[0] + '/'


def read_json(z, path):
    return json.loads(z.read(prefix(z) + path))


def read_csv(z, path):
    return pd.read_csv(io.BytesIO(z.read(prefix(z) + path)))


def old_location(e, seed):
    return ('reactiontrust_results_31164733.zip', 'output/revision_v1/all_classes/') if e == 1 else (
        'reactiontrust_robustness_recovered_31182829.zip',
        f'output/revision_robustness_recovered_v1/split_{seed}/all_classes/')


def input_hashes():
    names = [
        ARCHIVE.name, 'reactiontrust_results_31164733.zip',
        'reactiontrust_robustness_recovered_31182829.zip']
    if all((ROOT/'output'/name).exists() for name in names):
        return {name: original.digest(ROOT/'output'/name) for name in names}
    return {'unpacked_material_manifest':original.digest(ROOT/'MATERIALS_MANIFEST.json')}


def datasets():
    raw = original.raw_catalog()
    with materials(ARCHIVE.name) as z, materials('reactiontrust_results_31164733.zip') as base:
        for e, seed in enumerate(SPLITS, 1):
            directory = root(seed)
            catalog = read_json(z, f'output/revision_stable_v1/split_{seed}/data/catalog_manifest.json')
            for name, expected in catalog['files'].items():
                assert original.digest(ROOT / name) == expected, name
            calibration = read_json(z, directory + 'calibration.json')
            data = {}
            for role in ['train', 'calibration', 'test']:
                frame, arrays, _, _ = load(z, directory, role)
                frame['std_threshold_pp'] = calibration['std_threshold_pp']
                smiles = pd.read_csv(io.BytesIO(z.read(prefix(z) + directory + role + '_component_smiles.csv')), keep_default_na=False)
                assert frame.idx.tolist() == smiles.idx.tolist()
                candidates, outputs = original.candidate_frame(frame, arrays, raw, smiles)
                candidates['pairwise_agreement'] = pairwise_sign_agreement(outputs['contributions_pp'], outputs['slot_mask'])
                candidates['productive_vote'] = (outputs['predictions_pp'] >= 50).mean(0)
                candidates['std_threshold_pp'] = calibration['std_threshold_pp']
                data[role] = (candidates, outputs, frame, arrays)
            yield e, raw, data, base
