"""Shared pieces of the CatBoost controls: Morgan fingerprints, recorded-metadata
columns and grouped TreeSHAP attributions.
"""
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import pandas as pd


FEATURE_GROUPS = ('catalyst_ligand', 'reactant_1', 'reactant_2', 'reactant_3',
                  'reagent_1', 'reagent_2', 'product', 'conditions')
EQ_COLUMNS = {'Catalyst_1_eq': 0, 'Catalyst_2_eq': 0, 'Reactant_1_eq': 1,
              'Reactant_2_eq': 2, 'Reactant_3_eq': 3, 'Reagent_1_eq': 4, 'Reagent_2_eq': 5}
NAME_COLUMNS = {'Catalyst_1_Short_Hand': 0, 'Catalyst_2_Short_Hand': 0,
                'Reagent_1_Short_Hand': 4, 'Reagent_2_Short_Hand': 5,
                'Solvent_1_Name': 7}


def support_and_percent(value):
    """Only explicit name tokens; stated percent is not reaction catalyst dosage."""
    name = value.strip() if isinstance(value, str) else ''
    match = re.search(r'^\s*(\d+(?:\.\d+)?)\s*%+', name)
    percent = float(match.group(1)) if match else np.nan
    if re.search(r'/\s*C(?:\s|$)', name, re.I):
        support = 'carbon'
    elif re.search(r'/\s*(Al2O3|alumina)', name, re.I):
        support = 'alumina'
    elif re.search(r'/\s*(SiO2|silica)', name, re.I):
        support = 'silica'
    else:
        support = '__not_explicit__'
    return support, percent


@lru_cache(maxsize=None)
def fingerprint(smiles, size=128):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    with Chem.rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            raise ValueError('A present graph slot has unparseable SMILES')
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        vector = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=size, includeChirality=True).GetFingerprint(mol)
        array = np.zeros(size, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(vector, array)
    return array


def grouped_shap(model, pool, groups, feature_names):
    shap = model.get_feature_importance(pool, type='ShapValues')
    contributions = np.zeros((len(shap), len(FEATURE_GROUPS)))
    for j, name in enumerate(feature_names):
        contributions[:, groups[name]] += shap[:, j]
    prediction = model.predict(pool)
    if not np.allclose(contributions.sum(axis=1) + shap[:, -1], prediction, atol=1e-5, rtol=1e-6):
        raise RuntimeError('Grouped TreeSHAP does not reconstruct predictions')
    return prediction, contributions, shap[:, -1]
