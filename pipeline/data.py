"""Build graphs once; partition before fitting scalars for new experiments."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

import build_data as original
from config import (COMPONENT_SLOTS, HITEA_FILES, COL_TEMPERATURE, COL_TIME,
                    COL_SOLVENT, COL_PRODUCT, COL_REACTANT_1, TOP_N_SOLVENTS)
from pipeline.common import (ROOT, CLASSES, SCHEMA, checked_merge, digest, object_digest,
                             grouped_partitions, included_classes, require_manifest, write_json)


def atomic_torch_save(value, path):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


@lru_cache(maxsize=None)
def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError(f'Cannot canonicalize parsed slot: {smiles}')
    Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


@lru_cache(maxsize=None)
def alkene(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    return bool(mol is not None and any(b.GetBondType() == Chem.BondType.DOUBLE
                and not b.GetIsAromatic() and b.GetBeginAtom().GetSymbol() == 'C'
                and b.GetEndAtom().GetSymbol() == 'C' for b in mol.GetBonds()))


def catalog_provenance(raw_dir):
    files = {str(Path('data/raw') / filename): digest(raw_dir / filename) for filename in HITEA_FILES.values()}
    files.update({name: digest(ROOT / name) for name in ('config.py', 'graph_utils.py', 'donor_utils.py', 'build_data.py')})
    files['pipeline/data.py'] = digest(Path(__file__))
    return {'schema': SCHEMA, 'files': files}


def build_catalog(out, raw_dir=None):
    raw_dir = Path(raw_dir or ROOT / 'data/raw')
    directory = out / 'data'
    directory.mkdir(parents=True, exist_ok=True)
    manifest = catalog_provenance(raw_dir)
    require_manifest(directory / 'catalog_manifest.json', manifest)
    cache = directory / 'catalog.pt'
    if cache.exists():
        saved = torch.load(cache, map_location='cpu', weights_only=False)
        if saved['provenance'] != manifest:
            raise RuntimeError('Graph catalog provenance mismatch')
        return saved['records'], pd.DataFrame(saved['metadata'])
    records, metadata = [], []
    reagents, errors, catalysts, ligands = [], [], [], []
    neutral = {'temp_mean': 0., 'temp_std': 1., 'time_mean': 0., 'time_std': 1.}
    # Graphs are immutable here and Batched/occluded on copies downstream.
    # Deduplication avoids constructing/storing the same molecule thousands of times.
    constructor = original.construct_component_graph
    original.construct_component_graph = lru_cache(maxsize=None)(constructor)
    dropped = []
    try:
        for c in CLASSES:
            raw = pd.read_csv(raw_dir / HITEA_FILES[c])
            for i, row in raw.iterrows():
                # The coverage audit below retains every failure; suppress
                # RDKit's repetitive per-atom deprecation/parse stderr spam.
                with Chem.rdBase.BlockLogs():
                    r = original.build_reaction_record(row, c, neutral, [], reagents, errors, catalysts, ligands)
                if r is None:
                    dropped.append({'row_id': f'{c}:{i}', 'reaction_class': c})
                    continue
                row_id = f'{c}:{i}'
                identities = [canonical(r['slot_smiles'][slot]) if bool(r['slot_mask'][j]) else None
                              for j, slot in enumerate(COMPONENT_SLOTS)]
                identities.append(canonical(row[COL_PRODUCT]))
                group_id = object_digest(identities)
                info = {'row_id': row_id, 'reaction_class': c, 'source_row': int(i),
                        'group_id': group_id, 'true_yield': r['y'],
                        'temperature': pd.to_numeric(row.get(COL_TEMPERATURE), errors='coerce'),
                        'time': pd.to_numeric(row.get(COL_TIME), errors='coerce'),
                        'solvent': row.get(COL_SOLVENT) if isinstance(row.get(COL_SOLVENT), str) else None,
                        'is_alkene': alkene(row.get(COL_REACTANT_1)),
                        'catalyst_present': bool(r['slot_mask'][0])}
                r.update({k: info[k] for k in ('row_id', 'group_id', 'is_alkene')})
                records.append(r)
                metadata.append(info)
            print(f'Graph catalog: {c}, {sum(m["reaction_class"] == c for m in metadata)}/{len(raw)} usable rows', flush=True)
    finally:
        original.construct_component_graph = constructor
    frame = pd.DataFrame(metadata)
    frame['partition'] = grouped_partitions(frame)
    frame.to_csv(directory / 'partition_manifest.csv', index=False)
    write_json(directory / 'coverage_audit.json', {
        'dropped': dropped, 'unmapped_reagents': dict(Counter(reagents)),
        'unmapped_catalysts': dict(Counter(catalysts)), 'unmapped_ligands': dict(Counter(ligands)),
        'component_parse_errors': errors,
        'partition_counts': frame.groupby(['reaction_class', 'partition']).size().to_dict(),
        'groups_per_class': frame.groupby('reaction_class').group_id.nunique().to_dict(),
        'missing_catalyst_per_class': frame.groupby('reaction_class').catalyst_present.apply(lambda s: int((~s).sum())).to_dict(),
        'grouping': 'Canonical present component graphs plus product; conditions and yields excluded. This does not hold out entire substrate scaffolds/campaigns.'})
    atomic_torch_save({'provenance': manifest, 'records': records,
                       'metadata': frame.to_dict('records')}, cache)
    return records, frame


def fit_preprocessing(frame):
    stats = {}
    for name, prefix in [('temperature', 'temp'), ('time', 'time')]:
        values = pd.to_numeric(frame[name], errors='coerce')
        mean, std = float(values.mean()), float(values.std())
        stats[prefix + '_mean'] = mean if np.isfinite(mean) else 0.
        stats[prefix + '_std'] = std if np.isfinite(std) and std > 1e-12 else 1.
    vocab = [k for k, _ in Counter(x for x in frame.solvent if isinstance(x, str)).most_common(TOP_N_SOLVENTS)]
    y = frame.true_yield.to_numpy(dtype=float)
    ys = {'mean': float(y.mean()), 'std': float(y.std()) if y.std() > 1e-12 else 1.}
    return {'scalar_stats': stats, 'solvent_vocab': vocab, 'yield_stats': ys}


def with_scalars(record, info, prep):
    r = dict(record)
    values = []
    for column, prefix in [('temperature', 'temp'), ('time', 'time')]:
        value = info[column]
        missing = pd.isna(value)
        stats = prep['scalar_stats']
        values += [0. if missing else (float(value) - stats[prefix + '_mean']) / stats[prefix + '_std'], float(missing)]
    values += original._solvent_onehot(info['solvent'], prep['solvent_vocab'])
    r['scalars'] = torch.tensor(values, dtype=torch.float32)
    return r


def prepare_experiment(out, experiment, records, metadata):
    directory = out / experiment
    directory.mkdir(parents=True, exist_ok=True)
    included = included_classes(experiment)
    keep = metadata.reaction_class.isin(included)
    train = metadata[keep & (metadata.partition == 'train')]
    prep = fit_preprocessing(train)
    split_rows = {}
    for split in ('train', 'validation', 'calibration', 'test'):
        mask = (metadata.partition == split) & (keep if split != 'test' else True)
        split_rows[split] = np.flatnonzero(mask.to_numpy()).tolist()
        if not split_rows[split]:
            raise ValueError(f'{experiment}/{split} is empty')
    group_sets = [set(metadata.iloc[indices].group_id) for indices in split_rows.values()]
    for i in range(len(group_sets)):
        for j in range(i):
            if group_sets[i] & group_sets[j]:
                raise ValueError('Chemical combination crosses partitions')
    hp = json.loads((ROOT / 'configs/best_hyperparameters.json').read_text())
    manifest = {'schema': SCHEMA, 'experiment': experiment, 'included_classes': included,
                'catalog_manifest_sha256': digest(out / 'data/catalog_manifest.json'),
                'partition_manifest_sha256': digest(out / 'data/partition_manifest.csv'),
                'hyperparameters': hp, 'preprocessing': prep,
                'row_ids': {s: metadata.iloc[idx].row_id.tolist() for s, idx in split_rows.items()},
                'protocol': 'Five fixed seeds; HPO frozen from coupling study; 70/10/10/10 grouped partitions; train-only preprocessing.'}
    require_manifest(directory / 'dataset_manifest.json', manifest)
    path = directory / 'dataset.pt'
    if path.exists():
        return
    built = {}
    for split, indices in split_rows.items():
        built[split] = [with_scalars(records[i], metadata.iloc[i], prep) for i in indices]
        for r in built[split]:
            r['is_ood'] = r['reaction_class'] not in included
    atomic_torch_save({'manifest': manifest, 'splits': built}, path)
    print(experiment, {s: len(v) for s, v in built.items()}, flush=True)
