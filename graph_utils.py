"""
graph_utils.py - SMILES -> PyG graph construction.

The atom feature layout, edge typing and node-role assignment follow the
encoder used in CoordBind-XAI (https://github.com/MujeebOnawole/CoordBind-XAI),
so metal complexes and metal-free reagents share one representation.

construct_component_graph() is deliberately general: it is used for the
catalyst-ligand system, for every plain organic precursor, and for the
product. A graph with no metal atom and no dative bonds still parses
correctly, it simply carries no METAL_COORD edges and every node gets
role 0 (see assign_node_roles below).
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Data

from config import (
    TMC_METAL_TYPES, TRANSITION_METALS, EDGE_TYPES,
    LINKER_ATOM_FEATURE_DIM, METAL_NODE_FEATURE_DIM,
)

logger = logging.getLogger(__name__)

METAL_PROPERTIES = {
    "Sc": {"atomic_num": 21, "electronegativity": 1.36, "common_coord": 6, "ionic_radius": 0.75},
    "Ti": {"atomic_num": 22, "electronegativity": 1.54, "common_coord": 6, "ionic_radius": 0.61},
    "V": {"atomic_num": 23, "electronegativity": 1.63, "common_coord": 6, "ionic_radius": 0.64},
    "Cr": {"atomic_num": 24, "electronegativity": 1.66, "common_coord": 6, "ionic_radius": 0.62},
    "Mn": {"atomic_num": 25, "electronegativity": 1.55, "common_coord": 6, "ionic_radius": 0.83},
    "Fe": {"atomic_num": 26, "electronegativity": 1.83, "common_coord": 6, "ionic_radius": 0.78},
    "Co": {"atomic_num": 27, "electronegativity": 1.88, "common_coord": 6, "ionic_radius": 0.75},
    "Ni": {"atomic_num": 28, "electronegativity": 1.91, "common_coord": 6, "ionic_radius": 0.69},
    "Cu": {"atomic_num": 29, "electronegativity": 1.9, "common_coord": 4, "ionic_radius": 0.73},
    "Zn": {"atomic_num": 30, "electronegativity": 1.65, "common_coord": 4, "ionic_radius": 0.74},
    "Y": {"atomic_num": 39, "electronegativity": 1.22, "common_coord": 8, "ionic_radius": 0.9},
    "Zr": {"atomic_num": 40, "electronegativity": 1.33, "common_coord": 8, "ionic_radius": 0.84},
    "Nb": {"atomic_num": 41, "electronegativity": 1.6, "common_coord": 6, "ionic_radius": 0.72},
    "Mo": {"atomic_num": 42, "electronegativity": 2.16, "common_coord": 6, "ionic_radius": 0.69},
    "Tc": {"atomic_num": 43, "electronegativity": 1.9, "common_coord": 6, "ionic_radius": 0.65},
    "Ru": {"atomic_num": 44, "electronegativity": 2.2, "common_coord": 6, "ionic_radius": 0.68},
    "Rh": {"atomic_num": 45, "electronegativity": 2.28, "common_coord": 6, "ionic_radius": 0.67},
    "Pd": {"atomic_num": 46, "electronegativity": 2.2, "common_coord": 4, "ionic_radius": 0.86},
    "Ag": {"atomic_num": 47, "electronegativity": 1.93, "common_coord": 2, "ionic_radius": 1.15},
    "Cd": {"atomic_num": 48, "electronegativity": 1.69, "common_coord": 6, "ionic_radius": 0.95},
    "Hf": {"atomic_num": 72, "electronegativity": 1.3, "common_coord": 8, "ionic_radius": 0.83},
    "Ta": {"atomic_num": 73, "electronegativity": 1.5, "common_coord": 6, "ionic_radius": 0.64},
    "W": {"atomic_num": 74, "electronegativity": 2.36, "common_coord": 6, "ionic_radius": 0.66},
    "Re": {"atomic_num": 75, "electronegativity": 1.9, "common_coord": 6, "ionic_radius": 0.63},
    "Os": {"atomic_num": 76, "electronegativity": 2.2, "common_coord": 6, "ionic_radius": 0.63},
    "Ir": {"atomic_num": 77, "electronegativity": 2.2, "common_coord": 6, "ionic_radius": 0.68},
    "Pt": {"atomic_num": 78, "electronegativity": 2.28, "common_coord": 4, "ionic_radius": 0.8},
    "Au": {"atomic_num": 79, "electronegativity": 2.54, "common_coord": 4, "ionic_radius": 1.37},
    "Hg": {"atomic_num": 80, "electronegativity": 2.0, "common_coord": 4, "ionic_radius": 1.02},
    "La": {"atomic_num": 57, "electronegativity": 1.1, "common_coord": 9, "ionic_radius": 1.03},
    "Al": {"atomic_num": 13, "electronegativity": 1.61, "common_coord": 6, "ionic_radius": 0.54},
    "Mg": {"atomic_num": 12, "electronegativity": 1.31, "common_coord": 6, "ionic_radius": 0.72},
    "Li": {"atomic_num": 3, "electronegativity": 0.98, "common_coord": 4, "ionic_radius": 0.59},
    "Na": {"atomic_num": 11, "electronegativity": 0.93, "common_coord": 6, "ionic_radius": 1.02},
    "K": {"atomic_num": 19, "electronegativity": 0.82, "common_coord": 6, "ionic_radius": 1.38},
    "Cs": {"atomic_num": 55, "electronegativity": 0.79, "common_coord": 6, "ionic_radius": 1.67},
    "Ca": {"atomic_num": 20, "electronegativity": 1.0, "common_coord": 8, "ionic_radius": 1.0},
    "other": {"atomic_num": 0, "electronegativity": 1.5, "common_coord": 6, "ionic_radius": 0.8},
}

_D_METALS_3D = {'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn'}
_D_METALS_4D = {'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd'}
_D_METALS_5D = {'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg'}
_LANTHANIDES = {'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu'}
_D_METALS = _D_METALS_3D | _D_METALS_4D | _D_METALS_5D
_PERIOD_MAP = {
    **{m: 4 for m in _D_METALS_3D}, **{m: 5 for m in _D_METALS_4D},
    'La': 6, **{m: 6 for m in _D_METALS_5D},
    'Li': 2, 'Na': 3, 'K': 4, 'Cs': 6, 'Mg': 3, 'Ca': 4, 'Al': 3,
}


def one_hot(value, choices: List) -> List[float]:
    encoding = [0.0] * len(choices)
    if value in choices:
        encoding[choices.index(value)] = 1.0
    return encoding


def get_metal_node_features(metal_type: str, formal_charge=None, S=None, mnd=None) -> np.ndarray:
    """120-dim metal node feature vector. Layout: (is_metal, metal-type one-hot,
    normalized properties, d-block flags, period one-hot, formal-charge
    one-hot, spin one-hot, coordination-number one-hot, padding)."""
    if metal_type not in METAL_PROPERTIES:
        metal_type = 'other'
    props = METAL_PROPERTIES.get(metal_type, METAL_PROPERTIES['other'])

    features = [1.0]
    features.extend(one_hot(metal_type, TMC_METAL_TYPES))
    features.append(props['atomic_num'] / 100.0)
    features.append(props['electronegativity'] / 4.0)
    features.append(props['common_coord'] / 8.0)
    features.append(props['ionic_radius'] / 2.0)
    features.append(1.0 if metal_type in _D_METALS else 0.0)
    features.append(1.0 if metal_type in _LANTHANIDES else 0.0)
    features.append(1.0 if metal_type in _D_METALS_3D else 0.0)
    features.append(1.0 if metal_type in _D_METALS_4D else 0.0)
    features.append(1.0 if metal_type in _D_METALS_5D else 0.0)

    period = _PERIOD_MAP.get(metal_type, 5)
    features.extend(one_hot(period, [2, 3, 4, 5, 6]))

    charge_choices = [-3, -2, -1, 0, 1, 2, 3]
    if formal_charge is not None and not pd.isna(formal_charge):
        fc_val = int(max(-3, min(3, formal_charge)))
        features.extend(one_hot(fc_val, charge_choices))
    else:
        features.extend([0.0] * len(charge_choices))

    s_choices = [1, 2, 3, 4, 5, 6, 7]
    if S is not None and not pd.isna(S):
        s_val = int(max(1, min(7, S)))
        features.extend(one_hot(s_val, s_choices))
    else:
        features.extend([0.0] * len(s_choices))

    mnd_choices = [2, 3, 4, 5, 6, 7, 8, 9]
    if mnd is not None and not pd.isna(mnd):
        mnd_val = int(max(2, min(9, mnd)))
        features.extend(one_hot(mnd_val, mnd_choices))
        features.append(0.0)
    else:
        features.extend([0.0] * len(mnd_choices))
        features.append(1.0)

    padding_needed = METAL_NODE_FEATURE_DIM - len(features)
    if padding_needed > 0:
        features.extend([0.0] * padding_needed)
    return np.array(features[:METAL_NODE_FEATURE_DIM], dtype=np.float32)


def is_coordination_site(atom) -> bool:
    """True if this non-metal atom is a plausible donor to a metal center."""
    symbol = atom.GetSymbol()
    if symbol == 'N':
        return atom.GetFormalCharge() < 1
    if symbol == 'O':
        return True
    if symbol == 'S':
        return True
    if symbol == 'P':
        return atom.GetFormalCharge() <= 0
    if symbol in ['Cl', 'Br', 'I']:
        return True
    return False


def get_ligand_atom_features(atom, metal_type: str = None) -> np.ndarray:
    """120-dim non-metal atom feature vector. Same layout as the metal node vector."""
    features = []

    atom_types = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'other']
    symbol = atom.GetSymbol()
    if symbol not in atom_types[:-1]:
        symbol = 'other'
    features.extend(one_hot(symbol, atom_types))

    features.extend(one_hot(min(atom.GetDegree(), 5), [0, 1, 2, 3, 4, 5]))
    features.extend(one_hot(max(-2, min(2, atom.GetFormalCharge())), [-2, -1, 0, 1, 2]))

    hybridizations = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ]
    hyb = atom.GetHybridization()
    hyb_encoding = [0.0] * 5
    if hyb in hybridizations:
        hyb_encoding[hybridizations.index(hyb)] = 1.0
    features.extend(hyb_encoding)

    features.append(1.0 if atom.GetIsAromatic() else 0.0)
    features.append(1.0 if atom.IsInRing() else 0.0)
    features.extend(one_hot(min(atom.GetTotalNumHs(), 4), [0, 1, 2, 3, 4]))

    chirality_types = [
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    ]
    chiral = atom.GetChiralTag()
    chiral_encoding = [0.0] * 3
    if chiral in chirality_types:
        chiral_encoding[chirality_types.index(chiral)] = 1.0
    features.extend(chiral_encoding)

    features.extend(one_hot(min(atom.GetImplicitValence(), 3), [0, 1, 2, 3]))

    # Context features
    features.append(0.0)  # is_metal
    if metal_type:
        features.extend(one_hot(metal_type, TMC_METAL_TYPES))
    else:
        features.extend([0.0] * len(TMC_METAL_TYPES))

    is_coord = is_coordination_site(atom)
    features.append(1.0 if is_coord else 0.0)

    donor_types = ['N', 'O', 'S', 'P', 'other']
    donor = atom.GetSymbol() if (is_coord and atom.GetSymbol() in donor_types[:-1]) else 'other'
    features.extend(one_hot(donor, donor_types))

    padding_needed = LINKER_ATOM_FEATURE_DIM - len(features)
    if padding_needed > 0:
        features.extend([0.0] * padding_needed)
    return np.array(features[:LINKER_ATOM_FEATURE_DIM], dtype=np.float32)


def find_metal_atom_indices(mol) -> List[int]:
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() in TRANSITION_METALS]


def construct_component_graph(smiles: str, metal_type: Optional[str] = None) -> Data:
    """
    Build one PyG graph from a SMILES string. Works uniformly for:
      - a metal-free organic reagent (aryl halide, base, additive, product)
      - a metal-ligand system with explicit dative bonds (donor->[Metal])
      - a metal-ligand or multi-fragment system with NO dative bonds
        (e.g. "Pd(OAc)2" or a dot-joined "[Ir(COD)Cl]2.ligand" system) —
        RDKit still parses the metal atom and any covalent bonds to it as
        ordinary SINGLE bonds; the graph is valid, it simply carries no
        METAL_COORD edges and the metal/ligand atoms are not distinguished
        by role (see assign_node_roles).

    Multiple disconnected fragments (dot-separated SMILES) are supported;
    RDKit and PyG both handle a disconnected graph in one Data object.
    """
    if not smiles or (isinstance(smiles, float) and pd.isna(smiles)) or str(smiles).strip() == '':
        raise ValueError("Empty SMILES")

    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {str(smiles)[:100]}")
    try:
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^
                          Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    except Exception as e:
        raise ValueError(f"Sanitization failed for {str(smiles)[:100]}: {e}")

    # MolFromSmiles(sanitize=False) skips RDKit's double-bond (E/Z) stereo
    # perception, which normally runs inside the parser's own sanitize path,
    # not as part of a later manual SanitizeMol call. Must be triggered
    # explicitly or every double bond silently reports STEREONONE regardless
    # of '/'/'\' markers in the input SMILES.
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)

    num_atoms = mol.GetNumAtoms()
    if num_atoms == 0:
        raise ValueError("Empty molecule from SMILES")

    metal_indices = find_metal_atom_indices(mol)
    primary_metal_idx = metal_indices[0] if metal_indices else None

    if metal_type is None and primary_metal_idx is not None:
        metal_type = mol.GetAtomWithIdx(primary_metal_idx).GetSymbol()

    metal_formal_charge = None
    metal_dative_count = None
    if primary_metal_idx is not None:
        metal_atom = mol.GetAtomWithIdx(primary_metal_idx)
        metal_formal_charge = metal_atom.GetFormalCharge()
        n_dative = sum(
            1 for b in mol.GetBonds()
            if b.GetBondType() == Chem.rdchem.BondType.DATIVE
            and (b.GetBeginAtomIdx() == primary_metal_idx or b.GetEndAtomIdx() == primary_metal_idx)
        )
        metal_dative_count = n_dative if n_dative > 0 else None

    node_features = []
    for idx, atom in enumerate(mol.GetAtoms()):
        if atom.GetSymbol() in TRANSITION_METALS:
            is_primary = (idx == primary_metal_idx)
            features = get_metal_node_features(
                atom.GetSymbol(),
                formal_charge=metal_formal_charge if is_primary else atom.GetFormalCharge(),
                S=1,
                mnd=metal_dative_count if is_primary else None,
            )
        else:
            features = get_ligand_atom_features(atom, metal_type)
        node_features.append(features)

    bond_type_map = {
        Chem.rdchem.BondType.SINGLE: EDGE_TYPES['SINGLE'],
        Chem.rdchem.BondType.DOUBLE: EDGE_TYPES['DOUBLE'],
        Chem.rdchem.BondType.TRIPLE: EDGE_TYPES['TRIPLE'],
        Chem.rdchem.BondType.AROMATIC: EDGE_TYPES['SINGLE'],
        Chem.rdchem.BondType.DATIVE: EDGE_TYPES['METAL_COORD'],
    }
    # STEREOCIS/STEREOTRANS are RDKit's older reference-atom-relative labels;
    # STEREOE/STEREOZ are the CIP-priority labels AssignStereochemistry
    # produces. Map both pairs in case either shows up.
    double_bond_stereo_map = {
        Chem.rdchem.BondStereo.STEREOE: EDGE_TYPES['DOUBLE_E'],
        Chem.rdchem.BondStereo.STEREOTRANS: EDGE_TYPES['DOUBLE_E'],
        Chem.rdchem.BondStereo.STEREOZ: EDGE_TYPES['DOUBLE_Z'],
        Chem.rdchem.BondStereo.STEREOCIS: EDGE_TYPES['DOUBLE_Z'],
    }

    edge_index, edge_type = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_t = bond_type_map.get(bond.GetBondType(), EDGE_TYPES['SINGLE'])
        if bond.GetBondType() == Chem.rdchem.BondType.DOUBLE:
            edge_t = double_bond_stereo_map.get(bond.GetStereo(), edge_t)
        edge_index.append([i, j]); edge_index.append([j, i])
        edge_type.append(edge_t); edge_type.append(edge_t)

    if len(edge_index) == 0:
        # Single-atom fragment (e.g. bare [Cu] or [Zn]) — add a self-loop so
        # the encoder has at least one edge to pass messages over.
        edge_index = [[0, 0]]
        edge_type = [EDGE_TYPES['SINGLE']]

    x = torch.tensor(np.stack(node_features), dtype=torch.float32)
    edge_index_t = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_type_t = torch.tensor(edge_type, dtype=torch.long)

    data = Data(x=x, edge_index=edge_index_t, edge_type=edge_type_t)
    data.metal_idx = primary_metal_idx if primary_metal_idx is not None else -1
    data.num_atoms = num_atoms
    data.metal_formal_charge = metal_formal_charge if metal_formal_charge is not None else -999
    data.coordination_number = metal_dative_count if metal_dative_count is not None else -999

    assign_node_roles(data, mol)
    return data


def assign_node_roles(data: Data, mol) -> None:
    """Attach data.node_roles: 0=ligand/backbone, 1=metal, 2=donor.
        Mutates `data` in place."""
    n_nodes = data.x.shape[0]
    node_roles = torch.zeros(n_nodes, dtype=torch.long)

    if mol is not None and mol.GetNumAtoms() == n_nodes:
        metal_indices = set()
        for atom in mol.GetAtoms():
            if atom.GetSymbol() in TRANSITION_METALS:
                node_roles[atom.GetIdx()] = 1
                metal_indices.add(atom.GetIdx())

        for bond in mol.GetBonds():
            if bond.GetBondType() == Chem.rdchem.BondType.DATIVE:
                begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                if begin in metal_indices and end not in metal_indices:
                    node_roles[end] = 2
                elif end in metal_indices and begin not in metal_indices:
                    node_roles[begin] = 2

    data.node_roles = node_roles
