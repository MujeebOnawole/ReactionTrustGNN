"""
donor_utils.py - Best-effort construction of a dative-bonded catalyst-ligand
SMILES from separate catalyst and ligand precursor strings.

Adapted from a dative-bond conversion routine for metal complexes. That routine
"ligand.[Metal+n]" pair (bare metal ion) into a dative-bonded SMILES by
inserting donor->[Metal] bonds, using a chemically motivated donor-atom
priority order.

The HTE data this project uses does not arrive in that clean shape: the
"catalyst" column is often the metal already covalently bound to something
else (acetate, chloride, a COD ligand, a halide), not a bare ion, and the
"ligand" column is frequently empty even when a phosphine is genuinely
present (folded into the catalyst string instead, e.g. pre-formed Pd G3/G4
precatalysts). attempt_dative_pairing() below handles the clean case
(exactly one metal atom in the catalyst SMILES, a separate non-metal ligand
SMILES available) the same way the original script does; anything messier
is left to graph_utils.construct_component_graph's plain fallback, which
still produces a valid graph, just without METAL_COORD edges or role
labels distinguishing metal/donor/backbone.
"""

import re
from typing import Optional, Tuple

from rdkit import Chem

from config import TRANSITION_METALS

# Donor priority, identical ordering to convert_iupac_to_dative.py's
# find_donor_atoms: lower rank = more likely to coordinate.
_DONOR_RULES_ORDER = [
    'carboxylate_O-', 'O-', 'S-', 'amine_N', 'pyridine_N', 'ring_N',
    'carbonyl_O', 'P', 'thioether_S',
]


def find_donor_atoms(mol):
    """Return [(atom_idx, priority, donor_type), ...] sorted by priority
    (lower = more likely to coordinate). Identical rule set and ordering
    to convert_iupac_to_dative.py's find_donor_atoms."""
    donors = []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        charge = atom.GetFormalCharge()
        idx = atom.GetIdx()
        in_ring = atom.IsInRing()
        aromatic = atom.GetIsAromatic()

        if symbol in TRANSITION_METALS:
            continue

        if symbol == 'O' and charge == -1:
            is_carboxylate = False
            for nbr in atom.GetNeighbors():
                if nbr.GetSymbol() == 'C':
                    other_os = [n for n in nbr.GetNeighbors() if n.GetSymbol() == 'O' and n.GetIdx() != idx]
                    if other_os:
                        is_carboxylate = True
                        break
            donors.append((idx, 1, 'carboxylate_O-' if is_carboxylate else 'O-'))
            continue

        if symbol == 'S' and charge == -1:
            donors.append((idx, 2, 'S-'))
            continue

        if symbol == 'N' and charge == 0 and not aromatic:
            n_h = atom.GetTotalNumHs()
            if n_h >= 1 or atom.GetDegree() <= 3:
                donors.append((idx, 3, 'amine_N'))
            continue

        if symbol == 'N' and aromatic and charge == 0:
            donors.append((idx, 4, 'pyridine_N'))
            continue

        if symbol == 'N' and in_ring and charge == 0 and not aromatic:
            donors.append((idx, 4, 'ring_N'))
            continue

        if symbol == 'O' and charge == 0:
            for nbr in atom.GetNeighbors():
                bond = mol.GetBondBetweenAtoms(idx, nbr.GetIdx())
                if nbr.GetSymbol() == 'C' and bond and bond.GetBondTypeAsDouble() == 2.0:
                    donors.append((idx, 5, 'carbonyl_O'))
                    break
            continue

        if symbol == 'P' and charge == 0:
            donors.append((idx, 6, 'P'))
            continue

        if symbol == 'S' and charge == 0:
            donors.append((idx, 7, 'thioether_S'))
            continue

    donors.sort(key=lambda x: x[1])
    return donors


def _extract_single_metal(smiles: str) -> Optional[Tuple[str, int, int]]:
    """If `smiles` parses to a molecule containing exactly one metal atom,
    return (element_symbol, formal_charge, atom_count). Otherwise None.
    Used to decide whether a catalyst string is "simple enough" to reduce
    to a bare metal ion for dative-bond reconstruction."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^
                          Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    except Exception:
        pass
    metal_atoms = [a for a in mol.GetAtoms() if a.GetSymbol() in TRANSITION_METALS]
    if len(metal_atoms) != 1:
        return None
    return metal_atoms[0].GetSymbol(), metal_atoms[0].GetFormalCharge(), mol.GetNumAtoms()


def attempt_dative_pairing(catalyst_smiles: Optional[str], ligand_smiles: Optional[str],
                            max_donors: int = 2) -> Optional[str]:
    """
    Best-effort: build "ligand_with_dative_bond->[Metal+n]" from separate
    catalyst and ligand SMILES. Returns None (caller should fall back to
    a plain dot-joined graph) when:
      - ligand_smiles is missing/unparseable, or
      - catalyst_smiles does not reduce to exactly one metal atom, or
      - no donor atom is found on the ligand, or
      - the resulting SMILES fails to round-trip through RDKit.
    """
    if not ligand_smiles or not catalyst_smiles:
        return None
    if not isinstance(ligand_smiles, str) or not isinstance(catalyst_smiles, str):
        return None

    metal_info = _extract_single_metal(catalyst_smiles)
    if metal_info is None:
        return None
    metal_symbol, metal_charge, _ = metal_info

    ligand_mol = Chem.MolFromSmiles(ligand_smiles)
    if ligand_mol is None:
        return None

    donors = find_donor_atoms(ligand_mol)
    if not donors:
        return None
    selected = donors[:max_donors]

    try:
        rw_mol = Chem.RWMol(ligand_mol)
        metal_idx = rw_mol.AddAtom(Chem.Atom(metal_symbol))
        rw_mol.GetAtomWithIdx(metal_idx).SetFormalCharge(int(metal_charge))

        for donor_idx, _, _ in selected:
            rw_mol.AddBond(donor_idx, metal_idx, Chem.BondType.DATIVE)

        try:
            Chem.SanitizeMol(rw_mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^
                              Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            pass

        dative_smiles = Chem.MolToSmiles(rw_mol)

        check_mol = Chem.MolFromSmiles(dative_smiles, sanitize=False)
        if check_mol is None:
            return None
        try:
            Chem.SanitizeMol(check_mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^
                              Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            return None

        n_dative = sum(1 for b in check_mol.GetBonds() if b.GetBondType() == Chem.BondType.DATIVE)
        if n_dative == 0:
            return None

        return dative_smiles
    except Exception:
        return None


def build_catalyst_ligand_smiles(catalyst_smiles: Optional[str], ligand_smiles: Optional[str]) -> Optional[str]:
    """
    Top-level entry point used by build_data.py. Tries the rich dative-bond
    reconstruction first; falls back to a plain dot-joined SMILES of
    whatever non-null fragments are present. Returns None only if both
    inputs are missing.
    """
    dative = attempt_dative_pairing(catalyst_smiles, ligand_smiles)
    if dative is not None:
        return dative

    fragments = [s for s in (catalyst_smiles, ligand_smiles) if isinstance(s, str) and s.strip()]
    if not fragments:
        return None
    return '.'.join(fragments)
