"""Configuration for ReactionTrustGNN: graph features, edge types, name-to-SMILES
lookups, data paths and model settings.
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict
from rdkit import Chem

# torch is imported lazily inside Configuration.__post_init__ / get_device()
# rather than at module level, so that config.py's constants (metal tables,
# edge types, reagent lookup, etc.) stay importable — and therefore testable
# — in a plain RDKit/pandas environment with no torch installed.

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# PERIODIC-TABLE-DERIVED METAL DETECTION
# =============================================================================

_NON_METALS = {
    'H', 'He', 'B', 'C', 'N', 'O', 'F', 'Ne',
    'Si', 'P', 'S', 'Cl', 'Ar',
    'Ge', 'As', 'Se', 'Br', 'Kr',
    'Te', 'I', 'Xe', 'At', 'Rn', 'Og',
}


def is_metal(symbol: str) -> bool:
    """True for alkali, alkaline earth, transition, lanthanide, actinide,
    and post-transition metals; False for everything else."""
    try:
        pt = Chem.GetPeriodicTable()
        num = pt.GetAtomicNumber(symbol)
        return num > 0 and symbol not in _NON_METALS
    except Exception:
        return False


TRANSITION_METALS = {
    symbol for symbol in [
        Chem.GetPeriodicTable().GetElementSymbol(z)
        for z in range(1, 119)
    ]
    if is_metal(symbol)
}

# =============================================================================
# METAL TYPES AND PROPERTIES
# =============================================================================

TMC_METAL_TYPES = [
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Ac", "Th", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Al", "Ga", "In", "Tl", "Sn", "Pb", "Bi",
    "Be", "Mg", "Ca", "Sr", "Ba", "Ra",
    "Li", "Na",
    "other",
]

NUM_METAL_TYPES = len(TMC_METAL_TYPES)  # 70

# =============================================================================
# EDGE TYPES (six bond types, including explicit E/Z double-bond stereochemistry)
# =============================================================================

EDGE_TYPES = {
    'SINGLE': 0,
    'DOUBLE': 1,       # double bond, no defined stereo (ring, terminal =CH2, etc.)
    'TRIPLE': 2,
    'METAL_COORD': 3,
    'DOUBLE_E': 4,     # double bond, RDKit-perceived E (CIP) configuration
    'DOUBLE_Z': 5,     # double bond, RDKit-perceived Z (CIP) configuration
}
NUM_EDGE_TYPES = 6

# =============================================================================
# NODE FEATURE DIMENSIONS
# =============================================================================

LINKER_ATOM_FEATURE_DIM = 120
METAL_NODE_FEATURE_DIM = 120

# =============================================================================
# REACTION COMPONENT SLOTS
# =============================================================================

# Every reaction is represented as a fixed set of named "slots". Not every
# slot is populated for every reaction class (e.g. hydrogenations have no
# halide/nucleophile pair); build_data.py fills in whichever slots the
# source CSV provides and records which slots were actually used so the
# model only ever sees the slots present for a given reaction class.
COMPONENT_SLOTS = [
    'catalyst_ligand',   # merged metal + ligand system (may be metal-only if no ligand present)
    'reactant_1',         # electrophile / substrate 1 (halide for BH/Ullmann, substrate for hydrogenation)
    'reactant_2',         # nucleophile / substrate 2 (may be absent)
    'reactant_3',         # rarely populated third reactant
    'reagent_1',          # base/reagent 1, resolved from short-hand name via REAGENT_SMILES
    'reagent_2',          # base/reagent 2
]
PRODUCT_SLOT = 'product'

# =============================================================================
# REAGENT NAME -> SMILES LOOKUP
# =============================================================================
# Bases, additives, and reagents in the HiTEA CSVs are given as short-hand
# names (e.g. "KOtPn", "K2CO3"), not SMILES. This table resolves the common
# ones. Seeded from the Buchwald-Hartwig (Dreher & Doyle) and Suzuki-Miyaura
# (Perera et al.) lookup tables shipped in the GNAN reference codebase
# (interpretable_yield_prediction/util.py, list_smiles_1 + list_smiles_2),
# extended with common HiTEA reagents identified from the cleaned CSVs.
#
# Any name NOT in this table is dropped from that reaction's precursor list
# (never crashes the pipeline) and logged to
# results/unmapped_reagents.csv by build_data.py, so coverage can be
# extended later without silently guessing a structure.
REAGENT_SMILES: Dict[str, str] = {
    # --- Bases ---
    'KOtPn': '[K+].CCC(C)(C)[O-]',
    'KOPnt': '[K+].CCC(C)(C)[O-]',        # same base as KOtPn, alternate name ordering in HiTEA
    'NaOtPn': '[Na+].CCC(C)(C)[O-]',
    'K2CO3': '[K+].[K+].[O-]C([O-])=O',
    'Na2CO3': '[Na+].[Na+].[O-]C([O-])=O',
    'K3PO4': '[K+].[K+].[K+].[O-]P([O-])([O-])=O',
    'Cs2CO3': '[Cs+].[Cs+].[O-]C([O-])=O',
    'CsF': '[F-].[Cs+]',
    'CsOPiv': '[Cs+].CC(C)(C)C(=O)[O-]',
    'NaOH': '[OH-].[Na+]',
    'KOH': '[K+].[OH-]',
    'NaHCO3': '[Na+].OC([O-])=O',
    'LiOtBu': '[Li+].[O-]C(C)(C)C',
    'LiOBut': '[Li+].[O-]C(C)(C)C',        # same base as LiOtBu, alternate name ordering in HiTEA
    'LiHMDS': '[Li+].C[Si](C)(C)[N-][Si](C)(C)C',
    'KHMDS': '[K+].C[Si](C)(C)[N-][Si](C)(C)C',
    'NaHMDS': '[Na+].C[Si](C)(C)[N-][Si](C)(C)C',
    'Et3N': 'CCN(CC)CC',
    'DIPEA': 'CC(C)N(C(C)C)CC',
    'MTBD': 'CN1CCCN2CCCN=C12',
    'BTMG': 'CN(C)C(N(C)C)=NC(C)(C)C',
    'P2Et': 'CN(C)P(N(C)C)(N(C)C)=NP(N(C)C)(N(C)C)=NCC',
    'P2-Et': 'CN(C)P(N(C)C)(N(C)C)=NP(N(C)C)(N(C)C)=NCC',  # same base, HiTEA's hyphenated name
    'NaOtBu': '[Na+].CC(C)(C)[O-]',
    'KOtBu': '[K+].CC(C)(C)[O-]',
    '1M K3PO4(aq.)': '[K+].[K+].[K+].[O-]P([O-])([O-])=O',
    'salicylaldoxime': 'ON=Cc1ccccc1O',
    'P(Ph)3': 'c1ccc(cc1)P(c1ccccc1)c1ccccc1',
    # --- Hydrogenation acids/additives ---
    'AcOH': 'CC(=O)O',
    'HCl': 'Cl',
    'TFA': 'OC(=O)C(F)(F)F',
    'Zinc dust': '[Zn]',
    'zinc dust': '[Zn]',
    'I2': 'II',
    'NH4OH': '[NH4+].[OH-]',
    # NOTE: 'P4-t-Bu' (Schwesinger phosphazene superbase) and 'KDMO' were
    # seen unmapped in a real build_data.py run (42 and 99 occurrences) but
    # deliberately left OUT of this table rather than guessed — both are
    # structurally involved/ambiguous enough from the short-hand name alone
    # that a wrong SMILES would silently corrupt those reactions' graphs,
    # worse than the current graceful masking. Verify the exact structures
    # before adding. 'L/001' and 'Special' are Pfizer internal catalog
    # codes with no resolvable public structure and are expected to stay
    # unmapped.
    # --- Solvents (kept here too in case a solvent ends up in a reagent slot) ---
    'MeCN': 'CC#N',
    'THF': 'C1CCOC1',
    'DMF': 'CN(C)C=O',
    'MeOH': 'CO',
    'Dioxane': 'C1COCCO1',
    'DMSO': 'CS(C)=O',
}

# Catalyst short-hand names to SMILES. Several hydrogenation records give a
# catalyst name where a structure is expected. Only the metal or oxide identity
# is encoded; supports (for example carbon in Pd/C) and metal loading have no
# molecular graph here and are not represented. Names without a verified
# structure are left unmapped.
CATALYST_SMILES: Dict[str, str] = {
    # --- Heterogeneous, carbon- or oxide-supported (hetero_hydrogenation.csv) ---
    '10% Pd/C': '[Pd]',
    '10% Pd/C (wet)': '[Pd]',
    '10%% Pd/C (dry)': '[Pd]',   # literal double '%%' as it appears in the raw CSV
    '10% Pd/C E101': '[Pd]',
    '5% Pd/C': '[Pd]',
    '10% Pt/C': '[Pt]',
    '5% Pt/C': '[Pt]',
    '5% Rh/C': '[Rh]',
    '5% Ru/C': '[Ru]',
    'PtO2': 'O=[Pt]=O',           # Adams' catalyst (platinum(IV) oxide)
    'RaNi 4100': '[Ni]',          # Raney nickel, specific activation grade
    'RaNi 4200': '[Ni]',          # Raney nickel, specific activation grade
    # --- Homogeneous organometallic (homo_hydrogenation.csv) ---
    '[Rh(cod)2]BF4': 'C1CC=CCCC=C1.C1CC=CCCC=C1.[Rh+].F[B-](F)(F)F',
    'Ir[COD(Cl)]2': 'C1CC=CCCC=C1.C1CC=CCCC=C1.Cl[Ir].Cl[Ir]',  # same complex as the dataset's own '[Ir(COD)Cl]2' entries, alternate short-hand spelling
    'Rh(COD)2OTf': 'C1CC=CCCC=C1.C1CC=CCCC=C1.[Rh+].[O-]S(=O)(=O)C(F)(F)F',
    '[RuCl2(PPh3)3]': 'Cl[Ru](Cl)(P(c1ccccc1)(c1ccccc1)c1ccccc1)(P(c1ccccc1)(c1ccccc1)c1ccccc1)P(c1ccccc1)(c1ccccc1)c1ccccc1',
    'RuCl3': 'Cl[Ru](Cl)Cl',
    # NOTE: 'Ir-93' (240 rows, homo_hydrogenation.csv) is almost certainly a
    # proprietary/internal Pfizer catalyst code, not a standard name — no
    # public structure to verify against, deliberately left unmapped.
    # 'Ru(Cp*)4' (2 rows) names a chemically implausible formula (four Cp*
    # ligands on one Ru is not a known stable compound); too ambiguous to
    # guess a structure for, deliberately left unmapped. Both stay masked
    # absent and logged to parse_errors.csv exactly as before.
}

# Co-ligand short-hand names to SMILES, used when the 'ligand' column is empty.
# Only individually checked structures are listed, and stereocentres are left
# unassigned. Other names stay unmapped.
LIGAND_SMILES: Dict[str, str] = {
    # (R,R)-Et-DuPhos (1,2-bis(2,5-diethylphospholano)benzene), Burk's DuPhos
    # ligand family. Connectivity + molecular formula (C22H36P2) verified
    # against PubChem/CAS 136705-64-1 / 136779-28-7 listings.
    '(R,R)-Et-DUPHOS-Rh': 'CCC1CCC(P1c2ccccc2P3C(CCC3CC)CC)CC',  # short-hand as it appears in the raw CSV (includes '-Rh' despite naming only the free ligand)
    '(R,R)-Et-DUPHOS': 'CCC1CCC(P1c2ccccc2P3C(CCC3CC)CC)CC',
    # (R,R)-QuinoxP* (2,3-bis(tert-butylmethylphosphino)quinoxaline),
    # Imamoto's P-chirogenic ligand. Connectivity + molecular formula
    # (C18H28N2P2) verified against PubChem CID 46184490 / CAS 866081-62-1.
    '(R,R)-QuinoxP*': 'CP(c1nc2ccccc2nc1P(C)C(C)(C)C)C(C)(C)C',
    # (R)-Xyl-SDP (a 3,5-xylyl-substituted spirobiindane diphosphine),
    # Zhou's SDP ligand family. Structure sourced directly from a vendor
    # listing (CAS 528521-89-3), not hand-derived.
    '(R)-Xyl-SDP': 'Cc1cc(C)cc(P(c2cc(C)cc(C)c2)c2cccc3c2CCC32CCc3cccc(P(c4cc(C)cc(C)c4)c4cc(C)cc(C)c4)c32)c1',
    # NOTE: '(R)-Tol-SDP' and '(R)-SDP' (9 rows each, homo_hydrogenation.csv)
    # are almost certainly the p-tolyl and unsubstituted-phenyl analogs of
    # the Xyl-SDP scaffold immediately above (same ligand family's own
    # naming convention), but that substitution was not independently
    # verified against a second source — deliberately left unmapped rather
    # than derived by analogy, per this project's own "don't batch-guess
    # chiral ligands" discipline. Good candidates for a future addition once
    # checked individually.
}

# Explicit non-chemistry token(s) HiTEA uses in Catalyst_2_Short_Hand to mean
# "no ligand was used" (a real experimental condition, not a data gap).
# Matched case-insensitively after stripping whitespace.
LIGAND_BLANK_TOKENS = {'blank'}

# =============================================================================
# DATA PATHS
# =============================================================================

DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
RAW_DIR = os.path.join(DATA_DIR, 'raw')
SPLIT_DIR = os.path.join(DATA_DIR, 'split')

HITEA_GITHUB_RAW = 'https://raw.githubusercontent.com/emmaking-smith/HiTEA/master/data/cleaned_datasets'
HITEA_FILES = {
    'buchwald': 'buchwald.csv',
    'ullmann': 'ullmann.csv',
    'hetero_hydrogenation': 'hetero_hydrogenation.csv',
    'homo_hydrogenation': 'homo_hydrogenation.csv',
}

# Training pool: C-heteroatom coupling chemistry (Buchwald-Hartwig + Ullmann).
TRAIN_POOL_CLASSES = ['buchwald', 'ullmann']
# External out-of-distribution test: mechanistically distant hydrogenation chemistry.
OOD_TEST_CLASSES = ['hetero_hydrogenation', 'homo_hydrogenation']

# Column names actually present in the HiTEA cleaned CSVs (verified by
# downloading and inspecting the real files, not assumed from headers alone).
COL_YIELD = 'Product_Yield_PCT_Area_UV'   # numeric 0-100 yield; the target.
COL_RXN_SMILES = 'RXN_SMILES'
COL_PRODUCT = 'PRODUCT_STRUCTURE'
COL_TEMPERATURE = 'Reaction_T'
COL_TIME = 'Reaction_Time_hrs'
COL_SOLVENT = 'Solvent_1_Name'
COL_CATALYST = 'catalyst'          # HiTEA's own best-effort extracted catalyst SMILES
COL_LIGAND = 'ligand'              # HiTEA's own best-effort extracted ligand SMILES (often NaN)
COL_CATALYST_2_SHORTHAND = 'Catalyst_2_Short_Hand'  # co-ligand name, used when COL_LIGAND is empty
COL_HALIDE = 'halide'              # present only for buchwald/ullmann
COL_NUC = 'nuc'                    # present only for buchwald/ullmann
COL_REACTANT_1 = 'Reactant_1_SMILES'
COL_REACTANT_2 = 'reactant_2_SMILES'
COL_REACTANT_3 = 'reactant_3_SMILES'
COL_REAGENT_1_NAME = 'Reagent_1_Short_Hand'
COL_REAGENT_2_NAME = 'Reagent_2_Short_Hand'
COL_REACTION_CLASS = 'ReactionClass'  # e.g. 'Pd coupling', 'Cu coupling', 'Hydrogenation'

TOP_N_SOLVENTS = 12  # one-hot encode the N most frequent solvents; rest -> 'other'

# =============================================================================
# YIELD STATISTICS (filled in by build_data.py after the first real run;
# placeholder values here are overwritten and saved to data/yield_stats.json)
# =============================================================================

YIELD_STATS = {
    'mean': 50.0,
    'std': 30.0,
    'unit': 'percent',
}

# Spread threshold for the original coupling study. A relative threshold
# (std / |mean|) is unstable because many yields are zero, so an absolute
# threshold in yield percentage points is used. The grouped evaluations select
# their cutoffs from calibration data (see pipeline/metrics.py).
ABS_STD_THRESHOLD = 2.0  # yield percentage points
AGREEMENT_THRESHOLD = 0.70
TOP_K_NODES = 5

# Applicability domain: cosine nearest-neighbour distance from a query
# embedding to a reference sample of the training reactions.
AD_REF_POOL_SIZE = 2000       # maximum reference sample size
AD_CUTOFF_PERCENTILE = 95     # leave-one-out self-distance percentile within the reference sample
AD_REFERENCE_SEED = 42
AD_REFERENCE_SPLIT = 'train_pool'  # always the training data, never a holdout/test split

# =============================================================================
# CONFIGURATION CLASS
# =============================================================================


@dataclass
class Configuration:
    task_name: str = "reaction_yield"

    data_dir: str = field(default_factory=lambda: DATA_DIR)
    output_dir: str = field(default_factory=lambda: os.path.join(SCRIPT_DIR, "output"))

    # Model architecture (component encoder — shared across all precursor types)
    node_feature_dim: int = LINKER_ATOM_FEATURE_DIM
    hidden_dim: int = 128
    num_conv_layers: int = 3
    num_edge_types: int = NUM_EDGE_TYPES
    dropout: float = 0.2

    # Reaction-level combiner. Note: the encoder's readout width is always
    # hidden_dim * 3 (triple-pool), derived inside ReactionTrustGNN itself,
    # not a separate field here — see model.py.
    predict_hidden_feats: int = 256
    # temperature(value+missing-flag) + time(value+missing-flag) + solvent one-hot(top-N + other bucket)
    n_scalar_feats: int = 4 + TOP_N_SOLVENTS + 1

    # Training
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 300
    patience: int = 25
    warmup_epochs: int = 10

    # GNAN-style auxiliary loss weights (reused from the published GNAN
    # objective: near-zero mean per component type, decorrelation between
    # component types, variance-maximization weighted by label deviation)
    loss_nll_weight: float = 0.1
    loss_alpha: float = 1.0
    loss_beta: float = 0.01
    loss_gamma: float = 0.01

    # CV / ensemble
    n_repeats: int = 3
    n_folds: int = 5

    device: str = field(default_factory=lambda: _detect_device())

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)


def _detect_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


SEARCH_SPACE = {
    'hidden_dim': [128, 256],
    'num_conv_layers': (2, 4),
    'dropout': (0.05, 0.3),
    'learning_rate': (3e-4, 5e-3),
    'weight_decay': (1e-6, 1e-3),
    'batch_size': [32],
}


def get_config() -> Configuration:
    return Configuration()
