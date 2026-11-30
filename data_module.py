"""
data_module.py - Dataset and collation for multi-component reaction graphs.

Each stored record (see build_data.py) is a dict with a fixed-length list
of per-slot PyG Data objects (config.COMPONENT_SLOTS order), a slot_mask,
a product graph, scalar reaction-condition features, and a yield label.
collate_reactions batches a list of such records the same way GNAN's
collate_reaction_graphs batches DGL graphs (dgl.batch per precursor
position) — here with torch_geometric.data.Batch per slot position instead.
"""

import os
from typing import List

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

from config import COMPONENT_SLOTS


class ReactionDataset(Dataset):
    def __init__(self, records: List[dict]):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


def load_records(path: str) -> List[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found — run build_data.py first.")
    return torch.load(path, weights_only=False)


def collate_reactions(batch: List[dict]):
    """
    Returns:
        slot_batches: list of Batch, one per COMPONENT_SLOTS entry, each a
            batched graph over the whole minibatch (batch_size components).
        slot_mask: FloatTensor [batch_size, n_slots] — 1.0 where that slot
            was genuinely present in that reaction, 0.0 where it was
            padded with a placeholder graph.
        product_batch: Batch of product graphs.
        scalars: FloatTensor [batch_size, n_scalar_feats].
        y: FloatTensor [batch_size].
    """
    n_slots = len(COMPONENT_SLOTS)
    slot_batches = []
    for slot_idx in range(n_slots):
        graphs = [rec['slots'][slot_idx] for rec in batch]
        slot_batches.append(Batch.from_data_list(graphs))

    slot_mask = torch.stack([rec['slot_mask'] for rec in batch], dim=0)
    product_batch = Batch.from_data_list([rec['product'] for rec in batch])
    scalars = torch.stack([rec['scalars'] for rec in batch], dim=0)
    y = torch.tensor([rec['y'] for rec in batch], dtype=torch.float32)

    return slot_batches, slot_mask, product_batch, scalars, y
