"""Shared component encoder and additive reaction-level combiner.

A relational graph convolutional encoder with donor-aware pooling is applied,
with shared weights, to every precursor component and to the product. The
combiner follows the additive decomposition of the graph neural additive
network (Kwon et al., 2025): predicted yield is a sum of per-slot
contributions, each computed from a slot embedding relative to a reaction
context. Absent slots contribute zero to the prediction and the loss.
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_mean_pool
from torch_geometric.data import Data, Batch

from config import COMPONENT_SLOTS


class ComponentEncoder(nn.Module):
    """Shared RGCN encoder: input projection, relational convolutions with layer
    normalisation and residual connections, then donor-aware triple pooling."""

    def __init__(self, node_feature_dim: int = 120, hidden_dim: int = 128,
                 num_conv_layers: int = 3, num_edge_types: int = 6, dropout: float = 0.2):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
        )
        self.convs = nn.ModuleList([
            RGCNConv(hidden_dim, hidden_dim, num_relations=num_edge_types, aggr='mean')
            for _ in range(num_conv_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_conv_layers)])
        self.dropout = nn.Dropout(dropout)

    def _role_pool(self, x, batch, roles, role_id, batch_size):
        mask = (roles == role_id)
        if mask.any():
            masked_x = x[mask]
            masked_batch = batch[mask]
            pool = torch.zeros(batch_size, self.hidden_dim, device=x.device)
            pool.scatter_add_(0, masked_batch.unsqueeze(1).expand_as(masked_x), masked_x)
            counts = torch.zeros(batch_size, device=x.device)
            counts.scatter_add_(0, masked_batch, torch.ones_like(masked_batch, dtype=torch.float))
            counts = counts.clamp(min=1).unsqueeze(1)
            pool = pool / counts
        else:
            pool = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        return pool

    def encode(self, data: Data) -> torch.Tensor:
        """Returns graph_repr, shape [batch_size, hidden_dim * 3]."""
        x = self.input_proj(data.x)
        edge_index, edge_type, batch = data.edge_index, data.edge_type, data.batch

        for conv, norm in zip(self.convs, self.norms):
            x_res = x
            x = conv(x, edge_index, edge_type)
            x = norm(x)
            x = F.relu(x)
            x = self.dropout(x)
            x = x + x_res

        batch_size = batch.max().item() + 1
        if hasattr(data, 'node_roles') and data.node_roles is not None:
            roles = data.node_roles
            metal_pool = self._role_pool(x, batch, roles, 1, batch_size)
            donor_pool = self._role_pool(x, batch, roles, 2, batch_size)
            ligand_pool = self._role_pool(x, batch, roles, 0, batch_size)
        else:
            pool = global_mean_pool(x, batch)
            metal_pool = donor_pool = ligand_pool = pool

        return torch.cat([metal_pool, donor_pool, ligand_pool], dim=1)

    def forward(self, data: Data) -> torch.Tensor:
        return self.encode(data)


class ReactionTrustGNN(nn.Module):
    """Reaction-level additive combiner over a shared ComponentEncoder.

    yield_std_units = sum_j( slot_mask_j * contribution_j )
    variance_std_units = sum_j( slot_mask_j * exp(logvar_j) )

    Targets are standardized (zero mean, unit std, statistics from the
    training pool only — see build_data.py) before training; callers
    de-standardize predictions using data/split/yield_stats.json.
    """

    def __init__(self, node_feature_dim: int = 120, hidden_dim: int = 128,
                 num_conv_layers: int = 3, num_edge_types: int = 6, dropout: float = 0.2,
                 n_scalar_feats: int = 17, predict_hidden_feats: int = 256):
        super().__init__()

        # Derived, not a separate constructor argument: ComponentEncoder's
        # triple-pool always outputs hidden_dim * 3, so accepting readout_feats
        # independently would let a caller pass a value inconsistent with
        # hidden_dim and get a shape-mismatch crash deep in context_proj.
        readout_feats = hidden_dim * 3
        self.readout_feats = readout_feats
        self.n_slots = len(COMPONENT_SLOTS)

        self.encoder = ComponentEncoder(node_feature_dim, hidden_dim, num_conv_layers,
                                         num_edge_types, dropout)

        # Reaction-context embedding: product + masked-mean of slot embeddings + scalar conditions.
        self.context_proj = nn.Sequential(
            nn.Linear(readout_feats * 2 + n_scalar_feats, readout_feats), nn.PReLU(),
        )

        # Shared prediction head: (component_embed - context_embed, slot-type one-hot) -> (contribution, logvar)
        self.predict = nn.Sequential(
            nn.Linear(readout_feats + self.n_slots, predict_hidden_feats), nn.PReLU(), nn.Dropout(dropout),
            nn.Linear(predict_hidden_feats, predict_hidden_feats), nn.PReLU(), nn.Dropout(dropout),
            nn.Linear(predict_hidden_feats, 2),
        )

        # Fixed one-hot slot-type indicators (registered as a buffer so they move with .to(device)).
        self.register_buffer('slot_eye', torch.eye(self.n_slots))

    def _encode_context(self, slot_batches: List[Batch], slot_mask: torch.Tensor,
                         product_batch: Batch, scalars: torch.Tensor):
        """Shared by forward() and embed(): everything up to and including
        the reaction-context embedding, before the per-slot predict head
        runs. Returns (slot_embeds, context_embed) so forward() can go on to
        compute contributions and embed() can stop here — the context
        embedding already fuses product + all present precursors + scalar
        conditions into one fixed-width reaction-level vector, exactly the
        "whole reaction, not one component" representation an applicability-
        domain distance needs."""
        batch_size = slot_mask.shape[0]

        slot_embeds = torch.stack(
            [self.encoder.encode(sb) for sb in slot_batches], dim=0
        )  # [n_slots, batch_size, readout_feats]
        product_embed = self.encoder.encode(product_batch)  # [batch_size, readout_feats]

        mask_t = slot_mask.t().unsqueeze(-1)  # [n_slots, batch_size, 1]
        masked_sum = (slot_embeds * mask_t).sum(dim=0)
        present_counts = slot_mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # [batch_size, 1]
        context_slots = masked_sum / present_counts

        context_embed = self.context_proj(
            torch.cat([product_embed, context_slots, scalars], dim=-1)
        )  # [batch_size, readout_feats]

        return slot_embeds, context_embed

    def forward(self, slot_batches: List[Batch], slot_mask: torch.Tensor,
                product_batch: Batch, scalars: torch.Tensor):
        """
        slot_batches: list (len n_slots) of Batch, each with batch_size graphs.
        slot_mask: [batch_size, n_slots]
        product_batch: Batch of batch_size product graphs.
        scalars: [batch_size, n_scalar_feats]

        Returns: pred [batch_size], var [batch_size], per_slot_contrib [batch_size, n_slots]
        """
        batch_size = slot_mask.shape[0]
        slot_embeds, context_embed = self._encode_context(slot_batches, slot_mask, product_batch, scalars)
        context_embed_rep = context_embed.unsqueeze(0).expand(self.n_slots, -1, -1)

        diff = slot_embeds - context_embed_rep  # [n_slots, batch_size, readout_feats]
        slot_type = self.slot_eye.unsqueeze(1).expand(-1, batch_size, -1)  # [n_slots, batch_size, n_slots]

        out = self.predict(torch.cat([diff, slot_type], dim=-1))  # [n_slots, batch_size, 2]
        out = out.permute(1, 0, 2)  # [batch_size, n_slots, 2]

        contrib = out[:, :, 0] * slot_mask       # zero out absent slots
        logvar = out[:, :, 1]
        var_per_slot = torch.exp(logvar) * slot_mask

        pred = contrib.sum(dim=1)
        var = var_per_slot.sum(dim=1).clamp(min=1e-8)

        return pred, var, contrib

    @torch.no_grad()
    def embed(self, slot_batches: List[Batch], slot_mask: torch.Tensor,
               product_batch: Batch, scalars: torch.Tensor) -> torch.Tensor:
        """Reaction-level context embedding, the same one forward() uses. Used for
        applicability-domain distances.
        
        Returns shape [batch_size, hidden_dim * 3]."""
        _, context_embed = self._encode_context(slot_batches, slot_mask, product_batch, scalars)
        return context_embed

    @torch.no_grad()
    def embed_catalyst_only(self, catalyst_batch: Batch) -> torch.Tensor:
        """Embedding of the catalyst/ligand slot alone, without reaction context. It
        needs its own applicability-domain reference.
        
        Returns shape [batch_size, hidden_dim * 3]."""
        return self.encoder.encode(catalyst_batch)


def create_model(node_feature_dim=120, hidden_dim=128, num_conv_layers=3,
                  num_edge_types=6, dropout=0.2,
                  n_scalar_feats=17, predict_hidden_feats=256) -> ReactionTrustGNN:
    return ReactionTrustGNN(
        node_feature_dim=node_feature_dim, hidden_dim=hidden_dim,
        num_conv_layers=num_conv_layers, num_edge_types=num_edge_types, dropout=dropout,
        n_scalar_feats=n_scalar_feats, predict_hidden_feats=predict_hidden_feats,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
