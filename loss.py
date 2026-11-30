"""
loss.py - Training objective for ReactionTrustGNN.

Adapted from GNAN's published learning objective (Kwon et al. 2025, eq. 9):
a primary hybrid MSE/NLL loss on the summed prediction, plus three soft
constraints on the per-slot contributions (near-zero mean per slot type,
decorrelation between slot types, variance amplification weighted by label
deviation).

One necessary adaptation: GNAN's benchmark datasets have every component
slot populated in every reaction (a fixed shape across the whole dataset),
so its auxiliary terms are computed directly over the raw per-slot output.
Here, slot_mask marks many entries as structurally absent (forced to
exactly zero, see model.py), and including those in a "mean near zero"
or "variance" computation would trivially satisfy the constraint without
saying anything about the genuinely present contributions. The three
auxiliary terms below are therefore computed over masked (present-only)
entries per slot type, skipping a slot type in a given batch if fewer than
two reactions in it actually populate that slot.
"""

import torch


def hybrid_loss(pred: torch.Tensor, var: torch.Tensor, labels: torch.Tensor,
                 nll_weight: float = 0.1) -> torch.Tensor:
    """MSE + weighted negative-log-likelihood, matching GNAN's training loss."""
    mse = (pred - labels) ** 2
    logvar = torch.log(var + 1e-10)
    nll = mse * torch.exp(-logvar) + logvar
    return (1 - nll_weight) * mse.mean() + nll_weight * nll.mean()


def auxiliary_losses(contrib: torch.Tensor, slot_mask: torch.Tensor, labels: torch.Tensor,
                      alpha: float = 1.0, beta: float = 0.01, gamma: float = 0.01):
    """
    contrib: [batch, n_slots] per-slot contributions (already zeroed at
        absent slots by the model).
    slot_mask: [batch, n_slots]
    labels: [batch] standardized yield.

    Returns (loss_a, loss_b, loss_c) as in GNAN eq. 9, computed over
    present entries only.
    """
    n_slots = contrib.shape[1]
    device = contrib.device

    # --- loss_a: mean contribution per slot type should be ~0 across
    # reactions where that slot is actually present.
    loss_a = torch.tensor(0.0, device=device)
    col_means = []
    for j in range(n_slots):
        present = slot_mask[:, j] > 0.5
        if present.sum() >= 2:
            col_mean = contrib[present, j].mean()
            loss_a = loss_a + col_mean.square()
            col_means.append(contrib[present, j])
        else:
            col_means.append(None)

    # --- loss_b: decorrelation between slot types, computed on reactions
    # where BOTH slot types are present (pairwise), skipped if too few.
    loss_b = torch.tensor(0.0, device=device)
    for j in range(n_slots):
        for k in range(j + 1, n_slots):
            both_present = (slot_mask[:, j] > 0.5) & (slot_mask[:, k] > 0.5)
            if both_present.sum() >= 3:
                xj = contrib[both_present, j]
                xk = contrib[both_present, k]
                if xj.std() > 1e-8 and xk.std() > 1e-8:
                    corr = torch.corrcoef(torch.stack([xj, xk]))[0, 1]
                    loss_b = loss_b + corr.square()

    # --- loss_c: amplify contribution variance within a reaction, weighted
    # by how far its label sits from the training mean (0 in standardized
    # units), over present slots only.
    loss_c_terms = []
    for i in range(contrib.shape[0]):
        present = slot_mask[i] > 0.5
        n_present = present.sum()
        if n_present >= 2:
            x = contrib[i, present]
            var_x = x.var(unbiased=False)
            if var_x > 1e-8:
                loss_c_terms.append((labels[i] ** 2) * (x ** 2).sum() / var_x)
    loss_c = torch.stack(loss_c_terms).mean() if loss_c_terms else torch.tensor(0.0, device=device)

    return loss_a, loss_b, loss_c


def total_loss(pred, var, contrib, slot_mask, labels,
                nll_weight=0.1, alpha=1.0, beta=0.01, gamma=0.01):
    main = hybrid_loss(pred, var, labels, nll_weight)
    loss_a, loss_b, loss_c = auxiliary_losses(contrib, slot_mask, labels, alpha, beta, gamma)
    return main + alpha * loss_a + beta * loss_b + gamma * loss_c


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.mean(torch.abs(pred - target)).item()
