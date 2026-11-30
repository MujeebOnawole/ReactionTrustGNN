"""Training loop for the original coupling study, with a warmup-cosine learning
rate schedule and the masked multi-slot loss in loss.py.
"""

import time
import logging

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

from loss import total_loss, compute_mae

logger = logging.getLogger(__name__)


def train_fold(model, train_loader, val_loader, device, yield_mean, yield_std,
                learning_rate=1e-3, weight_decay=1e-5, max_epochs=300, patience=25,
                warmup_epochs=10, nll_weight=0.1, alpha=1.0, beta=0.01, gamma=0.01,
                log_every=20):
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    steps_per_epoch = max(1, len(train_loader))
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = max_epochs * steps_per_epoch
    scheduler_1 = LinearLR(optimizer, start_factor=1e-2, end_factor=1.0, total_iters=warmup_steps)
    scheduler_2 = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=1e-5)
    scheduler = SequentialLR(optimizer, [scheduler_1, scheduler_2], [warmup_steps])

    best_val_mae = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(max_epochs):
        model.train()
        start = time.time()
        epoch_loss = 0.0
        n_batches = 0

        for slot_batches, slot_mask, product_batch, scalars, y in train_loader:
            slot_batches = [sb.to(device) for sb in slot_batches]
            slot_mask = slot_mask.to(device)
            product_batch = product_batch.to(device)
            scalars = scalars.to(device)
            y = y.to(device)

            labels = (y - yield_mean) / yield_std

            pred, var, contrib = model(slot_batches, slot_mask, product_batch, scalars)
            loss = total_loss(pred, var, contrib, slot_mask, labels, nll_weight, alpha, beta, gamma)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            n_batches += 1

        epoch_loss /= max(n_batches, 1)

        if val_loader is not None:
            val_mae = evaluate_mae(model, val_loader, device, yield_mean, yield_std)

            if (epoch + 1) % log_every == 0:
                logger.info(f"  Epoch {epoch+1:3d} | train loss {epoch_loss:.4f} | "
                            f"val MAE {val_mae:.3f} | {(time.time()-start)/60:.2f} min")

            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    logger.info(f"  Early stopping at epoch {epoch+1}")
                    break

    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        best_val_mae = evaluate_mae(model, val_loader, device, yield_mean, yield_std) \
            if val_loader is not None else float('nan')

    return best_val_mae, best_state


@torch.no_grad()
def evaluate_mae(model, loader, device, yield_mean, yield_std):
    model.eval()
    preds, targets = [], []
    for slot_batches, slot_mask, product_batch, scalars, y in loader:
        slot_batches = [sb.to(device) for sb in slot_batches]
        slot_mask = slot_mask.to(device)
        product_batch = product_batch.to(device)
        scalars = scalars.to(device)

        pred_std, _, _ = model(slot_batches, slot_mask, product_batch, scalars)
        pred = pred_std.cpu() * yield_std + yield_mean

        preds.append(pred)
        targets.append(y)

    preds = torch.cat(preds)
    targets = torch.cat(targets)
    return compute_mae(preds, targets)
