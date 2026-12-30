"""
A number of functions that help with evaluating a base model.
"""
import math
import torch
import torch.distributed as dist

@torch.no_grad()
def evaluate_bpb(model, batches, steps, token_bytes):
    """
    Instead of the naive 'mean loss', this function returns the bits per byte (bpb),
    which is a tokenization vocab size-independent metric, meaning you are still comparing
    apples:apples if you change the vocab size. The way this works is that instead of just
    calculating the average loss as usual, you calculate the sum loss, and independently
    also the sum bytes (of all the target tokens), and divide. This normalizes the loss by
    the number of bytes that the target tokens represent.

    The added complexity is so that:
    1) All "normal" tokens are normalized by the length of the token in bytes
    2) No special tokens (e.g. <|bos|>) are included in the metric - they are masked out.
    3) No actively masked tokens (using ignore_index of e.g. -1) are included in the metric.

    In addition to evaluate_loss, we need the token_bytes tensor:
    It is a 1D tensor of shape (vocab_size,), indicating the number of bytes for
    each token id, or 0 if the token is to not be counted (e.g. special tokens).
    """
    # record the losses
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    for _ in range(steps):
        x, y = next(batch_iter)
        loss2d = model(x, y, loss_reduction='none') # (B, T)
        loss2d = loss2d.view(-1) # flatten
        y = y.view(-1) # flatten
        if (y.int() < 0).any(): # mps does not currently have kernel for < 0 for int64, only int32
            # slightly more complex code path if some target tokens are ignore_index (e.g. -1)
            # any target token < 0 is to be ignored: do NOT index token_bytes with negatives
            valid = y >= 0
            y_safe = torch.where(valid, y, torch.zeros_like(y))
            # map valid targets to their byte length; ignored targets contribute 0 bytes
            num_bytes2d = torch.where(
                valid,
                token_bytes[y_safe],
                torch.zeros_like(y, dtype=token_bytes.dtype)
            )
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
        else:
            # fast path: no ignored targets, safe to index directly
            num_bytes2d = token_bytes[y]
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
    # sum reduce across all ranks
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    # move both to cpu, calculate bpb and return
    total_nats = total_nats.item()
    total_bytes = total_bytes.item()
    if total_bytes == 0:
        return float('inf')
    bpb = total_nats / (math.log(2) * total_bytes)
    return bpb

# -----------------------------------------------------------------------------
# n1650: held-out loss per source label

@torch.no_grad()
def evaluate_sources(model, eval_sets, B, rank, world, device, token_bytes=None, no_target_ids=None):
    """
    eval_sets: {name: (rows (N, T+1) int64 numpy, valid lengths (N,))} from dataloader.build_eval_rows.
    Rows are split round-robin over ranks and run in batches of exactly B rows (padding rows are fully
    masked), so the compiled model sees one shape. Returns {name: {"loss": nats/token, "bpb": bits/byte, "tokens": n}}.
    The <|bos|> and label tokens are never targets that count (the first target is the first text token).
    """
    from nanochat.dataloader import rows_to_xy
    import numpy as np
    out = {}
    for name, (rows, valid) in eval_sets.items():
        mine = np.arange(rank, len(rows), world)
        nb = -(-len(rows) // (B * world))  # same number of batches on every rank
        tot = torch.zeros(3, dtype=torch.float64, device=device)  # nats, tokens, bytes
        for b in range(nb):
            idx = mine[b * B:(b + 1) * B]
            r = np.full((B, rows.shape[1]), rows[0, 0], dtype=np.int64)
            v = np.zeros(B, dtype=np.int64)
            r[:len(idx)] = rows[idx]; v[:len(idx)] = valid[idx]
            x, y = rows_to_xy(r, v, device, no_target_ids)
            y[:, 0] = -1  # target of <|bos|> is a label or tag token: not a text prediction
            loss = model(x, y, loss_reduction='none').view(-1)
            yf = y.view(-1)
            ok = yf >= 0
            tot[0] += loss[ok].double().sum()
            tot[1] += ok.sum()
            if token_bytes is not None:
                tot[2] += token_bytes[yf[ok]].double().sum()
        if world > 1:
            dist.all_reduce(tot, op=dist.ReduceOp.SUM)
        nats, ntok, nbytes = tot.tolist()
        out[name] = {"loss": nats / max(1, ntok), "bpb": nats / (math.log(2) * nbytes) if nbytes else float("nan"), "tokens": int(ntok)}
    return out

@torch.no_grad()
def evaluate_xy(model, X, Y, B, rank, world, device):
    """Mean loss over all targets >= 0 of fixed (N, T) input/target arrays, rows split over ranks, batches of B."""
    import numpy as np
    tot = torch.zeros(2, dtype=torch.float64, device=device)
    mine = np.arange(rank, len(X), world)
    nb = -(-len(X) // (B * world))
    for b in range(nb):
        idx = mine[b * B:(b + 1) * B]
        x = np.zeros((B, X.shape[1]), dtype=np.int64); y = np.full((B, X.shape[1]), -1, dtype=np.int64)
        x[:len(idx)] = X[idx]; y[:len(idx)] = Y[idx]
        xt, yt = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        loss = model(xt, yt, loss_reduction='none').view(-1)
        ok = yt.view(-1) >= 0
        tot[0] += loss[ok].double().sum(); tot[1] += ok.sum()
    if world > 1:
        dist.all_reduce(tot, op=dist.ReduceOp.SUM)
    return tot[0].item() / max(1.0, tot[1].item())
