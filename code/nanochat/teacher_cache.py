"""
Saved teacher guesses (sampled sparse logits; Anshumann et al. 2025, "Sparse Logit Sampling").

For each position, draw n_draws tokens from the teacher (ensemble mean) distribution with replacement and keep
the distinct tokens with their counts: the target q = count / n_draws is an unbiased estimate of the teacher's
distribution, so the student's gradient is right in expectation (top-k caching is biased). Stored per position:
k token ids (uint16; vocab 32,768 fits) and k counts (uint8), 3 bytes per kept token; unused slots have count 0.

The student loss is GPT.forward(..., teacher_sparse=(ids, q)). Plan arms (docs/folio_review/agreed_plan.md, test E):
one fixed cache; two caches alternated by pass; 16 kept and 8 drawn from them each pass.
"""
import numpy as np
import torch


@torch.no_grad()
def sample_sparse(logits, k=16, n_draws=32, generator=None, chunk=4096):
    """logits (N, V) (any scale: softmax is taken) -> ids (N, k) int64, q (N, k) float32 summing to 1 per row."""
    N, V = logits.shape
    ids_out = torch.zeros(N, k, dtype=torch.int64)
    q_out = torch.zeros(N, k, dtype=torch.float32)
    for a in range(0, N, chunk):
        p = torch.softmax(logits[a:a + chunk].float(), dim=-1).cpu()
        draws = torch.multinomial(p, n_draws, replacement=True, generator=generator)  # (n, n_draws)
        counts = torch.zeros_like(p).scatter_add_(1, draws, torch.ones_like(draws, dtype=p.dtype))
        c, i = counts.topk(k, dim=-1)  # more than k distinct tokens: keep the k most drawn
        ids_out[a:a + chunk] = i
        q_out[a:a + chunk] = c / c.sum(-1, keepdim=True).clamp(min=1)
    q_out[q_out == 0] = 0.0
    return ids_out, q_out


def pack(ids, q, n_draws):
    """-> (uint16 ids, uint8 counts) numpy arrays, 3 bytes per kept token."""
    counts = torch.round(q * n_draws).clamp(0, 255).to(torch.uint8)
    return ids.to(torch.int32).numpy().astype(np.uint16), counts.numpy()


def unpack(ids_u16, counts_u8, device="cpu"):
    """-> ids int64, q float32 (renormalised counts) on device."""
    ids = torch.from_numpy(ids_u16.astype(np.int64)).to(device)
    c = torch.from_numpy(counts_u8.astype(np.float32)).to(device)
    return ids, c / c.sum(-1, keepdim=True).clamp(min=1)


def subsample(ids, q, n_draws, generator=None):
    """Draw n_draws tokens from a stored sparse target (the "16 kept, 8 drawn each pass" arm): a fresh unbiased target."""
    flat = q.view(-1, q.size(-1))
    d = torch.multinomial(flat.clamp(min=0) + (flat.sum(-1, keepdim=True) == 0).float(), n_draws, replacement=True, generator=generator)
    c = torch.zeros_like(flat).scatter_add_(1, d, torch.ones_like(d, dtype=flat.dtype))
    return ids, (c / n_draws).view_as(q)
