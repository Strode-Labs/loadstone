"""
n1650 data loader: multi-epoch, weighted mixture of sources, exactly resumable.

Upstream nanochat read a huge web corpus once, tokenizing on the fly, and BOS-aligned rows by cropping
documents (it threw away ~35% of tokens). We have ~1.6B tokens and read them ~4 times, so nothing is thrown
away and each pass is cut and shuffled differently:

- Each source (eebo, doom, kjv, ...) is a list of documents in the token cache (nanochat/tokcache.py).
- At the start of every pass over a source, every document is cut into pieces of at most T-1 tokens
  (T = sequence length) at a random phase, so the cut points move from pass to pass, and the pieces are
  shuffled. The random numbers depend only on (seed, source, pass), so a pass can be rebuilt on resume.
- Every piece is written into a row as <|bos|><label> + piece tokens. Rows are T+1 tokens and are packed
  with no gaps: a piece that does not fit is split, and its tail starts the next row (again behind
  <|bos|><label>). Only if fewer than 8 slots remain is the row padded (targets masked with -1).
- n1650 1600s man: documents with tags (TokenSource.tags) get <|bos|> + their tags instead of <|bos|><label>,
  on every piece, each tag dropped with probability tag_drop (drawn per piece per pass, so resumable).
  Rows also return a loss mask: targets that are a tag or label token are not trained (MeCo-style).
  Sources named chat* (Tier 1 exchanges) are never split across rows: a piece that does not fit ends the row.
- Which source the next piece comes from is drawn with probability proportional to
  weight / mean piece length, so the weights are shares of TOKENS read, not of pieces.
- All ranks generate the same global stream and take their own slice, so the state is the same on every
  rank, does not depend on the number of GPUs, and resume is exact (state = per-source pass and cursor,
  the carried tail, and the picker's random state).
"""

import numpy as np
import torch

MIN_HEAD = 8 # never start a piece in the last <8 slots of a row; pad those instead

def parse_weights(spec):
    """'eebo=0.74,doom=0.14,kjv=0.03' -> dict. Empty -> {} (= natural token proportions)."""
    out = {}
    for part in filter(None, (spec or "").split(",")):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out

class MixtureLoader:

    def __init__(self, sources, label_ids, bos_id, seq_len, weights=None, seed=1650, log=print, tag_drop=0.15):
        """
        sources: {name: TokenSource} (train split of the token cache)
        label_ids: {name: token id of <name>}
        weights: {name: token share}; empty/None = proportional to each source's size. Sources not named get 0.
        """
        self.sources = {n: s for n, s in sources.items() if s.n_tokens > 0}
        self.names = sorted(self.sources)
        self.src_index = {n: i for i, n in enumerate(self.names)}
        self.label_ids = label_ids
        self.bos_id = bos_id
        self.R = seq_len + 1             # row length (inputs + 1 for the shifted targets)
        self.tag_drop = float(tag_drop)
        self.max_head = 1 + max([1] + [s.tags.shape[1] for s in self.sources.values() if s.tags is not None])
        self.C = self.R - self.max_head  # most content tokens a piece can carry behind its header
        self.seed = seed
        self.log = log
        self._pieces = {}                # name -> (epoch, starts, ends) for the current pass
        self.state = {
            "src": {n: {"epoch": 0, "cursor": 0} for n in self.names},
            "carry": None,               # (name, start, end) tail of a split piece, goes first into the next row
            "picker": np.random.Generator(np.random.PCG64([seed, 7])).bit_generator.state,
            "rows": 0, "tokens": 0,      # rows emitted, real (non-pad) tokens emitted
        }
        self._picker = np.random.Generator(np.random.PCG64())
        self._picker.bit_generator.state = self.state["picker"]
        # mean piece length per source (from pass 0) turns token shares into piece probabilities
        self.mean_piece = {n: max(1.0, (lambda st, en, _h: float((en - st).mean()))(*self._build(n, 0))) for n in self.names}
        self.set_weights(weights)

    # ---- mixture
    def set_weights(self, weights):
        weights = dict(weights or {})
        if not weights:
            weights = {n: float(self.sources[n].n_tokens) for n in self.names}
        unknown = [n for n in weights if n not in self.src_index]
        if unknown:
            self.log(f"WARNING: weights for sources not in the cache are ignored: {unknown}")
        zero = [n for n in self.names if weights.get(n, 0) <= 0]
        w = np.array([max(0.0, weights.get(n, 0.0)) for n in self.names])
        assert w.sum() > 0, "all source weights are zero"
        self.token_share = {n: float(x) for n, x in zip(self.names, w / w.sum())}
        p = w / np.array([self.mean_piece[n] for n in self.names])
        self.probs = p / p.sum()
        if zero and getattr(self, "_warned_zero", None) != tuple(zero):
            self._warned_zero = tuple(zero)
            self.log(f"NOTE: these sources get weight 0 (not read): {zero}")

    # ---- one pass over one source: random cut phase per document, shuffled
    def _build(self, name, epoch):
        src = self.sources[name]
        rng = np.random.default_rng([self.seed, self.src_index[name], epoch])
        offs = src.offsets
        L = np.diff(offs)
        C = self.C
        phase = rng.integers(0, C, size=len(L))
        p = np.where(L > C, phase, 0)                    # short docs: one piece, no cut
        m = -(-(L - p) // C)                             # pieces after the first cut
        cnt = m + (p > 0)
        doc = np.repeat(np.arange(len(L)), cnt)
        first = np.cumsum(cnt) - cnt
        k = np.arange(cnt.sum()) - first[doc]
        hasp = (p > 0)[doc]
        rel = np.where(hasp, np.where(k == 0, 0, p[doc] + (k - 1) * C), k * C)
        starts = offs[doc] + rel
        lens = np.where(hasp & (k == 0), p[doc], C)
        ends = np.minimum(starts + lens, offs[doc + 1])
        perm = rng.permutation(len(starts))
        starts, ends, doc = starts[perm], ends[perm], doc[perm]
        if src.tags is not None:   # per piece: which tags survive this pass (same rng stream, after the shuffle)
            keepmask = rng.random((len(starts), src.tags.shape[1])) >= self.tag_drop
            heads = np.where(keepmask, src.tags[doc], -1).astype(np.int32)
        else:
            heads = None
        return starts, ends, heads

    def _next_piece(self, name):
        st = self.state["src"][name]
        cached = self._pieces.get(name)
        if cached is None or cached[0] != st["epoch"]:
            self._pieces[name] = cached = (st["epoch"], *self._build(name, st["epoch"]))
        _, starts, ends, heads = cached
        if st["cursor"] >= len(starts):                  # pass finished: next pass, new cuts, new order
            st["epoch"] += 1; st["cursor"] = 0
            self._pieces[name] = cached = (st["epoch"], *self._build(name, st["epoch"]))
            _, starts, ends, heads = cached
        i = st["cursor"]; st["cursor"] += 1
        return int(starts[i]), int(ends[i]), self._header(name, heads, i)

    def _header(self, name, heads, i):
        if heads is None:
            return [self.bos_id, self.label_ids[name]]
        return [self.bos_id] + [int(t) for t in heads[i] if t >= 0]

    # ---- rows
    def next_rows(self, n):
        """n packed rows: (tokens int64 (n, T+1), valid lengths int64 (n,))."""
        rows = np.full((n, self.R), self.bos_id, dtype=np.int64)
        valid = np.full(n, self.R, dtype=np.int64)
        for r in range(n):
            pos = 0
            while pos < self.R:
                remaining = self.R - pos
                if remaining < MIN_HEAD:
                    valid[r] = pos
                    break
                if self.state["carry"] is not None:
                    name, s, e, head = self.state["carry"]; self.state["carry"] = None
                    head = list(head)
                else:
                    name = self.names[int(self._picker.choice(len(self.names), p=self.probs))]
                    s, e, head = self._next_piece(name)
                H = len(head)
                room = remaining - H
                if e - s > room:
                    if name.startswith("chat") and pos > 0:   # exchanges are not split: pad, whole piece next row
                        self.state["carry"] = (name, s, e, tuple(head))
                        valid[r] = pos
                        break
                    self.state["carry"] = (name, s + room, e, tuple(head))   # split: tail first in the next row
                    e = s + room
                src = self.sources[name]
                rows[r, pos:pos + H] = head
                rows[r, pos + H:pos + H + (e - s)] = src.tokens[s:e]
                pos += H + (e - s)
        self.state["rows"] += n
        self.state["tokens"] += int(valid.sum())
        return rows, valid

    # ---- state
    def state_dict(self):
        self.state["picker"] = self._picker.bit_generator.state
        return {
            "src": {n: dict(v) for n, v in self.state["src"].items()},
            "carry": None if self.state["carry"] is None else [*self.state["carry"][:3], list(self.state["carry"][3])],
            "picker": self.state["picker"],
            "rows": self.state["rows"], "tokens": self.state["tokens"], "seed": self.seed,
        }

    def load_state_dict(self, sd):
        assert sd["seed"] == self.seed, f"loader seed changed ({sd['seed']} -> {self.seed})"
        for n in self.names:
            if n not in sd["src"]:
                self.log(f"WARNING: source {n} is new since the checkpoint, starting it at pass 0")
        self.state["src"] = {n: dict(sd["src"].get(n, {"epoch": 0, "cursor": 0})) for n in self.names}
        self.state["carry"] = None if sd["carry"] is None else (*sd["carry"][:3], tuple(sd["carry"][3])) if len(sd["carry"]) == 4 else None
        if self.state["carry"] is not None and (self.state["carry"][0] not in self.src_index or len(self.state["carry"]) != 4):
            self.state["carry"] = None
        self.state["rows"], self.state["tokens"] = sd["rows"], sd["tokens"]
        self._picker.bit_generator.state = sd["picker"]
        self._pieces = {}

    def passes(self):
        """Fractional passes read so far, per source."""
        out = {}
        for n in self.names:
            st = self.state["src"][n]
            cached = self._pieces.get(n)
            if cached is None or cached[0] != st["epoch"]:
                self._pieces[n] = cached = (st["epoch"], *self._build(n, st["epoch"]))
            out[n] = st["epoch"] + st["cursor"] / max(1, len(cached[1]))
        return out

def rows_to_xy(rows, valid, device, no_target_ids=None):
    """(B, T+1) rows -> inputs (B, T), targets (B, T) with padding targets set to -1.
    no_target_ids: token ids (tags, labels) that are never trained as targets; those targets are set to -1."""
    t = torch.from_numpy(rows)
    x = t[:, :-1]
    y = t[:, 1:].clone()
    T = y.size(1)
    pad = torch.arange(T).unsqueeze(0) >= (torch.from_numpy(valid) - 1).unsqueeze(1)
    y[pad] = -1
    if no_target_ids is not None and len(no_target_ids):
        y[torch.isin(y, torch.as_tensor(list(no_target_ids), dtype=y.dtype))] = -1
    use_cuda = (torch.device(device).type == "cuda")   # tpu/cpu: plain copy (TorchTPU copies asynchronously anyway)
    if use_cuda:
        x = x.pin_memory(); y = y.pin_memory()
    return x.to(device, non_blocking=use_cuda), y.to(device, non_blocking=use_cuda)

def distributed_batches(loader, B, rank, world, device, before_next=None, no_target_ids=None):
    """
    Infinite iterator of this rank's (x, y, state_before). state_before is the loader state from just
    BEFORE this batch was made: saving it with a checkpoint makes the resumed run start with this batch.
    before_next(loader) is called before each batch (e.g. to switch the mixture late in training).
    """
    while True:
        if before_next is not None:
            before_next(loader)
        state_before = loader.state_dict()
        rows, valid = loader.next_rows(B * world)
        sl = slice(rank * B, (rank + 1) * B)
        x, y = rows_to_xy(rows[sl], valid[sl], device, no_target_ids)
        yield x, y, state_before

def build_eval_rows(source, label_id, bos_id, seq_len, max_tokens, doc_parity=None):
    """
    Fixed held-out rows for one source: its documents in order, cut into pieces, one piece per row behind
    <|bos|><label> (or <|bos|> + all the document's tags, none dropped), short pieces padded.
    Returns (rows, valid) like next_rows, about max_tokens tokens.
    """
    R = seq_len + 1
    maxh = 1 + (source.tags.shape[1] if source.tags is not None else 1)
    C = R - maxh
    rows, valid, total = [], [], 0
    offs = source.offsets
    for d in range(source.n_docs):
        if doc_parity is not None and d % 2 != doc_parity:  # dev/test split by whole documents (even = dev, odd = test)
            continue
        for s in range(int(offs[d]), int(offs[d + 1]), C):
            e = min(s + C, int(offs[d + 1]))
            if e - s < 16:
                continue
            head = [bos_id] + ([int(t) for t in source.tags[d] if t >= 0] if source.tags is not None else [label_id])
            H = len(head)
            row = np.full(R, bos_id, dtype=np.int64)
            row[:H] = head
            row[H:H + e - s] = source.tokens[s:e]
            rows.append(row); valid.append(H + e - s); total += e - s
            if total >= max_tokens:
                return np.stack(rows), np.asarray(valid, dtype=np.int64)
    if not rows:
        return np.zeros((0, R), dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.stack(rows), np.asarray(valid, dtype=np.int64)
