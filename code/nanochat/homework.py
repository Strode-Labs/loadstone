"""
n1650 homework (SFT) data: JSONL of {"q": ..., "a": ...} pairs (e.g. mined from 1600s "Quest./Answ." catechisms),
rendered in nanochat's chat format:

    <|bos|>[<label>]<|user_start|>q<|user_end|><|assistant_start|>a<|assistant_end|>

Loss is on the answer and <|assistant_end|> only. Optional per-row "label" (a source label such as "catechism")
overrides the default --label. Pairs are deduplicated by normalised question; the held-out split is chosen by a
hash of the question, so it does not depend on file order and never leaks a question into training.
"""
import re
import json
import hashlib
import numpy as np

def _norm(q):
    return re.sub(r"\s+", " ", q.strip().lower())

def load_pairs(paths, log=print):
    pairs, seen, bad = [], set(), 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    if "messages" in d:  # stage 6 layout: {"header", "messages": [user, assistant], "split"}
                        q, a = d["messages"][0]["content"].strip(), d["messages"][1]["content"].strip()
                    else:
                        q, a = d["q"].strip(), d["a"].strip()
                except (ValueError, KeyError, AttributeError, IndexError):
                    bad += 1; continue
                header = (d.get("header") or "").strip()
                # with a facts card the same question is asked of several personas, and one persona may have
                # several answer forms: the key is the whole (card, question, answer)
                key = (_norm(header), _norm(q), _norm(a)) if header else _norm(q)
                if not q or not a or key in seen or d.get("split") in ("heldout_card", "heldout_test"):
                    continue
                seen.add(key)
                work = str(d.get("work") or d.get("id") or "").split(":")[0] or None
                pairs.append({"q": q, "a": a, "label": d.get("label"), "work": work, "header": header or None})
    if bad:
        log(f"WARNING: skipped {bad} malformed homework lines")
    return pairs

def split_pairs(pairs, val_frac, val_min=1):
    """Held-out = about val_frac of the pairs, chosen by WORK (FableBot final review, item 6): pairs from one
    catechism or one trial are near-duplicates, so a work goes wholly to training or wholly to held-out.
    Pairs without a work id are their own group (hash of the question)."""
    key = lambda p: ("w:" + p["work"]) if p.get("work") else ("q:" + _norm(p["q"]))
    groups = {}
    for i, p in enumerate(pairs):
        groups.setdefault(key(p), []).append(i)
    gh = sorted(groups, key=lambda k: hashlib.sha1(k.encode()).hexdigest())
    n_val = max(val_min, int(round(val_frac * len(pairs)))) if pairs else 0
    val_idx = set()
    for k in gh:
        if len(val_idx) >= n_val:
            break
        val_idx.update(groups[k])
    return [p for i, p in enumerate(pairs) if i not in val_idx], [p for i, p in enumerate(pairs) if i in val_idx]

def render_man1600(tokenizer, pair, tags, max_tokens=2048):
    """The serving layout (bestofn.build_prompt, fmt man1600): <|bos|> + tags + header (the facts card, {decade}
    -> 1690s) + one chat turn. Loss on the answer and <|assistant_end|> only."""
    sp = tokenizer.encode_special
    header = (pair.get("header") or "").replace("{decade}", "1690s").rstrip()
    prompt = [tokenizer.get_bos_token_id()] + [tokenizer.label_id(t) for t in tags]
    if header:
        prompt += tokenizer.encode(header + "\n\n")
    prompt += [sp("<|user_start|>")] + tokenizer.encode(pair["q"].strip()) + [sp("<|user_end|>"), sp("<|assistant_start|>")]
    ans = tokenizer.encode(pair["a"].strip()) + [sp("<|assistant_end|>")]
    ids, mask = (prompt + ans)[:max_tokens], ([0] * len(prompt) + [1] * len(ans))[:max_tokens]
    return ids, mask

def render(tokenizer, pair, default_label=None, max_tokens=2048):
    conv = {"messages": [{"role": "user", "content": pair["q"]}, {"role": "assistant", "content": pair["a"]}]}
    label = pair.get("label") or default_label
    if label:
        conv["label"] = label
    return tokenizer.render_conversation(conv, max_tokens=max_tokens)

def prompt_tokens(tokenizer, question, label=None):
    """What the model sees at serving time: the conversation up to <|assistant_start|>."""
    conv = {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": ""}]}
    if label:
        conv["label"] = label
    return tokenizer.render_for_completion(conv)

class ConversationPacker:
    """
    Upstream's BOS-aligned best-fit packing with padding (no conversation is ever cropped), made deterministic
    and resumable-ish: the order is a fixed permutation per epoch. Rows are (T+1) tokens + loss mask.
    """
    def __init__(self, rendered, row_len, seed=0, buffer_size=100, pad_id=0):
        self.items = rendered            # list of (ids, mask)
        self.R = row_len
        self.seed = seed
        self.buffer_size = buffer_size
        self.pad_id = pad_id
        self.epoch, self.cursor, self.consumed = 0, 0, 0
        self.buf = []
        self._perm = np.random.default_rng([seed, 0]).permutation(len(self.items))

    def _refill(self):
        while len(self.buf) < self.buffer_size:
            if self.cursor >= len(self._perm):
                self.epoch += 1; self.cursor = 0
                self._perm = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.items))
            self.buf.append(self.items[self._perm[self.cursor]]); self.cursor += 1

    def progress(self):
        """Epochs of homework consumed (by conversations actually placed in rows)."""
        return self.consumed / max(1, len(self.items))

    def next_row(self):
        row, mask = [], []
        while len(row) < self.R:
            self._refill()
            remaining = self.R - len(row)
            best, best_len = -1, 0
            for i, (ids, _) in enumerate(self.buf):
                if best_len < len(ids) <= remaining:
                    best, best_len = i, len(ids)
            if best < 0:
                if not row:  # a conversation longer than a row: crop it (rare; render() already caps length)
                    ids, m = self.buf.pop(0); self.consumed += 1
                    return np.asarray(ids[:self.R]), np.asarray(m[:self.R])
                row += [self.pad_id] * remaining; mask += [0] * remaining
                break
            ids, m = self.buf.pop(best); self.consumed += 1
            row += ids; mask += m
        return np.asarray(row, dtype=np.int64), np.asarray(mask, dtype=np.int64)

def rows_from_conversations(rendered, row_len, pad_id):
    """One conversation per row, padded: for fixed held-out evaluation. Returns (rows (N,R), mask (N,R))."""
    rows = np.full((len(rendered), row_len), pad_id, dtype=np.int64)
    masks = np.zeros((len(rendered), row_len), dtype=np.int64)
    for i, (ids, m) in enumerate(rendered):
        ids, m = ids[:row_len], m[:row_len]
        rows[i, :len(ids)] = ids; masks[i, :len(m)] = m
    return rows, masks
