"""
n1650: a token cache built once from the parquet shards, so that multi-epoch reading with a fresh shuffle
per pass and exact resume are cheap (upstream nanochat tokenized on the fly and read the web once).

Layout (<base dir>/tokcache by default):
    manifest.json                    tokenizer sha256, vocab size, dtype, per split/source token and doc counts
    train/<source>.tokens            all documents of that source, concatenated token ids (uint16, or uint32 if vocab > 65536)
    train/<source>.docs.npy          int64 document offsets into .tokens, length n_docs + 1
    val/<source>.tokens, val/<source>.docs.npy    the same for the held-out shard

    train/<source>.tags.npy          int32 (n_docs, MAX_TAGS) tag token ids per document, -1 = none (only if the
                                     shards have a tags column)

Label, tag and BOS tokens are NOT stored in .tokens: the loader puts <|bos|> + tags (or <|bos|><label> for
documents without tags) in front of every piece it cuts.
Sources named chat*: each text is JSON {"header": str (optional), "messages": [{"role", "content"}, ...]} and is
stored as  header tokens + <|user_start|> q <|user_end|><|assistant_start|> a <|assistant_end|> ...  (no BOS).
"""

import os
import json
import time
import hashlib
import numpy as np

from nanochat.common import get_base_dir
from nanochat.dataset import split_files, validate_shard, iter_documents
from nanochat.tags import MAX_TAGS

def get_cache_dir(cache_dir=None):
    return cache_dir or os.environ.get("N1650_TOKCACHE_DIR") or os.path.join(get_base_dir(), "tokcache")

def tokenizer_sha(tokenizer_dir):
    with open(os.path.join(tokenizer_dir, "tokenizer.pkl"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def render_chat(tokenizer, text):
    """Tier 1 exchange (JSON) -> token ids, without BOS. Loss is on the whole exchange in pretraining."""
    conv = json.loads(text)
    sp = tokenizer.encode_special
    ids = []
    if conv.get("header"):
        ids += tokenizer.encode(conv["header"].rstrip() + "\n\n")
    for i, m in enumerate(conv["messages"]):
        role = "user" if i % 2 == 0 else "assistant"
        assert m["role"] == role, f"message {i} should be {role}"
        ids += [sp(f"<|{role}_start|>")] + tokenizer.encode(m["content"]) + [sp(f"<|{role}_end|>")]
    return ids

# Sources that are read under another source's label token (scan-data trial, 29 Dec 2026: OCR text from scans of EEBO
# books is labelled <eebo>, like the transcribed books, but kept as its own source so its share can be set and measured).
SOURCE_LABEL = {"scan": "eebo"}


def label_of(source):
    return SOURCE_LABEL.get(source, source)


def build_cache(tokenizer, tokenizer_dir, data_dir=None, cache_dir=None, val_shard=None, num_threads=None, log=print):
    cache_dir = get_cache_dir(cache_dir)
    train_paths, val_path = split_files(data_dir, val_shard)
    for p in train_paths + [val_path]:
        validate_shard(p)
    vocab = tokenizer.get_vocab_size()
    dtype = np.uint16 if vocab <= 65536 else np.uint32
    labels = set(tokenizer.labels)
    num_threads = num_threads or os.cpu_count() or 4
    manifest = {
        "tokenizer_sha256": tokenizer_sha(tokenizer_dir), "vocab_size": vocab, "dtype": np.dtype(dtype).name,
        "train_files": [os.path.basename(p) for p in train_paths], "val_file": os.path.basename(val_path),
        "splits": {}, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    t0 = time.time()
    for split, paths in (("train", train_paths), ("val", [val_path])):
        out_dir = os.path.join(cache_dir, split + ".tmp")
        os.makedirs(out_dir, exist_ok=True)
        files, offsets, ntok, ndocs, nempty, tagrows, anytags = {}, {}, {}, {}, 0, {}, set()
        for texts, sources, tagcol in iter_documents(paths, with_tags=True):
            keep = [(t, s, g) for t, s, g in zip(texts, sources, tagcol) if t and t.strip()]
            nempty += len(texts) - len(keep)
            if not keep:
                continue
            for s in set(s for _, s, _ in keep):
                if label_of(s) not in labels:
                    raise ValueError(f"source '{s}' has no label token in the tokenizer (labels: {sorted(labels)}); "
                                     f"retrain the tokenizer with this label or fix the converter")
            plain = [i for i, (_, s, _) in enumerate(keep) if not s.startswith("chat")]
            enc = tokenizer.encode([keep[i][0] for i in plain], num_threads=num_threads) if plain else []
            ids = [None] * len(keep)
            for i, d in zip(plain, enc):
                ids[i] = d
            for i, (t, s, _) in enumerate(keep):
                if ids[i] is None:
                    ids[i] = render_chat(tokenizer, t)
            for (_, s, g), doc in zip(keep, ids):
                if s not in files:
                    files[s] = open(os.path.join(out_dir, f"{s}.tokens"), "wb")
                    offsets[s], ntok[s], ndocs[s], tagrows[s] = [0], 0, 0, []
                row = [-1] * MAX_TAGS
                if g:
                    names = g.split()
                    assert len(names) <= MAX_TAGS, f"too many tags: {g}"
                    for j, n in enumerate(names):
                        if n not in labels:
                            raise ValueError(f"tag '{n}' is not a label of the tokenizer; retrain it with --labels man1600")
                        row[j] = tokenizer.label_id(n)
                    anytags.add(s)
                tagrows[s].append(row)
                arr = np.asarray(doc, dtype=dtype)
                files[s].write(arr.tobytes())
                ntok[s] += len(arr); ndocs[s] += 1
                offsets[s].append(ntok[s])
            log(f"  {split}: {sum(ntok.values()) / 1e6:.1f}M tokens so far ({time.time() - t0:.0f}s)")
        for s, f in files.items():
            f.close()
            np.save(os.path.join(out_dir, f"{s}.docs.npy"), np.asarray(offsets[s], dtype=np.int64))
            if s in anytags:
                np.save(os.path.join(out_dir, f"{s}.tags.npy"), np.asarray(tagrows[s], dtype=np.int32))
        manifest["splits"][split] = {s: {"tokens": ntok[s], "docs": ndocs[s]} for s in sorted(files)}
        if nempty:
            log(f"  {split}: skipped {nempty} empty documents")
        final = os.path.join(cache_dir, split)
        if os.path.exists(final):
            import shutil; shutil.rmtree(final)
        os.replace(out_dir, final)
    with open(os.path.join(cache_dir, "manifest.json.tmp"), "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(os.path.join(cache_dir, "manifest.json.tmp"), os.path.join(cache_dir, "manifest.json"))
    return manifest

class TokenSource:
    """One source of one split: memmapped tokens, document offsets, per-document tag ids (or None)."""
    def __init__(self, name, tokens, offsets, tags=None):
        self.name, self.tokens, self.offsets, self.tags = name, tokens, offsets, tags
        self.n_tokens = int(offsets[-1])
        self.n_docs = len(offsets) - 1

def load_cache(cache_dir=None, tokenizer_dir=None, split="train"):
    """Returns (manifest, {source: TokenSource}). Checks that the cache matches the tokenizer."""
    cache_dir = get_cache_dir(cache_dir)
    mpath = os.path.join(cache_dir, "manifest.json")
    assert os.path.exists(mpath), f"no token cache at {cache_dir}; run: python -m scripts.pretok"
    manifest = json.load(open(mpath))
    if tokenizer_dir is not None:
        sha = tokenizer_sha(tokenizer_dir)
        assert sha == manifest["tokenizer_sha256"], "token cache was built with a different tokenizer; rerun scripts.pretok"
    dtype = np.dtype(manifest["dtype"])
    sources = {}
    for name, info in manifest["splits"][split].items():
        d = os.path.join(cache_dir, split)
        tokens = np.memmap(os.path.join(d, f"{name}.tokens"), dtype=dtype, mode="r") if info["tokens"] else np.zeros(0, dtype)
        offsets = np.load(os.path.join(d, f"{name}.docs.npy"))
        tp = os.path.join(d, f"{name}.tags.npy")
        tags = np.load(tp) if os.path.exists(tp) else None
        sources[name] = TokenSource(name, tokens, offsets, tags)
    return manifest, sources

def subset_sources(sources, frac, seed=1650):
    """A fixed random fraction of each source's documents (same pick for every run with the same seed), copied into RAM."""
    out = {}
    for name, src in sources.items():
        if src.n_docs == 0:
            out[name] = src; continue
        rng = np.random.default_rng([seed, sum(map(ord, name))])
        k = max(1, int(round(src.n_docs * frac)))
        pick = np.sort(rng.choice(src.n_docs, size=k, replace=False))
        lens = src.offsets[pick + 1] - src.offsets[pick]
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        toks = np.empty(int(offs[-1]), dtype=src.tokens.dtype)
        for j, i in enumerate(pick):
            toks[offs[j]:offs[j + 1]] = src.tokens[src.offsets[i]:src.offsets[i + 1]]
        out[name] = TokenSource(name, toks, offs, src.tags[pick] if src.tags is not None else None)
    return out
