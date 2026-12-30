"""
n1650: train the BPE tokenizer (rustbpe, GPT-4 style split pattern) on OUR training shards only
(the held-out shard is never read). Label tokens (<eebo>, <doom>, ...) and nanochat's chat tokens are added as
special tokens; --vocab-size counts them.

    python -m scripts.tok_train --data-dir /data/n1650 --vocab-size 32768 --labels eebo,doom,kjv,prophets,...

Upstream capped every document at its first 10,000 characters; our documents are whole books, so that would
mostly train on title pages. Instead every document is cut into --doc-cap character chunks and an even sample
of chunks over the whole corpus is used, up to --max-chars.
"""
import os
import time
import json
import argparse
import torch
import pyarrow.parquet as pq
import pyarrow.compute as pc
from nanochat.tokenizer import RustBPETokenizer, DEFAULT_LABELS, MAN1600_LABELS, get_tokenizer_dir
from nanochat.dataset import split_files, validate_shard, iter_documents

parser = argparse.ArgumentParser(description='Train a BPE tokenizer on our own shards')
parser.add_argument('--data-dir', type=str, default=None, help='parquet shards (default $N1650_DATA_DIR or <base>/n1650_data)')
parser.add_argument('--val-shard', type=str, default=None, help='file name of the held-out shard (default: last shard)')
parser.add_argument('--max-chars', type=int, default=2_000_000_000, help='characters to train on (default: 2B)')
parser.add_argument('--doc-cap', type=int, default=10_000, help='chunk size in characters (default: 10,000)')
parser.add_argument('--vocab-size', type=int, default=32768, help='vocabulary size including special and label tokens (default: 32768)')
parser.add_argument('--labels', type=str, default=",".join(DEFAULT_LABELS), help='comma-separated source labels, each becomes a <label> token; "man1600" = the 1600s man buckets and tags')
args = parser.parse_args()
labels = MAN1600_LABELS if args.labels == "man1600" else [l.strip() for l in args.labels.split(",") if l.strip()]
print(f"max_chars: {args.max_chars:,} | doc_cap: {args.doc_cap:,} | vocab_size: {args.vocab_size:,}")
print(f"labels ({len(labels)}): {', '.join(labels)}")

train_paths, val_path = split_files(args.data_dir, args.val_shard)
total_chars = 0
for p in train_paths:
    validate_shard(p)
    t = pq.read_table(p, columns=["text"])
    total_chars += pc.sum(pc.utf8_length(t.column("text"))).as_py() or 0
stride = max(1, -(-total_chars // args.max_chars))
print(f"training shards: {len(train_paths)} ({total_chars:,} chars), held-out shard {os.path.basename(val_path)} not used; taking every {stride}. chunk")

def text_iterator():
    nchars, k = 0, 0
    for texts, sources in iter_documents(train_paths):
        for doc, src in zip(texts, sources):
            if src.startswith("chat"):      # Tier 1 exchanges are JSON; their text is also in the books
                continue
            for i in range(0, len(doc or ""), args.doc_cap):
                k += 1
                if (k - 1) % stride:
                    continue
                chunk = doc[i:i + args.doc_cap]
                nchars += len(chunk)
                yield chunk
                if nchars > args.max_chars:
                    return

t0 = time.time()
tokenizer = RustBPETokenizer.train_from_iterator(text_iterator(), args.vocab_size, labels=labels)
print(f"Training time: {time.time() - t0:.2f}s")

tokenizer_dir = get_tokenizer_dir()
tokenizer.save(tokenizer_dir)
with open(os.path.join(tokenizer_dir, "labels.json"), "w") as f:
    json.dump({l: tokenizer.label_id(l) for l in tokenizer.labels}, f, indent=2)

test_text = "In the beginning God created the heauen and the earth. Quest. What is the chiefe end of man? Answ. To glorifie God.\nAnd it came to passe, 1641."
encoded = tokenizer.encode(test_text)
assert tokenizer.decode(encoded) == test_text
assert tokenizer.encode("<eebo>") != [tokenizer.label_id("eebo")] if "eebo" in tokenizer.labels else True, "label text must not become a label token"
print(f"sample: {len(test_text)} chars -> {len(encoded)} tokens")

# token id -> bytes (for bits per byte); special and label tokens count 0
vocab_size = tokenizer.get_vocab_size()
special_ids = set(tokenizer.encode_special(s) for s in tokenizer.get_special_tokens())
token_bytes = torch.tensor([0 if i in special_ids else len(tokenizer.decode_single_token_bytes(i)) for i in range(vocab_size)], dtype=torch.int32)
torch.save(token_bytes, os.path.join(tokenizer_dir, "token_bytes.pt"))
print(f"Saved tokenizer ({vocab_size} tokens, {len(special_ids)} special incl. labels) to {tokenizer_dir}")
