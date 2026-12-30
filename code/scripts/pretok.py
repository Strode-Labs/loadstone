"""
n1650: tokenize the parquet shards once into the token cache (nanochat/tokcache.py) used by base_train and chat_sft.

    python -m scripts.pretok --data-dir /data/n1650 [--val-shard shard_00099.parquet]

Run after scripts.tok_train; rerun if the tokenizer or the shards change (base_train checks the tokenizer hash).
"""
import time
import argparse
from nanochat.tokenizer import get_tokenizer, get_tokenizer_dir
from nanochat.tokcache import build_cache, get_cache_dir

parser = argparse.ArgumentParser(description="Tokenize our parquet shards into the token cache")
parser.add_argument("--data-dir", type=str, default=None, help="parquet shards (default $N1650_DATA_DIR or <base>/n1650_data)")
parser.add_argument("--cache-dir", type=str, default=None, help="output (default $N1650_TOKCACHE_DIR or <base>/tokcache)")
parser.add_argument("--val-shard", type=str, default=None, help="file name of the held-out shard (default: last shard)")
parser.add_argument("--threads", type=int, default=0, help="tokenizer threads (default: all cores)")
args = parser.parse_args()

t0 = time.time()
tok = get_tokenizer()
m = build_cache(tok, get_tokenizer_dir(), args.data_dir, args.cache_dir, args.val_shard, args.threads or None)
print(f"token cache at {get_cache_dir(args.cache_dir)} in {time.time() - t0:.0f}s")
for split, srcs in m["splits"].items():
    tot = sum(v["tokens"] for v in srcs.values())
    print(f"  {split}: {tot:,} tokens")
    for n, v in srcs.items():
        print(f"    {n:16s} {v['tokens']:>14,} tokens {v['docs']:>8,} docs")
