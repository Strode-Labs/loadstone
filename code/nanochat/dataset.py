"""
n1650: our own pretraining corpus, a directory of parquet text shards (pre-1701 English only).

Nothing is downloaded here: upstream nanochat fetched FineWeb/ClimbMix shards from the Hugging Face hub,
this version only reads shards that our converter has written. The layout is the same as upstream's:

    <data dir>/shard_00000.parquet
    <data dir>/shard_00001.parquet
    ...
    <data dir>/shard_NNNNN.parquet    <- the LAST file in sorted order is the fixed held-out shard,
                                         unless --val-shard names another file

Schema of every shard (see NOTE.md, "Corpus schema"):
    text    string, required   one document (a whole work, or a part of one), plain UTF-8 text
    source  string, required   source label without brackets, e.g. "eebo", "doom", "kjv", "prophets";
                               must be one of the labels the tokenizer was trained with
    id      string, optional   stable document id (e.g. the TCP id "A00001"), ignored by training
    year    int32,  optional   year of printing, ignored by training (the converter enforces < 1701)
    tags    string, optional   space-separated tag names written before every piece (nanochat/tags.py),
                               e.g. "d1690 g_trial s_eebo"; each must be a label of the tokenizer
Sources whose name starts with "chat" hold Tier 1 exchanges: text is JSON {"header": str, "messages": [...]},
rendered with the chat tokens by the token cache.
Any other columns are ignored. Row groups of ~1,000 documents (or ~64 MB) keep memory low.
"""

import os
import pyarrow.parquet as pq

from nanochat.common import get_base_dir

REQUIRED_COLUMNS = ("text", "source")

def get_data_dir(data_dir=None):
    """--data-dir, else $N1650_DATA_DIR, else <base dir>/n1650_data."""
    return data_dir or os.environ.get("N1650_DATA_DIR") or os.path.join(get_base_dir(), "n1650_data")

def list_parquet_files(data_dir=None):
    """Full paths to all parquet shards in the data dir, sorted by name."""
    data_dir = get_data_dir(data_dir)
    assert os.path.isdir(data_dir), f"data dir {data_dir} does not exist (set --data-dir or N1650_DATA_DIR)"
    names = sorted(f for f in os.listdir(data_dir) if f.endswith(".parquet") and not f.endswith(".tmp"))
    return [os.path.join(data_dir, f) for f in names]

def split_files(data_dir=None, val_shard=None):
    """Returns (train_paths, val_path). The held-out shard is fixed: by name if given, else the last shard."""
    paths = list_parquet_files(data_dir)
    assert len(paths) >= 2, f"need at least 2 parquet shards (train + held-out) in {get_data_dir(data_dir)}, found {len(paths)}"
    if val_shard:
        matches = [p for p in paths if os.path.basename(p) == os.path.basename(val_shard)]
        assert matches, f"held-out shard {val_shard} not found among {len(paths)} shards"
        val = matches[0]
    else:
        val = paths[-1]
    return [p for p in paths if p != val], val

def validate_shard(path):
    """Checks the schema of one shard; returns its row count."""
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    missing = [c for c in REQUIRED_COLUMNS if c not in names]
    assert not missing, f"{path}: missing column(s) {missing}; schema is {pf.schema_arrow}"
    for c in REQUIRED_COLUMNS:
        t = str(pf.schema_arrow.field(c).type)
        assert t in ("string", "large_string"), f"{path}: column {c} must be string, is {t}"
    return pf.metadata.num_rows

def iter_documents(paths, columns=REQUIRED_COLUMNS, with_tags=False):
    """Yields (texts, sources) lists, one row group at a time, over the given shards in order.
    with_tags=True yields (texts, sources, tags); tags is a list of str (or None where a shard has no column)."""
    for path in paths:
        pf = pq.ParquetFile(path)
        has_tags = "tags" in pf.schema_arrow.names
        cols = list(columns) + (["tags"] if with_tags and has_tags else [])
        for rg_idx in range(pf.num_row_groups):
            rg = pf.read_row_group(rg_idx, columns=cols)
            texts, sources = rg.column("text").to_pylist(), rg.column("source").to_pylist()
            if with_tags:
                tags = rg.column("tags").to_pylist() if has_tags else [None] * len(texts)
                yield texts, sources, tags
            else:
                yield texts, sources
