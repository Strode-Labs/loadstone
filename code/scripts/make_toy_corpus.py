"""
n1650: write a tiny corpus in the shard schema from the KJV verses file in this repo (site/verses.txt), for the
CPU smoke test. Also the reference writer for the schema documented in NOTE.md: a real converter should
produce the same columns and the same file layout.

    python -m scripts.make_toy_corpus --verses ../../site/verses.txt --out /tmp/n1650_data

Sources (arbitrary, just so the test has several labels): Genesis..Esther -> eebo, Job..Song -> doom,
Isaiah..Malachi -> prophets, New Testament -> kjv. Documents are runs of 30 verses. Every 20th document goes
to the held-out shard, which is written last (shard_00003.parquet) so it sorts last.
"""
import os
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([("text", pa.string()), ("source", pa.string()), ("id", pa.string()), ("year", pa.int32())])

def write_shard(rows, path, row_group_size=1000):
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    tmp = path + ".tmp"
    pq.write_table(table, tmp, row_group_size=row_group_size, compression="zstd")
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verses-per-doc", type=int, default=30)
    a = ap.parse_args()
    lines = open(a.verses, encoding="utf-8").read().split("\n")
    titles = set()
    books = []  # (book index, [verses])
    # lines 0-1 list the book titles of each testament; lines like "The First Book of Moses: Called Genesis" start a book
    for ln in lines[2:]:
        ln = ln.strip()
        if not ln:
            continue
        if ln in lines[0] or ln in lines[1]:
            if ln.startswith("The Old Testament") or ln.startswith("The New Testament"):
                continue
            books.append((len(books), []))
            titles.add(ln)
            continue
        if books:
            books[-1][1].append(ln)
    def source(bi):
        if bi < 17: return "eebo"        # Genesis .. Esther
        if bi < 22: return "doom"        # Job .. Song of Solomon
        if bi < 39: return "prophets"    # Isaiah .. Malachi
        return "kjv"                     # New Testament
    docs = []
    for bi, verses in books:
        for i in range(0, len(verses), a.verses_per_doc):
            docs.append({"text": "\n".join(verses[i:i + a.verses_per_doc]), "source": source(bi),
                         "id": f"kjv-{bi:02d}-{i // a.verses_per_doc:03d}", "year": 1611})
    val = docs[::20]
    train = [d for j, d in enumerate(docs) if j % 20]
    os.makedirs(a.out, exist_ok=True)
    n = 3
    for k in range(n):
        write_shard(train[k::n], os.path.join(a.out, f"shard_{k:05d}.parquet"))
    write_shard(val, os.path.join(a.out, f"shard_{n:05d}.parquet"))
    print(f"{len(books)} books, {len(docs)} docs: {len(train)} train in {n} shards, {len(val)} held-out in shard_{n:05d}.parquet")

if __name__ == "__main__":
    main()
