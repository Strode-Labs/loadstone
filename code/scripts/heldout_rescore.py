"""Held-out score without some books (scan trial leak fix, docs/test_specs/scan_trial_reading.md).

Builds the same held-out rows as base_train (build_eval_rows, --eval-tokens per source, --max-seq-len), remembers which
document each row came from (the cache's val documents are in the held-out shard's order, per source), and reports the
score (mean of the sources' mean token loss) with all rows and with the rows of --drop books removed.
With nothing dropped it must reproduce the training log's number for the same checkpoint (checked and reported).

  python3 -m scripts.heldout_rescore --cache-dir TOKCACHE --shard shard_00027.parquet --models A,B --drop drop.json --out OUT.json
--drop: a JSON list of held-out ids, or a JSON object with the list under "drop_from_scan_rescore".
"""
import argparse, json, time
import numpy as np
import pyarrow.parquet as pq
import torch
from nanochat.checkpoint_manager import load_any
from nanochat.tokcache import load_cache
from nanochat.dataloader import rows_to_xy

ap = argparse.ArgumentParser()
ap.add_argument("--cache-dir", required=True); ap.add_argument("--shard", required=True)
ap.add_argument("--models", required=True); ap.add_argument("--drop", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--sources", default="eebo,eebo_rel"); ap.add_argument("--eval-tokens", type=int, default=524288)
ap.add_argument("--max-seq-len", type=int, default=2048); ap.add_argument("--batch", type=int, default=4)
a = ap.parse_args()
d = json.load(open(a.drop)); drop = set(d["drop_from_scan_rescore"] if isinstance(d, dict) else d)
base = lambda i: i.split(":")[0]
drop_base = {base(x) for x in drop}
ids_by_src = {}
for r in pq.read_table(a.shard, columns=["id", "source"]).to_pylist():
    ids_by_src.setdefault(r["source"], []).append(r["id"])
dev = "cuda" if torch.cuda.is_available() else "cpu"


def rows_with_docs(source, label_id, bos_id):  # same loop as nanochat.dataloader.build_eval_rows, plus the doc index
    R = a.max_seq_len + 1; maxh = 1 + (source.tags.shape[1] if source.tags is not None else 1); C = R - maxh
    rows, valid, docs, total = [], [], [], 0
    offs = source.offsets
    for di in range(source.n_docs):
        for s in range(int(offs[di]), int(offs[di + 1]), C):
            e = min(s + C, int(offs[di + 1]))
            if e - s < 16:
                continue
            head = [bos_id] + ([int(t) for t in source.tags[di] if t >= 0] if source.tags is not None else [label_id])
            H = len(head); row = np.full(R, bos_id, dtype=np.int64); row[:H] = head; row[H:H + e - s] = source.tokens[s:e]
            rows.append(row); valid.append(H + e - s); docs.append(di); total += e - s
            if total >= a.eval_tokens:
                return rows, valid, docs
    return rows, valid, docs


out = {"drop_n": len(drop), "models": {}}
for mpath in a.models.split(","):
    model, tok, meta = load_any(mpath, dev); model.eval()
    _, cache = load_cache(a.cache_dir, split="val")
    bos = tok.get_bos_token_id(); res = {}; no_target = sorted(tok.label_id(n) for n in tok.labels)
    for src in a.sources.split(","):
        s = cache[src]; ids = ids_by_src[src]
        assert len(ids) == s.n_docs, f"{src}: shard has {len(ids)} docs, cache {s.n_docs}"
        rows, valid, docs = rows_with_docs(s, tok.label_id(src), bos)
        tot_all = n_all = tot_keep = n_keep = 0.0; t0 = time.time()
        rows_np, valid_np = np.stack(rows), np.asarray(valid, dtype=np.int64)
        for b in range(0, len(rows), a.batch):  # same masking as nanochat.loss_eval.evaluate_sources
            x, y = rows_to_xy(rows_np[b:b + a.batch], valid_np[b:b + a.batch], dev, no_target)
            y[:, 0] = -1
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = model(x, y, loss_reduction="none").view(y.shape).float()
            m = (y >= 0).float()
            for k in range(x.shape[0]):
                lk, nk = float((loss[k] * m[k]).sum()), float(m[k].sum())
                tot_all += lk; n_all += nk
                if base(ids[docs[b + k]]) not in drop_base:
                    tot_keep += lk; n_keep += nk
        kept_docs = sorted({docs[i] for i in range(len(rows)) if base(ids[docs[i]]) not in drop_base})
        res[src] = {"all": tot_all / n_all, "kept": tot_keep / max(1, n_keep), "rows": len(rows),
                    "docs_in_eval": len(set(docs)), "docs_kept": len(kept_docs), "tokens_all": n_all, "tokens_kept": n_keep,
                    "seconds": round(time.time() - t0)}
        print(mpath, src, json.dumps(res[src]), flush=True)
    srcs = a.sources.split(",")
    res["score_all"] = float(np.mean([res[s]["all"] for s in srcs])); res["score_kept"] = float(np.mean([res[s]["kept"] for s in srcs]))
    res["logged_score"] = meta.get("score"); res["step"] = meta.get("step")
    out["models"][mpath] = res
    print("RESCORE", mpath, json.dumps({k: res[k] for k in ("score_all", "score_kept", "logged_score", "step")}), flush=True)
    del model
json.dump(out, open(a.out, "w"), indent=1)
