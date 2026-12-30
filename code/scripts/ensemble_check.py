"""Free ensemble check (docs/folio_cold_read.md, section 1): does averaging several models' predictions beat the best one?

For each model, the log-probability of every held-out target token (same rows as base_train's held-out eval).
The ensemble's probability of a token is the mean of the members' probabilities. Score = mean held-out loss of the
--sources (default eebo, eebo_rel), as in base_train's best-score.

Frozen bar (29 Dec 2026, before running): the ensemble beats the best single member by at least 0.03 on the score.

  python3 -m scripts.ensemble_check --cache-dir TOKCACHE --models A,B,C --out OUT.json
"""
import argparse, json, math, time
import numpy as np
import torch
from nanochat.checkpoint_manager import load_any
from nanochat.tokcache import load_cache
from nanochat.dataloader import build_eval_rows, rows_to_xy

ap = argparse.ArgumentParser()
ap.add_argument("--cache-dir", required=True)
ap.add_argument("--models", required=True, help="comma-separated checkpoint dirs")
ap.add_argument("--sources", default="eebo,eebo_rel")
ap.add_argument("--eval-tokens", type=int, default=131072)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--out", required=True)
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, torch.get_num_threads()))
_, val = load_cache(a.cache_dir, split="val")
paths = a.models.split(",")
srcs = a.sources.split(",")
lp = {}  # (model, source) -> per-token log-prob of the target
rows_by = {}
for mi, p in enumerate(paths):
    model, tok, meta = load_any(p, dev)
    model.eval()
    no_target = sorted(tok.label_id(n) for n in tok.labels)
    T = model.config.sequence_len
    for s in srcs:
        if s not in rows_by:
            rows_by[s] = build_eval_rows(val[s], tok.label_id(s), tok.get_bos_token_id(), T, a.eval_tokens)
        rows, valid = rows_by[s]
        out, t0 = [], time.time()
        with torch.no_grad():
            for b in range(0, len(rows), a.batch):
                x, y = rows_to_xy(rows[b:b + a.batch], valid[b:b + a.batch], dev, no_target)
                y[:, 0] = -1
                loss = model(x, y, loss_reduction="none").view(-1).float()
                yf = y.view(-1)
                out.append((-loss[yf >= 0]).cpu().numpy())
        lp[(mi, s)] = np.concatenate(out)
        print(f"MODEL {p} {s} tokens {len(lp[(mi, s)])} loss {-lp[(mi, s)].mean():.4f} {time.time()-t0:.0f}s", flush=True)
    del model

res = {"models": paths, "sources": srcs, "eval_tokens": a.eval_tokens, "single": {}, "ensembles": {}}
for mi, p in enumerate(paths):
    per = {s: float(-lp[(mi, s)].mean()) for s in srcs}
    res["single"][p] = dict(per, score=float(np.mean(list(per.values()))))


def ens(ids):
    per = {}
    for s in srcs:
        m = np.stack([lp[(i, s)] for i in ids])
        mx = m.max(0)
        per[s] = float(-(mx + np.log(np.exp(m - mx).mean(0))).mean())
    return dict(per, score=float(np.mean(list(per.values()))))


import itertools
for k in range(2, len(paths) + 1):
    for ids in itertools.combinations(range(len(paths)), k):
        res["ensembles"]["+".join(paths[i].rstrip("/").split("/")[-2] for i in ids)] = ens(ids)
best_single = min(v["score"] for v in res["single"].values())
full = res["ensembles"][list(res["ensembles"])[-1]]["score"]
res["gain_vs_best_single"] = best_single - full
res["pass"] = bool(best_single - full >= 0.03)
json.dump(res, open(a.out, "w"), indent=1)
print("SINGLE " + json.dumps({k.rstrip('/').split('/')[-2]: round(v["score"], 4) for k, v in res["single"].items()}))
print("ENSEMBLES " + json.dumps({k: round(v["score"], 4) for k, v in res["ensembles"].items()}))
print(f"ENSEMBLE_CHECK gain {res['gain_vs_best_single']:.4f} (bar 0.03) pass {res['pass']}")
