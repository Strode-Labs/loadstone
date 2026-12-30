"""Fair re-score with calibration (agreed Folio test plan, test A: docs/folio_review/agreed_plan.md).

For each checkpoint: build the held-out rows of each source split by document (even = dev, odd = test; the same split
as base_train --eval-split 1), compute the loss at a grid of softmax temperatures, choose the temperature on dev,
and report the test score at T = 1 and at the dev-chosen T. A gain that survives the T-scaled comparison is not just
"the taught model is less over-confident" (distillation partly works as calibration; Yuan et al. 2020).

  python3 -m scripts.calib_score --cache-dir TOKCACHE --models A,B --out OUT.json [--sources eebo,eebo_rel]
Note: old runs picked best.tgz on the whole held-out set, so their test half is not fully untouched (disclosed).
"""
import argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F
from nanochat.checkpoint_manager import load_any
from nanochat.tokcache import load_cache
from nanochat.dataloader import build_eval_rows, rows_to_xy

ap = argparse.ArgumentParser()
ap.add_argument("--cache-dir", required=True); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--sources", default="eebo,eebo_rel"); ap.add_argument("--eval-tokens", type=int, default=524288)
ap.add_argument("--max-seq-len", type=int, default=2048); ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--temps", default="0.80,0.85,0.90,0.925,0.95,0.975,1.0,1.025,1.05,1.075,1.10,1.15,1.20,1.30")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
temps = [float(t) for t in a.temps.split(",")]
srcs = a.sources.split(",")

out = {"temps": temps, "models": {}}
_, cache = load_cache(a.cache_dir, split="val")
for mpath in a.models.split(","):
    model, tok, meta = load_any(mpath, dev); model.eval()
    bos = tok.get_bos_token_id(); no_target = sorted(tok.label_id(n) for n in tok.labels)
    res = {}
    for split, parity in (("dev", 0), ("test", 1)):
        for src in srcs:
            rows, valid = build_eval_rows(cache[src], tok.label_id(src), bos, a.max_seq_len, a.eval_tokens, doc_parity=parity)
            nats = np.zeros(len(temps)); n = 0.0; t0 = time.time()
            for b in range(0, len(rows), a.batch):
                x, y = rows_to_xy(rows[b:b + a.batch], valid[b:b + a.batch], dev, no_target)
                y[:, 0] = -1
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    logits = model(x).float()
                yf = y.view(-1); ok = yf >= 0; lg = logits.view(-1, logits.size(-1))[ok]; yk = yf[ok]
                for i, t in enumerate(temps):
                    nats[i] += float(F.cross_entropy(lg / t, yk, reduction="sum"))
                n += float(ok.sum())
            res[(split, src)] = nats / max(1.0, n)
            print(mpath, split, src, f"T=1 {res[(split, src)][temps.index(1.0)]:.4f}", f"({time.time() - t0:.0f}s)", flush=True)
    dev_score = np.mean([res[("dev", s)] for s in srcs], axis=0)
    test_score = np.mean([res[("test", s)] for s in srcs], axis=0)
    i1, ib = temps.index(1.0), int(np.argmin(dev_score))
    out["models"][mpath] = {
        "step": meta.get("step"), "logged_score": meta.get("score"),
        "dev_T1": float(dev_score[i1]), "test_T1": float(test_score[i1]),
        "T_dev": temps[ib], "test_Tdev": float(test_score[ib]), "dev_Tdev": float(dev_score[ib]),
        "per_source": {f"{sp}/{s}": [float(v) for v in res[(sp, s)]] for (sp, s) in res},
    }
    m = out["models"][mpath]
    print(f"{mpath}: test {m['test_T1']:.4f} at T=1 | T chosen on dev {m['T_dev']} -> test {m['test_Tdev']:.4f}", flush=True)
json.dump(out, open(a.out, "w"), indent=1)
