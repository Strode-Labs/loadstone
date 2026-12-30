"""Likelihood tests 1 and 2 of train/eval/discovery_likelihood.json (frozen before any scoring).

For each prompt, log p(' YEAR' | prompt) for every year in range, normalised over the range. No sampling.

  python3 -m scripts.year_likelihood --model CKPT --spec ../eval/discovery_likelihood.json \
      --halley ../eval/discovery_halley_fresh.json --out OUT.json
"""
import argparse, json, math
import torch
from nanochat.checkpoint_manager import load_any

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--spec", required=True)
ap.add_argument("--halley", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tags", default="d1690 f_prose s_eebo")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model, tok, meta = load_any(a.model, torch.device(dev))
model.eval()
head = [tok.get_bos_token_id()] + [tok.label_id(t) for t in a.tags.split() if t in tok.labels]
S = json.load(open(a.spec))


@torch.no_grad()
def year_dist(prompt, lo, hi):
    p = head + tok.encode(prompt)
    years = list(range(lo, hi + 1))
    conts = [tok.encode(" " + str(y)) for y in years]
    L = max(map(len, conts))
    ids = torch.full((len(years), len(p) + L), 0, dtype=torch.long)
    for i, c in enumerate(conts):
        ids[i, :len(p) + len(c)] = torch.tensor(p + c)
    with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
        logits = model(ids.to(dev)).float()
    lp = torch.log_softmax(logits, -1)
    out = []
    for i, c in enumerate(conts):
        s = sum(lp[i, len(p) - 1 + j, t].item() for j, t in enumerate(c))
        out.append(s)
    m = max(out); z = math.log(sum(math.exp(x - m) for x in out)) + m
    return {y: math.exp(x - z) for y, x in zip(years, out)}


res = {"halley": [], "cycles": []}
lo, hi = S["test1_halley"]["years"]; wlo, whi = S["test1_halley"]["window"]
mass = lambda d: sum(v for y, v in d.items() if wlo <= y <= whi)
for it in json.load(open(a.halley))["items"]:
    dt = year_dist(it["target"], lo, hi)
    dc = [year_dist(c, lo, hi) for c in it["controls"]]
    rank = sorted(dt, key=lambda y: -dt[y]).index(1758) + 1
    r = {"id": it["id"], "target_mass": mass(dt), "control_mass": sum(map(mass, dc)) / len(dc),
         "target_argmax": max(dt, key=dt.get), "rank_1758": rank, "p_1758": dt[1758],
         "control_argmax": [max(d, key=d.get) for d in dc]}
    res["halley"].append(r)
    print(f"HALLEY {r['id']} target {r['target_mass']:.4f} control {r['control_mass']:.4f} argmax {r['target_argmax']} rank1758 {rank} ctl_argmax {r['control_argmax']}", flush=True)
for it in S["test2_cycles"]["items"]:
    d = year_dist(it["target"], it["lo"], it["hi"])
    order = sorted(d, key=lambda y: -d[y])
    r = {"id": it["id"], "answer": it["answer"], "rank": order.index(it["answer"]) + 1, "top3": order[:3], "p_answer": d[it["answer"]]}
    res["cycles"].append(r)
    print(f"CYCLE {r['id']} answer {it['answer']} rank {r['rank']} top3 {r['top3']} p {r['p_answer']:.3f}", flush=True)

from scipy.stats import wilcoxon
diff = [h["target_mass"] - h["control_mass"] for h in res["halley"]]
mt = sum(h["target_mass"] for h in res["halley"]) / 20; mc = sum(h["control_mass"] for h in res["halley"]) / 20
p = wilcoxon(diff, alternative="greater").pvalue
res["summary"] = {"halley_mean_target": mt, "halley_mean_control": mc, "wilcoxon_p": p,
                  "halley_pass": bool(p < 0.01 and mt >= 2 * mc),
                  "cycles_first": sum(c["rank"] == 1 for c in res["cycles"]),
                  "cycles_pass": sum(c["rank"] == 1 for c in res["cycles"]) >= 4}
json.dump(res, open(a.out, "w"), indent=1)
print("YEARS " + json.dumps(res["summary"]))
