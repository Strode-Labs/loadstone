"""
n1650 homework (SFT): teach the reading model to answer, without letting it overfit.

    python -m scripts.chat_sft --base d18 --homework hw/catechism.jsonl [--label catechism]
    torchrun --standalone --nproc_per_node=4 -m scripts.chat_sft -- --base d18 --homework hw/catechism.jsonl

- homework: JSONL of {"q": ..., "a": ...} (optional "label"), rendered in nanochat's chat format
- a fraction of every batch (--reading-frac, rows) is ordinary reading from the token cache, so the voice holds
- early stopping on held-out homework loss: evaluated every --eval-every steps, the best model is kept and
  training stops after --patience evaluations without improvement (or at --max-epochs); the best is saved
- replaces upstream's SmolTalk/MMLU/GSM8K mixture and ChatCORE evals (none of that is pre-1701)
"""

import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import gc
import sys
import json
import time
import math
import argparse
import numpy as np
import torch
import torch.distributed as dist

from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON
from nanochat.tokenizer import get_token_bytes, get_tokenizer_dir
from nanochat.checkpoint_manager import build_model, load_checkpoint, resolve_checkpoint, checkpoint_root, save_model_only
from nanochat.tokcache import load_cache
from nanochat.dataloader import MixtureLoader, build_eval_rows, parse_weights
from nanochat.loss_eval import evaluate_sources, evaluate_xy
from nanochat.homework import load_pairs, split_pairs, render, ConversationPacker, rows_from_conversations

parser = argparse.ArgumentParser(description="n1650 homework (SFT) with early stopping")
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--compile", type=int, default=1, help="torch.compile the model")
# what to start from
parser.add_argument("--base", type=str, default="d18", help="base checkpoint: a ckpt dir, a checkpoint root, or a model tag under base_checkpoints")
parser.add_argument("--from-best", type=int, default=0, help="with a model tag: start from <tag>/best instead of the newest ckpt")
parser.add_argument("--load-optimizer", type=int, default=1, help="warm-start Muon/AdamW moments from the base checkpoint")
parser.add_argument("--out-tag", type=str, default=None, help="output under sft_checkpoints/<out-tag> (default: base tag)")
# homework
parser.add_argument("--homework", type=str, required=True, help="comma-separated JSONL files of {'q','a'} pairs")
parser.add_argument("--label", type=str, default="", help="voice label put after <|bos|> in every conversation (e.g. catechism); empty = none")
parser.add_argument("--val-frac", type=float, default=0.05, help="fraction of distinct questions held out")
parser.add_argument("--val-max", type=int, default=2000, help="at most this many held-out pairs")
parser.add_argument("--reading-frac", type=float, default=0.2, help="fraction of rows that are plain reading")
parser.add_argument("--reading-mix", type=str, default="", help="token shares of the reading rows (empty = natural sizes)")
parser.add_argument("--format", type=str, default="chat", choices=["chat", "man1600"], help="man1600 = the serving layout: tags + facts card + one chat turn (stage 6)")
parser.add_argument("--tags", type=str, default="d1690,g_dialogue,s_eebo", help="with --format man1600: the serving tags")
parser.add_argument("--heldout", type=str, default="", help="explicit held-out JSONL (stage 6): used for early stopping instead of a split; rows with split 'heldout_card' (the never-trained card) are left out")
parser.add_argument("--cache-dir", type=str, default=None, help="token cache for the reading rows (default: under NANOCHAT_BASE_DIR)")
parser.add_argument("--max-seq-len", type=int, default=-1, help="row length (default: the base model's)")
# optimization
parser.add_argument("--device-batch-size", type=int, default=8)
parser.add_argument("--total-batch-size", type=int, default=65536, help="tokens per step (same on any number of GPUs)")
parser.add_argument("--init-lr-frac", type=float, default=0.8, help="LR as a fraction of the base run's LRs (sqrt-scaled to this batch)")
parser.add_argument("--warmup-steps", type=int, default=10)
parser.add_argument("--warmdown-ratio", type=float, default=0.3, help="linear warmdown over the last part of the --max-epochs horizon")
parser.add_argument("--max-epochs", type=float, default=3.0, help="upper bound on passes over the homework")
parser.add_argument("--max-steps", type=int, default=-1, help="upper bound on steps (-1 = from --max-epochs)")
# early stopping
parser.add_argument("--eval-every", type=int, default=20, help="held-out homework loss every N steps")
parser.add_argument("--patience", type=int, default=3, help="stop after this many evaluations without improvement")
parser.add_argument("--min-delta", type=float, default=0.002, help="improvement smaller than this does not count")
parser.add_argument("--eval-reading-tokens", type=int, default=65536, help="held-out reading tokens per source (to watch forgetting; 0 = off)")
parser.add_argument("--seed", type=int, default=1650)
if len(sys.argv) > 1 and sys.argv[1] == "--": # upstream docs use `torchrun ... -m scripts.x -- --flag`; Python 3.12+ argparse rejects it
    del sys.argv[1]
args = parser.parse_args()
user_config = vars(args).copy()

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
gpu_peak_flops = get_peak_flops(torch.cuda.get_device_name(0)) if device_type == "cuda" else float("inf")
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
wandb_run = DummyWandb()
if args.run != "dummy" and master_process:
    import wandb
    wandb_run = wandb.init(project="n1650-sft", name=args.run, config=user_config)

# ---- model
base = args.base
if not os.path.exists(base):
    base = os.path.join(checkpoint_root("base", base), "best") if args.from_best else checkpoint_root("base", base)
base_path = resolve_checkpoint(base)
print0(f"Starting from {base_path}")
model, tokenizer, meta = build_model(base_path, device, phase="train")
base_tag = os.path.basename(os.path.dirname(base_path)) if os.path.basename(base_path).startswith("ckpt_") or os.path.basename(base_path) == "best" else os.path.basename(base_path)
out_root = checkpoint_root("sft", args.out_tag or base_tag)
seq_len = args.max_seq_len if args.max_seq_len > 0 else meta["model_config"]["sequence_len"]
assert seq_len <= meta["model_config"]["sequence_len"] * 10
R = seq_len + 1
orig_model = model
if args.compile:
    model = torch.compile(model, dynamic=False)
num_flops_per_token = orig_model.estimate_flops()

tokens_per_fwdbwd = args.device_batch_size * seq_len * ddp_world_size
assert args.total_batch_size % tokens_per_fwdbwd == 0, f"--total-batch-size must be a multiple of {tokens_per_fwdbwd}"
grad_accum_steps = args.total_batch_size // tokens_per_fwdbwd
print0(f"Rows of {seq_len} tokens, {args.device_batch_size}/rank x {ddp_world_size} ranks x {grad_accum_steps} accumulation = {args.total_batch_size:,} tokens/step")

# ---- optimizer: the base run's LRs, sqrt-scaled to this batch size, times --init-lr-frac; no weight decay
puc = meta.get("user_config", {})
batch_lr_scale = (args.total_batch_size / 2**19) ** 0.5
optimizer = orig_model.setup_optimizer(
    unembedding_lr=puc.get("unembedding_lr", 0.008) * batch_lr_scale,
    embedding_lr=puc.get("embedding_lr", 0.3) * batch_lr_scale,
    matrix_lr=puc.get("matrix_lr", 0.02) * batch_lr_scale,
    scalar_lr=puc.get("scalar_lr", 0.5) * batch_lr_scale,
    weight_decay=0.0,
)
if args.load_optimizer and os.path.exists(os.path.join(base_path, "optim.pt")):
    _, optim_data, _, _ = load_checkpoint(base_path, "cpu", load_optimizer=True)
    optimizer.load_full_state_dict(optim_data)
    del optim_data
    print0("Warm-started optimizer moments from the base checkpoint")
for group in optimizer.param_groups:
    group["lr"] = group["initial_lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]

# ---- data
pairs = load_pairs(args.homework.split(","), log=print0)
if args.heldout:
    train_pairs, val_pairs = pairs, load_pairs(args.heldout.split(","), log=print0)
else:
    train_pairs, val_pairs = split_pairs(pairs, args.val_frac)
val_pairs = val_pairs[:args.val_max]
label = args.label or None
if args.format == "man1600":
    from nanochat.homework import render_man1600
    tags = [t for t in args.tags.split(",") if t]
    train_r = [render_man1600(tokenizer, p, tags, R) for p in train_pairs]
    val_r = [render_man1600(tokenizer, p, tags, R) for p in val_pairs]
else:
    train_r = [render(tokenizer, p, label, R) for p in train_pairs]
    val_r = [render(tokenizer, p, label, R) for p in val_pairs]
print0(f"Homework: {len(pairs):,} distinct pairs -> {len(train_pairs):,} train / {len(val_pairs):,} held-out | "
       f"{sum(len(i) for i, _ in train_r):,} train tokens, {sum(sum(m) for _, m in train_r):,} answer tokens")
assert train_r and val_r, "need homework pairs for both training and held-out"
bos_id = tokenizer.get_bos_token_id()
packer = ConversationPacker(train_r, R, seed=args.seed, pad_id=bos_id)
vrows, vmask = rows_from_conversations(val_r, R, bos_id)
VX = vrows[:, :-1]; VY = np.where(vmask[:, 1:] == 1, vrows[:, 1:], -1)

if args.reading_frac > 0 or args.eval_reading_tokens > 0:
    manifest, train_sources = load_cache(args.cache_dir, get_tokenizer_dir(), "train")
    _, val_sources = load_cache(args.cache_dir, None, "val")
else:  # homework only (dry runs): no token cache needed
    train_sources, val_sources = {}, {}
label_ids = {n: tokenizer.label_id(n) for n in set(train_sources) | set(val_sources)}
reader = MixtureLoader(train_sources, label_ids, bos_id, seq_len, weights=parse_weights(args.reading_mix), seed=args.seed + 1, log=print0) if args.reading_frac > 0 else None
token_bytes = get_token_bytes(device=device)
eval_reading = {}
if args.eval_reading_tokens > 0:
    for n, s in sorted(val_sources.items()):
        rows, valid = build_eval_rows(s, label_ids[n], bos_id, seq_len, args.eval_reading_tokens)
        if len(rows):
            eval_reading[n] = (rows, valid)
pick_rng = np.random.default_rng([args.seed, 99])

def next_batch():
    """This rank's (x, y): the global batch of B*world rows is built identically on every rank."""
    n = args.device_batch_size * ddp_world_size
    X = np.zeros((n, seq_len), dtype=np.int64); Y = np.zeros((n, seq_len), dtype=np.int64)
    is_read = pick_rng.random(n) < args.reading_frac
    if reader is not None and is_read.any():
        rrows, rvalid = reader.next_rows(int(is_read.sum()))
    j = 0
    for i in range(n):
        if is_read[i] and reader is not None:
            row, v = rrows[j], rvalid[j]; j += 1
            X[i] = row[:-1]; y = row[1:].copy(); y[max(0, v - 1):] = -1; Y[i] = y
        else:
            row, mask = packer.next_row()
            X[i] = row[:-1]; Y[i] = np.where(mask[1:] == 1, row[1:], -1)
    sl = slice(ddp_rank * args.device_batch_size, (ddp_rank + 1) * args.device_batch_size)
    return torch.from_numpy(X[sl]).to(device), torch.from_numpy(Y[sl]).to(device)

# ---- horizon and schedule
answer_tokens_per_epoch = sum(len(i) for i, _ in train_r)
steps_per_epoch = max(1, math.ceil(answer_tokens_per_epoch / ((1 - args.reading_frac) * args.total_batch_size)))
max_steps = args.max_steps if args.max_steps > 0 else max(1, round(args.max_epochs * steps_per_epoch))
print0(f"~{steps_per_epoch} steps per homework epoch; at most {max_steps} steps; eval every {args.eval_every}, patience {args.patience}")
def get_lr_multiplier(it):
    if it < args.warmup_steps:
        return (it + 1) / args.warmup_steps
    wd_start = max_steps * (1 - args.warmdown_ratio)
    if it < wd_start:
        return 1.0
    return max(0.0, (max_steps - it) / max(1, max_steps - wd_start))
def get_muon_momentum(it):
    frac = min(it / 300, 1)
    return (1 - frac) * 0.85 + frac * 0.95

def evaluate(step):
    model.eval()
    hw = evaluate_xy(model, VX, VY, args.device_batch_size, ddp_rank, ddp_world_size, device)
    rd = evaluate_sources(model, eval_reading, args.device_batch_size, ddp_rank, ddp_world_size, device, token_bytes) if eval_reading else {}
    model.train()
    print0(f"Step {step:05d} | held-out homework loss {hw:.4f} | reading " + "  ".join(f"{n} {r['loss']:.4f}" for n, r in rd.items()) + f" | epoch {packer.progress():.2f}")
    if master_process:
        os.makedirs(out_root, exist_ok=True)
        with open(os.path.join(out_root, "metrics.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "homework_loss": hw, "reading": {n: r["loss"] for n, r in rd.items()}, "epochs": packer.progress()}) + "\n")
    wandb_run.log({"step": step, "val/homework_loss": hw, **{f"val/{n}_loss": r["loss"] for n, r in rd.items()}})
    return hw, rd

# ---- loop
step, best, best_step, bad_evals = 0, float("inf"), 0, 0
best_state, best_eval = None, None
smooth, ema = 0.0, 0.9
x, y = next_batch()
while True:
    if step % args.eval_every == 0 or step >= max_steps:
        hw, rd = evaluate(step)
        if hw < best - args.min_delta:
            best, best_step, bad_evals, best_eval = hw, step, 0, {n: r["loss"] for n, r in rd.items()}
            if master_process:
                best_state = {k: v.detach().cpu().clone() for k, v in orig_model.state_dict().items()}
        else:
            bad_evals += 1
        if bad_evals >= args.patience:
            print0(f"Early stop at step {step}: no improvement for {bad_evals} evaluations (best {best:.4f} at step {best_step})")
            break
    if step >= max_steps:
        print0(f"Reached the step limit ({max_steps})")
        break
    synchronize(); t0 = time.time()
    train_loss = torch.zeros((), device=device)
    for _ in range(grad_accum_steps):
        loss = model(x, y)
        train_loss += loss.detach() / grad_accum_steps
        (loss / grad_accum_steps).backward()
        x, y = next_batch()
    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group["kind"] == "muon":
            group["momentum"] = get_muon_momentum(step)
    optimizer.step()
    model.zero_grad(set_to_none=True)
    if ddp:
        dist.all_reduce(train_loss, op=dist.ReduceOp.AVG)
    tl = train_loss.item()
    synchronize(); dt = time.time() - t0
    step += 1
    smooth = ema * smooth + (1 - ema) * tl
    mfu = 100 * num_flops_per_token * args.total_batch_size / dt / (gpu_peak_flops * ddp_world_size)
    print0(f"step {step:05d}/{max_steps} | loss: {smooth / (1 - ema ** step):.4f} | lrm: {lrm:.2f} | dt: {dt * 1000:.0f}ms | tok/sec: {int(args.total_batch_size / dt):,} | mfu: {mfu:.1f}% | homework epochs: {packer.progress():.2f}")
    if step == 1:
        gc.collect(); gc.freeze(); gc.disable()

if master_process:
    sft_meta = dict(meta, step=best_step, sft={"base": base_path, "homework": args.homework, "label": label, "format": args.format, "heldout": args.heldout, "best_homework_loss": best,
                    "best_step": best_step, "reading_at_best": best_eval, "user_config": user_config})
    save_model_only(os.path.join(out_root, "best"), best_state, sft_meta)
    print0(f"Saved the best homework model (held-out loss {best:.4f}, step {best_step}) to {os.path.join(out_root, 'best')}")
wandb_run.finish()
compute_cleanup()
