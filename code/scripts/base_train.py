"""
n1650 pretraining ("reading"): train from scratch on our token cache of pre-1701 English.

    python -m scripts.base_train --depth=18 --passes=4
    torchrun --standalone --nproc_per_node=4 -m scripts.base_train -- --depth=18 --passes=4 --resume

Differences from upstream nanochat's base_train.py (see NOTE.md for the full list):
- data: our own parquet shards via the token cache, weighted mixture of sources with a label token per piece,
  multi-epoch with a reshuffle per pass, fixed held-out shard; no FineWeb/ClimbMix
- horizon: --target-tokens or --passes (or --num-iterations), not the param:data ratio
- resumable: --resume restores model, Muon+AdamW state, step, tokens, data position and RNG; checkpoints every
  N minutes, atomically, newest 2 kept, $CKPT_HOOK run on each; works across 1/4/8 GPUs (full optimizer state)
- logs train loss, held-out loss per source label, tokens/s, MFU; no CORE eval
"""

import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import gc
import sys
import json
import time
import math
import random
import signal
import argparse
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist

from nanochat.gpt import GPT, GPTConfig, Linear
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, print_banner, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_tokenizer, get_token_bytes, get_tokenizer_dir
from nanochat.tokcache import load_cache, tokenizer_sha
from nanochat.dataloader import MixtureLoader, distributed_batches, build_eval_rows, parse_weights
from nanochat.checkpoint_manager import save_checkpoint, save_model_only, load_checkpoint, latest_checkpoint, resolve_checkpoint, checkpoint_root, CheckpointHook
from nanochat.loss_eval import evaluate_sources
from nanochat.engine import Engine
print_banner()

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="n1650: pretrain a model from scratch on pre-1701 English")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
parser.add_argument("--log-every", type=int, default=1, help="print a training line every N steps")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|tpu|cpu|mps (empty = autodetect)")
parser.add_argument("--compile", type=int, default=1, help="torch.compile the model (1) or not (0)")
# FP8 training
parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe")
# Model architecture
parser.add_argument("--depth", type=int, default=18, help="number of layers (18 = ~336M class, 20 = ~500M class; see NOTE.md)")
parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio (rounded up to head_dim)")
parser.add_argument("--n-embd", type=int, default=-1, help="explicit model dim (overrides aspect ratio; multiple of head_dim)")
parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
parser.add_argument("--window-pattern", type=str, default="L", help="sliding window pattern (keep L for SDPA / RTX 4090-5090)")
# Data
parser.add_argument("--cache-dir", type=str, default=None, help="token cache (default <base>/tokcache, from scripts.pretok)")
parser.add_argument("--mix", type=str, default="", help="token shares per source, e.g. 'eebo=0.74,doom=0.14,kjv=0.03' (empty = natural sizes; unnamed sources get 0)")
parser.add_argument("--finish-mix", type=str, default="", help="token shares for the last --finish-frac of the steps (empty = keep --mix)")
parser.add_argument("--finish-frac", type=float, default=0.1, help="fraction of steps at the end that read --finish-mix")
parser.add_argument("--mix-rates", type=str, default="", help="passes per main pass for each source, e.g. 'eebo=1,eebo_rel=0.6,early=0.5,incun=0.25,chat=0.5' (overrides --mix; shares = rate x tokens)")
parser.add_argument("--finish-rates", type=str, default="", help="the same for the last --finish-frac of the steps (overrides --finish-mix)")
parser.add_argument("--max-chat-rate", type=float, default=0.5, help="reuse cap: chat* sources may be read at most this many passes per main pass (FableBot final review, item 4)")
parser.add_argument("--tag-drop", type=float, default=0.15, help="probability of dropping each document tag on a piece")
parser.add_argument("--pin-passes", type=str, default="", help="save and pin a checkpoint when --pin-source has read these passes, e.g. '4,6,8' (never pruned)")
parser.add_argument("--pin-source", type=str, default="eebo", help="source whose passes --pin-passes counts")
parser.add_argument("--data-seed", type=int, default=1650, help="seed of cuts/shuffles/picks (fixed for a run; resume keeps it)")
# Training horizon (first one set wins: num-iterations, target-tokens, passes)
parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of optimizer steps (-1 = off)")
parser.add_argument("--target-tokens", type=float, default=-1, help="tokens to read in total, e.g. 6.5e9 (-1 = off)")
parser.add_argument("--passes", type=float, default=4.0, help="passes over the training split of the cache (tokens = passes x cache size)")
# Optimization
parser.add_argument("--device-batch-size", type=int, default=8, help="sequences per GPU per micro-step (8 fits d18 on a 32 GB 5090, use 4 on a 24 GB 4090)")
parser.add_argument("--total-batch-size", type=int, default=524288, help="tokens per optimizer step, the same on 1, 4 or 8 GPUs (gradient accumulation makes up the rest)")
parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--weight-decay", type=float, default=0.28, help="cautious weight decay for Muon (scaled by batch and horizon as upstream)")
parser.add_argument("--wd-schedule", type=str, default="cosine", choices=["cosine", "constant", "wsd"], help="Muon weight decay over the run: cosine to zero (upstream) or constant (weight-decay round 2, W1)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown (upstream's warmup-stable-decay)")
parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
# Evaluation
parser.add_argument("--eval-every", type=int, default=250, help="held-out loss per source every N steps (-1 = only at the end)")
parser.add_argument("--eval-tokens", type=int, default=524288, help="held-out tokens per source label")
parser.add_argument("--best-sources", type=str, default="eebo,doom", help="sources whose mean held-out loss picks <root>/best (all if none present)")
parser.add_argument("--best-every-minutes", type=float, default=15, help="write <root>/best at most this often")
parser.add_argument("--sample-every", type=int, default=2000, help="print a few samples every N steps (-1 = disable)")
# Checkpoints
parser.add_argument("--model-tag", type=str, default=None, help="checkpoint dir name (default d<depth>)")
parser.add_argument("--save-every-minutes", type=float, default=30, help="save a full checkpoint every N minutes (-1 = off)")
parser.add_argument("--save-every-steps", type=int, default=-1, help="also save every N steps (-1 = off)")
parser.add_argument("--keep-last", type=int, default=2, help="keep the newest N checkpoints")
parser.add_argument("--avg-snapshots", type=int, default=0, help="save N weight-only snapshots evenly over the last --avg-span-frac of the steps (the last at the final step) and write their average to <ckpt>/avg (0 = off)")
parser.add_argument("--avg-span-frac", type=float, default=0.1, help="share of the steps, at the end, that --avg-snapshots covers")
parser.add_argument("--frac-exempt", type=str, default="", help="comma list of sources --train-frac leaves whole (e.g. scan)")
parser.add_argument("--train-frac", type=float, default=1.0, help="train on a fixed random fraction of each source's documents (held-out unchanged); for small experiments")
parser.add_argument("--teacher", type=str, default=None, help="distill from this checkpoint dir (same tokenizer); off when unset")
parser.add_argument("--distill-alpha", type=float, default=0.5, help="weight on the teacher's KL term; 1 - alpha on the ordinary loss")
parser.add_argument("--distill-temp", type=float, default=1.0, help="softmax temperature for distillation")
parser.add_argument("--label-smoothing", type=float, default=0.0, help="label smoothing on the ordinary loss (control arm for distillation; evals never smooth)")
parser.add_argument("--cooldown-frac", type=float, default=-1, help="WSD: constant LR, then a linear cooldown over the last this share of the steps (overrides --warmdown-ratio; -1 = off)")
parser.add_argument("--branch-passes", type=str, default="", help="WSD save points: for each pass count P (e.g. '7,10,13') pin a checkpoint where a P-pass run would start its cooldown; resume it with --passes P to finish that branch")
parser.add_argument("--wd-ref-passes", type=float, default=-1, help="scale Muon weight decay by this fixed horizon (in passes) instead of the run's own, so a trunk and its branches share one value (-1 = off)")
parser.add_argument("--eval-split", type=int, default=0, help="1 = split each held-out source by document into dev (even docs; picks best) and test (odd docs; reported)")
parser.add_argument("--resume", type=str, nargs="?", const="auto", default=None, help="resume: 'auto' (newest in the checkpoint dir, or start fresh if none) or a checkpoint path")
parser.add_argument("--stop-after-steps", type=int, default=-1, help="save and exit after this step (schedule unchanged; for smoke tests)")
parser.add_argument("--stop-after-minutes", type=float, default=-1, help="save and exit after this many minutes of this process")
if len(sys.argv) > 1 and sys.argv[1] == "--": # upstream docs use `torchrun ... -m scripts.x -- --flag`; Python 3.12+ argparse rejects it
    del sys.argv[1]
args = parser.parse_args()
user_config = vars(args).copy()  # for logging
# -----------------------------------------------------------------------------
# Compute init and wandb logging

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
synchronize = torch.cuda.synchronize if device_type == "cuda" else (torch.accelerator.synchronize if device_type == "tpu" else lambda: None)
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else (torch.accelerator.max_memory_allocated if device_type == "tpu" else lambda: 0)
if device_type == "xla":   # TPU port step 2 (torch_xla, TPU v2-v4): lazy tensors; sync() cuts and runs the step graph
    import torch_xla, torch_xla.core.xla_model as xm
    from nanochat.common import xla_shard_batch, xla_peak_flops
    synchronize = xm.wait_device_ops
    if args.compile:
        print0("torch_xla: --compile ignored (XLA compiles the traced step graph itself)")
        args.compile = 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
elif device_type == "xla":
    gpu_device_name, gpu_peak_flops = xla_peak_flops()
    print0(f"torch_xla device: {gpu_device_name}, slice bf16 peak {gpu_peak_flops:.3g} FLOP/s")
elif device_type == "tpu":   # TPU port (30 Dec 2026): MFU against the chip's bf16 peak
    gpu_device_name = torch.tpu.get_device_properties().name
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"TPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

use_dummy_wandb = args.run == "dummy" or not master_process
if use_dummy_wandb:
    wandb_run = DummyWandb()
else:
    import wandb
    wandb_run = wandb.init(project="n1650", name=args.run, config=user_config)

from nanochat.flash_attention import USE_FA3
print0("Attention: " + ("Flash Attention 3" if USE_FA3 else "PyTorch SDPA"))
if not USE_FA3 and args.window_pattern != "L":
    print0(f"WARNING: SDPA has no fast sliding window (window_pattern='{args.window_pattern}'); use --window-pattern L")

# -----------------------------------------------------------------------------
# Tokenizer and data
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
bos_id = tokenizer.get_bos_token_id()
print0(f"Vocab size: {vocab_size:,} | labels: {', '.join(tokenizer.labels)}")
manifest, train_sources = load_cache(args.cache_dir, get_tokenizer_dir(), "train")
if args.train_frac < 1.0:
    from nanochat.tokcache import subset_sources
    _ex = set(x for x in args.frac_exempt.split(',') if x)
    train_sources = {**subset_sources({k: v for k, v in train_sources.items() if k not in _ex}, args.train_frac),
                     **{k: v for k, v in train_sources.items() if k in _ex}}
    print0(f"--train-frac {args.train_frac}: training on {sum(t.n_tokens for t in train_sources.values())/1e6:.1f}M tokens")
_, val_sources = load_cache(args.cache_dir, None, "val")
from nanochat.tokcache import label_of
label_ids = {n: tokenizer.label_id(label_of(n)) for n in set(train_sources) | set(val_sources)}
train_tokens_total = sum(s.n_tokens for s in train_sources.values())
print0(f"Token cache: train {train_tokens_total:,} tokens in {sum(s.n_docs for s in train_sources.values()):,} docs | held-out shard {manifest['val_file']}")
for n, s in sorted(train_sources.items()):
    v = val_sources.get(n)
    print0(f"  {n:16s} train {s.n_tokens / 1e6:10.2f}M tokens {s.n_docs:7d} docs | held-out {(v.n_tokens if v else 0) / 1e6:8.2f}M")

# -----------------------------------------------------------------------------
# Initialize the Model

def build_model_meta(depth, n_embd=-1):
    """Build a model on meta device for a given depth (shapes/dtypes only, no data)."""
    base_dim = depth * args.aspect_ratio if n_embd <= 0 else n_embd
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    config = GPTConfig(
        sequence_len=args.max_seq_len, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern=args.window_pattern,
    )
    with torch.device("meta"):
        model_meta = GPT(config)
    return model_meta

model = build_model_meta(args.depth, args.n_embd)
model_config = model.config
model_config_kwargs = asdict(model_config)
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
model.to_empty(device=device)
model.init_weights()

# Resume?
model_tag = args.model_tag if args.model_tag else f"d{args.depth}"
ckpt_root = checkpoint_root("base", model_tag)
resume_path = None
if args.resume == "auto":
    resume_path = latest_checkpoint(ckpt_root)
    print0(f"--resume auto: {'resuming from ' + resume_path if resume_path else 'no checkpoint in ' + ckpt_root + ', starting fresh'}")
elif args.resume:
    resume_path = resolve_checkpoint(args.resume)
resuming = resume_path is not None
if resuming:
    model_data, optim_data, ckpt_meta, train_state = load_checkpoint(resume_path, device, load_optimizer=True, load_train_state=True)
    assert ckpt_meta["model_config"] == model_config_kwargs, f"model config differs from the checkpoint:\n{ckpt_meta['model_config']}\nvs\n{model_config_kwargs}"
    assert ckpt_meta.get("tokenizer_sha256") == manifest["tokenizer_sha256"], "checkpoint was trained with a different tokenizer"
    if device_type == "xla":
        model_data = {k: v.to(device) for k, v in model_data.items()}
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data
    print0(f"Resumed model from {resume_path} (step {train_state['step']}, saved on {ckpt_meta.get('world_size')} rank(s))")

# FP8 (upstream; H100+ only, not used on the RTX path)
if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn
        def fp8_module_filter(mod, fqn):
            return isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0 and min(mod.in_features, mod.out_features) >= 128
        convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name(args.fp8_recipe), module_filter_fn=fp8_module_filter)

teacher = None
if args.teacher:
    from nanochat.checkpoint_manager import model_from_state
    teachers = []
    for tpath in args.teacher.split(","):  # several paths = an ensemble: the target is the mean of their probabilities
        t_data, _, t_meta, _ = load_checkpoint(resolve_checkpoint(tpath), device)
        assert t_meta["model_config"]["vocab_size"] == vocab_size, "teacher vocab differs"
        assert t_meta.get("tokenizer_sha256") in (None, manifest["tokenizer_sha256"]), "teacher was trained with a different tokenizer"
        assert t_meta["model_config"]["sequence_len"] >= args.max_seq_len, "teacher context shorter than --max-seq-len"
        tm = model_from_state(t_meta["model_config"], t_data, device, phase="eval")
        del t_data
        for q in tm.parameters():
            q.requires_grad_(False)
        if args.compile:
            tm = torch.compile(tm, dynamic=False)
        teachers.append(tm)
        print0(f"Distilling from {tpath} (depth {t_meta['model_config']['n_layer']}, alpha {args.distill_alpha}, T {args.distill_temp})")
    if len(teachers) > 1:
        assert args.distill_temp == 1.0, "an ensemble teacher averages probabilities at T = 1"
        print0(f"Ensemble teacher: {len(teachers)} models, target = mean of their probabilities")
    from nanochat.gpt import mean_prob_logits
    def teacher(inp):  # one teacher: its logits; several: log of their mean probability
        if len(teachers) == 1:
            return teachers[0](inp)
        acc = None  # streamed: one teacher's logits in memory at a time (same result as mean_prob_logits)
        for tm in teachers:
            lp = torch.log_softmax(tm(inp).float(), dim=-1)
            acc = lp if acc is None else torch.logaddexp(acc, lp, out=acc)
            del lp
        return acc - math.log(len(teachers))
orig_model = model # uncompiled, for saving, evaluation with odd shapes, and sampling
if args.compile:
    model = torch.compile(model, dynamic=False)

# -----------------------------------------------------------------------------
# Sizes, horizon, batch, LR and weight decay scaling

param_counts = orig_model.num_scaling_params()
print0("Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts['total']
num_scaling_params = param_counts['transformer_matrices'] + param_counts['lm_head']
print0(f"Total {num_params:,} | without value embeddings {num_params - param_counts['value_embeds']:,} | scaling (matrices + lm_head) {num_scaling_params:,}")
num_flops_per_token = orig_model.estimate_flops()
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

total_batch_size = args.total_batch_size
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
assert total_batch_size % world_tokens_per_fwdbwd == 0, f"--total-batch-size {total_batch_size} must be a multiple of device_batch_size x seq_len x GPUs = {world_tokens_per_fwdbwd}"
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} tokens on {ddp_world_size} rank(s) => gradient accumulation steps: {grad_accum_steps}")

if args.num_iterations > 0:
    num_iterations = args.num_iterations
    print0(f"Horizon: {num_iterations:,} steps (--num-iterations)")
elif args.target_tokens > 0:
    num_iterations = max(1, round(args.target_tokens / total_batch_size))
    print0(f"Horizon: {num_iterations:,} steps for --target-tokens {args.target_tokens:.3e}")
else:
    assert args.passes > 0, "set --num-iterations, --target-tokens or --passes"
    num_iterations = max(1, round(args.passes * train_tokens_total / total_batch_size))
    print0(f"Horizon: {num_iterations:,} steps for --passes {args.passes} over {train_tokens_total:,} tokens")
target_tokens = total_batch_size * num_iterations
print0(f"Total training tokens: {target_tokens:,} = {target_tokens / train_tokens_total:.2f} passes over the cache (the mixture decides how often each source is read)")
print0(f"Tokens : scaling params ratio: {target_tokens / num_scaling_params:.2f} | FLOPs estimate: {num_flops_per_token * target_tokens:e}")

# upstream's muP-style transfer from its d12 reference; kept, with our token horizon in place of the ratio
B_REF = 2**19
D_REF = 12 * (lambda c: c['transformer_matrices'] + c['lm_head'])(build_model_meta(12).num_scaling_params())
batch_lr_scale = (total_batch_size / B_REF) ** 0.5
if batch_lr_scale != 1.0:
    print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})")
wd_tokens = target_tokens if args.wd_ref_passes <= 0 else round(args.wd_ref_passes * train_tokens_total / total_batch_size) * total_batch_size
weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / wd_tokens)
print0(f"Muon weight decay: {args.weight_decay} -> {weight_decay_scaled:.6f} (scaled by batch and horizon)")

optimizer = orig_model.setup_optimizer(
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    matrix_lr=args.matrix_lr * batch_lr_scale,
    weight_decay=weight_decay_scaled,
)
if resuming:
    assert optim_data is not None, f"{resume_path} has no optim.pt"
    optimizer.load_full_state_dict(optim_data)
    del optim_data
    print0("Restored optimizer state (Muon + AdamW)")

scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None

# -----------------------------------------------------------------------------
# Data loader, mixture schedule, held-out sets

def rates_to_weights(spec, what):
    rates = parse_weights(spec)
    for n, r in rates.items():
        if n.startswith("chat") and r > args.max_chat_rate + 1e-9:
            raise SystemExit(f"{what}: {n}={r} breaks the reuse cap (--max-chat-rate {args.max_chat_rate})")
    return {n: r * train_sources[n].n_tokens for n, r in rates.items() if n in train_sources}
mix = rates_to_weights(args.mix_rates, "--mix-rates") if args.mix_rates else parse_weights(args.mix)
finish_mix = rates_to_weights(args.finish_rates, "--finish-rates") if args.finish_rates else parse_weights(args.finish_mix)
finish_start = num_iterations - round(args.finish_frac * num_iterations) if finish_mix else num_iterations + 1
loader = MixtureLoader(train_sources, label_ids, bos_id, args.max_seq_len, weights=mix, seed=args.data_seed, log=print0, tag_drop=args.tag_drop)
no_target_ids = sorted(tokenizer.label_id(n) for n in tokenizer.labels)  # tags and labels are never trained as targets
print0("Mixture (token shares): " + ", ".join(f"{n} {w:.3f}" for n, w in loader.token_share.items()))
if finish_mix:
    print0(f"Finish mixture from step {finish_start}: {args.finish_mix}")
batch_step = [0] # the optimizer step that the next batch made by the loader belongs to
mix_phase = ["main"]
def before_next(ld):
    phase = "finish" if batch_step[0] >= finish_start else "main"
    if phase != mix_phase[0]:
        ld.set_weights(finish_mix if phase == "finish" else mix)
        mix_phase[0] = phase
        print0(f"Mixture switched to {phase}: " + ", ".join(f"{n} {w:.3f}" for n, w in ld.token_share.items()))

if resuming:
    loader.load_state_dict(train_state["loader"])
    batch_step[0] = train_state["step"]
train_iter = distributed_batches(loader, args.device_batch_size, ddp_rank, ddp_world_size, device, before_next, no_target_ids)
x, y, state_before = next(train_iter)
if device_type == "xla":
    xla_shard_batch(x, y)

eval_sets, test_sets = {}, {}
for n, s in sorted(val_sources.items()):
    rows, valid = build_eval_rows(s, label_ids[n], bos_id, args.max_seq_len, args.eval_tokens, doc_parity=0 if args.eval_split else None)
    if len(rows):
        eval_sets[n] = (rows, valid)
    if args.eval_split:
        rows, valid = build_eval_rows(s, label_ids[n], bos_id, args.max_seq_len, args.eval_tokens, doc_parity=1)
        if len(rows):
            test_sets[n] = (rows, valid)
print0("Held-out rows per source: " + ", ".join(f"{n} {len(r)}" for n, (r, _) in eval_sets.items()) + (" (dev: even documents)" if args.eval_split else ""))
if test_sets:
    print0("Test rows per source: " + ", ".join(f"{n} {len(r)}" for n, (r, _) in test_sets.items()) + " (odd documents; reported, never used to pick)")
best_sources = [n for n in args.best_sources.split(",") if n in eval_sets] or list(eval_sets)

warmdown_share = args.cooldown_frac if args.cooldown_frac > 0 else args.warmdown_ratio
if args.cooldown_frac > 0:
    print0(f"WSD schedule: constant LR, cooldown over the last {args.cooldown_frac:.0%} of {num_iterations:,} steps (from step {num_iterations - round(args.cooldown_frac * num_iterations):,})")
def get_lr_multiplier(it):
    warmup_iters = args.warmup_steps
    warmdown_iters = round(warmdown_share * num_iterations)
    if it < warmup_iters:
        return (it + 1) / warmup_iters
    elif it <= num_iterations - warmdown_iters:
        return 1.0
    else:
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

def get_muon_momentum(it):
    warmdown_iters = round(warmdown_share * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    elif it >= warmdown_start:
        progress = (it - warmdown_start) / max(1, warmdown_iters)
        return 0.97 * (1 - progress) + 0.90 * progress
    else:
        return 0.97

def get_weight_decay(it):
    if args.wd_schedule == "constant":
        return weight_decay_scaled
    if args.wd_schedule == "wsd":  # same shape as the LR: constant, then down in the cooldown (shared by a trunk and its branches)
        return weight_decay_scaled * get_lr_multiplier(it)
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

# -----------------------------------------------------------------------------
# Loop state

if not resuming:
    step = 0
    loop = {"smooth_train_loss": 0.0, "total_training_time": 0.0, "best_score": float("inf"), "last_eval": None}
else:
    step = train_state["step"]
    loop = train_state["loop"]
    if train_state.get("num_iterations") != num_iterations:
        print0(f"WARNING: horizon changed since the checkpoint ({train_state.get('num_iterations')} -> {num_iterations} steps): the LR schedule shifts")
    if train_state.get("total_batch_size") != total_batch_size:
        print0(f"WARNING: tokens per step changed since the checkpoint ({train_state.get('total_batch_size')} -> {total_batch_size})")
    # RNG (training itself draws no random numbers; restored anyway so that sampling etc. continues identically)
    rng = train_state["rng"]
    torch.set_rng_state(rng["torch"])
    if device_type == "cuda" and rng.get("cuda") is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    np.random.set_state(rng["numpy"]); random.setstate(rng["python"])
resume_step = step

meta_common = {
    "model_config": model_config_kwargs, "user_config": user_config, "tokenizer_sha256": manifest["tokenizer_sha256"],
    "labels": tokenizer.labels, "max_seq_len": args.max_seq_len, "total_batch_size": total_batch_size,
    "num_iterations": num_iterations, "param_counts": param_counts,
}
hook = CheckpointHook()
metrics_path = os.path.join(ckpt_root, "metrics.jsonl")
def log_metrics(d):
    if master_process:
        os.makedirs(ckpt_root, exist_ok=True)
        with open(metrics_path, "a") as f:
            f.write(json.dumps(d) + "\n")

def do_save(step, pin=None):
    """Collective: every rank takes part in gathering the optimizer state; rank 0 writes."""
    t0 = time.time()
    optim_full = optimizer.full_state_dict()
    if master_process:
        train_state_out = {
            "step": step, "tokens": step * total_batch_size, "num_iterations": num_iterations, "total_batch_size": total_batch_size,
            "loader": state_before, "loop": loop,
            "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if device_type == "cuda" else None,
                    "numpy": np.random.get_state(), "python": random.getstate()},
        }
        meta = dict(meta_common, step=step, tokens=step * total_batch_size, world_size=ddp_world_size,
                    last_eval=loop.get("last_eval"), time=time.strftime("%Y-%m-%d %H:%M:%S"))
        model_state = {k: v.detach().cpu() for k, v in orig_model.state_dict().items()}
        save_checkpoint(ckpt_root, step, model_state, optim_full, meta, train_state_out, keep=args.keep_last, hook=hook, pin=pin)
        print0(f"checkpoint at step {step} took {time.time() - t0:.1f}s")
    if ddp:
        dist.barrier()

snap_steps = set()
if args.avg_snapshots > 0:
    span = max(1, round(args.avg_span_frac * num_iterations))
    snap_steps = {num_iterations - round(span * i / args.avg_snapshots) for i in range(args.avg_snapshots)}
    print0(f"Checkpoint averaging: snapshots at steps {sorted(snap_steps)}")

def save_snapshot(step):
    if not master_process: return
    from nanochat.checkpoint_manager import save_model_only
    state = {k: v.detach().to("cpu", torch.bfloat16) if v.is_floating_point() else v.detach().cpu()
             for k, v in orig_model.state_dict().items()}
    save_model_only(os.path.join(ckpt_root, "snapshots", f"step_{step:06d}"), state, dict(meta_common, step=step))

def write_average():
    if not master_process: return
    from nanochat.checkpoint_manager import average_models
    d = os.path.join(ckpt_root, "snapshots")
    paths = sorted(os.path.join(d, n) for n in os.listdir(d)) if os.path.isdir(d) else []
    if len(paths) >= 2:
        average_models(paths, os.path.join(ckpt_root, "avg"))

# stop on SIGTERM / SIGINT at the next step boundary, after saving
stop_signal = [False]
def _on_signal(signum, frame):
    stop_signal[0] = True
    print(f"[rank {ddp_rank}] got signal {signum}: will save and stop after this step", flush=True)
signal.signal(signal.SIGTERM, _on_signal)
signal.signal(signal.SIGINT, _on_signal)

def agree(*flags):
    """All ranks take the OR of every rank's flags (rank 0's clock decides time-based saves)."""
    t = torch.tensor([float(f) for f in flags], device=device)
    if ddp:
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return [bool(v) for v in t.tolist()]

def run_eval(step):
    model.eval()
    res = evaluate_sources(model, eval_sets, args.device_batch_size, ddp_rank, ddp_world_size, device, token_bytes, no_target_ids)
    model.train()
    score = float(np.mean([res[n]["loss"] for n in best_sources])) if best_sources else float("inf")
    print0(f"Step {step:05d} | held-out loss " + "  ".join(f"{n} {r['loss']:.4f}" for n, r in res.items()) + f" | best-score({'+'.join(best_sources)}) {score:.4f}")
    test = None
    if test_sets:
        model.eval()
        test = evaluate_sources(model, test_sets, args.device_batch_size, ddp_rank, ddp_world_size, device, token_bytes, no_target_ids)
        model.train()
        tscore = float(np.mean([test[n]["loss"] for n in best_sources if n in test])) if best_sources else float("inf")
        print0(f"Step {step:05d} | test loss " + "  ".join(f"{n} {r['loss']:.4f}" for n, r in test.items()) + f" | test-score {tscore:.4f}")
    log_metrics({"step": step, "tokens": step * total_batch_size, "eval": res, "score": score, **({"test": test} if test else {})})
    wandb_run.log({"step": step, **{f"val/{n}_loss": r["loss"] for n, r in res.items()}, **{f"val/{n}_bpb": r["bpb"] for n, r in res.items()}})
    return res, score

# -----------------------------------------------------------------------------
# Training loop
t_process = time.time()
last_save_time = time.time()
last_best_time = 0.0
pin_passes = sorted(float(p) for p in args.pin_passes.split(",") if p.strip())
branch_steps = {}  # WSD: step -> pass count whose cooldown starts there
if args.branch_passes:
    assert args.cooldown_frac > 0, "--branch-passes needs --cooldown-frac"
    for P in (float(p) for p in args.branch_passes.split(",") if p.strip()):
        nP = max(1, round(P * train_tokens_total / total_batch_size))
        sP = nP - round(args.cooldown_frac * nP)
        if sP < num_iterations:
            branch_steps[sP] = P
    print0("WSD branch save points: " + ", ".join(f"{P:g} passes at step {s:,}" for s, P in sorted(branch_steps.items())))
def loader_passes_from_state(st):
    """Passes read by one source from its saved state {epoch, cursor} (cursor / pieces in that pass)."""
    name = args.pin_source
    if name not in loader.sources:
        return 0.0
    if st["epoch"] not in _pieces_per_pass:
        _pieces_per_pass[st["epoch"]] = len(loader._build(name, st["epoch"])[0])
    return st["epoch"] + st["cursor"] / max(1, _pieces_per_pass[st["epoch"]])
_pieces_per_pass = {}
print0(f"Starting at step {step}/{num_iterations} ({step * total_batch_size:,} tokens done)")
while True:
    last_step = step == num_iterations

    # held-out loss per source label (all ranks)
    if eval_sets and ((args.eval_every > 0 and step % args.eval_every == 0) or last_step):
        res, score = run_eval(step)
        loop["last_eval"] = {n: r["loss"] for n, r in res.items()}
        if score < loop["best_score"] and step > 0 and (last_step or time.time() - last_best_time > args.best_every_minutes * 60):
            loop["best_score"] = score
            last_best_time = time.time()
            if master_process:
                save_model_only(os.path.join(ckpt_root, "best"), {k: v.detach().cpu() for k, v in orig_model.state_dict().items()},
                                dict(meta_common, step=step, tokens=step * total_batch_size, score=score, eval=loop["last_eval"]))

    # samples (rank 0, uncompiled model)
    # (skipped under torch_xla: the KV-cache sampler uses torch.accelerator APIs that XLA lacks; sample after export)
    if args.sample_every > 0 and master_process and step > 0 and device_type != "xla" and (last_step or step % args.sample_every == 0):
        orig_model.eval()
        engine = Engine(orig_model, tokenizer)
        for lab, text in [("eebo", "Of the end of the world,"), ("doom", "The signs of the last days are these:"), ("kjv", "And it came to pass")]:
            if lab not in tokenizer.labels:
                continue
            toks = [bos_id, tokenizer.label_id(lab)] + tokenizer.encode(text)
            out, _ = engine.generate_batch(toks, num_samples=1, max_tokens=48, temperature=0.8, top_k=50, seed=step)
            print0(f"  <{lab}> {tokenizer.decode(out[0][2:])!r}")
        orig_model.train()

    # checkpoint: time-based (rank 0 decides), step-based, on a signal, at stop-after, at the end
    stop_now = (args.stop_after_steps > 0 and step >= args.stop_after_steps and step != resume_step) or \
               (args.stop_after_minutes > 0 and time.time() - t_process > args.stop_after_minutes * 60)
    timed = master_process and args.save_every_minutes > 0 and time.time() - last_save_time > args.save_every_minutes * 60
    stepped = args.save_every_steps > 0 and step % args.save_every_steps == 0
    timed, stop_any, stop_now = agree(timed, stop_signal[0], stop_now)
    pin = None
    if pin_passes and step != resume_step:
        done = state_before["src"].get(args.pin_source)   # loader state at the start of the next batch
        if done is not None:
            p_now = loader_passes_from_state(done)
            due = [p for p in pin_passes if p <= p_now and p not in loop.setdefault("pinned", [])]
            if due:
                pin = f"{args.pin_source} {max(due):g} passes"
                loop["pinned"].extend(due)
    if step in branch_steps and step != resume_step:
        pin = (pin + "; " if pin else "") + f"branch {branch_steps[step]:g}p"
    if step in snap_steps and step != resume_step:
        save_snapshot(step)
    if step != resume_step and (last_step or timed or stepped or stop_any or stop_now or pin):
        do_save(step, pin=pin)
        last_save_time = time.time()
    if last_step and snap_steps:
        write_average()
    if last_step or stop_any or stop_now:
        if not last_step:
            print0(f"Stopping at step {step} (resume with --resume)")
        break

    # -------------------------------------------------------------------------
    # one optimizer step: grad_accum_steps micro-batches on every rank
    synchronize()
    t0 = time.time()
    train_loss = torch.zeros((), device=device)
    for micro_step in range(grad_accum_steps):
        if teacher is not None:
            with torch.no_grad():
                t_logits = teacher(x)
                if step == 0 and micro_step == 0:
                    t_ce = torch.nn.functional.cross_entropy(t_logits.view(-1, t_logits.size(-1)).float(), y.view(-1), ignore_index=-1)
                    print0(f"TEACHER_CHECK first-batch teacher loss {t_ce.item():.4f}")
            loss = model(x, y, teacher_logits=t_logits, distill_alpha=args.distill_alpha, distill_temp=args.distill_temp, label_smoothing=args.label_smoothing)
            del t_logits
        else:
            loss = model(x, y, label_smoothing=args.label_smoothing)
        train_loss += loss.detach() / grad_accum_steps # mean over the micro-batches (and ranks, below)
        loss = loss / grad_accum_steps
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        batch_step[0] = step if micro_step < grad_accum_steps - 1 else step + 1
        x, y, state_before = next(train_iter) # prefetch; state_before = loader state just before this batch
        if device_type == "xla":
            xla_shard_batch(x, y)
    lrm = get_lr_multiplier(step)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    if scaler is not None:
        scaler.unscale_(optimizer)
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
    if device_type == "xla":
        torch_xla.sync()   # run this step's graph on the TPU
    if ddp:
        dist.all_reduce(train_loss, op=dist.ReduceOp.AVG)
    train_loss_f = train_loss.item()
    synchronize()
    dt = time.time() - t0
    # -------------------------------------------------------------------------

    ema_beta = 0.9
    loop["smooth_train_loss"] = ema_beta * loop["smooth_train_loss"] + (1 - ema_beta) * train_loss_f
    debiased_smooth_loss = loop["smooth_train_loss"] / (1 - ema_beta**(step + 1))
    tok_per_sec = int(total_batch_size / dt)
    mfu = 100 * num_flops_per_token * total_batch_size / dt / (gpu_peak_flops * ddp_world_size)
    if step - resume_step > 10:
        loop["total_training_time"] += dt
    step += 1
    tokens_done = step * total_batch_size
    if step % args.log_every == 0 or step == num_iterations:
        eta = (num_iterations - step) * dt / 60
        print0(f"step {step:05d}/{num_iterations:05d} ({100 * step / num_iterations:.2f}%) | loss: {debiased_smooth_loss:.4f} | lrm: {lrm:.2f} | dt: {dt * 1000:.0f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.1f}% | tokens: {tokens_done / 1e9:.4f}B ({tokens_done / train_tokens_total:.2f} passes) | train time: {loop['total_training_time'] / 60:.1f}m | eta: {eta:.1f}m")
    if step % 100 == 0 or step == num_iterations:
        log_metrics({"step": step, "tokens": tokens_done, "loss": debiased_smooth_loss, "lrm": lrm, "tok_per_sec": tok_per_sec, "mfu": mfu, "passes": loader.passes()})
        wandb_run.log({"step": step, "train/loss": debiased_smooth_loss, "train/lrm": lrm, "train/tok_per_sec": tok_per_sec, "train/mfu": mfu})

    if step == resume_step + 1:
        gc.collect(); gc.freeze(); gc.disable()
    elif step % 5000 == 0:
        gc.collect()

print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {loop['total_training_time'] / 60:.2f}m")
print0("Passes per source: " + ", ".join(f"{n} {p:.2f}" for n, p in loader.passes().items()))
if master_process:
    hook.wait(timeout=6 * 3600) # let the last upload finish
wandb_run.finish()
compute_cleanup()
