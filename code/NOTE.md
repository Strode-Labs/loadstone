# n1650: nanochat adapted to pre-1701 English

This directory is a copy of **karpathy/nanochat** (MIT, see `LICENSE`, kept unchanged) at upstream commit
`92d63d4e8bb4df75c3b71618f31ddde2378b2bcd` (2026-07-03, "clean up fragile code"), changed to train a model
from scratch on English printed before 1701 (EEBO-TCP plus a few period sources), with source label tokens,
several passes over a limited corpus, resumable checkpoints, homework (SFT) with early stopping, and best-of-N
serving. Upstream's web data (FineWeb/ClimbMix), CORE/MMLU/GSM8K/ARC/HumanEval evals, RL and tool tasks are
not in this path.

Everything below was run on CPU only (4 cores, no GPU) by `test/n1650_smoke.sh`. GPU behaviour (speed,
memory, MFU, NCCL) is not tested.

## Pipeline

```
converter (separate)  ->  parquet shards          (schema below)
scripts.tok_train     ->  <base>/tokenizer/        (BPE, trained on the training shards only)
scripts.pretok        ->  <base>/tokcache/         (token ids per source, built once)
scripts.base_train    ->  <base>/base_checkpoints/<tag>/ckpt_<step>/, best/, metrics.jsonl
scripts.chat_sft      ->  <base>/sft_checkpoints/<tag>/best/, metrics.jsonl
scripts.export        ->  <dir>/model.safetensors, config.json, tokenizer/
scripts.serve         ->  HTTP POST /ask (best-of-N), or --once
```
`<base>` is `$NANOCHAT_BASE_DIR` (default `~/.cache/nanochat`). Shards are read from `--data-dir`, else
`$N1650_DATA_DIR`, else `<base>/n1650_data`.

## Corpus schema (what the converter must write)

A directory of parquet files, the same layout upstream's dataset used:

```
shard_00000.parquet
shard_00001.parquet
...
shard_NNNNN.parquet     <- the LAST file in sorted name order is the fixed held-out shard
                           (or name another one with --val-shard on tok_train and pretok)
```

Columns of every shard (Arrow types; extra columns are ignored):

| column   | type             | required | meaning |
|----------|------------------|----------|---------|
| `text`   | `string` (utf-8) | yes      | one document: a whole work or a part of one, plain text, no markup. Paragraphs separated by `\n`. Empty texts are skipped. |
| `source` | `string`         | yes      | source label without brackets: `eebo`, `doom`, `kjv`, `prophets`, ... Must be one of the labels the tokenizer was trained with (pretok stops with an error otherwise). |
| `id`     | `string`         | no       | stable document id (e.g. TCP id `A00001`). Not used by training. |
| `year`   | `int32`          | no       | year printed. Not used by training (the converter enforces < 1701). |

- Row groups of about 1,000 documents (`pq.write_table(..., row_group_size=1000)`) keep memory low;
  any size works.
- Write to `name.parquet.tmp` and rename: files ending in `.tmp` are ignored.
- The held-out shard should hold whole works only, with other editions of those works removed from the
  training shards (the plan: ~300 works, ~1M tokens). It can contain any mix of sources; held-out loss is
  reported per source found in it.
- The "doom shelf" is simply a source: the converter writes those books with `source = "doom"` (and NOT
  again as `eebo`, unless double reading is wanted; reading more often is better done with `--mix`).
- Reference writer: `scripts/make_toy_corpus.py` (used by the smoke test).

## Token cache

`python -m scripts.pretok` writes `<base>/tokcache/` (or `--cache-dir`, `$N1650_TOKCACHE_DIR`):

```
manifest.json                tokenizer sha256, vocab size, dtype, file list, per split/source token+doc counts
train/<source>.tokens        concatenated token ids of all documents of that source (uint16; uint32 if vocab > 65536)
train/<source>.docs.npy      int64 document offsets, length docs + 1
val/<source>.tokens, val/<source>.docs.npy
```
No BOS/label tokens are stored. ~1.6B tokens is ~3.2 GB. Training refuses a cache made with another tokenizer.

## How reading works (nanochat/dataloader.py)

- At the start of each pass over a source, every document is cut into pieces of at most T-1 tokens
  (T = `--max-seq-len`, 2048) at a random phase (so the cut points move every pass), and the pieces are
  shuffled. The randomness depends only on (`--data-seed`, source, pass number).
- Each piece goes into a row as `<|bos|><label>` + tokens. Rows (T+1 tokens) are packed with no gaps: a piece
  that does not fit is split and its tail starts the next row (again behind `<|bos|><label>`). Nothing is
  cropped away (upstream's BOS-aligned loader dropped ~35% of tokens). Only when fewer than 8 slots remain is
  a row padded, and padded targets are masked.
- `--mix eebo=0.74,doom=0.14,...` gives **token shares** (the piece picker corrects for piece length).
  Unnamed sources get 0 (a NOTE is printed). Empty `--mix` = natural proportions. `--finish-mix` with
  `--finish-frac 0.1` switches the shares for the last 10% of steps.
- A source finishing its pass starts a new pass with new cuts and a new order; per-source passes are logged
  at the end and in `metrics.jsonl`.
- All ranks build the same global row stream and take their own slice, so the data order per optimizer step
  is the same on 1, 4 or 8 GPUs, and the loader state is tiny (pass and cursor per source, the carried
  tail, the picker RNG state).
- Held-out: for each source in the held-out shard, its documents in order, cut into T-1 pieces, one per row,
  up to `--eval-tokens` (default 524,288) tokens per source. Loss excludes the label token.

## Model sizes (vocab 32,768, value embeddings on alternate layers, head_dim 128)

| --depth | dim  | heads | total (all params) | value embeds | **total without value embeds** | transformer matrices | wte | lm_head | scaling (matrices + lm_head) | GFLOP/token (train) |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 1024 | 8  | 536,871,738 | 268,435,456 | 268,436,282 | 201,327,360 | 33,554,432 | 33,554,432 | 234,881,792 | 1.81 |
| **18** | 1152 | 9  | **701,891,594** | 339,738,624 | **362,152,970** | 286,655,436 | 37,748,736 | 37,748,736 | **324,404,172** | 2.46 |
| **20** | 1280 | 10 | **896,533,746** | 419,430,400 | **477,103,346** | 393,217,200 | 41,943,040 | 41,943,040 | **435,160,240** | 3.24 |
| 22 | 1408 | 11 | 1,123,157,490 | 507,510,784 | 615,646,706 | 523,371,948 | 46,137,344 | 46,137,344 | 569,509,292 | 4.18 |

Which count: "~336M" and "~500M" here mean **total without value embeddings** (comparable with the old
Stage 2 model's 336M: GPT-2-style transformer + embeddings). So **d18 = the ~336M class (362M)** and
**d20 = the ~500M class (477M)**. Value embeddings are per-token lookup tables (no matmul FLOPs) that add
340M (d18) / 419M (d20) parameters on top. nanochat's own "scaling params" (matrices + lm_head) are 324M / 435M.
At 6.5B tokens read: d18 = 20 tokens per scaling param (Chinchilla-like), d20 = 15.
(`--n-embd` sets the width directly, e.g. `--depth 24 --n-embd 1024` is the old 24x1024 shape: 369M without VE.)

## Training (scripts/base_train.py)

- Horizon: `--num-iterations`, else `--target-tokens` (e.g. `6.5e9`), else `--passes` (default 4) x the
  training tokens in the cache. Not upstream's param:data ratio. Upstream's weight-decay and LR transfer
  rules are kept, fed with this token horizon.
- Batch: `--total-batch-size` tokens per optimizer step (default 524,288 = 2^19, upstream's reference) is the
  same on any number of GPUs; gradient accumulation = total / (device batch x seq len x GPUs). For the
  handoff's ~262k tokens/step use `--total-batch-size 262144` (LRs are sqrt-scaled automatically).
- Schedule: upstream's warmup / constant / linear warmdown (65% of steps, to 5%), Muon momentum and
  weight-decay schedules, all functions of the step, so resume is exact.
- Attention: PyTorch SDPA, `--window-pattern L` (default), bf16 (auto on SM80+). FA3 only if `N1650_FA3=1`
  (it downloads kernels from the HF hub; not wanted on RTX 4090/5090).
- Logging per step: train loss (mean over micro-batches and ranks, EMA), LR multiplier, ms/step, tokens/s,
  MFU, tokens read, passes. Every `--eval-every` steps: held-out loss per source label. Samples with
  `<eebo>`, `<doom>`, `<kjv>` every `--sample-every` steps. JSON lines in `<root>/metrics.jsonl`.
  MFU uses upstream's peak table (RTX 5090 209.5 TFLOPS, 4090 165.2); GeForce cards may run bf16 with
  fp32 accumulation at half that rate, so MFU on them can read low. Not checked.
- `<root>/best/` (model only) holds the lowest mean held-out loss over `--best-sources` (default eebo,doom),
  written at most every `--best-every-minutes`.

### Checkpoints and resume

- Every `--save-every-minutes` (default 30; rank 0's clock, agreed by all ranks) and/or
  `--save-every-steps`, on SIGTERM/SIGINT (at the next step boundary), at `--stop-after-steps` /
  `--stop-after-minutes`, and at the end.
- `<root>/ckpt_<step:08d>/` = `model.pt` (fp32/bf16 as trained), `optim.pt` (**full** Muon + AdamW state,
  gathered from all ranks), `train_state.pt` (step, tokens, loader state, RNG states, EMA loss, timers,
  best score), `meta.json` (written last). Written to `ckpt_<step>.tmp/`, fsynced, renamed. Newest
  `--keep-last` (2) kept.
- `CKPT_HOOK`: if set, `$CKPT_HOOK <checkpoint dir>` runs in the background after each save (also
  `$CKPT_PATH`). Its exit code is logged. A checkpoint whose hook is still running is not deleted; the
  trainer waits up to 6 h for the last hook before exiting.
- `--resume` (= `--resume auto`): newest complete checkpoint in `<root>`, or start fresh if there is none,
  so the same command line can be used to start and to restart. `--resume <path>` for a given checkpoint.
  Restores model, optimizer, step, tokens, data position (the exact next batch) and RNG. Because the
  optimizer state is stored unsharded, a run can resume on a different number of GPUs.
- Size: d18 is ~2.1 GB of model (fp32 matrices, bf16 embeddings) + ~3 GB of optimizer state per checkpoint (estimate). The Cloudflare drop
  box (~1 GB, 20 MB parts) cannot hold that; the hook needs another destination (or the box's own disk, or
  model-only uploads of `best/`).

## Homework (scripts/chat_sft.py)

- `--homework a.jsonl,b.jsonl`: lines `{"q": "...", "a": "..."}` (optional `"label"`). Deduplicated by
  normalised question. Held-out = `--val-frac` (5%, at most `--val-max` 2,000) of the distinct questions,
  chosen by a hash of the question.
- Rendered in nanochat's chat format: `<|bos|>[<label>]<|user_start|>q<|user_end|><|assistant_start|>a<|assistant_end|>`,
  loss on the answer and `<|assistant_end|>` only. `--label catechism` puts that voice label in every
  conversation (the label must exist in the tokenizer).
- `--reading-frac 0.2`: that fraction of rows is ordinary reading from the token cache (`--reading-mix`).
- Early stopping: held-out homework loss every `--eval-every` steps; the best model is kept in memory;
  stop after `--patience` (3) evaluations without an improvement of `--min-delta`, or at `--max-epochs` (3).
  Only the best is saved (`sft_checkpoints/<tag>/best`). Held-out reading loss per source is logged too.
- LRs: the base run's, sqrt-scaled to `--total-batch-size` (default 65,536), times `--init-lr-frac` (0.8),
  no weight decay, optimizer moments warm-started from the base checkpoint.

## Serving

- `nanochat/bestofn.py`: N candidates (default 16) in one batch through the KV-cache `Engine` (one prefill,
  N rows), each with its mean log-probability. Pluggable judge (`--judge package.module:function`,
  signature `judge(question, answer, finished, mean_logprob) -> (score or None, reason)`). Default judge
  rejects unfinished answers, fewer than 6 words, any 8-word run copied from the question, any repeated
  4-word run (loop); score = mean log-prob + overlap with the question's non-stopwords.
- `--format chat` (after homework) or `--format catechism` (`<|bos|><label>Quest. q\nAnsw.`, for a raw
  reading model, one answer line).
- `scripts/serve.py`: stdlib HTTP server, `POST /ask {"question": ..., "n": 16, "label": ...}` ->
  `{"answer", "candidates": [{text, score, rejected, mean_logprob, tokens}], "accepted", "seconds"}`,
  `GET /` info, `GET /health`, CORS open, one request at a time. `--once "question"` prints one answer.
- `scripts/export.py`: checkpoint -> `model.safetensors` (bf16 by default), `config.json`, `tokenizer/`.
  The server loads either an export or a checkpoint.
- `space/`: Dockerfile + README header for a Hugging Face Docker Space (2 vCPU). Untested on HF.
  Measured in this container (2 torch threads, fp32, random weights so every row ran to the limit): a d18
  model with a 4,096 vocab answered best-of-16 x 120 tokens in 15.6 s. The real 32,768 vocab adds ~10% of
  matmul work and a Space CPU may be slower: expect ~20 s per question; RAM ~3 GB (fp32 weights).

## Commands for a rented 4x RTX 5090 box

(Untested on GPU. Assumes a CUDA PyTorch image, e.g. torch 2.9+ built for CUDA 12.8 (needed for Blackwell),
and this repo checked out at /root/loadstone.)

```bash
cd /root/loadstone/code
pip install -r requirements-n1650.txt
export NANOCHAT_BASE_DIR=/root/n1650 N1650_DATA_DIR=/root/n1650/shards OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
# export CKPT_HOOK=/root/push_ckpt.sh   # optional: gets the checkpoint dir as $1
LABELS=eebo,doom,kjv,prophets,geneva,douay,milton,shakespeare,enoch,kjv_apocrypha,bunyan,augustine,donne,kempis,foxe,saints,medieval,catechism,homework
python -m scripts.tok_train --vocab-size 32768 --labels $LABELS
python -m scripts.pretok
MIX="eebo=0.74,doom=0.14,kjv=0.03,prophets=0.015,geneva=0.008,douay=0.008,milton=0.008,shakespeare=0.008,enoch=0.004,kjv_apocrypha=0.004,bunyan=0.004,augustine=0.004,donne=0.004,kempis=0.003,foxe=0.008,saints=0.006,medieval=0.006"
FINISH="eebo=0.33,doom=0.35,kjv=0.12,prophets=0.08,enoch=0.03,geneva=0.03,milton=0.02,foxe=0.02,kjv_apocrypha=0.01,douay=0.01"
# 1) GPU smoke (minutes): compile, memory, tok/s, MFU, save + kill + resume. Kill it once after "Saved checkpoint", rerun the same line.
torchrun --standalone --nproc_per_node=4 -m scripts.base_train --depth 18 --device-batch-size 8 --passes 4 \
  --mix "$MIX" --model-tag smoke --save-every-steps 20 --eval-every 20 --eval-tokens 65536 --stop-after-steps 60 --resume
# 2) the run (same line again after any interruption; it resumes from the newest checkpoint)
torchrun --standalone --nproc_per_node=4 -m scripts.base_train --depth 18 --device-batch-size 8 --passes 4 \
  --mix "$MIX" --finish-mix "$FINISH" --finish-frac 0.1 --save-every-minutes 30 --model-tag d18 --resume 2>&1 | tee -a /root/n1650/d18.log
# 3) homework, export, one answer
torchrun --standalone --nproc_per_node=4 -m scripts.chat_sft --base d18 --homework /root/n1650/hw/catechism.jsonl --label catechism
python -m scripts.export --ckpt $NANOCHAT_BASE_DIR/sft_checkpoints/d18/best --out /root/n1650/export-d18
python -m scripts.serve --model /root/n1650/export-d18 --label catechism --once "What shall become of the world?"
```
On 1 or 8 GPUs change only `--nproc_per_node` (tokens per step stay 524,288). On 24 GB RTX 4090s use
`--device-batch-size 4`. If d18 at batch 8 does not fit in 32 GB (estimated ~25-30 GB peak), use 4.
`--depth 20` for the ~500M class (probably `--device-batch-size 4`).

## Every change from upstream

Removed (not in our path): `.claude/` (upstream's agent skill), `dev/` (notebooks, images, data repackaging),
`runs/` (speedrun/miniseries/scaling/CPU scripts that download FineWeb/ClimbMix), `tasks/` (ARC, GSM8K,
HumanEval, MMLU, SmolTalk, spelling), `scripts/base_eval.py` (CORE), `scripts/chat_eval.py` (ChatCORE),
`scripts/chat_rl.py` (GSM8K RL), `scripts/chat_cli.py`, `scripts/infer_bench.py`, `scripts/tok_eval.py`
(compares with GPT-2/4 tokenizers), `nanochat/core_eval.py`, `nanochat/execution.py`,
`tests/test_execution.py`, `tests/test_tasks.py`, `uv.lock` (pinned the removed deps).

Changed:
- `README.md`: a 3-line banner pointing here; upstream text kept.
- `pyproject.toml`: dropped `kernels`, `wandb`, `psutil` from required deps, added `safetensors`.
- `nanochat/common.py`: `compute_init` starts a gloo process group for multi-process CPU runs (so the
  distributed paths can be tested without a GPU).
- `nanochat/flash_attention.py`: FA3 only with `N1650_FA3=1`; default is SDPA (no HF hub download).
- `nanochat/gpt.py`: default `window_pattern` "L" (was "SSSL").
- `nanochat/tokenizer.py`: label tokens (`DEFAULT_LABELS`, `label_token`, `.labels`, `.label_id()`);
  `train_from_iterator(..., labels=)` adds them as special tokens after the chat ones (vocab size counts
  them); `render_conversation` puts an optional `conversation["label"]` token after `<|bos|>`;
  `get_tokenizer_dir()` with `$N1650_TOKENIZER_DIR` override.
- `nanochat/dataset.py`: rewritten. Lists/validates our shards, fixed held-out shard (last or
  `--val-shard`), iterates (text, source). No download code, no FineWeb/ClimbMix URLs.
- `nanochat/dataloader.py`: rewritten. `MixtureLoader` (multi-epoch, per-pass random cuts and reshuffle,
  label per piece, token-share weights, no cropping, exact state), `distributed_batches` (same global stream
  on every rank, state from before each batch), `build_eval_rows`.
- `nanochat/optim.py`: `MuonAdamW.full_state_dict()` / `load_full_state_dict()` (world-size independent
  optimizer checkpoints); `_future()` so async collectives also work on gloo (NCCL unchanged).
- `nanochat/checkpoint_manager.py`: rewritten. Atomic checkpoint dirs, keep-last-N, `CheckpointHook`,
  `load_checkpoint`, `build_model`, `model_from_state`, `resolve_checkpoint`, `load_any` (also safetensors
  exports). Upstream's per-rank optimizer shards and base/sft/rl directory guessing are gone.
- `nanochat/loss_eval.py`: added `evaluate_sources` (held-out loss and bpb per source label) and
  `evaluate_xy`; upstream `evaluate_bpb` kept.
- `nanochat/engine.py`: `generate(..., with_logprobs=True)` also yields the chosen tokens' log-probs;
  removed the import of upstream's `load_model` and the `__main__` self-test that loaded a base checkpoint.
- `scripts/tok_train.py`: rewritten for our shards (training shards only), `--labels`, chunked sampling
  over whole books instead of the first 10k characters of each document, early-modern sanity text.
- `scripts/base_train.py`: rewritten around upstream's loop: token cache + mixture loader, `--target-tokens`
  / `--passes` horizon, `--n-embd`, `--resume`, timed/step/signal checkpoints with hook, held-out loss
  per source, best/, train loss averaged over micro-batches and ranks, metrics.jsonl, `--stop-after-*`,
  `--compile`, lazy wandb, CORE eval and its prompts removed, accepts a leading `--`.
- `scripts/chat_sft.py`: rewritten: JSONL homework, reading rows mixed in, early stopping, best kept.

Added: `nanochat/tokcache.py`, `nanochat/homework.py`, `nanochat/bestofn.py`, `scripts/pretok.py`,
`scripts/export.py`, `scripts/serve.py`, `scripts/make_toy_corpus.py`, `space/Dockerfile`,
`space/README.md`, `requirements-n1650.txt`, this `NOTE.md`; and `test/n1650_smoke.sh` at the repo root.

Unchanged: `LICENSE`, `.gitignore`, `.python-version`, `nanochat/fp8.py`, `nanochat/__init__.py`,
`tests/test_attention_fallback.py`, `tests/test_engine.py`, `tests/test_optim.py`, `tests/test_tokenizer.py`.

## TPU port step 2: torch_xla for TPU v2/v3/v4 (30 Dec 2026)
For Kaggle's free TPU v3-8 and older TRC grants. `bash tpu_xla_train.sh <base_train flags>` sets N1650_XLA=1, which
nothing else sets, so GPU boxes never import torch_xla. One process drives all cores (SPMD, batch split on dim 0).
CPU check (PJRT_DEVICE=CPU, torch 2.9.0 + torch_xla 2.9.0, depth 2, 30 steps, toy corpus): final best-score
6.617 (bf16) and 6.615 (fp32) vs eager CPU 6.635 (fp32) / 6.644 (bf16); checkpoint saved; a 2-teacher ensemble ran.
Fixes it needed: torch.load to CPU then move (cannot map onto xla); optimizer 0-D scalars on the XLA device;
Muon orthogonalization in fp32 under XLA (bf16 gave NaN by step 10; N1650_XLA_MUON_BF16=1 to retry on a TPU);
no sampling under XLA. Not yet run on a real TPU: speed and MFU unknown. Kaggle runner: kaggle/overnight.py.

## Folio test plan tools (30 Dec 2026, free; plan: docs/folio_review/agreed_plan.md)
- `--label-smoothing X`: the "be less sure" control arm (evals never smooth).
- WSD save points: `--cooldown-frac 0.2 --wd-schedule wsd --wd-ref-passes P0 --branch-passes 7,10,13` on the long
  (trunk) run pins a checkpoint where each shorter run would start its cooldown; finish a branch with
  `--resume <that ckpt> --passes 7 --model-tag <new>` and the same flags. `--wd-ref-passes` fixes the weight-decay
  horizon so the trunk and every branch use one value. CPU check (depth 2): a branch finished from its save point
  matched a separate run of that length exactly (6.9186 = 6.9186 at the end, 6.9627 = 6.9627 midway).
- `--eval-split 1`: held-out split by whole documents; even = dev (picks best, "held-out loss" lines), odd = test
  ("test loss" lines, reported only).
- `scripts/calib_score.py`: dev/test score at a grid of temperatures, T chosen on dev, test reported at T=1 and T_dev.
  Reproduces the training log's dev score exactly (6.9186, 6.0505 on CPU).
- `nanochat/teacher_cache.py` + `GPT.forward(teacher_sparse=(ids, q))`: sampled sparse teacher targets
  (Anshumann et al. 2025), 3 bytes per kept token; tests check that full-vocab sparse equals the full-logit loss.
  Still to do: the cache writer and a fixed-cut loader mode. The loader moves its cut points and drops tags at random
  every pass, so a saved cache only lines up with training text if cuts are fixed (or one cache is saved per cut set);
  test E must then also check, untaught, whether fixed cuts alone change the score.
