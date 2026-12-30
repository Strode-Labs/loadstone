"""
n1650: export a checkpoint to a plain safetensors file (plus config.json and the tokenizer), e.g. for a
Hugging Face Space or for converting to another runtime.

    python -m scripts.export --ckpt <base or sft checkpoint dir> --out exports/n1650-d18 [--dtype bf16]

Writes
    <out>/model.safetensors     every tensor of the model's state_dict, names as in nanochat/gpt.py
    <out>/config.json           model_config (GPTConfig fields), labels, chat format, training metadata
    <out>/tokenizer/            tokenizer.pkl (tiktoken encoding), token_bytes.pt, labels.json
The safetensors header metadata also carries the model config as JSON under "n1650_config".
"""
import os
import json
import shutil
import argparse
import torch
from safetensors.torch import save_file
from nanochat.checkpoint_manager import load_checkpoint, resolve_checkpoint
from nanochat.tokenizer import get_tokenizer_dir

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="checkpoint dir (ckpt_*, best, or an SFT result) or a checkpoint root")
ap.add_argument("--out", required=True)
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"], help="bf16 halves the file; the server upcasts on CPU")
a = ap.parse_args()

path = resolve_checkpoint(a.ckpt)
sd, _, meta, _ = load_checkpoint(path, "cpu")
from nanochat.tokcache import tokenizer_sha
if meta.get("tokenizer_sha256"):
    assert tokenizer_sha(get_tokenizer_dir()) == meta["tokenizer_sha256"], "the tokenizer in the base dir is not the one this model was trained with"
dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
sd = {k.removeprefix("_orig_mod."): (v.to(dt) if v.is_floating_point() else v).contiguous() for k, v in sd.items()}
os.makedirs(a.out, exist_ok=True)
config = {
    "format": "n1650-export-v1", "source_checkpoint": path, "dtype": a.dtype,
    "model_config": meta["model_config"], "labels": meta.get("labels"), "tokenizer_sha256": meta.get("tokenizer_sha256"),
    "chat_format": "<|bos|>[<label>]<|user_start|>question<|user_end|><|assistant_start|>answer<|assistant_end|>",
    "step": meta.get("step"), "tokens": meta.get("tokens"), "param_counts": meta.get("param_counts"), "sft": meta.get("sft"),
}
save_file(sd, os.path.join(a.out, "model.safetensors"), metadata={"n1650_config": json.dumps(meta["model_config"])})
with open(os.path.join(a.out, "config.json"), "w") as f:
    json.dump(config, f, indent=2)
tdir = os.path.join(a.out, "tokenizer")
os.makedirs(tdir, exist_ok=True)
for name in ("tokenizer.pkl", "token_bytes.pt", "labels.json"):
    src = os.path.join(get_tokenizer_dir(), name)
    if os.path.exists(src):
        shutil.copy(src, tdir)
n = sum(v.numel() for v in sd.values())
print(f"exported {len(sd)} tensors, {n:,} parameters ({a.dtype}) from {path} to {a.out} "
      f"({os.path.getsize(os.path.join(a.out, 'model.safetensors')) / 1e6:.1f} MB)")
