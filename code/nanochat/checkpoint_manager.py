"""
n1650 checkpoints: complete, atomic, resumable, world-size independent.

A checkpoint is a directory  <root>/ckpt_<step:08d>/  holding
    model.pt          model state_dict (fp32 matrices, bf16 embeddings, exactly as in training)
    optim.pt          FULL optimizer state (Muon momentum + second moments, AdamW moments), gathered from all
                      ranks, so it can be resumed on any number of GPUs (see MuonAdamW.full_state_dict)
    train_state.pt    step, tokens, data loader position, RNG states, loop state (EMA loss, timers, best)
    meta.json         model config, run arguments, tokenizer sha256, labels; written LAST

It is written to ckpt_<step>.tmp/ and renamed into place, so a crash never leaves a half checkpoint under a
real name. Only the newest `keep` checkpoints are kept (default 2). After each save, the shell command in
$CKPT_HOOK (if set) is started in the background as:  $CKPT_HOOK <checkpoint dir>  (also in $CKPT_PATH).
A checkpoint whose hook is still running is never deleted.

<root>/best/ (model.pt + meta.json only) holds the model with the lowest held-out loss so far.
"""
import os
import re
import json
import shlex
import shutil
import logging
import subprocess
import torch

from nanochat.common import get_base_dir, setup_default_logging
from nanochat.gpt import GPT, GPTConfig

setup_default_logging()
logger = logging.getLogger(__name__)
def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

CKPT_RE = re.compile(r"^ckpt_(\d{8})$")

def checkpoint_root(kind, tag):
    """kind: 'base' or 'sft'."""
    return os.path.join(get_base_dir(), f"{kind}_checkpoints", tag)

def list_checkpoints(root):
    """[(step, path)] of complete checkpoints, oldest first."""
    if not os.path.isdir(root):
        return []
    out = []
    for name in os.listdir(root):
        m = CKPT_RE.match(name)
        path = os.path.join(root, name)
        if m and os.path.exists(os.path.join(path, "meta.json")):
            out.append((int(m.group(1)), path))
    return sorted(out)

def latest_checkpoint(root):
    ck = list_checkpoints(root)
    return ck[-1][1] if ck else None

def _atomic_dir_write(final, files):
    """files: {name: callable(path)}; meta.json must come last in the dict."""
    tmp = final + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    for name, write in files.items():
        write(os.path.join(tmp, name))
    for name in os.listdir(tmp):
        with open(os.path.join(tmp, name), "rb") as f:
            os.fsync(f.fileno())
    if os.path.exists(final):
        shutil.rmtree(final)
    os.replace(tmp, final)

def _json_writer(obj):
    def write(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
    return write

def _torch_writer(obj):
    return lambda path: torch.save(obj, path)

class CheckpointHook:
    """Runs $CKPT_HOOK <path> in the background after each save; remembers which paths are still busy."""
    def __init__(self, command=None):
        self.command = command if command is not None else os.environ.get("CKPT_HOOK", "")
        self.running = {}  # path -> Popen

    def start(self, path):
        if not self.command:
            return
        self.poll()
        env = dict(os.environ, CKPT_PATH=path)
        cmd = f"{self.command} {shlex.quote(path)}"
        log0(f"CKPT_HOOK: starting `{cmd}`")
        self.running[path] = subprocess.Popen(cmd, shell=True, env=env)

    def poll(self):
        for path, p in list(self.running.items()):
            code = p.poll()
            if code is not None:
                log0(f"CKPT_HOOK finished for {os.path.basename(path)} with exit code {code}")
                del self.running[path]

    def busy(self, path):
        self.poll()
        return path in self.running

    def wait(self, timeout=None):
        for path, p in list(self.running.items()):
            try:
                code = p.wait(timeout=timeout)
                log0(f"CKPT_HOOK finished for {os.path.basename(path)} with exit code {code}")
            except subprocess.TimeoutExpired:
                log0(f"CKPT_HOOK still running for {path} after {timeout}s, leaving it")
            self.running.pop(path, None)

def is_pinned(path):
    return os.path.exists(os.path.join(path, "PINNED"))

def save_checkpoint(root, step, model_state, optim_state, meta, train_state, keep=2, hook=None, pin=None):
    """Rank 0 only. Returns the checkpoint path. pin (a short reason string) writes a PINNED file into the
    checkpoint: pinned checkpoints (branch points at 4, 6 and 8 passes) are never removed by `keep`."""
    os.makedirs(root, exist_ok=True)
    final = os.path.join(root, f"ckpt_{step:08d}")
    files = {"model.pt": _torch_writer(model_state)}
    if optim_state is not None:
        files["optim.pt"] = _torch_writer(optim_state)
    if train_state is not None:
        files["train_state.pt"] = _torch_writer(train_state)
    if pin:
        files["PINNED"] = _json_writer({"reason": str(pin), "step": step})
    files["meta.json"] = _json_writer(meta)
    _atomic_dir_write(final, files)
    log0(f"Saved checkpoint {final}")
    if hook is not None:
        hook.start(final)
    # keep only the newest `keep` (never delete one whose hook is still running)
    if keep > 0:
        unpinned = [(s, p) for s, p in list_checkpoints(root) if not is_pinned(p)]
        for _, path in unpinned[:-keep]:
            if hook is not None and hook.busy(path):
                log0(f"keeping {os.path.basename(path)} for now: its CKPT_HOOK is still running")
                continue
            shutil.rmtree(path, ignore_errors=True)
            log0(f"Removed old checkpoint {os.path.basename(path)}")
    return final

def save_model_only(path, model_state, meta):
    """For <root>/best and SFT results: model.pt + meta.json, atomically."""
    _atomic_dir_write(path, {"model.pt": _torch_writer(model_state), "meta.json": _json_writer(meta)})
    log0(f"Saved model to {path}")

def average_models(paths, out):
    """Uniform average of the model weights in several checkpoint or snapshot dirs (same shapes), written as a
    model-only dir with the last one's meta (plus "averaged_from"). Non-float tensors are taken from the last."""
    acc, meta = None, None
    for p in paths:
        st = torch.load(os.path.join(p, "model.pt"), map_location="cpu")
        if acc is None:
            acc = {k: (v.float().clone() if v.is_floating_point() else v) for k, v in st.items()}
        else:
            for k, v in st.items():
                if v.is_floating_point(): acc[k] += v.float()
                else: acc[k] = v
        with open(os.path.join(p, "meta.json")) as f: meta = json.load(f)
    n = len(paths)
    dtype = next((v.dtype for v in st.values() if v.is_floating_point()), torch.float32)
    avg = {k: ((v / n).to(dtype) if v.is_floating_point() else v) for k, v in acc.items()}
    meta = dict(meta, averaged_from=[os.path.basename(p) for p in paths])
    save_model_only(out, avg, meta)
    return out

def load_checkpoint(path, device, load_optimizer=False, load_train_state=False):
    model_data = torch.load(os.path.join(path, "model.pt"), map_location="cpu" if torch.device(device).type == "xla" else device)
    optim = None
    if load_optimizer and os.path.exists(os.path.join(path, "optim.pt")):
        optim = torch.load(os.path.join(path, "optim.pt"), map_location="cpu")
    train_state = None
    if load_train_state:
        train_state = torch.load(os.path.join(path, "train_state.pt"), map_location="cpu", weights_only=False)
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return model_data, optim, meta, train_state

def model_from_state(model_config_kwargs, model_data, device, phase="eval"):
    """Builds a GPT from a config dict and a state_dict (used by checkpoints and safetensors exports)."""
    if torch.device(device).type in {"cpu", "mps"}:
        model_data = {k: v.float() if v.dtype == torch.bfloat16 else v for k, v in model_data.items()}
    model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    if torch.device(device).type == "xla":   # loaded on CPU (torch.load cannot map onto xla); assign=True keeps the tensors' device
        model_data = {k: v.to(device) for k, v in model_data.items()}
    config = GPTConfig(**model_config_kwargs)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights() # needed for the rotary buffers
    model.load_state_dict(model_data, strict=True, assign=True)
    model.eval() if phase == "eval" else model.train()
    return model

def build_model(path, device, phase="eval"):
    """Model + tokenizer + meta from a checkpoint dir (ckpt_*, best, or an SFT result)."""
    from nanochat.tokenizer import get_tokenizer
    model_data, _, meta, _ = load_checkpoint(path, device)
    model = model_from_state(meta["model_config"], model_data, device, phase)
    tokenizer = get_tokenizer()
    assert tokenizer.get_vocab_size() == meta["model_config"]["vocab_size"], "tokenizer does not match the model"
    return model, tokenizer, meta

def resolve_checkpoint(path_or_root):
    """A checkpoint dir, or a root holding ckpt_* dirs (-> the newest one)."""
    if os.path.exists(os.path.join(path_or_root, "meta.json")):
        return path_or_root
    latest = latest_checkpoint(path_or_root)
    assert latest is not None, f"no checkpoint found at {path_or_root}"
    return latest

def load_any(path, device, phase="eval"):
    """
    An exported model (dir with model.safetensors + config.json + tokenizer/, from scripts.export) or any
    training checkpoint (ckpt dir, checkpoint root, best/, SFT result). Returns model, tokenizer, meta.
    """
    if os.path.exists(os.path.join(path, "model.safetensors")):
        from safetensors.torch import load_file
        from nanochat.tokenizer import RustBPETokenizer
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            meta = json.load(f)
        model = model_from_state(meta["model_config"], load_file(os.path.join(path, "model.safetensors"), device=str(device)), device, phase)
        tokenizer = RustBPETokenizer.from_directory(os.path.join(path, "tokenizer"))
        assert tokenizer.get_vocab_size() == meta["model_config"]["vocab_size"], "tokenizer does not match the model"
        return model, tokenizer, meta
    return build_model(resolve_checkpoint(path), device, phase)
