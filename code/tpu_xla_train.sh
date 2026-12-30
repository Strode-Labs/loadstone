# TPU port, step 2 (30 Dec 2026): run base_train on an OLDER Google TPU (v2, v3, v4) with torch_xla.
# Where: a Kaggle "TPU VM v3-8" notebook, or a TRC/Cloud TPU VM v2/v3/v4. For v5e/v6e/v7 use tpu_train.sh (TorchTPU).
# One process drives all cores with SPMD (the batch is split over the cores; XLA adds the gradient all-reduce).
# Usage, from train/n1650:  bash tpu_xla_train.sh --depth 6 --passes 3 --cache-dir ... (any base_train flags)
# Smoke test with no TPU:   PJRT_DEVICE=CPU bash tpu_xla_train.sh --depth 2 ... (same code path, on CPU)
# Install once on the VM:   pip install torch==2.9.0 'torch_xla[tpu]==2.9.0'  (versions must match each other)
set -e
export N1650_XLA=1
export PJRT_DEVICE=${PJRT_DEVICE:-TPU}
export XLA_USE_BF16=0                       # we cast ourselves (COMPUTE_DTYPE); do not let XLA downcast fp32 master weights
export XLA_PERSISTENT_CACHE_PATH=${XLA_PERSISTENT_CACHE_PATH:-$HOME/.xla_cache}   # compiled graphs survive restarts
python3 -c "import torch_xla, torch_xla.runtime as xr; print('torch_xla', torch_xla.__version__, 'devices', xr.global_runtime_device_count())"
# --compile 0: XLA compiles the traced step itself. Keep shapes fixed (one batch size) so it compiles once.
exec python3 -m scripts.base_train --device-type xla --compile 0 "$@"
