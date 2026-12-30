"""Average the weights of several checkpoints (e.g. the cool-down snapshots, or the pinned branch ends).

  python -m scripts.avg_ckpt OUT DIR [DIR ...]
"""
import sys
from nanochat.checkpoint_manager import average_models

if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit(__doc__)
    print(average_models(sys.argv[2:], sys.argv[1]))
