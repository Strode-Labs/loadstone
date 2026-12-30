# Loadstone

Strode Labs is an independent research lab. We train language models from scratch on one fixed library, to learn how to get more from less data. Our first library is everything printed in English before 1700.

Site: https://strodelabs.com · Research: https://strodelabs.com/research · Ask Octavo: https://strodelabs.com/octavo · Contact: research@strodelabs.com

## Loadstone Octavo, First Edition (weights released)

- 896,533,746 parameters (477M without the value-embedding tables; 435M "scaling" parameters), 20 layers, width 1280, context 2,048 tokens, vocabulary 32,768.
- Trained from scratch on English printed before 1700 only: 11.4B tokens read (about 7.5 passes over the library), for about $35 of rented GPU time.
- Held-out loss 2.566 (mean over two held-out book sets); our 537M pilot scored 2.920.
- **Weights: https://huggingface.co/StrodeLabs/loadstone-octavo** (`model.safetensors`, bf16, 1.79 GB, sha256 `33d40109...c8345`, plus `config.json` and `tokenizer/`). Licence: Apache 2.0 (`LICENSE-WEIGHTS`).
- It is a base model of its period: it knows nothing after 1700, shares the views of its books, and is often wrong. See `MODEL_CARD.md`.

## Research so far (single runs; repeats planned)

- **Small teachers can lift a bigger student.** Three 286M models trained on the same slice of the library taught a 537M model reading that slice for 8 passes: best held-out loss 2.989 against 3.128 trained alone (end of run 2.990 against 3.384). The taught run used more compute; the data was the same.
- **Teachers make rereading pay.** Untaught small models start memorising after a few passes; taught ones keep improving.
- **What did not work** is published too: see the research pages.

The next model, **Loadstone Folio**, is Octavo's size on about three times the text, taught by earlier models, after the pre-registered test plan in `docs/folio_test_plan.md`.

## Code (`code/`)

A fork of Andrej Karpathy's nanochat (MIT), adapted for a closed corpus: token cache and mixture loader, multi-pass training, distillation from one teacher or an ensemble, sampled sparse teacher targets, warmup-stable-decay save points, dev/test held-out split with temperature scaling, and a PyTorch/XLA port for Google TPUs (`tpu_xla_train.sh`, checked on CPU). `code/NOTE.md` lists every change from upstream.

```
cd code && pip install -r requirements-n1650.txt && python -m pytest -q tests
```

Loading the released weights:
```
from nanochat.checkpoint_manager import load_any
model, tokenizer, meta = load_any("path/to/loadstone-octavo", "cpu")
```
Note: `tokenizer/tokenizer.pkl` is a Python pickle (a tiktoken encoding); load it only from this release.

The book list, the corpus converter and Technical Report 01 will follow in this repository.

## Licences

Code: MIT (`code/LICENSE`, upstream nanochat). Octavo weights: Apache 2.0 (`LICENSE-WEIGHTS`).
