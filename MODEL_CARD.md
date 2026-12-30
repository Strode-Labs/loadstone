# Model card: Loadstone Octavo, First Edition

**What it is.** A 896.5M-parameter decoder-only transformer (nanochat architecture: rotary positions, RMSNorm, QK-norm, ReLU² MLP, value embeddings on alternate layers, logit softcap), trained from random initialisation on English printed before 1700. Base model, no instruction tuning.

**Data.** Transcribed early modern English books (mainly EEBO-TCP, which is public domain) and earlier print, with modern editorial matter cut by rule. No text written after 1700 is in training by design. Held-out books were set aside before training and checked for leaks.

**Training.** 21,750 steps of 524,288 tokens (11.4B tokens, about 7.5 passes), Muon + AdamW, on rented RTX 5090 GPUs, about $35. Released checkpoint: best held-out score (2.566).

**Format.** `model.safetensors` (bf16), `config.json` (model config, source labels, chat format), `tokenizer/` (tiktoken BPE, 32,768 tokens, plus source-label tokens). Prompts start with `<|bos|>` and a source label such as `<eebo>`.

**Limits.** It knows nothing after 1700. It reproduces the beliefs and prejudices of its books, including religious and political views now considered harmful. It invents facts and citations. It is a research artifact, not an assistant; do not rely on it for any decision.

**Licence.** Apache 2.0.

**Contact.** research@strodelabs.com
