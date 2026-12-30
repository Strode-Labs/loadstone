"""
n1650 best-of-N answering: sample N candidates in one batch through the KV-cache Engine (one prefill, N rows),
judge each, return the best. The judge is pluggable: any function

    judge(question: str, answer: str, finished: bool, mean_logprob: float) -> (score: float | None, reason: str | None)

returning score None (and a reason) rejects the candidate. Pick another with --judge package.module:function.
The default judge is the website's: it rejects loops, 8+ word copies from the question, too-short and
unfinished answers, and scores mean log-probability plus overlap with the question's words.
"""
import re
import time
import importlib

WORD = re.compile(r"[A-Za-z']+")
# common words that do not count as "using the question's words" (modern and early modern spellings)
STOPWORDS = set("""a an the and or but if of to in on at by for with from as is are was were be been being am
it its it's this that these those there here then than so no not nor yes do does did done doth hath have has
had shall should will would can could may might must i me my mine we us our you your ye thou thee thy thine
he him his she her they them their what which who whom whose why how when where unto upon also all any some
such very more most into out up down about over again only own same too just now o oh""".split())

def words(s):
    return [w.lower() for w in WORD.findall(s)]

def ngrams(ws, n):
    return {" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1)}

def default_judge(question, answer, finished, mean_logprob, min_words=6, copy_n=8, loop_n=4, qweight=1.0):
    w = words(answer)
    if not finished:
        return None, "unfinished"
    if len(w) < min_words:
        return None, "short"
    if ngrams(w, copy_n) & ngrams(words(question), copy_n):
        return None, "copy"
    seen = set()
    for i in range(len(w) - loop_n + 1):
        g = " ".join(w[i:i + loop_n])
        if g in seen:
            return None, "loop"
        seen.add(g)
    qw = set(words(question)) - STOPWORDS
    overlap = len(qw & set(w)) / max(1, len(qw))
    return mean_logprob + qweight * overlap, None

RESIDUE = re.compile(r"\[\.\.\.\]|\[|\]|<\||\|>|\bQuest\.|\bAnsw\.")

def man1600_judge(question, answer, finished, mean_logprob, min_words=12, copy_n=8, loop_n=4, qweight=1.0):
    """The 1600s man's rule filter (final plan, Serving): unfinished, looping, copying or residue -> rejected;
    otherwise mean log-probability plus the share of the question's content words the answer uses."""
    if RESIDUE.search(answer):
        return None, "residue"
    if finished and not re.search(r"[\.\?!]\s*$", answer.strip()):
        return None, "no_sentence_end"
    return default_judge(question, answer, finished, mean_logprob, min_words, copy_n, loop_n, qweight)

def content_words(s):
    return set(words(s)) - STOPWORDS

def consensus(texts):
    """Mean Jaccard overlap of content words with the other candidates (a cheap minimum-Bayes-risk pick:
    the answer most of the others agree with)."""
    sets = [content_words(t) for t in texts]
    out = []
    for i, a in enumerate(sets):
        sims = [len(a & b) / max(1, len(a | b)) for j, b in enumerate(sets) if j != i]
        out.append(sum(sims) / len(sims) if sims else 0.0)
    return out

def load_judge(spec):
    """'package.module:function' -> callable; '' -> default_judge; 'man1600' -> man1600_judge."""
    if not spec:
        return default_judge
    if spec == "man1600":
        return man1600_judge
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)

def build_prompt(tokenizer, question, fmt="chat", label=None, tags=None, header=""):
    """chat: nanochat's chat format (after homework). catechism: '<|bos|><label>Quest. q\\nAnsw.' (a raw reading model).
    man1600: <|bos|> + tags (e.g. ["d1690", "g_trial", "s_eebo"]) + header text + one chat turn, the layout of Tier 1."""
    if fmt == "man1600":
        sp = tokenizer.encode_special
        toks = [tokenizer.get_bos_token_id()] + [tokenizer.label_id(t) for t in (tags or [])]
        if header:
            toks += tokenizer.encode(header.rstrip() + "\n\n")
        return toks + [sp("<|user_start|>")] + tokenizer.encode(question.strip()) + [sp("<|user_end|>"), sp("<|assistant_start|>")]
    if fmt == "chat":
        from nanochat.homework import prompt_tokens
        return prompt_tokens(tokenizer, question, label)
    toks = [tokenizer.get_bos_token_id()]
    if label:
        toks.append(tokenizer.label_id(label))
    return toks + tokenizer.encode(f"Quest. {question.strip()}\nAnsw.")

def banned_gap_ids(tokenizer):
    """Token ids whose text contains a square bracket: the gap token "[...]" can never be generated."""
    out = []
    for i in range(tokenizer.get_vocab_size()):
        try:
            t = tokenizer.decode([i])
        except Exception:
            continue
        if "[" in t or "]" in t:
            out.append(i)
    return out

def best_of_n(engine, tokenizer, question, n=16, max_tokens=120, temperature=1.0, top_k=40, seed=0,
              fmt="chat", label=None, judge=default_judge, tags=None, header="", top_p=None, min_p=None,
              banned_ids=None, no_repeat_ngram=0, consensus_weight=0.0, batch=None):
    """batch: generate in batches of this many and stop at the first batch with an accepted answer (CPU
    serving); None = all n at once."""
    t0 = time.time()
    if batch and batch < n:
        res = None; cands = []
        for b in range(0, n, batch):
            res = best_of_n(engine, tokenizer, question, min(batch, n - b), max_tokens, temperature, top_k, seed + b,
                            fmt, label, judge, tags, header, top_p, min_p, banned_ids, no_repeat_ngram, consensus_weight)
            cands += res["candidates"]
            if res["answer"] is not None:
                break
        res.update(candidates=cands, n=len(cands), accepted=sum(c["rejected"] is None for c in cands),
                   seconds=round(time.time() - t0, 2))
        return res
    prompt = build_prompt(tokenizer, question, fmt, label, tags, header)
    max_ctx = engine.model.config.sequence_len
    prompt = prompt[-max(1, max_ctx - max_tokens):]
    stop_ids = {tokenizer.encode_special("<|assistant_end|>"), tokenizer.get_bos_token_id()}
    out = [[] for _ in range(n)]
    lps = [0.0] * n
    done = [False] * n
    for column, _, logprobs in engine.generate(prompt, num_samples=n, max_tokens=max_tokens, temperature=temperature,
                                               top_k=top_k, seed=seed, with_logprobs=True, top_p=top_p, min_p=min_p,
                                               banned_ids=banned_ids, no_repeat_ngram=no_repeat_ngram):
        for i, (tok, lp) in enumerate(zip(column, logprobs)):
            if done[i]:
                continue
            if tok in stop_ids:
                done[i] = True; continue
            out[i].append(tok); lps[i] += lp
            if fmt == "catechism" and "\n" in tokenizer.decode(out[i][-1:]):   # one answer line
                done[i] = True
        if all(done):
            break
    cands = []
    for i in range(n):
        text = tokenizer.decode(out[i]).split("\n")[0].strip() if fmt == "catechism" else tokenizer.decode(out[i]).strip()
        mlp = lps[i] / max(1, len(out[i]))
        score, reason = judge(question, text, done[i], mlp)
        cands.append({"text": text, "score": score, "rejected": reason, "mean_logprob": round(mlp, 4), "tokens": len(out[i])})
    ok = [c for c in cands if c["rejected"] is None]
    if consensus_weight and len(ok) > 1:
        for c, k in zip(ok, consensus([c["text"] for c in ok])):
            c["consensus"] = round(k, 4); c["score"] += consensus_weight * k
    best = max(ok, key=lambda c: c["score"]) if ok else None
    return {"question": question, "answer": best["text"] if best else None, "candidates": cands,
            "n": n, "accepted": len(ok), "seconds": round(time.time() - t0, 2)}
