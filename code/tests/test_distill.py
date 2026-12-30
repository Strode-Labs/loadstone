import torch
from nanochat.gpt import GPT, GPTConfig

def tiny():
    torch.manual_seed(0)
    c = GPTConfig(sequence_len=32, vocab_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=64, window_pattern="L")
    with torch.device("meta"):
        m = GPT(c)
    m.to_empty(device="cpu"); m.init_weights()
    return m.float()

def test_distill_loss():
    m = tiny()
    x = torch.randint(0, 64, (2, 16)); y = torch.randint(0, 64, (2, 16)); y[0, :4] = -1
    ce = m(x, y)
    with torch.no_grad():
        same = m(x)
    # identical teacher: KL is zero, loss is (1-a) * CE
    l = m(x, y, teacher_logits=same, distill_alpha=0.3)
    assert torch.allclose(l, 0.7 * ce, atol=1e-5)
    # different teacher: loss grows and gradients reach the student
    other = torch.randn_like(same) * 3
    l2 = m(x, y, teacher_logits=other, distill_alpha=0.5, distill_temp=2.0)
    assert l2 > 0.5 * ce
    l2.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    # alpha 0 is ordinary training
    assert torch.allclose(m(x, y, teacher_logits=other, distill_alpha=0.0), ce, atol=1e-5)

def test_ensemble_target_is_mean_probability():
    # the function base_train's ensemble teacher calls
    from nanochat.gpt import mean_prob_logits
    a, b, c = torch.randn(3, 5, 64), torch.randn(3, 5, 64), torch.randn(3, 5, 64)
    target = mean_prob_logits([a, b, c])
    mean_p = sum(torch.softmax(t, -1) for t in (a, b, c)) / 3
    assert torch.allclose(torch.softmax(target, -1), mean_p, atol=1e-6)
    assert mean_prob_logits([a]) is a
    # and the distillation loss against an ensemble of identical teachers equals the single-teacher loss
    m = tiny(); x = torch.randint(0, 64, (2, 16)); y = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        t = m(x)
    l1 = m(x, y, teacher_logits=t, distill_alpha=0.5)
    l3 = m(x, y, teacher_logits=mean_prob_logits([t, t, t]), distill_alpha=0.5)
    assert torch.allclose(l1, l3, atol=1e-5)

def test_label_smoothing_flag():
    import torch.nn.functional as F
    m = tiny(); x = torch.randint(0, 64, (2, 16)); y = torch.randint(0, 64, (2, 16)); y[1, :3] = -1
    with torch.no_grad():
        logits = m(x)
    want = F.cross_entropy(logits.view(-1, 64), y.view(-1), ignore_index=-1, label_smoothing=0.1)
    assert torch.allclose(m(x, y, label_smoothing=0.1), want, atol=1e-5)
    assert torch.allclose(m(x, y, label_smoothing=0.0), m(x, y), atol=1e-6)

def test_sparse_teacher_matches_full_kl():
    # all 64 tokens stored with the teacher's exact probabilities: the sparse loss equals the full-logit loss
    m = tiny(); x = torch.randint(0, 64, (2, 16)); y = torch.randint(0, 64, (2, 16)); y[0, :2] = -1
    t = torch.randn(2, 16, 64) * 2
    ids = torch.arange(64).expand(2 * 16, 64).reshape(2, 16, 64)
    q = torch.softmax(t, -1)
    full = m(x, y, teacher_logits=t, distill_alpha=0.6)
    sparse = m(x, y, teacher_sparse=(ids, q), distill_alpha=0.6)
    assert torch.allclose(full, sparse, atol=1e-5)
    # sampled targets (counts / N) give the same gradient in expectation; with many draws the loss is close
    from nanochat.teacher_cache import sample_sparse
    sid, sq = sample_sparse(t.view(-1, 64), k=64, n_draws=20000, generator=torch.Generator().manual_seed(0))
    approx = m(x, y, teacher_sparse=(sid.view(2, 16, -1), sq.view(2, 16, -1)), distill_alpha=0.6)
    ce = m(x, y)
    # compare the cross-entropy-to-teacher parts (the entropy constant differs for sampled targets)
    def xent(ids_, q_):
        import torch.nn.functional as F
        lp = F.log_softmax(m(x).view(-1, 64), -1).gather(1, ids_.view(-1, ids_.size(-1)))
        return -(q_.view(-1, q_.size(-1)) * lp).sum(-1)
    assert torch.allclose(xent(ids, q).mean(), xent(sid, sq).mean(), atol=0.02)
