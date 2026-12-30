"""Tags on every window, tag dropout, chat pieces kept whole, exact resume, tag targets masked, pinning."""
import os, sys, tempfile
import numpy as np
import torch
from nanochat.tokcache import TokenSource
from nanochat.dataloader import MixtureLoader, rows_to_xy, build_eval_rows
from nanochat.tags import GENRES, decade_tag
from nanochat import checkpoint_manager as cm

BOS, TAGS = 1, [900, 901, 902]
CHAT_S, CHAT_E = 500, 501


def make(n_docs=50, seed=0, tags=True, chat=False):
    rng = np.random.default_rng(seed)
    L = rng.integers(20, 400, n_docs) if not chat else rng.integers(20, 60, n_docs)
    toks = rng.integers(10, 400, L.sum()).astype(np.uint16)
    offs = np.concatenate([[0], np.cumsum(L)]).astype(np.int64)
    if chat:
        toks[offs[:-1]] = CHAT_S
    tg = np.tile(np.array(TAGS + [-1], dtype=np.int32), (n_docs, 1)) if tags else None
    return TokenSource("chat" if chat else "eebo", toks, offs, tg)


def headers(rows, valid):
    out = []
    for r, v in zip(rows, valid):
        i = 0
        while i < v:
            assert r[i] == BOS, f"row does not start a piece with BOS at {i}"
            j = i + 1
            h = []
            while j < v and r[j] in TAGS:
                h.append(int(r[j])); j += 1
            out.append(h)
            k = j
            while k < v and r[k] != BOS:
                k += 1
            i = k
    return out


def test_every_piece_tagged_with_dropout():
    src = {"eebo": make()}
    ld = MixtureLoader(src, {"eebo": 7}, BOS, 128, seed=3, tag_drop=0.15)
    rows, valid = ld.next_rows(400)
    hs = headers(rows, valid)
    assert len(hs) > 300
    kept = sum(len(h) for h in hs) / (3 * len(hs))
    assert 0.78 < kept < 0.92, kept           # ~85% of tags survive
    assert all(h == [t for t in TAGS if t in h] for h in hs)   # order preserved
    assert 7 not in rows                      # bucket label not written when the doc has tags


def test_no_dropout_means_full_header():
    ld = MixtureLoader({"eebo": make()}, {"eebo": 7}, BOS, 128, seed=3, tag_drop=0.0)
    rows, valid = ld.next_rows(50)
    assert all(h == TAGS for h in headers(rows, valid))


def test_untagged_source_keeps_label():
    ld = MixtureLoader({"eebo": make(tags=False)}, {"eebo": 7}, BOS, 128, seed=3)
    rows, valid = ld.next_rows(10)
    assert rows[0, 0] == BOS and rows[0, 1] == 7


def test_chat_pieces_never_split():
    src = {"eebo": make(), "chat": make(80, 1, chat=True)}
    ld = MixtureLoader(src, {"eebo": 7, "chat": 8}, BOS, 128, weights={"eebo": 1, "chat": 1}, seed=5, tag_drop=0.0)
    rows, valid = ld.next_rows(300)
    for r, v in zip(rows, valid):
        for i in np.where(r[:v] == CHAT_S)[0]:
            # the piece containing a chat start must have its header right before it
            assert list(r[i - 4:i]) == [BOS] + TAGS, "chat piece split or cut"


def test_resume_exact():
    src = {"eebo": make(), "chat": make(80, 1, chat=True)}
    w = {"eebo": 1, "chat": 1}
    a = MixtureLoader(src, {"eebo": 7, "chat": 8}, BOS, 128, weights=w, seed=9)
    a.next_rows(37)
    sd = a.state_dict()
    ra, va = a.next_rows(60)
    b = MixtureLoader(src, {"eebo": 7, "chat": 8}, BOS, 128, weights=w, seed=9)
    b.load_state_dict(sd)
    rb, vb = b.next_rows(60)
    assert (ra == rb).all() and (va == vb).all()


def test_tag_targets_masked():
    ld = MixtureLoader({"eebo": make()}, {"eebo": 7}, BOS, 128, seed=3, tag_drop=0.0)
    rows, valid = ld.next_rows(4)
    x, y = rows_to_xy(rows, valid, "cpu", no_target_ids=TAGS + [7])
    assert not torch.isin(y, torch.tensor(TAGS)).any()
    assert (y == BOS).any()                   # BOS targets (document boundaries) are still trained


def test_eval_rows_full_tags():
    rows, valid = build_eval_rows(make(), 7, BOS, 128, 4000)
    assert all(list(r[:4]) == [BOS] + TAGS for r in rows)


def test_genres_match_converter():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tcp"))
    import pytest
    genre = pytest.importorskip("genre")  # the corpus converter is not in this release
    assert GENRES == ["g_" + g for g in genre.LABELS]
    from nanochat.tags import PLACES
    assert PLACES == ["p_" + p for p in genre.PLACES]
    assert genre.place_label("Prynted at Roane [i.e. London?] :") == "london"
    assert genre.place_label("[Edinburgh? :") == "scotland" and genre.place_label("[S.l.] :") is None
    assert genre.place_label("At Strasborowe :") == "abroad" and genre.place_label("Oxford :") == "oxford"
    assert decade_tag(1473) == "dpre1560" and decade_tag(1564) == "d1560" and decade_tag(1700) == "d1700"


def test_pinned_checkpoints_survive_pruning():
    with tempfile.TemporaryDirectory() as root:
        st = {"w": torch.zeros(1)}
        for step in range(1, 7):
            cm.save_checkpoint(root, step, st, None, {"step": step}, None, keep=2, pin="4 passes" if step == 2 else None)
        left = [os.path.basename(p) for _, p in cm.list_checkpoints(root)]
        assert left == ["ckpt_00000002", "ckpt_00000005", "ckpt_00000006"], left
