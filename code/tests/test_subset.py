import numpy as np
from nanochat.tokcache import TokenSource, subset_sources

def test_subset():
    offs = np.array([0, 3, 5, 9, 10, 14], dtype=np.int64); toks = np.arange(14, dtype=np.uint16)
    tags = np.arange(10).reshape(5, 2)
    a = subset_sources({"eebo": TokenSource("eebo", toks, offs, tags)}, 0.4)["eebo"]
    b = subset_sources({"eebo": TokenSource("eebo", toks, offs, tags)}, 0.4)["eebo"]
    assert a.n_docs == 2 and np.array_equal(a.tokens, b.tokens)
    for j in range(a.n_docs):
        doc = a.tokens[a.offsets[j]:a.offsets[j + 1]]
        i = int(a.tags[j][0]) // 2
        assert np.array_equal(doc, toks[offs[i]:offs[i + 1]])
