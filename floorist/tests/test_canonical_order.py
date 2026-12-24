"""canonical_order: the token sequence is a function of the set of segments."""

import numpy as np
import torch

from floorist.model.tokenize import NUM_CODE_TOKENS, VertexSequenceEncoder


def encoder(**kw):
    return VertexSequenceEncoder(torch.tensor([15.0, 15.0]), (121, 121), canonical_endpoints=True, **kw)


def random_segments(n, seed):
    g = torch.Generator().manual_seed(seed)
    # Many segments on a few grid cells, so distances tie often.
    return (torch.randint(-20, 21, (n, 2, 2), generator=g).float() + 0.5) * 15.0/121


def test_order_does_not_depend_on_input_order():
    enc = encoder(canonical_order=True)
    segs = random_segments(60, 0)
    want = enc(segs)
    for seed in range(5):
        perm = torch.randperm(len(segs), generator=torch.Generator().manual_seed(seed))
        flipped = segs[perm].flip(1)
        assert torch.equal(enc(flipped), want)


def vertex_keys(tokens):
    "(squared radius, index) as one integer, per vertex token"
    v = tokens - NUM_CODE_TOKENS
    i, j = v // 121, v % 121
    return ((2*i - 120)**2 + (2*j - 120)**2)*121*121 + v


def test_segments_sorted_by_vertex_keys():
    enc = encoder(canonical_order=True)
    k = vertex_keys(enc(random_segments(80, 1))[1:-1]).reshape(-1, 2)
    assert torch.all(k[:, 0] <= k[:, 1])
    pairs = k.tolist()
    assert pairs == sorted(pairs)


def test_sequences_match_forward():
    enc = encoder(canonical_order=True)
    sets = [random_segments(n, s) for n, s in ((5, 2), (0, 3), (17, 4))]
    for seq, segs in zip(enc.sequences(sets), sets):
        assert torch.equal(seq, enc(segs))


def test_off_keeps_data_order():
    segs = random_segments(30, 5)
    a, b = encoder(canonical_order=False)(segs), encoder()(segs)
    assert torch.equal(a, b)
    assert not torch.equal(a, encoder(canonical_order=True)(segs))
