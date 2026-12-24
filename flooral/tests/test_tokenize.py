"""The token sequence is a function of the set of segments."""

import torch

from flooral.tokenize import NUM_CODE_TOKENS, VertexSequenceDecoder, VertexSequenceEncoder
from floorist.model.tokenize import VertexSequenceEncoder as FlooristVertexSequenceEncoder

SCALE = torch.tensor([15.0, 15.0])


def random_segments(n, seed):
    g = torch.Generator().manual_seed(seed)
    # Many segments on a few grid cells, so distances tie often.
    return (torch.randint(-20, 21, (n, 2, 2), generator=g).float() + 0.5) * 15.0/121


def test_order_does_not_depend_on_input_order():
    enc = VertexSequenceEncoder(SCALE, (121, 121))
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
    enc = VertexSequenceEncoder(SCALE, (121, 121))
    k = vertex_keys(enc(random_segments(80, 1))[1:-1]).reshape(-1, 2)
    assert torch.all(k[:, 0] <= k[:, 1])
    pairs = k.tolist()
    assert pairs == sorted(pairs)


def test_sequences_match_forward():
    enc = VertexSequenceEncoder(SCALE, (121, 121))
    sets = [random_segments(n, s) for n, s in ((5, 2), (0, 3), (17, 4))]
    for seq, segs in zip(enc.sequences(sets), sets):
        assert torch.equal(seq, enc(segs))


def test_same_segments_as_floorist():
    "Only the order differs from Floorist's tokens, and they decode the same"
    segs = random_segments(30, 5)
    ours, floorists = VertexSequenceEncoder(SCALE, (121, 121))(segs), FlooristVertexSequenceEncoder(SCALE, (121, 121))(segs)
    assert not torch.equal(ours, floorists)
    as_set = lambda t: sorted(map(sorted, t[1:-1].reshape(-1, 2).tolist()))
    assert as_set(ours) == as_set(floorists)
    dec = VertexSequenceDecoder(SCALE, (121, 121))
    assert sorted(map(sorted, dec(ours).tolist())) == sorted(map(sorted, dec(floorists).tolist()))
