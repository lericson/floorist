"""Vertex index flattening and segment quantization, sequencing and decoding.
Formerly import-time self-tests in floorist.model.embed."""

import numpy as np
import torch

from floorist.model.embed import SegmentsEmbedding
from floorist.model.tokenize import flatinds


def test_flatinds():
    assert (inds := flatinds(torch.tensor([[3, 5], [3, 0]]), (10, 10)).tolist()) == [35, 30], inds
    assert (inds := flatinds(torch.tensor([[[3, 5], [3, 0]]]), (10, 10)).tolist()) == [[35, 30]], inds


def test_quantize_small_grid():
    E, N, S, V = 16, 100, 2.0, 4
    emb = SegmentsEmbedding(torch.tensor([S, S]), (V, V), N, E)
    qe = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
    ke = np.array([[-3*S/8, -3*S/8],
                   [-1*S/8, -1*S/8],
                   [ 1*S/8,  1*S/8],
                   [ 3*S/8,  3*S/8]])
    assert np.allclose((ko := emb.dequantize(torch.tensor(qe))), ke), (ko, ke)
    assert (qo := emb.quantize(torch.tensor(ke))).tolist() == qe.tolist(), (qo.tolist(), qe.tolist())

    qe = np.array([[0, 1], [3, 2]])
    ke = np.array([[-2.8*S/6, -0.8*S/6],
                   [ 2.8*S/6,  0.8*S/6]])
    assert (qo := emb.quantize(torch.tensor(ke))).tolist() == qe.tolist(), (qo.tolist(), qe.tolist())


def test_sequence_round_trip():
    E, N, S, V = 16, 100, 2.0, 200
    emb = SegmentsEmbedding(torch.tensor([S+S/V, S+S/V]), (V, V), N, E)
    x = 1.0
    z = torch.tensor([[[-x, -x], [x, x]]])
    assert (qo := emb.quantize(z)).tolist() == (qe := [[[0, 0], [199, 199]]]), (qo.tolist(), qe)
    assert (so := emb.sequence(qo)).tolist() == (se := [1, 2, 200*199 + 199 + 2, 0]), (so.tolist(), se)
    assert (do := emb.decode(so, dequantize=False)).tolist() == (de := qo.tolist()), (do.tolist(), de)
    ko = emb.dequantize(do)
    assert (qo := emb.quantize(ko)).tolist() == (qe := [[[0, 0], [199, 199]]]), (qo.tolist(), qe)
    assert torch.all((ko := emb.dequantize(qo)) - (ke := z) < 1e-3), (ko.tolist(), ke.tolist())

    def vertpairs(seq):
        return [{tuple(v0), tuple(v1)} for v0, v1 in seq.tolist()]
    z = torch.tensor([[[0.0, 0.0], [x, x]],
                      [[x/2, x/2], [0.0, 0.0]],
                      [[-x/2, -x/2], [x/2, x/2]],
                      [[x, x], [0.0, 0.0]]])
    qe = [{(100, 100), (199, 199)},
          {(149, 149), (100, 100)},
          {( 50,  50), (149, 149)},
          {(199, 199), (100, 100)}]
    se = [1,
          V*100+100+2, V*199+199+2,
          V*149+149+2, V*100+100+2,
          V* 50+ 50+2, V*149+149+2,
          V*199+199+2, V*100+100+2,
          0]
    assert vertpairs(qo := emb.quantize(z)) == qe, f'mismatch.\nobserved: {vertpairs(qo)}\nexpected: {qe}'
    assert (so := emb.sequence(qo)).tolist() == se, f'mismatch.\nobserved: {so.tolist()}\nexpected: {se}'
    assert vertpairs(do := emb.decode(so, dequantize=False)) == (de := vertpairs(qo)), (do.tolist(), de)
    assert (diffmax := torch.amax(diff := torch.abs((ko := emb.dequantize(do)) - (ke := z)))) < 0.01, (ko, ke, diff, diffmax)
