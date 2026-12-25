"""Flooral's tokens: Floorist's vocabulary and decoder, with segments and
their endpoints in a canonical order along a square spiral from the robot."""

import numpy as np
import torch

from floorist.model.tokenize import (NUM_CODE_TOKENS, NUM_COORDS_PER_VERTEX, NUM_VERTICES_PER_SEGMENT,
                                     TOK_START, TOK_STOP, VertexSequenceDecoder, flatinds)
from floorist.model.tokenize import VertexSequenceEncoder as FlooristVertexSequenceEncoder

__all__ = ['NUM_CODE_TOKENS', 'NUM_COORDS_PER_VERTEX', 'NUM_VERTICES_PER_SEGMENT', 'TOK_START',
           'TOK_STOP', 'VertexSequenceDecoder', 'VertexSequenceEncoder']


def spiral_rank(shape) -> np.ndarray:
    """Each vertex's rank along a square spiral out from the grid center, by
    row-major index. With (u, v) the vertex's offset from the center, ring
    max(|u|, |v|) comes first, then the counter-clockwise angle in the (u, v)
    plane from +u. On an integer grid no two vertices of a ring share an
    angle, so the order is exact."""
    h, w = shape
    u, v = np.mgrid[0:h, 0:w]
    u, v = u - (h - 1)/2, v - (w - 1)/2
    ring = np.maximum(np.abs(u), np.abs(v))
    angle = np.arctan2(v, u) % (2*np.pi)
    order = np.lexsort((angle.ravel(), ring.ravel()))
    rank = np.empty(h*w, dtype=np.int64)
    rank[order] = np.arange(h*w)
    return rank


class VertexSequenceEncoder(FlooristVertexSequenceEncoder):
    """Each vertex has a key, its rank along a square spiral out from the robot
    (spiral_rank). Each segment's endpoint with the smaller key comes first,
    and segments are sorted lexicographically by their endpoints' keys, in this
    (possibly jittered) frame: the sequence is a function of the set of
    segments, and consecutive segments are mostly neighbours."""

    spiral: torch.Tensor

    def __init__(self, *args, **kwds):
        super().__init__(*args, **kwds)
        rank = spiral_rank(tuple(int(n) for n in self.vertex_grid_size))
        self.register_buffer('spiral', torch.as_tensor(rank), persistent=False)

    def forward(self, segments):

        if segments.dtype.is_floating_point:
            segments = self.quantize(segments.detach())

        num_segs, num_verts_seg, num_coords_vert = segments.shape
        assert num_verts_seg == NUM_VERTICES_PER_SEGMENT
        assert num_coords_vert == NUM_COORDS_PER_VERTEX

        segments = flatinds(segments, self.vertex_grid_size)
        key = self.spiral.to(segments.device)[segments]

        swap = key[:, 1] < key[:, 0]
        segments = torch.where(swap[:, None], segments.flip(-1), segments)
        key = torch.where(swap[:, None], key.flip(-1), key)

        if len(segments):
            order = torch.argsort(key[:, 1], stable=True)
            order = order[torch.argsort(key[order, 0], stable=True)]
            segments = segments[order]

        tokens       = torch.empty(2 + len(segments)*num_verts_seg,
                                   device=segments.device,
                                   dtype=segments.dtype)
        tokens[0]    = TOK_START
        tokens[1:-1] = segments.reshape(-1) + NUM_CODE_TOKENS
        tokens[-1]   = TOK_STOP

        return tokens

    def sequences(self, segments_list):
        "Same as [self(segs) for segs in segments_list]"
        # The order is per set of segments, so they cannot be tokenized at once.
        return [self(segs) for segs in segments_list]
