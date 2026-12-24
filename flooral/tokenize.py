"""Flooral's tokens: Floorist's vocabulary and decoder, with segments and
their endpoints in a canonical order."""

import torch

from floorist.model.tokenize import (NUM_CODE_TOKENS, NUM_COORDS_PER_VERTEX, NUM_VERTICES_PER_SEGMENT,
                                     TOK_START, TOK_STOP, VertexSequenceDecoder, flatinds)
from floorist.model.tokenize import VertexSequenceEncoder as FlooristVertexSequenceEncoder

__all__ = ['NUM_CODE_TOKENS', 'NUM_COORDS_PER_VERTEX', 'NUM_VERTICES_PER_SEGMENT', 'TOK_START',
           'TOK_STOP', 'VertexSequenceDecoder', 'VertexSequenceEncoder']


class VertexSequenceEncoder(FlooristVertexSequenceEncoder):
    """Each vertex has a key: its squared distance from the grid center, then
    its row-major index, one integer exact in int64. Each segment's endpoint
    with the smaller key comes first, and segments are sorted
    lexicographically by their endpoints' keys, in this (possibly jittered)
    frame: the sequence is a function of the set of segments."""

    def forward(self, segments):

        if segments.dtype.is_floating_point:
            segments = self.quantize(segments.detach())

        num_segs, num_verts_seg, num_coords_vert = segments.shape
        assert num_verts_seg == NUM_VERTICES_PER_SEGMENT
        assert num_coords_vert == NUM_COORDS_PER_VERTEX

        # Squared distance from the grid center, exact in integers (doubled
        # coordinates), then the row-major index i*W + j.
        r2 = ((2*segments - (self.vertex_grid_size - 1))**2).sum(dim=-1)
        segments = flatinds(segments, self.vertex_grid_size)
        key = r2*int(torch.prod(self.vertex_grid_size)) + segments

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
