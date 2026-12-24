"""Tokens: wall segments as sequences of vertex tokens on the vertex grid, and back."""

from warnings import warn

import numpy as np
import torch
from torch import nn


def flatinds(arr, shape):
    "Flatten vertex indices"
    assert arr.shape[-1] == len(shape)
    out = torch.zeros_like(arr[..., 0])
    fac = 1
    for dim in range(len(shape))[::-1]:
        out += fac*arr[..., dim]
        fac *= shape[dim]
    return out



TOK_STOP = 0
TOK_START = 1
NUM_CODE_TOKENS = 2

NUM_COORDS_PER_VERTEX    = 2
NUM_VERTICES_PER_SEGMENT = 2

# Vertex Sequence Codec
#   - Knows codes
#   - Knows vertex grid
#   - Knows token vocabulary size
# Sequence Embedding
#   - Knows token embedding weights


class VertexSequenceEncoder(nn.Module):

    scale:            torch.Tensor
    vertex_grid_size: torch.Tensor

    def __init__(self, scale, vertex_grid_size, *, canonical_endpoints=False, canonical_order=False):
        super().__init__()
        self.register_buffer('scale', torch.as_tensor(scale), persistent=False)
        self.register_buffer('vertex_grid_size', torch.as_tensor(np.array(vertex_grid_size)), persistent=False)
        self.canonical_endpoints = canonical_endpoints
        self.canonical_order = canonical_order
        assert NUM_COORDS_PER_VERTEX == len(vertex_grid_size)

    def quantize(self, segments):
        assert segments.dtype.is_floating_point
        # segments coordinates are in [-scale/2, +scale/2]
        segments  = segments.clone()
        segments += self.scale/2.0
        segments *= (self.vertex_grid_size) / self.scale
        return segments.long()

    def forward(self, segments):

        if segments.dtype.is_floating_point:
            segments = self.quantize(segments.detach())

        num_segs, num_verts_seg, num_coords_vert = segments.shape
        assert num_verts_seg == NUM_VERTICES_PER_SEGMENT
        assert num_coords_vert == NUM_COORDS_PER_VERTEX

        # Squared distance of each vertex from the grid center, exact in
        # integers (doubled coordinates).
        r2 = ((2*segments - (self.vertex_grid_size - 1))**2).sum(dim=-1)

        # Lose a dimension
        segments = flatinds(segments, self.vertex_grid_size)

        # Vertex key: radius first, then the row-major index i*W + j, which
        # orders (i, j) lexicographically. One integer, exact in int64.
        key = r2*int(torch.prod(self.vertex_grid_size)) + segments

        if self.canonical_endpoints or self.canonical_order:
            # Endpoint with the smaller key first, so the sequence is a function
            # of the set of segments.
            swap = key[:, 1] < key[:, 0]
            segments = torch.where(swap[:, None], segments.flip(-1), segments)
            key = torch.where(swap[:, None], key.flip(-1), key)

        if self.canonical_order and len(segments):
            # Segments lexicographically by their endpoints' keys, in this
            # (possibly jittered) frame: the first endpoints then come in
            # nondecreasing key order. The data's distance order is computed
            # before quantization, so its ties are in an order the model cannot see.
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
        "Same as [self(segs) for segs in segments_list], quantizing all at once"
        if self.canonical_order:
            # The order is per set of segments.
            return [self(segs) for segs in segments_list]
        counts = [len(segs) for segs in segments_list]
        tokens = self(torch.cat(list(segments_list)))[1:-1]
        start  = tokens.new_tensor([TOK_START])
        stop   = tokens.new_tensor([TOK_STOP])
        return [torch.cat((start, part, stop))
                for part in tokens.split([NUM_VERTICES_PER_SEGMENT*n for n in counts])]


class VertexSequenceDecoder(nn.Module):

    scale:                 torch.Tensor
    vertex_grid_size:      torch.Tensor
    vertex_grid_inds_flat: torch.Tensor

    def __init__(self, scale, vertex_grid_size):
        super().__init__()
        assert NUM_COORDS_PER_VERTEX == len(vertex_grid_size)
        self.register_buffer('scale', torch.as_tensor(scale), persistent=False)
        self.register_buffer('vertex_grid_size', torch.as_tensor(np.array(vertex_grid_size)), persistent=False)
        self.num_vertex_tokens = int(np.prod(vertex_grid_size))
        self.vocab_size = NUM_CODE_TOKENS + self.num_vertex_tokens
        grid_inds = torch.meshgrid(*[torch.arange(int(n)) for n in vertex_grid_size], indexing='ij')
        self.register_buffer('vertex_grid_inds_flat',
                             torch.stack(grid_inds, dim=-1).reshape(self.num_vertex_tokens, NUM_COORDS_PER_VERTEX),
                             persistent=False)

    def dequantize(self, segments):
        assert not segments.dtype.is_floating_point
        segments  = segments.clone()
        segments  = segments.float() + 0.5
        segments *= self.scale / self.vertex_grid_size
        segments -= self.scale / 2.0
        return segments

    def forward(self, tokens, *, dequantize=True):

        if tokens[0] == TOK_START:
            tokens = tokens[1:]

        stop_idx = torch.argwhere(tokens == TOK_STOP)
        if 0 < len(stop_idx):
            tokens = tokens[:stop_idx[0]]

        verts = tokens - NUM_CODE_TOKENS

        assert torch.all(verts >= 0)
        assert torch.all(verts < self.num_vertex_tokens)

        verts = self.vertex_grid_inds_flat[verts]

        num_segs = len(verts) // NUM_VERTICES_PER_SEGMENT
        if len(verts) != num_segs * NUM_VERTICES_PER_SEGMENT:
            warn('num vertices not divisible by verts per segment, cutting')
            verts = verts[:num_segs * NUM_VERTICES_PER_SEGMENT]

        segments = verts.reshape(num_segs, NUM_VERTICES_PER_SEGMENT, verts.shape[-1])

        if dequantize:
            segments = self.dequantize(segments)

        return segments
