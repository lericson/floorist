from warnings import warn

import numpy as np
import torch
from torch import nn
from torch.nn import init
from torch.nn.parameter import Parameter


weight_init_ = init.xavier_uniform_


def flatinds(arr, shape):
    "Flatten vertex indices"
    assert arr.shape[-1] == len(shape)
    out = torch.zeros_like(arr[..., 0])
    fac = 1
    for dim in range(len(shape))[::-1]:
        out += fac*arr[..., dim]
        fac *= shape[dim]
    return out


def segment_dist2(segments):
    "Squared distance from the origin to each segment (N, 2, 2)"
    a, b = segments[:, 0], segments[:, 1]
    ab = b - a
    t = (-(a*ab).sum(-1) / (ab*ab).sum(-1).clamp(min=1e-12)).clamp(0.0, 1.0)
    p = a + t[:, None]*ab
    return (p*p).sum(-1)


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

        # Vertices in doubled coordinates around the grid center, so squared
        # distances are exact in integers.
        centered = 2*segments - (self.vertex_grid_size - 1)

        if self.canonical_endpoints:
            r2 = (centered**2).sum(dim=-1)

        # Lose a dimension
        segments = flatinds(segments, self.vertex_grid_size)

        if self.canonical_endpoints:
            # Nearer endpoint first, ties lexicographically (the row-major vertex
            # index i*W + j orders (i, j) lexicographically), so the sequence is a
            # function of the set of segments.
            swap = (r2[:, 1] < r2[:, 0]) | ((r2[:, 1] == r2[:, 0]) & (segments[:, 1] < segments[:, 0]))
            segments = torch.where(swap[:, None], segments.flip(-1), segments)

        if self.canonical_order and len(segments):
            # Segments by distance from the grid center to the segment, as in the
            # data, but measured on the quantized vertices, with ties broken
            # lexicographically by first vertex, then second vertex (via their
            # row-major indices), in this (possibly jittered) frame: the data's
            # tie order comes from sub-cell positions the model never sees.
            order = torch.argsort(segments[:, 1], stable=True)
            order = order[torch.argsort(segments[order, 0], stable=True)]
            order = order[torch.argsort(segment_dist2(centered.double())[order], stable=True)]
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


class StructuredVertexTable(nn.Module):
    """Embeddings of the vertices of a grid, as the sum of learned embeddings
    of (a subset of) the vertex's row, column, distance from the grid center
    (in quarter cells) and position within the dicing grid, plus an optional
    per-vertex residual that starts at zero. Each of the n parts is
    initialized with std/sqrt(n), so their sum has std *std*."""

    parts_idx: torch.Tensor

    def __init__(self, vertex_grid_size, dicing_factor, embed_dim, *, std, residual=True,
                 features=('row', 'col', 'radius', 'dice')):
        super().__init__()
        h, w = map(int, vertex_grid_size)
        i, j = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        i, j = i.reshape(-1), j.reshape(-1)
        radius = torch.round(4*torch.hypot(i - (h - 1)/2, j - (w - 1)/2)).long()
        phase  = (i % dicing_factor)*dicing_factor + (j % dicing_factor)
        parts = {'row': (i, h), 'col': (j, w), 'radius': (radius, int(radius.max()) + 1),
                 'dice': (phase, dicing_factor**2)}
        parts = [parts[name] for name in features]
        parts_idx = torch.stack([idx for idx, _ in parts], dim=-1)
        self.register_buffer('parts_idx', parts_idx, persistent=False)
        self.parts = nn.ParameterList([Parameter(torch.empty((n, embed_dim))) for _, n in parts])
        for part in self.parts:
            init.normal_(part, std=std/np.sqrt(len(parts)))
        self.residual = Parameter(torch.zeros((h*w, embed_dim))) if residual else None
        self.num_vertices = h*w

    def forward(self, verts=None):
        "Rows for vertex indices *verts*, or the whole table"
        idx = self.parts_idx if verts is None else self.parts_idx[verts]
        rows = sum(part[idx[..., k]] for k, part in enumerate(self.parts))
        if self.residual is not None:
            rows = rows + (self.residual if verts is None else self.residual[verts])
        return rows


class FourierVertexTable(nn.Module):
    """Embeddings of the vertices of a grid, as a learned linear map of fixed
    Fourier features plus an optional per-vertex residual that starts at zero.
    The features are sines and cosines of the row, column and distance from the
    grid center at *num_freqs* geometrically spaced periods, from the grid size
    down to two cells, and of the position within the dicing grid."""

    features: torch.Tensor

    def __init__(self, vertex_grid_size, dicing_factor, embed_dim, *, std, num_freqs=32, residual=True,
                 features=('row', 'col', 'radius', 'dice')):
        super().__init__()
        h, w = map(int, vertex_grid_size)
        i, j = torch.meshgrid(torch.arange(h, dtype=torch.float64),
                              torch.arange(w, dtype=torch.float64), indexing='ij')
        i, j = i.reshape(-1), j.reshape(-1)
        radius  = torch.hypot(i - (h - 1)/2, j - (w - 1)/2)
        periods = torch.logspace(np.log10(max(h, w)), np.log10(2.0), num_freqs, dtype=torch.float64)
        coords  = {'row': i, 'col': j, 'radius': radius}
        phases  = [2*torch.pi*coords[name][:, None]/periods for name in features if name in coords]
        if 'dice' in features:
            phases += [2*torch.pi*(coord % dicing_factor)[:, None]/dicing_factor for coord in (i, j)]
        phases  = torch.concat(phases, dim=-1)
        features = torch.concat((torch.sin(phases), torch.cos(phases)), dim=-1)
        self.register_buffer('features', features.float(), persistent=False)
        self.linear = nn.Linear(features.shape[-1], embed_dim, bias=False)
        # Features have mean square 1/2, so this gives rows of std *std*.
        init.normal_(self.linear.weight, std=std*np.sqrt(2/features.shape[-1]))
        self.residual = Parameter(torch.zeros((h*w, embed_dim))) if residual else None
        self.num_vertices = h*w

    def forward(self, verts=None):
        "Rows for vertex indices *verts*, or the whole table"
        feats = self.features if verts is None else self.features[verts]
        rows = self.linear(feats)
        if self.residual is not None:
            rows = rows + (self.residual if verts is None else self.residual[verts])
        return rows


class SequenceEmbedding(nn.Module):
    def __init__(self, vocab_size, max_num_segments, embed_dim, *, vertex_table=None):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_num_segments = max_num_segments
        self.max_num_tokens = 2 + max_num_segments*NUM_VERTICES_PER_SEGMENT
        def embed_param(*shape):
            return Parameter(torch.empty((*shape, embed_dim)))
        # Vertex tokens come from vertex_table if given, else from a table row each.
        self.vertex_table = vertex_table
        if vertex_table is None:
            self.token_embed_weight  = embed_param(self.vocab_size)
        else:
            self.code_embed_weight   = embed_param(NUM_CODE_TOKENS)
        self.vert_coord_embed_weight = embed_param(NUM_VERTICES_PER_SEGMENT)
        self.seg_num_embed_weight    = embed_param(self.max_num_segments)
        self.reset_parameters()

    def reset_parameters(self):
        if self.vertex_table is None:
            weight_init_(self.token_embed_weight)
        else:
            weight_init_(self.code_embed_weight)
        weight_init_(self.vert_coord_embed_weight)
        weight_init_(self.seg_num_embed_weight)

    def token_embed(self, tokens):
        if self.vertex_table is None:
            return self.token_embed_weight[tokens]
        is_code = tokens < NUM_CODE_TOKENS
        code = self.code_embed_weight[tokens.clamp(max=NUM_CODE_TOKENS - 1)]
        vert = self.vertex_table((tokens - NUM_CODE_TOKENS).clamp(min=0))
        return torch.where(is_code[..., None], code, vert)

    def forward(self, tokens):

        stop_idx = torch.argwhere(tokens == TOK_STOP)
        if 0 < len(stop_idx):
            tokens = tokens[:stop_idx[0]]

        num_tokens = tokens.shape[-1]
        if self.max_num_tokens < num_tokens:
            raise ValueError('max_num_tokens < num_tokens')

        token_embed = self.token_embed(tokens.detach())

        seq_embed = torch.zeros((self.max_num_tokens, self.embed_dim),
                                device=token_embed.device,
                                dtype=token_embed.dtype)
        seq_embed[:num_tokens] += token_embed

        # Add per-vertex coordinate embedding. Important! Token sequence can
        # end in a partial segment, therefore round up so that we embed
        # coordinates for the half-built segment. Later on we erase the
        # embedding data beyond num_tokens.
        num_segs = min((num_tokens - 1) // NUM_VERTICES_PER_SEGMENT + 1, self.max_num_segments)
        num_verts = num_segs * NUM_VERTICES_PER_SEGMENT
        assert tokens[0] == TOK_START
        assert torch.all(tokens[1:][:num_verts] >= NUM_CODE_TOKENS)

        vert_embed  = seq_embed[1:][:num_verts]
        vert_embed  = vert_embed.reshape(num_segs, NUM_VERTICES_PER_SEGMENT, self.embed_dim)

        vert_embed += self.vert_coord_embed_weight[None]
        vert_embed += self.seg_num_embed_weight[:num_segs, None]

        seq_embed[num_tokens:] = 0.0

        return seq_embed

    def forward_batch(self, seqs, *, embed_stop=False):
        """Same as torch.stack([self(seq) for seq in seqs]), in one pass.
        *seqs* is a list of 1-D token tensors, or a 2-D tensor. With
        *embed_stop*, the first STOP token is not zeroed like the padding after
        it, but embedded with the segment number embedding of the segment it
        would start, so it tells how many segments the sequence has."""

        T = self.max_num_tokens

        if isinstance(seqs, torch.Tensor):
            tokens = seqs
        else:
            tokens = nn.utils.rnn.pad_sequence(list(seqs), batch_first=True,
                                               padding_value=TOK_STOP)

        # Length up to the first stop token.
        is_stop = tokens == TOK_STOP
        lens = torch.where(is_stop.any(dim=-1),
                           is_stop.int().argmax(dim=-1),
                           tokens.shape[-1])
        if T < lens.max():
            raise ValueError('max_num_tokens < num_tokens')

        if tokens.shape[-1] < T:
            tokens = nn.functional.pad(tokens, (0, T - tokens.shape[-1]), value=TOK_STOP)
        tokens = tokens[..., :T].detach()

        pos   = torch.arange(T, device=tokens.device)
        valid = pos < lens[:, None]

        # Position p >= 1 is vertex (p - 1) % 2 of segment (p - 1) // 2.
        vert_idx = (pos - 1).clamp(min=0) % NUM_VERTICES_PER_SEGMENT
        seg_idx  = (pos - 1).clamp(min=0) // NUM_VERTICES_PER_SEGMENT
        is_vert  = valid & (1 <= pos) & (seg_idx < self.max_num_segments)
        at_stop  = (pos == lens[:, None]) if embed_stop else torch.zeros_like(valid)
        seg_idx  = seg_idx.clamp(max=self.max_num_segments - 1)

        assert torch.all(tokens[:, 0] == TOK_START)
        assert torch.all(NUM_CODE_TOKENS <= tokens[is_vert])

        # Add in the same order as forward() so results are bit-identical.
        seq_embed = self.token_embed(tokens)
        seq_embed = torch.where(is_vert[..., None], seq_embed + self.vert_coord_embed_weight[vert_idx], seq_embed)
        seq_embed = torch.where(is_vert[..., None], seq_embed + self.seg_num_embed_weight[seg_idx], seq_embed)
        if embed_stop:
            seq_embed = torch.where(at_stop[..., None], seq_embed + self.seg_num_embed_weight[seg_idx], seq_embed)
        seq_embed = torch.where((valid | at_stop)[..., None], seq_embed, 0.0)

        return seq_embed


class SegmentsEmbedding(nn.Module):

    @property
    def vertex_grid_size(self) -> torch.Tensor:
        return self.sequence.vertex_grid_size

    @property
    def scale(self) -> torch.Tensor:
        return self.sequence.scale

    def __init__(self, scale, vertex_grid_size, max_num_segments, embed_dim, *,
                 vertex_table=None, canonical_endpoints=False, canonical_order=False):

        super().__init__()

        self.sequence          = VertexSequenceEncoder(scale, vertex_grid_size,
                                                       canonical_endpoints=canonical_endpoints,
                                                       canonical_order=canonical_order)
        self.quantize          = self.sequence.quantize

        self.decode            = VertexSequenceDecoder(scale, vertex_grid_size)
        self.dequantize        = self.decode.dequantize
        self.num_vertex_tokens = self.decode.num_vertex_tokens
        self.vocab_size        = self.decode.vocab_size

        self.embed             = SequenceEmbedding(self.vocab_size, max_num_segments, embed_dim,
                                                   vertex_table=vertex_table)
        self.forward           = self.embed.forward
        self.forward_batch     = self.embed.forward_batch
        self.sequences         = self.sequence.sequences
        self.embed_dim         = self.embed.embed_dim
        self.max_num_tokens    = self.embed.max_num_tokens

        self.max_num_segments  = max_num_segments
