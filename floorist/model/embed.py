from warnings import warn

import numpy as np
import torch
from torch import nn
from torch.nn import init
from torch.nn.parameter import Parameter


from .tokenize import (NUM_CODE_TOKENS, NUM_COORDS_PER_VERTEX, NUM_VERTICES_PER_SEGMENT, TOK_START,
                       TOK_STOP, VertexSequenceDecoder, VertexSequenceEncoder, flatinds)

weight_init_ = init.xavier_uniform_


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
