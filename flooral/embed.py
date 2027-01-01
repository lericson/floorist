"""Flooral's token embeddings: vertex rows from Fourier features of the vertex."""

import numpy as np
import torch
from torch import nn
from torch.nn import init
from torch.nn.parameter import Parameter

from floorist.model.tokenize import VertexSequenceEncoder as FlooristVertexSequenceEncoder

from .tokenize import (NUM_CODE_TOKENS, NUM_VERTICES_PER_SEGMENT, TOK_START, TOK_STOP,
                       VertexSequenceDecoder, VertexSequenceEncoder)

weight_init_ = init.xavier_uniform_


def inference_cache_ok(module: nn.Module) -> bool:
    "Eval mode, no grad, and not being traced or exported"
    return (not module.training and not torch.is_grad_enabled()
            and not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export())


class FourierVertexTable(nn.Module):
    """Embeddings of the vertices of a grid, as a learned linear map of fixed
    Fourier features plus a per-vertex residual that starts at zero. The
    features are sines and cosines of the row, column and distance from the
    grid center at *num_freqs* geometrically spaced periods, from the grid size
    down to two cells, and of the position within the dicing grid."""

    features: torch.Tensor

    def __init__(self, vertex_grid_size, dicing_factor, embed_dim, *, std, num_freqs=32, residual=True):
        super().__init__()
        h, w = map(int, vertex_grid_size)
        i, j = torch.meshgrid(torch.arange(h, dtype=torch.float64),
                              torch.arange(w, dtype=torch.float64), indexing='ij')
        i, j = i.reshape(-1), j.reshape(-1)
        radius  = torch.hypot(i - (h - 1)/2, j - (w - 1)/2)
        periods = torch.logspace(np.log10(max(h, w)), np.log10(2.0), num_freqs, dtype=torch.float64)
        phases  = [2*torch.pi*coord[:, None]/periods for coord in (i, j, radius)]
        phases += [2*torch.pi*(coord % dicing_factor)[:, None]/dicing_factor for coord in (i, j)]
        phases  = torch.concat(phases, dim=-1)
        features = torch.concat((torch.sin(phases), torch.cos(phases)), dim=-1)
        self.register_buffer('features', features.float(), persistent=False)
        self.linear = nn.Linear(features.shape[-1], embed_dim, bias=False)
        # Features have mean square 1/2, so this gives rows of std *std*.
        init.normal_(self.linear.weight, std=std*np.sqrt(2/features.shape[-1]))
        self.residual = Parameter(torch.zeros((h*w, embed_dim))) if residual else None
        self.num_vertices = h*w

    def _params_version(self):
        params = (self.linear.weight,) if self.residual is None else (self.linear.weight, self.residual)
        return tuple((p.data_ptr(), p._version, p.device, p.dtype) for p in params)

    def forward(self, verts=None):
        "Rows for vertex indices *verts*, or the whole table"
        # In inference (eval mode, no grad), build the whole table once and
        # reuse it: sampling calls this at every step, and the table (the
        # features through the linear map, plus the residual) does not change.
        # The cache is keyed on the parameters' storage and version counters,
        # so loading weights or an optimizer step invalidates it.
        if inference_cache_ok(self):
            key = self._params_version()
            if getattr(self, '_table_key', None) != key:
                self._table = self.linear(self.features)
                if self.residual is not None:
                    self._table = self._table + self.residual
                self._table_key = key
            return self._table if verts is None else self._table[verts]
        if verts is None:
            rows = self.linear(self.features)
            return rows if self.residual is None else rows + self.residual
        rows = self.linear(self.features[verts])
        return rows if self.residual is None else rows + self.residual[verts]


class SequenceEmbedding(nn.Module):
    "Code tokens from a table row each, vertex tokens from a FourierVertexTable"

    def __init__(self, max_num_segments, embed_dim, vertex_table):
        super().__init__()
        self.vocab_size = NUM_CODE_TOKENS + vertex_table.num_vertices
        self.embed_dim = embed_dim
        self.max_num_segments = max_num_segments
        self.max_num_tokens = 2 + max_num_segments*NUM_VERTICES_PER_SEGMENT
        def embed_param(*shape):
            return Parameter(torch.empty((*shape, embed_dim)))
        self.vertex_table            = vertex_table
        self.code_embed_weight       = embed_param(NUM_CODE_TOKENS)
        self.vert_coord_embed_weight = embed_param(NUM_VERTICES_PER_SEGMENT)
        self.seg_num_embed_weight    = embed_param(self.max_num_segments)
        self.reset_parameters()

    def reset_parameters(self):
        weight_init_(self.code_embed_weight)
        weight_init_(self.vert_coord_embed_weight)
        weight_init_(self.seg_num_embed_weight)

    def token_embed(self, tokens):
        is_code = tokens < NUM_CODE_TOKENS
        code = self.code_embed_weight[tokens.clamp(max=NUM_CODE_TOKENS - 1)]
        vert = self.vertex_table((tokens - NUM_CODE_TOKENS).clamp(min=0))
        return torch.where(is_code[..., None], code, vert)

    def forward_batch(self, seqs, *, embed_stop=False):
        """Embeddings (B, max_num_tokens, d) of *seqs*, a list of 1-D token
        tensors or a 2-D tensor, zero after the first STOP. With *embed_stop*,
        as for the context, the first STOP token is embedded with the segment
        number embedding of the segment it would start, so it tells how many
        segments the sequence has."""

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

        seq_embed = self.token_embed(tokens)
        seq_embed = torch.where(is_vert[..., None], seq_embed + self.vert_coord_embed_weight[vert_idx], seq_embed)
        seq_embed = torch.where((is_vert | at_stop)[..., None], seq_embed + self.seg_num_embed_weight[seg_idx], seq_embed)
        seq_embed = torch.where((valid | at_stop)[..., None], seq_embed, 0.0)

        return seq_embed


class SegmentsEmbedding(nn.Module):

    @property
    def vertex_grid_size(self) -> torch.Tensor:
        return self.sequence.vertex_grid_size

    @property
    def scale(self) -> torch.Tensor:
        return self.sequence.scale

    def __init__(self, scale, vertex_grid_size, max_num_segments, embed_dim, vertex_table, *, order='spiral'):

        super().__init__()

        encoder = {'spiral': VertexSequenceEncoder, 'data': FlooristVertexSequenceEncoder}[order]
        self.sequence          = encoder(scale, vertex_grid_size)
        self.quantize          = self.sequence.quantize

        self.decode            = VertexSequenceDecoder(scale, vertex_grid_size)
        self.dequantize        = self.decode.dequantize
        self.num_vertex_tokens = self.decode.num_vertex_tokens
        self.vocab_size        = self.decode.vocab_size

        self.embed             = SequenceEmbedding(max_num_segments, embed_dim, vertex_table)
        self.forward_batch     = self.embed.forward_batch
        self.sequences         = self.sequence.sequences
        self.embed_dim         = self.embed.embed_dim
        self.max_num_tokens    = self.embed.max_num_tokens

        self.max_num_segments  = max_num_segments
        assert self.vocab_size == self.embed.vocab_size
