from warnings import warn

import numpy as np
import torch
from torch import nn
from torch.nn import init
from torch.nn.parameter import Parameter


from .tokenize import (NUM_CODE_TOKENS, NUM_COORDS_PER_VERTEX, NUM_VERTICES_PER_SEGMENT, TOK_START,
                       TOK_STOP, VertexSequenceDecoder, VertexSequenceEncoder, flatinds)

weight_init_ = init.xavier_uniform_


class SequenceEmbedding(nn.Module):
    def __init__(self, vocab_size, max_num_segments, embed_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_num_segments = max_num_segments
        self.max_num_tokens = 2 + max_num_segments*NUM_VERTICES_PER_SEGMENT
        def embed_param(*shape):
            return Parameter(torch.empty((*shape, embed_dim)))
        self.token_embed_weight      = embed_param(self.vocab_size)
        self.vert_coord_embed_weight = embed_param(NUM_VERTICES_PER_SEGMENT)
        self.seg_num_embed_weight    = embed_param(self.max_num_segments)
        self.reset_parameters()

    def reset_parameters(self):
        weight_init_(self.token_embed_weight)
        weight_init_(self.vert_coord_embed_weight)
        weight_init_(self.seg_num_embed_weight)

    def token_embed(self, tokens):
        return self.token_embed_weight[tokens]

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

    def forward_batch(self, seqs):
        """Same as torch.stack([self(seq) for seq in seqs]), in one pass.
        *seqs* is a list of 1-D token tensors, or a 2-D tensor."""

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
        seg_idx  = seg_idx.clamp(max=self.max_num_segments - 1)

        assert torch.all(tokens[:, 0] == TOK_START)
        assert torch.all(NUM_CODE_TOKENS <= tokens[is_vert])

        # Add in the same order as forward() so results are bit-identical.
        seq_embed = self.token_embed(tokens)
        seq_embed = torch.where(is_vert[..., None], seq_embed + self.vert_coord_embed_weight[vert_idx], seq_embed)
        seq_embed = torch.where(is_vert[..., None], seq_embed + self.seg_num_embed_weight[seg_idx], seq_embed)
        seq_embed = torch.where(valid[..., None], seq_embed, 0.0)

        return seq_embed


class SegmentsEmbedding(nn.Module):

    @property
    def vertex_grid_size(self) -> torch.Tensor:
        return self.sequence.vertex_grid_size

    @property
    def scale(self) -> torch.Tensor:
        return self.sequence.scale

    def __init__(self, scale, vertex_grid_size, max_num_segments, embed_dim):

        super().__init__()

        self.sequence          = VertexSequenceEncoder(scale, vertex_grid_size)
        self.quantize          = self.sequence.quantize

        self.decode            = VertexSequenceDecoder(scale, vertex_grid_size)
        self.dequantize        = self.decode.dequantize
        self.num_vertex_tokens = self.decode.num_vertex_tokens
        self.vocab_size        = self.decode.vocab_size

        self.embed             = SequenceEmbedding(self.vocab_size, max_num_segments, embed_dim)
        self.forward           = self.embed.forward
        self.forward_batch     = self.embed.forward_batch
        self.sequences         = self.sequence.sequences
        self.embed_dim         = self.embed.embed_dim
        self.max_num_tokens    = self.embed.max_num_tokens

        self.max_num_segments  = max_num_segments
