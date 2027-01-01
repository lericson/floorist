from __future__ import annotations

from typing import Callable, Container, TypeAlias

import numpy as np
import torch
from torch import nn
from torch.nn.parameter import Parameter

from floorist.config import ViTConfig
from floorist.model.model import BitChromatization, ViTEncoder, meshgrid_ranges
from lisa.types import Batch, Loss, Modality

from . import decoder
from .config import FlooralConfig
from .embed import FourierVertexTable, SegmentsEmbedding, inference_cache_ok
from .tokenize import NUM_CODE_TOKENS, TOK_STOP


def encoder_from_config(cfg: FlooralConfig) -> nn.Module:
    "Floorist's image encoder: bit planes of the gridmap, then a ViT"

    from lisa.simulate.occupancy_grid import OccupancyGrid

    assert cfg.image_shape is not None
    enc = cfg.image_encoder
    if not isinstance(enc, ViTConfig):
        raise ValueError(enc)

    # Bits of the OccupancyGrid codes: FREE, OCCUPIED, WINDOW_BIT, UNKNOWN_XP.
    nbits = 4
    clear_bits = OccupancyGrid.WINDOW_BIT if cfg.mask_windows else 0
    im_h, im_w, _ = cfg.image_shape

    return nn.Sequential(BitChromatization(nbits=nbits, clear_bits=clear_bits),
                         ViTEncoder(image_size=(im_h, im_w),
                                    channels=nbits,
                                    embed_dim=cfg.embed_dim,
                                    re_zero=cfg.re_zero,
                                    patch_size=enc.patch_size,
                                    num_layers=enc.num_layers,
                                    num_heads=enc.num_heads,
                                    hidden_dim=enc.hidden_dim,
                                    dropout=enc.dropout))


def decoder_from_config(cfg: FlooralConfig, *, device=None, dtype=None) -> decoder.Decoder:
    dec = cfg.decoder
    layer_fn = lambda: decoder.DecoderLayer(d_model=cfg.embed_dim, nhead=dec.nhead,
                                            dim_feedforward=dec.dim_feedforward,
                                            dropout=dec.dropout, activation=dec.activation,
                                            re_zero=cfg.re_zero, device=device, dtype=dtype)
    norm = nn.LayerNorm(cfg.embed_dim, eps=1e-5, device=device, dtype=dtype)
    return decoder.Decoder(layer_fn, dec.num_layers, norm)


TensorTransform: TypeAlias = Callable[[torch.Tensor], torch.Tensor]

# Memory tokens (B, M, d) and the key padding mask (B, M), True where padding
Memory: TypeAlias = tuple[torch.Tensor, torch.Tensor]


class FlooralModel(nn.Module):

    image_encoder:  TensorTransform | None
    mask:           torch.Tensor
    context_segemb: SegmentsEmbedding
    target_segemb:  SegmentsEmbedding
    decoder:        decoder.Decoder
    proj:           TensorTransform
    sliced_tensors: bool
    modalities:     Container[Modality]

    def __init__(self, *,
                 image_encoder:  TensorTransform | None,
                 context_segemb: SegmentsEmbedding,
                 target_segemb:  SegmentsEmbedding,
                 decoder:        decoder.Decoder,
                 proj:           nn.Module,
                 sliced_tensors: bool = True,
                 modalities:     Container[Modality] = {'context_segments', 'context_gridmap', 'target_segments'}) -> None:

        super().__init__()

        assert context_segemb.embed_dim == target_segemb.embed_dim

        self.image_encoder     = image_encoder
        self.context_segemb    = context_segemb
        self.target_segemb     = target_segemb
        self.embed_dim         = target_segemb.embed_dim
        self.num_vertex_tokens = target_segemb.num_vertex_tokens
        self.max_num_tokens    = target_segemb.max_num_tokens
        self.max_num_segments  = target_segemb.max_num_segments
        self.vocab_size        = target_segemb.vocab_size
        self.decoder           = decoder
        self.proj              = proj
        self.sliced_tensors    = sliced_tensors
        self.modalities        = modalities
        # True at mask[i, j]: target position i may NOT attend to position j.
        I, J  = meshgrid_ranges(self.max_num_tokens,
                                self.max_num_tokens)
        self.register_buffer('mask', I < J, persistent=False)

    def encode_contexts(self, contexts) -> Memory:
        """Memory tokens: image tokens, then the context segment sequence, and
        the key padding mask. In the sequence, START, the vertices and the
        first STOP (embedded with the number of segments) are real; the
        padding after it is masked."""

        if isinstance(contexts, tuple):
            return contexts

        tokens, pad = [], []

        if 'context_gridmap' in self.modalities:
            assert self.image_encoder is not None
            tokens.append(self.image_encoder(torch.stack(contexts.image)))
            pad.append(torch.zeros(tokens[-1].shape[:2], dtype=torch.bool, device=tokens[-1].device))

        if 'context_segments' in self.modalities:
            if contexts.sequence is None:
                contexts.sequence = self.context_segemb.sequences(contexts.segments)
            tokens.append(self.context_segemb.forward_batch(contexts.sequence, embed_stop=True))
            seqs = nn.utils.rnn.pad_sequence(list(contexts.sequence), batch_first=True,
                                             padding_value=TOK_STOP)
            seqs = nn.functional.pad(seqs, (0, tokens[-1].shape[-2] - seqs.shape[-1]), value=TOK_STOP)
            pad.append(1 < torch.cumsum(seqs == TOK_STOP, dim=-1))

        return torch.concat(tokens, dim=-2), torch.concat(pad, dim=-1)

    def encode(self, contexts, seqs, *, start_at=None):

        ctx_emb, ctx_pad = self.encode_contexts(contexts)

        # A decoder with a cache can only continue from what it holds.
        if start_at is not None:
            start_at = min(start_at, self.decoder.cached_len())

        seqs_emb = self.target_segemb.forward_batch(seqs)

        *batch_shape, seq_len, _ = seqs_emb.shape
        device = seqs_emb.device
        inds = torch.arange(self.max_num_tokens, device=device)
        inds = inds.expand(*batch_shape, -1)

        lens = [len(seq) for seq in seqs]
        new_seq_len = max(lens) if self.sliced_tensors else self.max_num_tokens
        # Round up so there are few distinct shapes; backends like MPS
        # cache a compiled graph per shape and run out of memory. Not
        # when decoding incrementally, the cache needs the exact length.
        if start_at is None:
            new_seq_len = min(-(-new_seq_len // 64) * 64, self.max_num_tokens)

        seqs_emb = seqs_emb[:, :new_seq_len]
        inds     = inds[:, :new_seq_len]

        lens_tensor = torch.tensor(lens, device=device)
        mask_pad = lens_tensor[..., None] <= inds

        mask = self.mask[:new_seq_len, :new_seq_len]

        if start_at is not None:
            seqs_emb = seqs_emb[..., start_at:, :]
            mask     =     mask[..., start_at:, :]

        return self.decoder(seqs_emb, ctx_emb, start_at=start_at,
                            tgt_mask=mask, tgt_key_padding_mask=mask_pad,
                            memory_key_padding_mask=ctx_pad)

    def forward(self, contexts, seqs, *, start_at=None):
        return self.proj(self.encode(contexts, seqs, start_at=start_at))

    def logits(self, contexts, seqs, *, start_at=None):
        return torch.log_softmax(self(contexts, seqs, start_at=start_at), dim=-1)

    def loss(self, batch: Batch, scale=np.log2(np.e)) -> Loss:

        if batch.targets.sequence is None:
            batch.targets.sequence = self.target_segemb.sequences(batch.targets.segments)

        seqs    = batch.targets.sequence
        inputs_ = [seq[ : -1] for seq in seqs]
        targets = [seq[1 : ]  for seq in seqs]

        seq_lens = list(map(len, targets))
        nlls = -self.logits(batch.contexts, inputs_)

        lens       = torch.tensor(seq_lens, device=nlls.device)
        starts     = torch.cumsum(lens, dim=0) - lens
        batch_inds = torch.repeat_interleave(torch.arange(len(seqs), device=nlls.device), lens)
        seq_inds   = torch.arange(int(lens.sum()), device=nlls.device) - torch.repeat_interleave(starts, lens)
        tok_inds   = torch.concat(targets)
        tok_nlls = scale * nlls[batch_inds, seq_inds, tok_inds]
        nll = torch.mean(tok_nlls)

        mles = nlls[batch_inds, seq_inds].argmin(dim=-1)
        accuracy = torch.mean((mles == tok_inds).float())

        return Loss(nll=nll, accuracy=accuracy, token_nll=tok_nlls.detach(),
                    token_pos=seq_inds, token_ids=tok_inds)


class VertexProjection(nn.Module):
    "Like nn.Linear to token logits, but with vertex rows from a FourierVertexTable"

    def __init__(self, embed_dim, vertex_table):
        super().__init__()
        bound = 1/np.sqrt(embed_dim)  # As nn.Linear initializes
        self.code_weight  = Parameter(torch.empty((NUM_CODE_TOKENS, embed_dim)).uniform_(-bound, bound))
        self.vertex_table = vertex_table
        self.bias         = Parameter(torch.empty((NUM_CODE_TOKENS + vertex_table.num_vertices,)).uniform_(-bound, bound))

    def forward(self, x):
        if inference_cache_ok(self):
            # Sampling calls this every step; build the weight once (see
            # FourierVertexTable.forward).
            p = self.code_weight
            key = (self.vertex_table._params_version(), p.data_ptr(), p._version, p.device, p.dtype)
            if getattr(self, '_weight_key', None) != key:
                self._weight = torch.concat((self.code_weight, self.vertex_table()), dim=0)
                self._weight_key = key
            return nn.functional.linear(x, self._weight, self.bias)
        weight = torch.concat((self.code_weight, self.vertex_table()), dim=0)
        return nn.functional.linear(x, weight, self.bias)


def vertex_table_from_config(cfg: FlooralConfig, *, std) -> FourierVertexTable:
    assert cfg.vertex_grid_size is not None and cfg.dicing_factor is not None
    return FourierVertexTable(cfg.vertex_grid_size, cfg.dicing_factor, cfg.embed_dim, std=std,
                              residual=cfg.per_vertex_residual)


def segment_embedding_from_config(cfg: FlooralConfig, *, device=None, dtype=None) -> SegmentsEmbedding:

    assert cfg.vertex_grid_size is not None and cfg.embedding_scale is not None

    vertex_grid_size = np.broadcast_to(cfg.vertex_grid_size, (2,))
    embedding_scale  = np.broadcast_to(cfg.embedding_scale,  (2,))

    # The std of Floorist's xavier-initialized table.
    vocab_size = NUM_CODE_TOKENS + int(np.prod(vertex_grid_size))
    std = np.sqrt(2/(cfg.embed_dim + vocab_size))

    return SegmentsEmbedding(torch.tensor(embedding_scale, dtype=dtype, device=device),
                             vertex_grid_size=vertex_grid_size,
                             max_num_segments=cfg.max_num_segments_embed,
                             embed_dim=cfg.embed_dim,
                             vertex_table=vertex_table_from_config(cfg, std=std),
                             order=cfg.segment_order)


def model_from_config(cfg: FlooralConfig, *, device=None, dtype=None) -> FlooralModel:
    "Build the model"

    target_segemb = segment_embedding_from_config(cfg, device=device, dtype=dtype)

    if not cfg.shared_segment_embedding:
        context_segemb = segment_embedding_from_config(cfg, device=device, dtype=dtype)
    else:
        context_segemb = target_segemb

    image_encoder = encoder_from_config(cfg) if 'context_gridmap' in cfg.modalities else None

    # The std of nn.Linear's uniform init.
    proj = VertexProjection(cfg.embed_dim, vertex_table_from_config(cfg, std=1/np.sqrt(3*cfg.embed_dim)))

    model = FlooralModel(image_encoder=image_encoder,
                         context_segemb=context_segemb,
                         target_segemb=target_segemb,
                         decoder=decoder_from_config(cfg, device=device),
                         proj=proj,
                         sliced_tensors=cfg.sliced_tensors,
                         modalities=set(cfg.modalities))

    return model.to(device=device, dtype=dtype)
