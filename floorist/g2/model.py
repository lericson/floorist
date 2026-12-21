from __future__ import annotations

from itertools import permutations, product
from typing import Callable, Container, TypeAlias, Mapping, Any

import numpy as np
import torch
from floorist import stats
from torch import nn
from torch.nn.parameter import Parameter

from ..config import (DecoderConfig, FlooralConfig, FlooristConfig, MLPMixerConfig,
                      PixelDownsamplerConfig, ViTConfig)
from ..types import Batch, Loss, Matching, Modality
from .embed import (NUM_CODE_TOKENS, NUM_VERTICES_PER_SEGMENT, TOK_STOP,
                    FourierVertexTable, ImageEmbedding, SegmentsEmbedding,
                    StructuredVertexTable)


def meshgrid_ranges(*ranges, indexing='ij', device=None, dtype=None, **kw):
    f = dict(device=device, dtype=dtype)
    ranges = [torch.arange(v, **f) if isinstance(v, int) else torch.tensor(v, **f) for v in ranges]
    return torch.meshgrid(*ranges, indexing=indexing, **kw)


def make_costmap(target_verts, vert_costs, *, permute_vertices=True):
    """Construct a costmap from target vertices and their costs.

    Assume that segments have two vertices a-b. Row *i* of *target_verts* is a
    pair of integers *a*, *b* representing two vertices that form a line
    segment from a to b in a V by V grid. Two costmaps are produced for the two
    possible orderings a-b and b-a.

    The first costmap at position i, j is the cost of those two endpoints in
    the order 0, 1:

      costmap_01[i, j] = vert_costs[i, 0, a] + vert_cost[i, 1, b]

    where a, b is the target vertices j. The second costmap is with the reverse
    order 1, 0:

      costmap_10[i, j] = vert_costs[i, 1, a] + vert_cost[i, 0, b]

    The result is the element-wise minimum of the two costmaps. For higher
    numbers of vertices, one costmap is created per vertex permutation.

    Takes:
      target_verts: (N, 2) integer indices in [0, V*V).
      vert_costs: (N, 2, V*V) costs in (0, inf).

    Returns:
      costmap: (N, N) cots in (0, inf).
    """

    # N, K
    num_segs, num_verts_seg = target_verts.shape

    # v is a tensor of target vertices in the shape (N, N, K).
    _, target_idx = meshgrid_ranges(num_segs, num_segs)
    v = target_verts[target_idx]

    perm = range(num_verts_seg)
    perms = permutations(perm) if permute_vertices else [perm]

    costmaps = []
    for perm in perms:
        # Indexing tricks abound.
        source_idx, _, vert_order = meshgrid_ranges(num_segs, num_segs, perm)
        costmap = vert_costs[source_idx, vert_order, v].sum(dim=-1)
        costmaps.append(costmap)

        if not 'verify costmap computation':
            v0, v1 = perm
            for j in range(num_segs):
                a, b = target_verts[j]
                for i in range(num_segs):
                    cost_ij = vert_costs[i, v0, a] + vert_costs[i, v1, b]
                    assert torch.isclose(costmap[i, j], cost_ij)

    if not permute_vertices:
        return costmaps[0]
    else:
        return torch.amin(torch.stack(costmaps, dim=0), dim=0)


class PixelDownsamplerEncoder(nn.Module):

    def __init__(self, image_embedding, stride=4):
        super().__init__()
        self.image_embedding = image_embedding
        self.embed_dim = image_embedding.embed_dim
        self.stride = np.broadcast_to(stride, (2,))

    def forward(self, images):
        #im_emb = torch.stack([self.image_embedding(image) for image in images])
        #im_emb = torch.stack((im_emb[..., 0::4, :],
        #                      im_emb[..., 1::4, :],
        #                      im_emb[..., 2::4, :],
        #                      im_emb[..., 3::4, :]), dim=-2)
        #im_emb = torch.sum(im_emb, dim=-2)

        #images = torch.stack((images[..., 0::2, 0::2], images[..., 0::2, 1::2],
        #                      images[..., 1::2, 0::2], images[..., 1::2, 1::2]),
        #                     dim=-1).amax(dim=-1)
        #print(11, images.shape)
        #images = torch.stack((images[..., 0::4, 0::4], images[..., 0::4, 1::4],
        #                      images[..., 0::4, 2::4], images[..., 0::4, 3::4],
        #                      images[..., 1::4, 0::4], images[..., 1::4, 1::4],
        #                      images[..., 1::4, 2::4], images[..., 1::4, 3::4],
        #                      images[..., 2::4, 0::4], images[..., 2::4, 1::4],
        #                      images[..., 2::4, 2::4], images[..., 2::4, 3::4],
        #                      images[..., 3::4, 0::4], images[..., 3::4, 1::4],
        #                      images[..., 3::4, 2::4], images[..., 3::4, 3::4]),
        #                     dim=-1).amax(dim=-1)

        # Look up embedding index for each pixel
        pixels = images.squeeze().long()
        pixel_embed_inds = self.image_embedding.pixel_embed_row[pixels]

        # Look up embedding vector for each index
        im_emb = self.image_embedding.pixel_embed_weight[pixel_embed_inds]

        # Downsample by taking mean
        sw, sh = self.stride
        offsets = product(range(sh), range(sw))
        subimages = [im_emb[..., di::sh, dj::sw] for di, dj in offsets]
        im_emb = sum(subimages) / len(subimages)

        # Flatten into sequence of embeddings
        im_emb = im_emb.reshape(len(images), -1, self.embed_dim)

        return im_emb


class BitChromatization(nn.Module):
    def __init__(self, *, nbits=4, clear_bits=0, device=None, dtype=None):
        super().__init__()
        self.nbits = nbits
        self.keep_bits = 0xFF & ~int(clear_bits)
        self.proto_pixel = Parameter(torch.empty((), device=device, dtype=dtype),
                                     requires_grad=False)

    def forward(self, images):
        #assert not images.dtype.is_floating_point

        if self.keep_bits != 0xFF:
            images = images & self.keep_bits

        bits = torch.arange(self.nbits, device=images.device)

        images_ch = images[:, None]
        bits_ch   = bits[None, :, None, None]

        mask = (images_ch & (2**bits_ch)) != 0
        #mask = ((images_ch >> bits_ch) & 1) == 1
        mask = mask.to(self.proto_pixel, memory_format=torch.channels_last)

        return mask


@(lambda f: f())
def _bitchroma_test() -> None:
    bc = BitChromatization(nbits=3)
    im = torch.ByteTensor([[1, 2], [3, 4]])
    ch = bc(im[None])[0]
    assert ch[:, 0, 0].tolist() == [1.0, 0.0, 0.0]
    assert ch[:, 0, 1].tolist() == [0.0, 1.0, 0.0]
    assert ch[:, 1, 0].tolist() == [1.0, 1.0, 0.0]
    assert ch[:, 1, 1].tolist() == [0.0, 0.0, 1.0]


class MLPMixerEncoder(nn.Module):
    def __init__(self, image_size, channels, patch_size=4, depth=12, dim=1024,
                 dropout=0.1, re_zero=True, coord_embed='linear',
                 device=None, dtype=None):
        kw = {'device': device, 'dtype': dtype}
        super().__init__()
        from .mlp_mixer import MLPMixer
        self.image_size = image_size
        self.patch_size = patch_size
        self.dim = dim
        mlp_mixer = MLPMixer(image_size=image_size,
                             channels=channels,
                             patch_size=patch_size,
                             dim=dim,
                             depth=depth,
                             dropout=dropout,
                             expansion_factor=0.5,
                             expansion_factor_token=0.5,
                             num_classes=1).to(**kw)
        self.features = nn.Sequential(*mlp_mixer[:2])
        self.mixer_blocks = mlp_mixer[2:-2]
        num_out = np.prod(image_size)//patch_size//patch_size
        if coord_embed == 'discrete':
            from .embed import weight_init_
            self.coord_weight = Parameter(torch.empty((num_out, dim), **kw))
            weight_init_(self.coord_weight)
        elif coord_embed == 'linear':
            self.coord_norm   = torch.meshgrid(torch.linspace(-1.0, 1.0, num_out),
                                               indexing='ij')
            self.coord_norm   = torch.stack(self.coord_norm, dim=-1)
            self.coord_proj   = nn.Linear(self.coord_norm.shape[-1], dim)
            self.coord_weight = Parameter(self.coord_proj(self.coord_norm))
        else:
            0/0

        if re_zero:
            self.alpha = Parameter(torch.zeros((), **kw))
        else:
            self.alpha = 1.0

    def forward(self, images):

        with stats.timed('mlp mixer'):

            x = self.features(images)
            for block in self.mixer_blocks:
                if self.alpha == 1:
                    x = block(x)
                else:
                    x = (1 - self.alpha)*x + self.alpha*block(x)

        im_emb = x + self.coord_weight
        return im_emb


class ViTEncoder(nn.Module):
    def __init__(self, *, image_size, channels, patch_size=4, embed_dim=1024,
                 num_layers=12, num_heads=12, hidden_dim=3072,
                 dropout=0.1, re_zero=True, device=None, dtype=None):
        super().__init__()
        from . import vit
        emb = vit.PatchEmbedding(image_size, patch_size, channels, embed_dim)
        self.patch_embedding = emb
        self.encoder = vit.Transformer(num_layers, embed_dim, num_heads,
                                       hidden_dim, emb.num_patches,
                                       atten_drop=0.0, proj_drop=dropout,
                                       re_zero=re_zero)

    def forward(self, images):
        patches = self.patch_embedding(images)
        tokens = self.encoder(patches)
        return tokens


def encoder_from_config(cfg: FlooristConfig) -> nn.Module:

    from ..lisa.occupancy_grid import OccupancyGrid

    assert cfg.image_shape is not None
    enc = cfg.image_encoder

    #nbits = int(max(OccupancyGrid.values)).bit_length()
    nbits = 4
    # Masking windows is part of the model, so that every caller of a model
    # trained without windows also feeds it inputs without windows.
    clear_bits = OccupancyGrid.WINDOW_BIT if cfg.mask_windows else 0
    bit_chroma = BitChromatization(nbits=nbits, clear_bits=clear_bits)
    im_h, im_w, im_c = cfg.image_shape

    if isinstance(enc, PixelDownsamplerConfig):
        max_num_pixels = 64**2
        im_emb = ImageEmbedding(pixel_vocab=OccupancyGrid.values,
                                im_shape=cfg.image_shape,
                                embed_dim=cfg.embed_dim,
                                max_num_pixels=max_num_pixels)
        return PixelDownsamplerEncoder(im_emb)

    layers: list[nn.Module] = [bit_chroma]

    if isinstance(enc, MLPMixerConfig):
        layers.append(MLPMixerEncoder(image_size=(im_h, im_w),
                                      channels=nbits,
                                      re_zero=cfg.re_zero,
                                      dim=cfg.embed_dim,
                                      patch_size=enc.patch_size,
                                      depth=enc.depth,
                                      dropout=enc.dropout))

    elif isinstance(enc, ViTConfig):
        layers.append(ViTEncoder(image_size=(im_h, im_w),
                                 channels=nbits,
                                 embed_dim=cfg.embed_dim,
                                 re_zero=cfg.re_zero,
                                 patch_size=enc.patch_size,
                                 num_layers=enc.num_layers,
                                 num_heads=enc.num_heads,
                                 hidden_dim=enc.hidden_dim,
                                 dropout=enc.dropout))

    else:
        raise ValueError(enc)

    return nn.Sequential(*layers)


class TransformerDecoder(nn.Module):
    def __init__(self,
                 layer_fn: Callable[[], nn.Module],
                 num_layers: int,
                 norm: nn.Module) -> None:
        super().__init__()
        self.layers = nn.ModuleList([layer_fn() for _ in range(num_layers)])
        self.norm = norm

    def forward(self, output, *args, **kwds) -> torch.Tensor:
        for layer in self.layers:
            output = layer(output, *args, **kwds)
        return self.norm(output)


def decoder_from_config(cfg: DecoderConfig, *, embed_dim, re_zero, max_seq_len,
                        max_batch_size, ff_norm3=False, device=None, dtype=None) -> nn.Module:

    if cfg.layer == 'prenorm':
        from . import decoder
        def prenorm_layer_fn():
            return decoder.DecoderLayer(d_model=embed_dim, nhead=cfg.nhead,
                                        dim_feedforward=cfg.dim_feedforward,
                                        dropout=cfg.dropout, activation=cfg.activation,
                                        re_zero=re_zero, device=device, dtype=dtype)
        norm = nn.LayerNorm(embed_dim, eps=1e-5, device=device, dtype=dtype)
        return decoder.Decoder(prenorm_layer_fn, cfg.num_layers, norm)

    #if re_zero:
    #    from .trafo import RZTXDecoderLayer as DecoderLayer
    #    norm = nn.LayerNorm(embed_dim, eps=1e-5, device=device, dtype=dtype)
    #    norm = None
    #else:
    #    from torch.nn import TransformerDecoderLayer as DecoderLayer
    #    norm = nn.LayerNorm(embed_dim, eps=1e-5, device=device, dtype=dtype)
    from .trafo import RZTXDecoderLayer as DecoderLayer
    norm = nn.LayerNorm(embed_dim, eps=1e-5, device=device, dtype=dtype)
    #x = dropout(alpha*multihead_attention(layer_norm(x), dropout_rate=0.))

    def layer_fn():
        return DecoderLayer(d_model=embed_dim, batch_first=True,
                            re_zero=re_zero, device=device, dtype=dtype,
                            max_batch_size=max_batch_size, max_seq_len=max_seq_len,
                            nhead=cfg.nhead, activation=cfg.activation,
                            dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout,
                            ff_norm3=ff_norm3)

    return TransformerDecoder(layer_fn, cfg.num_layers, norm)


TensorTransform: TypeAlias = Callable[[torch.Tensor], torch.Tensor]


class AutoRegressiveModel(nn.Module):

    image_encoder:  TensorTransform
    context_segemb: SegmentsEmbedding
    target_segemb:  SegmentsEmbedding
    decoder:        TransformerDecoder
    proj:           TensorTransform
    batch_first:    bool
    sliced_tensors: bool
    matching:       Matching
    modalities:     Container[Modality]

    def __init__(self, *,
                 image_encoder:  TensorTransform,
                 context_segemb: SegmentsEmbedding,
                 target_segemb:  SegmentsEmbedding,
                 decoder:        TransformerDecoder,
                 proj:           nn.Module | None = None,
                 image_pos:      torch.Tensor | None = None,
                 batch_first:    bool = True,
                 sliced_tensors: bool = True,
                 matching:       Matching = 'direct',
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
        self.proj              = proj if proj is not None else nn.Linear(self.embed_dim, self.vocab_size.item())
        # With image_pos (positions of the image tokens), tokens get 2D
        # positions for the decoder's rotary embeddings.
        self.rope2d            = image_pos is not None
        self.register_buffer('image_pos', image_pos, persistent=False)
        self.batch_first       = batch_first
        self.sliced_tensors    = sliced_tensors
        self.modalities        = modalities
        # Compute attention mask M of shape (L, S) where L is target sequence
        # length and S is source sequence length. True at M[i, j] indicates
        # that target position i is NOT allowed to attend to source position j.
        # In our case, we want the target i to attend to source positions j
        # less than or equal to i, so the mask will be ~(j <= i) == i < j
        I, J  = meshgrid_ranges(self.max_num_tokens,
                                self.max_num_tokens)
        mask = I < J
        self.ind_i = nn.Parameter(I.clone(), requires_grad=False)
        self.ind_j = nn.Parameter(J.clone(), requires_grad=False)
        self.mask  = nn.Parameter(mask.clone(), requires_grad=False)

        self.matching = matching
        match matching:
            case 'optimal':
                self._solve_assignment = self._solve_assignment_lsap
                self._item_loss        = self._item_loss_costmap
            case 'diagonal':
                self._solve_assignment = self._solve_assignment_diag
                self._item_loss        = self._item_loss_costmap
            case 'direct':
                self._solve_assignment = lambda x: x
                self._item_loss        = self._item_loss_direct
            case _:
                raise ValueError(matching)

        #self.image_encoder = torch.jit.script(self.image_encoder)
        #self.decoder = torch.jit.script(self.decoder)
        #self.proj = torch.jit.script(self.proj)

    def token_pos(self, tokens: torch.Tensor) -> torch.Tensor:
        "2D positions (..., 2) of tokens (...) in grid cells around the robot; code tokens are at the robot"
        h, w = map(int, self.target_segemb.vertex_grid_size)
        v = (tokens - NUM_CODE_TOKENS).clamp(min=0)
        pos = torch.stack((v // w - (h - 1)/2, v % w - (w - 1)/2), dim=-1).float()
        return torch.where((NUM_CODE_TOKENS <= tokens)[..., None], pos, 0.0)

    def encode_contexts(self, contexts) -> tuple[torch.Tensor, torch.Tensor | None]:
        "Memory tokens and, with rope2d, their positions"

        if isinstance(contexts, tuple):
            return contexts
        if isinstance(contexts, torch.Tensor):
            return contexts, None

        if contexts.sequence is None:
            # FIXME Cut EOS and SOS from context sequence?
            contexts.sequence = self.context_segemb.sequences(contexts.segments)

        tokens, pos = [], []

        if 'context_gridmap' in self.modalities:
            tokens.append(self.image_encoder(torch.stack(contexts.image)))
            if self.rope2d:
                pos.append(self.image_pos.expand(len(tokens[-1]), -1, -1))

        if 'context_segments' in self.modalities:
            tokens.append(self.context_segemb.forward_batch(contexts.sequence))
            if self.rope2d:
                seqs = nn.utils.rnn.pad_sequence(list(contexts.sequence), batch_first=True,
                                                 padding_value=TOK_STOP)
                seqs = nn.functional.pad(seqs, (0, tokens[-1].shape[-2] - seqs.shape[-1]), value=TOK_STOP)
                pos.append(self.token_pos(seqs))

        # Concatenate along sequence dimension.
        return torch.concat(tokens, dim=-2), (torch.concat(pos, dim=-2) if pos else None)

    def encode(self, contexts, seqs, *, start_at=None):

        with stats.timed('context_encoder'):
            ctx_emb, ctx_pos = self.encode_contexts(contexts)

        # A decoder with a cache can only continue from what it holds.
        if start_at is not None and hasattr(self.decoder, 'cached_len'):
            start_at = min(start_at, self.decoder.cached_len())

        with stats.timed('sequence embedding'):
            seqs_emb = self.target_segemb.forward_batch(seqs)

        with stats.timed('attention masks'):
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

        with stats.timed('trafo'):

            kw = {}
            if self.rope2d:
                tokens = seqs if isinstance(seqs, torch.Tensor) else \
                    nn.utils.rnn.pad_sequence(list(seqs), batch_first=True, padding_value=TOK_STOP)
                tokens = nn.functional.pad(tokens, (0, max(0, new_seq_len - tokens.shape[-1])), value=TOK_STOP)
                kw = dict(pos=self.token_pos(tokens[:, :new_seq_len]), mem_pos=ctx_pos)

            if start_at is not None:
                seqs_emb = seqs_emb[..., start_at:, :]
                mask     =     mask[..., start_at:, :]
                if 'pos' in kw:
                    kw['pos'] = kw['pos'][..., start_at:, :]

            if not self.batch_first:
                ctx_emb  = ctx_emb.transpose(0, 1)
                seqs_emb = seqs_emb.transpose(0, 1)

            encoding = self.decoder(seqs_emb, ctx_emb, start_at=start_at,
                                    tgt_mask=mask, tgt_key_padding_mask=mask_pad, **kw)

            if not self.batch_first:
                encoding = encoding.transpose(0, 1)

            return encoding

    def forward(self, contexts, seqs, *, start_at=None):
        encoding = self.encode(contexts, seqs, start_at=start_at)
        logits   = self.proj(encoding)
        return logits

    def logits(self, contexts, seqs, *, start_at=None):
        logits = self(contexts, seqs, start_at=start_at)
        return torch.log_softmax(logits, dim=-1)

    def logits_checked(self, contexts, seqs, *, start_at=None):
        logits = self(contexts, seqs, start_at=start_at)
        if not torch.all(torch.isfinite(logits)):
            raise ValueError('10 logits not finite')
        logits = logits - logits.amax(dim=-1, keepdim=True)
        if not torch.all(torch.isfinite(logits)):
            raise ValueError('11 logits not finite')
        logits = logits - torch.log(torch.sum(torch.exp(logits), dim=-1, keepdim=True))
        if not torch.all(torch.isfinite(logits)):
            raise ValueError('12 logits not finite')
        return logits

    def loss(self, batch: Batch) -> Loss:
        return self._loss_seqs(batch)

    def _loss_seqs(self, batch: Batch, scale=np.log2(np.e)) -> Loss:

        if batch.targets.sequence is None:
            batch.targets.sequence = self.target_segemb.sequences(batch.targets.segments)

        seqs    = batch.targets.sequence
        inputs_ = [seq[ : -1] for seq in seqs]
        targets = [seq[1 : ]  for seq in seqs]

        seq_lens = list(map(len, targets))
        nlls = -self.logits(batch.contexts, inputs_)

        with stats.timed('loss computation'):
            lens       = torch.tensor(seq_lens, device=nlls.device)
            starts     = torch.cumsum(lens, dim=0) - lens
            batch_inds = torch.repeat_interleave(torch.arange(len(seqs), device=nlls.device), lens)
            seq_inds   = torch.arange(int(lens.sum()), device=nlls.device) - torch.repeat_interleave(starts, lens)
            tok_inds   = torch.concat(targets)
            assert batch_inds.device == seq_inds.device == tok_inds.device
            nll = scale * torch.mean(nlls[batch_inds, seq_inds, tok_inds])

            mles = nlls[batch_inds, seq_inds].argmin(dim=-1)
            accuracy = torch.mean((mles == tok_inds).float())

        return Loss(nll=nll, accuracy=accuracy)

    def _item_loss_costmap(self, nlls, input_, target):

        assert len(target) <= nlls.shape[0]

        #stop_idx = len(target) - 1
        stop_idx = torch.argwhere(target == TOK_STOP)[0]

        num_verts_seg = NUM_VERTICES_PER_SEGMENT
        num_vert_toks = self.num_vertex_tokens
        num_verts  = stop_idx
        num_segs   = num_verts // num_verts_seg
        nlls_verts = nlls[:num_verts, NUM_CODE_TOKENS:]
        nlls_verts = nlls_verts.reshape(num_segs, num_verts_seg, num_vert_toks)

        # Turn token sequence into (N, K) flat vertex coordinates
        assert torch.all(target[num_verts:] == TOK_STOP)
        target_verts = target[:num_verts].reshape(num_segs, num_verts_seg) - NUM_CODE_TOKENS

        assert torch.all(0 <= target_verts)
        assert torch.all(target_verts < num_vert_toks)

        #idx_seg, idx_vert = meshgrid_ranges(*target_verts.shape, device=target_verts.device)
        #idx_seg = idx_seg + 1
        #idx_seg = idx_seg % num_segs
        #target_verts = target_verts[idx_seg, idx_vert]

        costmap = make_costmap(target_verts, nlls_verts, permute_vertices=False)

        # Enforce the autoregressive formulation. This means target vertex at
        # position i is only allowed permute with target positions j s.t. i <=
        # j, otherwise the permutation breaks causality in the conditioning
        # (i.e. letting the model target vertex 3 at output position 5, when
        # the model is allowed to look at the ground truth for position 3 at
        # that point.)
        I, J = meshgrid_ranges(*costmap.shape, device=costmap.device)
        costmap[J < I] = np.inf

        costmap_np = costmap.float().numpy(force=True)

        rowperm, colperm = self._solve_assignment(costmap_np)

        loss_b  = nlls[stop_idx, target[stop_idx]].clone()
        loss_b += costmap[rowperm, colperm].sum()

        return loss_b

    def _solve_assignment_diag(self, costmap):
        idx = torch.arange(costmap.shape[1], device=costmap.device)
        return (idx, idx)

    def _solve_assignment_lsap(self, costmap):
        from scipy.optimize import linear_sum_assignment  # type: ignore
        return linear_sum_assignment(costmap)

    def _item_loss_direct(self, nlls, input_, target):
        seq_idx = torch.arange(len(target), device=nlls.device)
        return nlls[seq_idx, target].sum()

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True) -> Any:

        renamings = {'input_segemb':   'context_segemb',
                     'predict_segemb': 'target_segemb'}

        # Renames key to the longest prefix match in renamings
        def rename(key: str) -> str:
            parts = key.split('.')
            for i in reversed(range(len(parts))):
                prefix = parts[:i]
                suffix = parts[i:]
                if (sub := renamings.get('.'.join(prefix))):
                    return '.'.join((sub, *suffix))
            return key

        state_dict = {rename(key): value for key, value in state_dict.items()}

        state_dict = {key: value for key, value in state_dict.items()
                      if not key.endswith('._target_cache')}

        return super().load_state_dict(state_dict, strict=strict)


class VertexProjection(nn.Module):
    "Like nn.Linear to token logits, but with vertex rows from a StructuredVertexTable"

    def __init__(self, embed_dim, vertex_table):
        super().__init__()
        bound = 1/np.sqrt(embed_dim)  # As nn.Linear initializes
        self.code_weight  = Parameter(torch.empty((NUM_CODE_TOKENS, embed_dim)).uniform_(-bound, bound))
        self.vertex_table = vertex_table
        self.bias         = Parameter(torch.empty((NUM_CODE_TOKENS + vertex_table.num_vertices,)).uniform_(-bound, bound))

    def forward(self, x):
        weight = torch.concat((self.code_weight, self.vertex_table()), dim=0)
        return nn.functional.linear(x, weight, self.bias)


def _vertex_table(cfg: FlooristConfig, *, std):
    cls = FourierVertexTable if cfg.vertex_embedding == 'fourier' else StructuredVertexTable
    return cls(cfg.vertex_grid_size, cfg.dicing_factor, cfg.embed_dim, std=std,
               residual=cfg.vertex_residual, features=tuple(cfg.vertex_features))


def image_positions(cfg: FlooristConfig) -> torch.Tensor:
    """Positions of the ViT's patch tokens: patch centres in grid cells around
    the robot, in the frame of token_pos (vertex (a, b) is on pixel (Q-1-b, a))."""
    if not isinstance(cfg.image_encoder, ViTConfig):
        raise ValueError('rope2d needs the ViT image encoder')
    h, w, _ = cfg.image_shape
    p = cfg.image_encoder.patch_size
    rows, cols = torch.meshgrid(torch.arange(h // p), torch.arange(w // p), indexing='ij')
    i, j = rows*p + (p - 1)/2, cols*p + (p - 1)/2
    return torch.stack((j - (w - 1)/2, (h - 1)/2 - i), dim=-1).reshape(-1, 2).float()


def _xavier_std(fan_in, fan_out):
    return np.sqrt(2/(fan_in + fan_out))


def segment_embedding_from_config(cfg: FlooristConfig, *, device=None, dtype=None):

    assert cfg.vertex_grid_size is not None and cfg.embedding_scale is not None

    vertex_grid_size = np.broadcast_to(cfg.vertex_grid_size, (2,))
    embedding_scale  = np.broadcast_to(cfg.embedding_scale,  (2,))

    vocab_size = NUM_CODE_TOKENS + int(np.prod(vertex_grid_size))
    std = _xavier_std(cfg.embed_dim, vocab_size)  # As the plain table's init
    vertex_table = None
    if cfg.vertex_embedding in ('structured', 'fourier'):
        vertex_table = _vertex_table(cfg, std=std)

    segemb = SegmentsEmbedding(torch.tensor(embedding_scale, dtype=dtype, device=device),
                               vertex_grid_size=vertex_grid_size,
                               max_num_segments=cfg.max_num_segments_embed,
                               embed_dim=cfg.embed_dim,
                               vertex_table=vertex_table,
                               canonical_endpoints=cfg.canonical_endpoints)

    return segemb


def proj_from_config(cfg: FlooristConfig) -> nn.Module:
    vocab_size = NUM_CODE_TOKENS + int(np.prod(cfg.vertex_grid_size))
    std = 1/np.sqrt(3*cfg.embed_dim)  # As nn.Linear's uniform init
    if cfg.vertex_embedding in ('structured', 'fourier'):
        return VertexProjection(cfg.embed_dim, _vertex_table(cfg, std=std))
    return nn.Linear(cfg.embed_dim, vocab_size)


def model_from_config(cfg: FlooristConfig, *, max_batch_size, device=None, dtype=None) -> nn.Module:
    """Build the model. *max_batch_size* sizes the decoder's incremental
    decoding cache."""

    target_segemb = segment_embedding_from_config(cfg, device=device, dtype=dtype)

    if not cfg.shared_segment_embedding:
        context_segemb = segment_embedding_from_config(cfg, device=device, dtype=dtype)
    else:
        context_segemb = target_segemb

    transformer   = decoder_from_config(cfg.decoder,
                                        embed_dim=cfg.embed_dim,
                                        re_zero=cfg.re_zero,
                                        max_seq_len=target_segemb.max_num_tokens,
                                        max_batch_size=max_batch_size,
                                        ff_norm3=isinstance(cfg, FlooralConfig),
                                        device=device)
    transformer   = transformer.to(dtype=dtype, device=device)

    if 'context_gridmap' in cfg.modalities:
        image_encoder = encoder_from_config(cfg)
        image_encoder = image_encoder.to(dtype=dtype, device=device)
    else:
        image_encoder = None

    model = AutoRegressiveModel(image_encoder=image_encoder,
                                context_segemb=context_segemb,
                                target_segemb=target_segemb,
                                decoder=transformer,
                                proj=proj_from_config(cfg),
                                image_pos=image_positions(cfg) if cfg.decoder.rope2d else None,
                                sliced_tensors=cfg.sliced_tensors,
                                modalities=set(cfg.modalities))

    model = model.to(device=device, dtype=dtype)

    return model
