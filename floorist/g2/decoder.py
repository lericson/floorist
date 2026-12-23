"""Transformer decoders with optional 2D rotary position embeddings, and a
key/value cache for incremental decoding: a pre-norm layer (DecoderLayer) and
Floorist's ReZero layer (RZTXDecoderLayer).

In DecoderLayer, each sublayer is x + gate*dropout(f(norm(x))) with its own
layer norm and its own gate, initialized to zero (ReZero) or one. Positions are 2D points in grid
cells around the robot; with them, attention scores depend on the spatial
offset between query and key (RoPE, rotating half of each head's dimensions by
x and half by y).
"""

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def rope2d(x: Tensor, pos: Tensor, *, min_period=2.0, max_period=256.0) -> Tensor:
    """Rotate x (..., L, D) by 2D positions pos (..., L, 2). Dimension k of
    the first half pairs with dimension k of the second half; the first D/4
    pairs turn with x, the last D/4 with y, at geometrically spaced periods
    from min_period to max_period cells."""
    D = x.shape[-1]
    assert D % 4 == 0
    periods = torch.logspace(math.log10(min_period), math.log10(max_period), D//4,
                             device=x.device, dtype=torch.float32)
    angles = (pos[..., None].float() * (2*math.pi/periods)).flatten(-2)   # (..., L, D/2)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    x1, x2 = x[..., :D//2], x[..., D//2:]
    return torch.concat((x1*cos - x2*sin, x1*sin + x2*cos), dim=-1)


class Attention(nn.Module):
    def __init__(self, d_model, nhead, *, device=None, dtype=None):
        super().__init__()
        kw: dict[str, Any] = dict(device=device, dtype=dtype)
        self.nhead = nhead
        self.q   = nn.Linear(d_model, d_model, **kw)
        self.k   = nn.Linear(d_model, d_model, **kw)
        self.v   = nn.Linear(d_model, d_model, **kw)
        self.out = nn.Linear(d_model, d_model, **kw)

    def heads(self, x: Tensor, linear: nn.Linear, pos: Tensor | None = None) -> Tensor:
        "Project x (B, L, d) to (B, H, L, d/H), rotated by pos (B, L, 2) if given"
        B, L, _ = x.shape
        y = linear(x).view(B, L, self.nhead, -1).transpose(1, 2)
        return y if pos is None else rope2d(y, pos[:, None])

    def forward(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        B, H, L, Dh = y.shape
        return self.out(y.transpose(1, 2).reshape(B, L, H*Dh))


class DecoderLayer(nn.Module):
    "Pre-norm decoder layer"

    def __init__(self, *, d_model, nhead, dim_feedforward, dropout=0.1,
                 activation='gelu', re_zero=True, device=None, dtype=None):
        super().__init__()
        kw: dict[str, Any] = dict(device=device, dtype=dtype)
        self.norm_sa    = nn.LayerNorm(d_model, **kw)
        self.norm_ca    = nn.LayerNorm(d_model, **kw)
        self.norm_ff    = nn.LayerNorm(d_model, **kw)
        self.self_attn  = Attention(d_model, nhead, **kw)
        self.cross_attn = Attention(d_model, nhead, **kw)
        self.ff = nn.Sequential(nn.Linear(d_model, dim_feedforward, **kw),
                                {'gelu': nn.GELU, 'relu': nn.ReLU}[activation](),
                                nn.Dropout(dropout),
                                nn.Linear(dim_feedforward, d_model, **kw))
        self.dropout = nn.Dropout(dropout)
        # Gates of the self-attention, cross-attention and feed-forward blocks.
        self.gates = nn.Parameter((torch.zeros if re_zero else torch.ones)((3,), **kw))

    def forward(self, x: Tensor, memory: Tensor, *, mask: Tensor | None = None,
                pos: Tensor | None = None, mem_pos: Tensor | None = None,
                mem_mask: Tensor | None = None, cache: dict | None = None) -> Tensor:
        """x (B, L, d) are the new tokens, mask (B, 1, L, S) is True where
        attention is allowed, and mem_mask (B, 1, 1, M) where attention to the
        memory is. With a cache, keys and values of earlier tokens and of the
        memory are kept in it between calls."""

        g_sa, g_ca, g_ff = self.gates

        h = self.norm_sa(x)
        q = self.self_attn.heads(h, self.self_attn.q, pos)
        k = self.self_attn.heads(h, self.self_attn.k, pos)
        v = self.self_attn.heads(h, self.self_attn.v)
        if cache is not None:
            if 'k' in cache:
                k = torch.concat((cache['k'], k), dim=2)
                v = torch.concat((cache['v'], v), dim=2)
            cache['k'], cache['v'] = k, v
        x = x + g_sa*self.dropout(self.self_attn(q, k, v, mask))

        h = self.norm_ca(x)
        q = self.cross_attn.heads(h, self.cross_attn.q, pos)
        if cache is not None and 'mk' in cache:
            mk, mv = cache['mk'], cache['mv']
        else:
            mk = self.cross_attn.heads(memory, self.cross_attn.k, mem_pos)
            mv = self.cross_attn.heads(memory, self.cross_attn.v)
            if cache is not None:
                cache['mk'], cache['mv'] = mk, mv
        x = x + g_ca*self.dropout(self.cross_attn(q, mk, mv, mem_mask))

        x = x + g_ff*self.dropout(self.ff(self.norm_ff(x)))
        return x


def mha_heads(mha: nn.MultiheadAttention, x: Tensor, which: int, pos: Tensor | None = None) -> Tensor:
    """Project x (B, L, d) with the query (0), key (1) or value (2) part of an
    nn.MultiheadAttention's input projection to heads (B, H, L, d/H), rotated
    by pos (B, L, 2) if given."""
    B, L, _ = x.shape
    weight = mha.in_proj_weight.chunk(3)[which]
    bias = mha.in_proj_bias.chunk(3)[which] if mha.in_proj_bias is not None else None
    y = F.linear(x, weight, bias).view(B, L, mha.num_heads, -1).transpose(1, 2)
    return y if pos is None else rope2d(y, pos[:, None])


def mha_out(mha: nn.MultiheadAttention, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    B, H, L, Dh = y.shape
    return mha.out_proj(y.transpose(1, 2).reshape(B, L, H*Dh))


class RZTXDecoderLayer(nn.Module):
    """Floorist's ReZero decoder layer (Bachlechner et al., "ReZero is All You
    Need", 2020), with the parameter names of the original implementation so
    its checkpoints load unchanged.

    Unlike DecoderLayer, each sublayer normalizes the residual stream itself
    (x = norm(x), then x + resweight*dropout(f(x))), and one resweight gates all
    three sublayers. Floorist normalizes the feed-forward input with norm2, the
    cross-attention's layer norm, leaving norm3 unused; ff_norm3 uses norm3."""

    def __init__(self, *, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation='relu', layer_norm_eps=1e-5, re_zero=True,
                 ff_norm3=False, device=None, dtype=None):
        super().__init__()
        kw: dict[str, Any] = dict(device=device, dtype=dtype)
        self.ff_norm3 = ff_norm3
        self.self_attn      = nn.MultiheadAttention(d_model, nhead, dropout=0.0, batch_first=True, **kw)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=0.0, batch_first=True, **kw)
        self.linear1 = nn.Linear(d_model, dim_feedforward, **kw)
        self.linear2 = nn.Linear(dim_feedforward, d_model, **kw)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, **kw)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, **kw)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps, **kw)
        self.dropout = nn.Dropout(dropout)
        self.activation = {'gelu': F.gelu, 'relu': F.relu}[activation]
        if re_zero:
            self.resweight = nn.Parameter(torch.zeros((1,), **kw))
        else:
            self.resweight = 1

    def forward(self, x: Tensor, memory: Tensor, *, mask: Tensor | None = None,
                pos: Tensor | None = None, mem_pos: Tensor | None = None,
                mem_mask: Tensor | None = None, cache: dict | None = None) -> Tensor:
        "As DecoderLayer.forward"

        x = self.norm1(x)
        q = mha_heads(self.self_attn, x, 0, pos)
        k = mha_heads(self.self_attn, x, 1, pos)
        v = mha_heads(self.self_attn, x, 2)
        if cache is not None:
            if 'k' in cache:
                k = torch.concat((cache['k'], k), dim=2)
                v = torch.concat((cache['v'], v), dim=2)
            cache['k'], cache['v'] = k, v
        x = x + self.dropout(mha_out(self.self_attn, q, k, v, mask))*self.resweight

        x = self.norm2(x)
        q = mha_heads(self.multihead_attn, x, 0, pos)
        if cache is not None and 'mk' in cache:
            mk, mv = cache['mk'], cache['mv']
        else:
            mk = mha_heads(self.multihead_attn, memory, 1, mem_pos)
            mv = mha_heads(self.multihead_attn, memory, 2)
            if cache is not None:
                cache['mk'], cache['mv'] = mk, mv
        x = x + self.dropout(mha_out(self.multihead_attn, q, mk, mv, mem_mask))*self.resweight

        x = self.norm3(x) if self.ff_norm3 else self.norm2(x)
        h = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = x + self.dropout(h)*self.resweight
        return x


class Decoder(nn.Module):
    """A stack of DecoderLayers or RZTXDecoderLayers and a final layer norm. Takes the same masks as
    the RZTX decoder (True where attention is NOT allowed). With start_at, it
    decodes incrementally: only the tokens from start_at on are passed, and
    earlier ones come from the cache, which must then hold exactly start_at
    tokens (see cached_len and reset_cache)."""

    def __init__(self, layer_fn, num_layers, norm):
        super().__init__()
        self.layers = nn.ModuleList([layer_fn() for _ in range(num_layers)])
        self.norm   = norm
        self.cache: list[dict] | None = None

    def reset_cache(self) -> None:
        self.cache = None

    def cached_len(self) -> int:
        return self.cache[0]['k'].shape[2] if self.cache and 'k' in self.cache[0] else 0

    def forward(self, x: Tensor, memory: Tensor, *, start_at=None,
                tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None,
                pos=None, mem_pos=None) -> Tensor:

        if start_at is None:
            caches = [None]*len(self.layers)
            mask = None
            if tgt_mask is not None or tgt_key_padding_mask is not None:
                blocked = torch.zeros((), dtype=torch.bool, device=x.device)
                if tgt_mask is not None:
                    blocked = blocked | tgt_mask
                if tgt_key_padding_mask is not None:
                    blocked = blocked | tgt_key_padding_mask[:, None, :]
                mask = ~blocked[:, None] if blocked.ndim == 3 else ~blocked
        else:
            if start_at == 0:
                self.reset_cache()
            if self.cache is None:
                self.cache = [{} for _ in self.layers]
            if self.cached_len() != start_at:
                raise ValueError(f'cache holds {self.cached_len()} tokens, not start_at = {start_at}')
            caches = self.cache
            # Query i (at position start_at + i) sees keys up to and including itself.
            L = x.shape[-2]
            S = start_at + L
            mask = (torch.arange(S, device=x.device)[None, :] <=
                    (start_at + torch.arange(L, device=x.device))[:, None])

        mem_mask = None if memory_key_padding_mask is None else ~memory_key_padding_mask[:, None, None, :]

        for layer, cache in zip(self.layers, caches):
            x = layer(x, memory, mask=mask, pos=pos, mem_pos=mem_pos, mem_mask=mem_mask, cache=cache)

        return self.norm(x)
