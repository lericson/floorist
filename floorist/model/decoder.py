"""Floorist's transformer decoder, with a key/value cache for incremental
decoding.

The layer is Floorist's ReZero layer (Bachlechner et al., "ReZero is All You
Need", 2020) with the parameter names of the original implementation, so its
checkpoints load unchanged.
"""

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def mha_heads(mha: nn.MultiheadAttention, x: Tensor, which: int) -> Tensor:
    """Project x (B, L, d) with the query (0), key (1) or value (2) part of an
    nn.MultiheadAttention's input projection to heads (B, H, L, d/H)."""
    B, L, _ = x.shape
    weight = mha.in_proj_weight.chunk(3)[which]
    bias = mha.in_proj_bias.chunk(3)[which] if mha.in_proj_bias is not None else None
    return F.linear(x, weight, bias).view(B, L, mha.num_heads, -1).transpose(1, 2)


def mha_out(mha: nn.MultiheadAttention, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    B, H, L, Dh = y.shape
    return mha.out_proj(y.transpose(1, 2).reshape(B, L, H*Dh))


class RZTXDecoderLayer(nn.Module):
    """Each sublayer normalizes the residual stream itself (x = norm(x), then
    x + resweight*dropout(f(x))), and one resweight gates all three sublayers.
    The feed-forward input is normalized with norm2, the cross-attention's
    layer norm, as Floorist was trained; norm3 is unused."""

    def __init__(self, *, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation='relu', layer_norm_eps=1e-5, re_zero=True,
                 device=None, dtype=None):
        super().__init__()
        kw: dict[str, Any] = dict(device=device, dtype=dtype)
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
                cache: dict | None = None) -> Tensor:
        """x (B, L, d) are the new tokens, mask (B, 1, L, S) is True where
        attention is allowed. With a cache, keys and values of earlier tokens
        and of the memory are kept in it between calls."""

        x = self.norm1(x)
        q = mha_heads(self.self_attn, x, 0)
        k = mha_heads(self.self_attn, x, 1)
        v = mha_heads(self.self_attn, x, 2)
        if cache is not None:
            if 'k' in cache:
                k = torch.concat((cache['k'], k), dim=2)
                v = torch.concat((cache['v'], v), dim=2)
            cache['k'], cache['v'] = k, v
        x = x + self.dropout(mha_out(self.self_attn, q, k, v, mask))*self.resweight

        x = self.norm2(x)
        q = mha_heads(self.multihead_attn, x, 0)
        if cache is not None and 'mk' in cache:
            mk, mv = cache['mk'], cache['mv']
        else:
            mk = mha_heads(self.multihead_attn, memory, 1)
            mv = mha_heads(self.multihead_attn, memory, 2)
            if cache is not None:
                cache['mk'], cache['mv'] = mk, mv
        x = x + self.dropout(mha_out(self.multihead_attn, q, mk, mv))*self.resweight

        x = self.norm2(x)
        h = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = x + self.dropout(h)*self.resweight
        return x


class Decoder(nn.Module):
    """A stack of RZTXDecoderLayers and a final layer norm. Takes the masks of
    torch's transformer (True where attention is NOT allowed). With start_at,
    it decodes incrementally: only the tokens from start_at on are passed, and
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
                tgt_mask=None, tgt_key_padding_mask=None) -> Tensor:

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

        for layer, cache in zip(self.layers, caches):
            x = layer(x, memory, mask=mask, cache=cache)

        return self.norm(x)
