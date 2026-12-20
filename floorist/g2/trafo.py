from typing import Optional

import torch
from torch import nn
from torch import Tensor
from torch.nn import functional as F


class RZTXEncoderLayer(nn.Module):
    r"""RZTXEncoderLayer is made up of self-attn and feedforward network with
    residual weights for faster convergece.
    This encoder layer is based on the paper "ReZero is All You Need:
    Fast Convergence at Large Depth".
    Thomas Bachlechner∗, Bodhisattwa Prasad Majumder∗, Huanru Henry Mao∗,
    Garrison W. Cottrell, Julian McAuley. 2020.
    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or gelu (default=relu).
        use_res_init: Use residual initialization
    Examples::
        >>> encoder_layer = RZTXEncoderLayer(d_model=512, nhead=8)
        >>> src = torch.rand(10, 32, 512)
        >>> out = encoder_layer(src)
    """

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation='relu', layer_norm_eps=1e-5, batch_first=False,
                 norm_first=True, re_zero=True, device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=0.0, batch_first=batch_first, **factory_kwargs)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, **factory_kwargs)
        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        if re_zero:
            self.resweight = nn.Parameter(torch.zeros((1,), **factory_kwargs))
        else:
            self.resweight = 1

        if activation == "relu":
            self.activation = F.relu
        elif activation == "gelu":
            self.activation = F.gelu

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super().__setstate__(state)

    def forward(self,
                src: Tensor,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None):
        r"""Pass the input through the encoder layer.
        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
        Shape:
            see the docs in PyTroch Transformer class.
        """
        # Self attention layer
        if self.norm_first:
            src = self.norm1(src)
        src2 = src
        src2 = self.self_attn(src2, src2, src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask,
                              need_weights=False)[0]
        src2 = src2 * self.resweight
        src = src + self.dropout1(src2)
        if not self.norm_first:
            src = self.norm1(src)

        # Pointiwse FF Layer
        if self.norm_first:
            src = self.norm2(src)
        src2 = src
        src2 = self.norm1(src2)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src2 = src2 * self.resweight
        src = src + self.dropout2(src2)
        if not self.norm_first:
            src = self.norm2(src)

        return src


class RZTXDecoderLayer(nn.Module):
    r"""RZTXDecoderLayer is made up of self-attn and feedforward network with
    residual weights for faster convergece.
    This encoder layer is based on the paper "ReZero is All You Need:
    Fast Convergence at Large Depth".
    Thomas Bachlechner∗, Bodhisattwa Prasad Majumder∗, Huanru Henry Mao∗,
    Garrison W. Cottrell, Julian McAuley. 2020.
    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or gelu (default=relu).
        use_res_init: Use residual initialization
    Examples::
        >>> decoder_layer = RZTXDecoderLayer(d_model=512, nhead=8)
        >>> src = torch.rand(10, 32, 512)
        >>> out = decoder_layer(src)
    """

    def __init__(self, *, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation='relu', layer_norm_eps=1e-5, batch_first=False,
                 norm_first=True, re_zero=True, max_batch_size, max_seq_len,
                 ff_norm3=False, device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        # Floorist normalizes the feed-forward input with norm2, shared with
        # cross-attention, leaving norm3 unused. ff_norm3 uses norm3 instead.
        self.ff_norm3 = ff_norm3
        self.self_attn = nn.MultiheadAttention(d_model,
                                               nhead,
                                               dropout=0.0,
                                               batch_first=batch_first,
                                               **factory_kwargs)
        self.multihead_attn = nn.MultiheadAttention(d_model,
                                                    nhead,
                                                    dropout=0.0,
                                                    batch_first=batch_first,
                                                    **factory_kwargs)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward, **factory_kwargs)
        self.dropout_p = dropout
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, **factory_kwargs)

        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        if re_zero:
            self.resweight = nn.Parameter(torch.zeros((1,), **factory_kwargs))
        else:
            self.resweight = 1

        if activation == "relu":
            self.activation = F.relu
        elif activation == "gelu":
            self.activation = F.gelu

        self._target_cache = torch.zeros((max_batch_size, max_seq_len, d_model), **factory_kwargs)
        self._target_cache.requires_grad_(False)

    def forward(self,
                tgt: Tensor,
                memory: Tensor,
                *,
                start_at=None,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None):
        r"""Pass the inputs (and mask) through the decoder layer.

        Args:
            tgt: the sequence to the decoder layer (required).
            memory: the sequnce from the last layer of the encoder (required).
            tgt_mask: the mask for the tgt sequence (optional).
            memory_mask: the mask for the memory sequence (optional).
            tgt_key_padding_mask: the mask for the tgt keys per batch (optional).
            memory_key_padding_mask: the mask for the memory keys per batch (optional).

        Shape:
            see the docs in PyTroch Transformer class.
        """

        if self.norm_first:
            tgt = self.norm1(tgt)

        if start_at is not None:
            assert not tgt.requires_grad
            *lead_shape, batch_size, seq_len, d_model = tgt.shape
            assert tuple(lead_shape) == tuple(self._target_cache.shape[:-3])
            assert batch_size <= self._target_cache.shape[-3]
            assert start_at + seq_len <= self._target_cache.shape[-2]
            assert d_model == self._target_cache.shape[-1]
            tgt_cache = self._target_cache[..., :batch_size, :start_at + seq_len, :]
            tgt_cache[..., start_at:, :] = tgt

            assert tgt_mask is None or not torch.any(tgt_mask)
            assert tgt_key_padding_mask is None or not torch.any(tgt_key_padding_mask)
            tgt_mask = None
            tgt_key_padding_mask = None

            q = tgt #torch.nested.nested_tensor(list(tgt))
            q.requires_grad_(False)
            kv = tgt_cache
            kv.requires_grad_(False)

            #tgt2 = torch._native_multi_head_attention(
            #    q, kv, kv,
            #    self.self_attn.embed_dim,
            #    self.self_attn.num_heads,
            #    self.self_attn.in_proj_weight,
            #    self.self_attn.in_proj_bias,
            #    self.self_attn.out_proj.weight,
            #    self.self_attn.out_proj.bias,
            #    tgt_key_padding_mask if tgt_key_padding_mask is not None else tgt_mask,
            #    False,
            #    False,
            #    1 if tgt_key_padding_mask is not None else 0 if tgt_mask is not None else None)[0]

        else:
            q = kv = tgt

        tgt2 = self.self_attn(q, kv, kv, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask,
                              need_weights=False)[0]

        tgt = tgt + self.dropout1(tgt2) * self.resweight

        if not self.norm_first:
            tgt = self.norm1(tgt)

        if self.norm_first:
            tgt = self.norm2(tgt)
        tgt2 = self.multihead_attn(tgt, memory, memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask,
                                   need_weights=False)[0]
        #assert not memory_mask and not memory_key_padding_mask
        #tgt2 = torch._native_multi_head_attention(
        #    tgt, memory, memory,
        #    self.multihead_attn.embed_dim,
        #    self.multihead_attn.num_heads,
        #    self.multihead_attn.in_proj_weight,
        #    self.multihead_attn.in_proj_bias,
        #    self.multihead_attn.out_proj.weight,
        #    self.multihead_attn.out_proj.bias,
        #    mask=None,
        #    need_weights=False,
        #    mask_type=None)[0]
        tgt = tgt + self.dropout2(tgt2) * self.resweight
        if not self.norm_first:
            tgt = self.norm2(tgt)

        if self.norm_first:
            tgt = self.norm3(tgt) if self.ff_norm3 else self.norm2(tgt)
        if hasattr(self, "activation"):
            tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        else:  # for backward compatibility
            tgt2 = self.linear2(self.dropout(F.relu(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2) * self.resweight
        if not self.norm_first:
            tgt = self.norm3(tgt)

        return tgt


def Transformer(*, num_encoder_layers, num_decoder_layers, **kw):
    layer_keywords = {'d_model', 'nhead', 'dim_feedforward', 'dropout',
                      'activation', 'batch_first', 'device', 'dtype'}
    layer_kwargs = {k: v for k, v in kw.items() if k in layer_keywords}
    encoder_layer = RZTXEncoderLayer(**layer_kwargs)
    decoder_layer = RZTXDecoderLayer(**layer_kwargs)
    encoder_norm = None
    decoder_norm = None
    encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)
    decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm)
    return nn.Transformer(**kw, custom_encoder=encoder, custom_decoder=decoder)
