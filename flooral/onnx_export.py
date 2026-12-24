"""Export a flooral model to ONNX for in-browser inference (web/demo/), as
floorist.onnx_export, with one more encoder output that the decoder takes:

    memory_bias float (1, 1, 1, M): 0 for the image tokens, START, the context
    vertices and the first STOP, -inf for the padding after it; added to the
    cross-attention scores.

config.json has canonical_endpoints and canonical_order, so the demo orders
context tokens as flooral.tokenize does.

Usage: python -m flooral.onnx_export --model-from DIR_OR_REPO [--subfolder SUB]
                                     [--dtype fp32|fp16|int8] OUT_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from floorist.onnx_export import bit_planes, compress_weights, context_tokens, demo_config

from .embed import SequenceEmbedding
from .tokenize import NUM_VERTICES_PER_SEGMENT, TOK_START, TOK_STOP

__all__ = ['context_tokens', 'export']


def embed_context(emb: SequenceEmbedding, tokens: torch.Tensor) -> torch.Tensor:
    "As SequenceEmbedding.forward_batch(embed_stop=True) for (B, T) tokens with a STOP, without its checks"
    T = tokens.shape[-1]
    lens = (tokens == TOK_STOP).int().argmax(dim=-1)
    pos = torch.arange(T, device=tokens.device)
    valid = pos < lens[:, None]
    at_stop = pos == lens[:, None]
    vert_idx = (pos - 1).clamp(min=0) % NUM_VERTICES_PER_SEGMENT
    seg_idx = (pos - 1).clamp(min=0) // NUM_VERTICES_PER_SEGMENT
    is_vert = valid & (1 <= pos) & (seg_idx < emb.max_num_segments)
    seg_idx = seg_idx.clamp(max=emb.max_num_segments - 1)
    x = emb.token_embed(tokens)
    x = torch.where(is_vert[..., None], x + emb.vert_coord_embed_weight[vert_idx], x)
    x = torch.where((is_vert | at_stop)[..., None], x + emb.seg_num_embed_weight[seg_idx], x)
    return torch.where((valid | at_stop)[..., None], x, 0.0)


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, gridmap, context_tokens):
        m = self.model
        chroma, vit = m.image_encoder
        image = vit(bit_planes(chroma, gridmap))
        memory = torch.concat((image, embed_context(m.context_segemb.embed, context_tokens)), dim=-2)
        cross = tuple(t for layer in m.decoder.layers
                      for t in (layer.cross_attn.heads(memory, layer.cross_attn.k),
                                layer.cross_attn.heads(memory, layer.cross_attn.v)))
        pad = torch.concat((torch.zeros(image.shape[:2], dtype=torch.bool, device=image.device),
                            1 < torch.cumsum((context_tokens == TOK_STOP).long(), dim=-1)), dim=-1)
        memory_bias = torch.zeros(pad.shape).masked_fill(pad, float('-inf'))[:, None, None, :]
        return (*cross, memory_bias)


class DecoderStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, token, position, *caches):
        m = self.model
        emb = m.target_segemb.embed
        L = len(m.decoder.layers)
        past, cross, memory_bias = caches[:2*L], caches[2*L:4*L], caches[4*L]
        p = position[:, None]                                       # (1, 1)
        vert_idx = (p - 1).clamp(min=0) % NUM_VERTICES_PER_SEGMENT
        seg_idx = (p - 1).clamp(min=0) // NUM_VERTICES_PER_SEGMENT
        is_vert = (1 <= p) & (seg_idx < emb.max_num_segments)
        seg_idx = seg_idx.clamp(max=emb.max_num_segments - 1)
        x = emb.token_embed(token)
        x = torch.where(is_vert[..., None], x + emb.vert_coord_embed_weight[vert_idx], x)
        x = torch.where(is_vert[..., None], x + emb.seg_num_embed_weight[seg_idx], x)
        presents = []
        for i, layer in enumerate(m.decoder.layers):
            cache = {'k': past[2*i], 'v': past[2*i + 1], 'mk': cross[2*i], 'mv': cross[2*i + 1]}
            x = layer(x, None, mask=None, mem_mask=memory_bias, cache=cache)
            presents += [cache['k'], cache['v']]
        logits = m.proj(m.decoder.norm(x))[:, -1]
        return (logits, *presents)


def export(model, cfg, out_dir: Path, *, dtype: str = 'fp32', opset: int = 17) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.cpu().float().eval()
    L = len(model.decoder.layers)
    Q = cfg.dataset.Q
    T = model.max_num_tokens

    gridmap = torch.zeros((1, Q, Q), dtype=torch.uint8)
    ctx = torch.full((1, T), TOK_STOP, dtype=torch.int64)
    ctx[0, 0] = TOK_START
    # Wrappers in eval mode: torch.onnx.export restores the mode of the module
    # it exports, and a train-mode wrapper would leave the model in train mode.
    enc = Encoder(model).eval()
    with torch.no_grad():
        *cross, memory_bias = enc(gridmap, ctx)
    cross_names = [f'cross_{kv}_{i}' for i in range(L) for kv in 'kv'] + ['memory_bias']
    torch.onnx.export(enc, (gridmap, ctx), str(out_dir / 'encoder.onnx'), dynamo=False,
                      input_names=['gridmap', 'context_tokens'], output_names=cross_names,
                      opset_version=opset, do_constant_folding=True)

    H, Dh = cross[0].shape[1], cross[0].shape[3]
    past = [torch.zeros((1, H, 0, Dh)) for _ in range(2*L)]
    past_names = [f'past_{kv}_{i}' for i in range(L) for kv in 'kv']
    present_names = [f'present_{kv}_{i}' for i in range(L) for kv in 'kv']
    token = torch.tensor([[TOK_START]])
    position = torch.tensor([0])
    dynamic = {name: {2: 'past_len'} for name in past_names}
    dynamic.update({name: {2: 'total_len'} for name in present_names})
    torch.onnx.export(DecoderStep(model).eval(), (token, position, *past, *cross, memory_bias),
                      str(out_dir / 'decoder.onnx'), dynamo=False,
                      input_names=['token', 'position', *past_names, *cross_names],
                      output_names=['logits', *present_names], dynamic_axes=dynamic,
                      opset_version=opset, do_constant_folding=True)

    if dtype != 'fp32':
        import onnx
        for name in ('encoder.onnx', 'decoder.onnx'):
            m = onnx.load(str(out_dir / name))
            compress_weights(m, dtype)
            onnx.save(m, str(out_dir / name))

    config = demo_config(model, cfg)
    config['model'].update(weights=dtype, mask_memory=True,
                           canonical_endpoints=True, canonical_order=True)
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')


def main(args=None) -> None:
    from .hub import from_pretrained
    parser = argparse.ArgumentParser(description='Export a flooral model to ONNX for the browser demo.')
    parser.add_argument('out_dir', type=Path, metavar='OUT_DIR')
    parser.add_argument('--model-from', required=True, help='model directory or Hugging Face repo id')
    parser.add_argument('--subfolder', default=None)
    parser.add_argument('--dtype', default='int8', choices=['fp32', 'fp16', 'int8'],
                        help='how weights are stored (default: %(default)s)')
    ns = parser.parse_args(args)
    model, cfg = from_pretrained(ns.model_from, subfolder=ns.subfolder, device='cpu')
    export(model, cfg, ns.out_dir, dtype=ns.dtype)
    for f in sorted(ns.out_dir.iterdir()):
        print(f'{f}: {f.stat().st_size/1e6:.1f} MB')


if __name__ == '__main__':
    main()
