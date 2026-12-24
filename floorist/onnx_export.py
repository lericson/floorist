"""Export a Floorist model to ONNX for in-browser inference (demo/).

Two graphs:

encoder.onnx
    inputs:  gridmap uint8 (1, Q, Q), context_tokens int64 (1, T)
    outputs: cross_k_<i>, cross_v_<i> float (1, H, M, D/H) for each decoder layer i
  context_tokens are the visible segments' token sequence (START, vertex
  tokens, STOP), padded with STOP to T = model.max_num_tokens. M is the number
  of memory tokens: image patches, then T context tokens.

decoder.onnx (one decoding step)
    inputs:  token int64 (1, 1), position int64 (1,), past_k_<i>, past_v_<i>
             float (1, H, t, D/H), cross_k_<i>, cross_v_<i>
    outputs: logits float (1, V), present_k_<i>, present_v_<i> (1, H, t + 1, D/H)
  position is t, the index of token in the target sequence (0 for START).

Usage: python -m floorist.onnx_export [--model-from DIR_OR_REPO] [--subfolder SUB]
                                      [--dtype fp32|fp16|int8] OUT_DIR

--dtype sets how weights are stored (see compress_weights); computation is
float32 either way.

writes encoder.onnx, decoder.onnx and config.json (geometry, token codes,
LIDAR) to OUT_DIR.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from floorist.model import decoder as decoder_mod
from floorist.model.embed import SequenceEmbedding
from floorist.model.tokenize import NUM_CODE_TOKENS, NUM_VERTICES_PER_SEGMENT, TOK_START, TOK_STOP


def embed_tokens(emb: SequenceEmbedding, tokens: torch.Tensor, *, embed_stop: bool = False) -> torch.Tensor:
    "As SequenceEmbedding.forward_batch for (B, T) tokens with a STOP, without its checks"
    T = tokens.shape[-1]
    lens = (tokens == TOK_STOP).int().argmax(dim=-1)
    pos = torch.arange(T, device=tokens.device)
    valid = pos < lens[:, None]
    vert_idx = (pos - 1).clamp(min=0) % NUM_VERTICES_PER_SEGMENT
    seg_idx = (pos - 1).clamp(min=0) // NUM_VERTICES_PER_SEGMENT
    is_vert = valid & (1 <= pos) & (seg_idx < emb.max_num_segments)
    seg_idx = seg_idx.clamp(max=emb.max_num_segments - 1)
    x = emb.token_embed(tokens)
    x = torch.where(is_vert[..., None], x + emb.vert_coord_embed_weight[vert_idx], x)
    x = torch.where(is_vert[..., None], x + emb.seg_num_embed_weight[seg_idx], x)
    if embed_stop:
        at_stop = pos == lens[:, None]
        x = torch.where(at_stop[..., None], x + emb.seg_num_embed_weight[seg_idx], x)
        valid = valid | at_stop
    return torch.where(valid[..., None], x, 0.0)


def cross_kv(layer: decoder_mod.DecoderLayer | decoder_mod.RZTXDecoderLayer,
             memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(layer, decoder_mod.RZTXDecoderLayer):
        return (decoder_mod.mha_heads(layer.multihead_attn, memory, 1),
                decoder_mod.mha_heads(layer.multihead_attn, memory, 2))
    return (layer.cross_attn.heads(memory, layer.cross_attn.k),
            layer.cross_attn.heads(memory, layer.cross_attn.v))


def bit_planes(chroma, gridmap: torch.Tensor) -> torch.Tensor:
    "As BitChromatization (*chroma*), with integer division instead of bitwise and"
    x = gridmap.long()[:, None]
    weights = 2**torch.arange(chroma.nbits, device=gridmap.device)[None, :, None, None]
    keep = torch.tensor([(chroma.keep_bits >> k) & 1 for k in range(chroma.nbits)],
                        dtype=torch.bool, device=gridmap.device)[None, :, None, None]
    return (((x // weights) % 2 == 1) & keep).to(chroma.proto_pixel.dtype)


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, gridmap, context_tokens):
        m = self.model
        chroma, vit = m.image_encoder
        image = vit(bit_planes(chroma, gridmap))
        memory = torch.concat((image, embed_tokens(m.context_segemb.embed, context_tokens,
                                                   embed_stop=m.mask_memory)), dim=-2)
        cross = tuple(t for layer in m.decoder.layers for t in cross_kv(layer, memory))
        if not m.mask_memory:
            return cross
        # With mask_memory, an additive mask (1, 1, 1, M) for cross-attention:
        # 0 for the image tokens, START, the vertices and the first STOP, -inf after it.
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
        past, cross = caches[:2*L], caches[2*L:4*L]
        memory_bias = caches[4*L] if m.mask_memory else None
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


def context_tokens(model, segments: np.ndarray) -> np.ndarray:
    "The encoder's context_tokens input for (N, 2, 2) segments in metres, as the JS port computes it"
    T = model.max_num_tokens
    segments = np.asarray(segments, dtype=np.float32)[:model.context_segemb.max_num_segments]
    seq = model.context_segemb.sequence(torch.as_tensor(segments).reshape(-1, 2, 2)).numpy()
    out = np.full((1, T), TOK_STOP, dtype=np.int64)
    out[0, :len(seq)] = seq
    return out


def export(model, cfg, out_dir: Path, *, dtype: str = 'fp32', opset: int = 17) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.cpu().float().eval()
    if getattr(model, 'rope2d', False):
        raise ValueError('rope2d models are not supported')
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
        cross = enc(gridmap, ctx)
    # With mask_memory, the encoder's last output memory_bias is the decoder's last input.
    cross_names = [f'cross_{kv}_{i}' for i in range(L) for kv in 'kv'] + \
                  (['memory_bias'] if model.mask_memory else [])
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
    torch.onnx.export(DecoderStep(model).eval(), (token, position, *past, *cross), str(out_dir / 'decoder.onnx'),
                      dynamo=False,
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
    config['model']['weights'] = dtype
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')


def compress_weights(m, dtype: str, min_size: int = 4096) -> None:
    """Store large float initializers of ONNX model *m* as fp16 (behind a Cast)
    or int8 with a scale per row (behind a Cast and a Mul). Computation stays
    in float32: onnxruntime folds these nodes into float32 weights when it loads
    the model, so this only shrinks the file."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    g = m.graph
    keep, nodes = [], []
    for init in g.initializer:
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < min_size:
            keep.append(init)
            continue
        w = numpy_helper.to_array(init)
        stored = init.name + '_' + dtype
        if dtype == 'fp16':
            keep.append(numpy_helper.from_array(w.astype(np.float16), stored))
            nodes.append(helper.make_node('Cast', [stored], [init.name], to=TensorProto.FLOAT))
        elif dtype == 'int8':
            rows = w.reshape(w.shape[0], -1)
            scale = np.maximum(np.abs(rows).max(axis=1), 1e-12)/127.0
            q = np.clip(np.round(rows/scale[:, None]), -127, 127).astype(np.int8).reshape(w.shape)
            scale = scale.astype(np.float32).reshape(w.shape[0], *[1]*(w.ndim - 1))
            keep += [numpy_helper.from_array(q, stored),
                     numpy_helper.from_array(scale, stored + '_scale')]
            # Cast and Mul rather than DequantizeLinear, which onnxruntime
            # fuses into int8 kernels instead of folding.
            nodes += [helper.make_node('Cast', [stored], [stored + '_float'], to=TensorProto.FLOAT),
                      helper.make_node('Mul', [stored + '_float', stored + '_scale'], [init.name])]
        else:
            raise ValueError(dtype)
    del g.initializer[:]
    g.initializer.extend(keep)
    for node in reversed(nodes):
        g.node.insert(0, node)
    onnx.checker.check_model(m)


def demo_config(model, cfg) -> dict:
    from lisa.annotate import Grids
    from lisa.simulate.sampler import lidar_from_config
    lidar = lidar_from_config(cfg.sampler)
    Q, S = cfg.dataset.Q, cfg.dataset.S
    L = len(model.decoder.layers)
    return {
        # As web.py's config.json, which the demo's drawing code uses.
        'H': Q, 'W': Q, 'H_per_s': S*1000, 'W_per_s': S*1000,
        'maps': ['50057022.svg', '50052753.svg'],
        'lidar': {'numRays': lidar.num_points, 'range': lidar.r_max*1000,
                  'angleStart': -np.pi, 'angleEnd': np.pi},
        # For the in-browser model.
        'model': {'Q': Q, 'S': S, 'dicing_factor': cfg.dataset.dicing_factor,
                  'num_layers': L, 'max_num_tokens': model.max_num_tokens,
                  'max_num_segments': model.max_num_segments,
                  'max_num_context_segments': model.context_segemb.max_num_segments,
                  # The encoder outputs memory_bias, which the decoder takes as input.
                  'mask_memory': bool(model.mask_memory),
                  'vocab_size': model.vocab_size, 'tok_stop': TOK_STOP, 'tok_start': TOK_START,
                  'num_code_tokens': NUM_CODE_TOKENS,
                  'mask_windows': bool(getattr(cfg.model, 'mask_windows', False)),
                  'canonical_endpoints': bool(getattr(cfg.model, 'canonical_endpoints', False)),
                  # The lines visible segments are diced along (demo/js/visible.js).
                  'dice_grid': Grids.from_dataset(cfg.dataset).dice_grid.tolist()},
    }


def main(args=None) -> None:
    from floorist.hub import from_pretrained
    parser = argparse.ArgumentParser(description='Export a model to ONNX for the browser demo.')
    parser.add_argument('out_dir', type=Path, metavar='OUT_DIR')
    parser.add_argument('--model-from', default='lericson/floorist',
                        help='model directory or Hugging Face repo id (default: %(default)s)')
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
