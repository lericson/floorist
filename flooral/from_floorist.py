"""Flooral initialized from a trained Floorist.

    python -m flooral.from_floorist FLOORIST.pt OUT.pt
    python -m flooral.train --training.init_from=OUT.pt ...

Every Floorist weight has a Flooral counterpart, and all but one part map
exactly: the image encoder; the token embeddings and the output projection
(Floorist's per-token rows go into Flooral's per-vertex residual tables, with
the Fourier maps zeroed); the decoder's attention (split into q, k, v),
feed-forward and norms; each layer's ReZero weight into all three gates. The
exception is where the decoder normalizes: Floorist renormalizes the residual
stream before each sublayer, Flooral's decoder is pre-norm, so the mapped model
starts far from Floorist (10.65 bits/token on the test set in spiral order) but
recovers within a few thousand batches and then beats it (RESEARCH.md, "Mapping
all of Floorist into Flooral").
"""

from __future__ import annotations

import argparse

import torch


@torch.no_grad()
def from_floorist(floorist, flooral) -> None:
    "Set the weights of *flooral* from those of the Floorist model *floorist*"
    src = floorist.state_dict()
    dst = flooral.state_dict()
    out: dict[str, torch.Tensor] = {}

    def put(key, value):
        if dst[key].shape != value.shape:
            raise ValueError(f'{key}: Flooral has shape {tuple(dst[key].shape)}, Floorist {tuple(value.shape)}')
        out[key] = value.clone()

    for key in dst:
        if key.startswith('image_encoder.'):
            put(key, src[key])

    for name in ('context_segemb', 'target_segemb'):
        tokens = src[f'{name}.embed.token_embed_weight']
        put(f'{name}.embed.code_embed_weight', tokens[:2])
        put(f'{name}.embed.vertex_table.residual', tokens[2:])
        put(f'{name}.embed.vertex_table.linear.weight', torch.zeros_like(dst[f'{name}.embed.vertex_table.linear.weight']))
        put(f'{name}.embed.vert_coord_embed_weight', src[f'{name}.embed.vert_coord_embed_weight'])
        put(f'{name}.embed.seg_num_embed_weight', src[f'{name}.embed.seg_num_embed_weight'])

    put('proj.code_weight', src['proj.weight'][:2])
    put('proj.vertex_table.residual', src['proj.weight'][2:])
    put('proj.vertex_table.linear.weight', torch.zeros_like(dst['proj.vertex_table.linear.weight']))
    put('proj.bias', src['proj.bias'])

    for i in range(len(flooral.decoder.layers)):
        s = d = f'decoder.layers.{i}.'
        put(d + 'gates', src[s + 'resweight'].expand(3))
        # Floorist normalizes the feed-forward input with norm2, as it was trained.
        for a, b in (('norm1', 'norm_sa'), ('norm2', 'norm_ca'), ('norm2', 'norm_ff')):
            put(f'{d}{b}.weight', src[f'{s}{a}.weight'])
            put(f'{d}{b}.bias', src[f'{s}{a}.bias'])
        for a, b in (('self_attn', 'self_attn'), ('multihead_attn', 'cross_attn')):
            weights = src[f'{s}{a}.in_proj_weight'].chunk(3)
            biases  = src[f'{s}{a}.in_proj_bias'].chunk(3)
            for part, w, bias in zip('qkv', weights, biases):
                put(f'{d}{b}.{part}.weight', w)
                put(f'{d}{b}.{part}.bias', bias)
            put(f'{d}{b}.out.weight', src[f'{s}{a}.out_proj.weight'])
            put(f'{d}{b}.out.bias', src[f'{s}{a}.out_proj.bias'])
        put(d + 'ff.0.weight', src[s + 'linear1.weight'])
        put(d + 'ff.0.bias',   src[s + 'linear1.bias'])
        put(d + 'ff.3.weight', src[s + 'linear2.weight'])
        put(d + 'ff.3.bias',   src[s + 'linear2.bias'])
    put('decoder.norm.weight', src['decoder.norm.weight'])
    put('decoder.norm.bias',   src['decoder.norm.bias'])

    flooral.load_state_dict(out, strict=True)


def main(args=None) -> None:
    from floorist.config import parse_args
    from floorist.train import build_model

    from .train import flooral_args

    parser = argparse.ArgumentParser(description='Write a Flooral state dict initialized from a trained Floorist.')
    parser.add_argument('floorist', help="Floorist's model.pt")
    parser.add_argument('out', help='where to write the Flooral state dict')
    ns = parser.parse_args(args)

    floorist_cfg, _ = parse_args(['--model=floorist', '--device=cpu'])
    floorist, _ = build_model(floorist_cfg)
    floorist.load_state_dict(torch.load(ns.floorist, map_location='cpu'), strict=True)

    flooral_cfg, _ = parse_args(flooral_args(['--device=cpu']))
    flooral, _ = build_model(flooral_cfg)
    from_floorist(floorist, flooral)
    torch.save(flooral.state_dict(), ns.out)
    print(f'wrote {ns.out}')


if __name__ == '__main__':
    main()
