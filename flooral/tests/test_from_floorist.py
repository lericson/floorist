"""Flooral from a trained Floorist: everything but the decoder's norm placement maps exactly."""

import pytest
import torch

from floorist import config
from floorist.model.model import model_from_config as floorist_from_config
from flooral.from_floorist import from_floorist

from .test_model import TINY, random_contexts, random_tokens, tiny_model


def tiny_floorist(seed=3):
    torch.manual_seed(seed)
    cfg = config.load(overrides=[('global.model', 'floorist'), ('global.device', 'cpu'), *TINY])
    assert isinstance(cfg.model, config.FlooristConfig)
    m = floorist_from_config(cfg.model, device='cpu', dtype=torch.float32)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith(('resweight', 'alpha')):
                p.uniform_(0.5, 1.0)
    return m.eval()


def run_floorist_style(layer, x, memory, mask):
    "A Flooral decoder layer computed as Floorist's: the stream renormalized before each sublayer"
    g = layer.gates
    x = layer.norm_sa(x)
    q, k, v = (layer.self_attn.heads(x, getattr(layer.self_attn, n)) for n in 'qkv')
    x = x + g[0]*layer.self_attn(q, k, v, mask)
    x = layer.norm_ca(x)
    q = layer.cross_attn.heads(x, layer.cross_attn.q)
    mk, mv = (layer.cross_attn.heads(memory, getattr(layer.cross_attn, n)) for n in 'kv')
    x = x + g[1]*layer.cross_attn(q, mk, mv, None)
    x = layer.norm_ff(x)
    return x + g[2]*layer.ff(x)


@pytest.fixture
def pair():
    floorist = tiny_floorist()
    flooral, cfg = tiny_model(seed=4)
    from_floorist(floorist, flooral)
    return floorist, flooral, cfg


@torch.no_grad()
def test_exact_parts(pair):
    floorist, flooral, cfg = pair
    contexts = random_contexts(cfg, 2)
    images = torch.stack(contexts.image)
    assert torch.equal(flooral.image_encoder(images), floorist.image_encoder(images))
    seqs = random_tokens(flooral, 2, 9)
    for name in ('context_segemb', 'target_segemb'):
        assert torch.equal(getattr(flooral, name).forward_batch(seqs), getattr(floorist, name).forward_batch(seqs))
    x = torch.randn(2, 5, cfg.model.embed_dim)
    assert torch.allclose(flooral.proj(x), floorist.proj(x), atol=1e-6)


@torch.no_grad()
def test_decoder_layers_match_when_run_floorists_way(pair):
    floorist, flooral, cfg = pair
    x = floorist.target_segemb.forward_batch(random_tokens(flooral, 2, 9))
    memory = torch.randn(2, 11, cfg.model.embed_dim)
    L = x.shape[1]
    mask = torch.ones(L, L, dtype=torch.bool).tril()[None, None]
    xf = xm = x
    for lf, lm in zip(floorist.decoder.layers, flooral.decoder.layers):
        xf = lf(xf, memory, mask=mask)
        xm = run_floorist_style(lm, xm, memory, mask)
        assert torch.allclose(xf, xm, atol=1e-5)
    # Flooral's own (pre-norm) computation is a different function.
    assert not torch.allclose(flooral.decoder.layers[0](x, memory, mask=mask),
                              floorist.decoder.layers[0](x, memory, mask=mask), atol=1e-3)


def test_shape_mismatch_is_refused():
    floorist = tiny_floorist()
    flooral, _ = tiny_model(overrides=[('model.decoder.dim_feedforward', 32)])
    with pytest.raises(ValueError, match='shape'):
        from_floorist(floorist, flooral)
