"""Decoder correctness: the key/value cache, the RZTX layer's equivalence to
Floorist's original nn.MultiheadAttention formulation, and loading of old
checkpoints."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from floorist import config
from floorist.model.decoder import RZTXDecoderLayer
from floorist.model.tokenize import NUM_CODE_TOKENS, TOK_START
from floorist.model.model import model_from_config
from floorist.model.sample import sample
from lisa.types import Batch

TINY = [('model.embed_dim', 32),
        ('model.max_num_segments_embed', 40),
        ('model.image_encoder.num_layers', 1),
        ('model.image_encoder.num_heads', 2),
        ('model.image_encoder.hidden_dim', 32),
        ('model.decoder.num_layers', 2),
        ('model.decoder.nhead', 4),
        ('model.decoder.dim_feedforward', 64)]

MODELS = ['floorist', 'flooral_rztx', 'flooral', 'flooral_rope']


def tiny_model(name, seed=0):
    torch.manual_seed(seed)
    cfg = config.load(overrides=[('global.model', name), ('global.device', 'cpu'), *TINY])
    assert isinstance(cfg.model, config.FlooristConfig)
    m = model_from_config(cfg.model, device='cpu', dtype=torch.float32)
    # Zero-initialized gates would make every layer the identity.
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith(('resweight', 'gates', 'alpha')):
                p.uniform_(0.5, 1.0)
    return m.eval(), cfg


def random_contexts(cfg, batch_size, num_segments=7, seed=1):
    g = torch.Generator().manual_seed(seed)
    h, w, _ = cfg.model.image_shape
    scale = float(np.max(cfg.model.embedding_scale))
    images = [torch.randint(0, 16, (h, w), generator=g, dtype=torch.uint8) for _ in range(batch_size)]
    segments = [(torch.rand((num_segments, 2, 2), generator=g) - 0.5)*0.9*scale for _ in range(batch_size)]
    return Batch.Modalities(image=images, segments=segments)


def random_tokens(m, batch_size, length, seed=2):
    g = torch.Generator().manual_seed(seed)
    seqs = torch.randint(NUM_CODE_TOKENS, m.vocab_size, (batch_size, length), generator=g)
    seqs[:, 0] = TOK_START
    return seqs


@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('batch_size', [1, 9])
def test_cached_decoding_matches_full_forward(name, batch_size):
    m, cfg = tiny_model(name)
    seqs = random_tokens(m, batch_size, 24)
    with torch.no_grad():
        ctx = m.encode_contexts(random_contexts(cfg, batch_size))
        full = m.logits(ctx, seqs)[:, :seqs.shape[1]]   # padded to a bucket of 64
        m.decoder.reset_cache()
        # A prefix of 5 tokens at once, then one token at a time.
        steps = [m.logits(ctx, seqs[:, :5], start_at=0)]
        for t in range(5, seqs.shape[1]):
            steps.append(m.logits(ctx, seqs[:, :t + 1], start_at=t))
    cached = torch.concat(steps, dim=1)
    assert cached.shape == full.shape
    torch.testing.assert_close(cached, full, atol=1e-5, rtol=1e-5)


def rztx_reference(layer: RZTXDecoderLayer, x, memory, causal):
    "The original RZTXDecoderLayer forward, in terms of nn.MultiheadAttention"
    r = layer.resweight
    x = layer.norm1(x)
    x = x + layer.self_attn(x, x, x, attn_mask=causal, need_weights=False)[0]*r
    x = layer.norm2(x)
    x = x + layer.multihead_attn(x, memory, memory, need_weights=False)[0]*r
    x = layer.norm3(x) if layer.ff_norm3 else layer.norm2(x)
    x = x + layer.linear2(layer.activation(layer.linear1(x)))*r
    return x


@pytest.mark.parametrize('ff_norm3', [False, True])
def test_rztx_layer_matches_multihead_attention(ff_norm3):
    torch.manual_seed(0)
    layer = RZTXDecoderLayer(d_model=32, nhead=4, dim_feedforward=64, activation='gelu',
                             ff_norm3=ff_norm3).eval()
    assert isinstance(layer.resweight, nn.Parameter)
    with torch.no_grad():
        layer.resweight.fill_(0.7)
        for norm in (layer.norm1, layer.norm2, layer.norm3):
            norm.weight.uniform_(0.5, 1.5)
            norm.bias.uniform_(-0.5, 0.5)
        x, memory = torch.randn(3, 10, 32), torch.randn(3, 17, 32)
        causal = torch.ones(10, 10, dtype=torch.bool).triu(1)     # True: not allowed
        expected = rztx_reference(layer, x, memory, causal)
        actual = layer(x, memory, mask=~causal)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_constants_are_not_parameters():
    m, _ = tiny_model('floorist')
    assert all(p.requires_grad for p in m.parameters())
    keys = set(m.state_dict())
    for key in keys:
        assert not key.endswith(('mask', 'ind_i', 'ind_j', 'vertex_grid_size', 'num_vertex_tokens',
                                 'vertex_grid_inds', 'vertex_grid_inds_flat', 'proto_pixel')), key


def test_sampling_any_batch_size():
    m, cfg = tiny_model('floorist')
    torch.manual_seed(0)
    with torch.no_grad():
        segments = sample(m, random_contexts(cfg, 11), max_num_segments=4)
    assert len(segments) == 11
    assert all(s.shape[1:] == (2, 2) and len(s) <= 4 for s in segments)


# Set FLOORIST_PRETRAINED to the 2023 base_model/model.pt to run this; the test
# plan is a dataset file made with make_dataset.sh from A0043004.
PRETRAINED = Path(os.environ.get('FLOORIST_PRETRAINED', '/nonexistent'))
TEST_PLAN = Path(__file__).parents[2] / 'ds/test1/A0043004_0510035341_A_40_1_103.arrow'


@pytest.mark.skipif(not (PRETRAINED.exists() and TEST_PLAN.exists()), reason='pretrained model or test data missing')
def test_pretrained_floorist_loss():
    "The pretrained Floorist's loss on 12 test examples, as computed by the original decoder"
    from floorist.loader import exrefs_iter, exrefs_to_batches_iter
    cfg = config.load(overrides=[('global.model', 'floorist'), ('global.device', 'cpu')])
    assert isinstance(cfg.model, config.FlooristConfig)
    m = model_from_config(cfg.model, device='cpu', dtype=torch.float32)
    m.load_state_dict(torch.load(PRETRAINED, map_location='cpu'), strict=True)
    m.eval()
    exrefs = list(exrefs_iter([TEST_PLAN], modalities=cfg.model.modalities,
                              embedding_scale=cfg.dataset.embedding_scale))
    exrefs = exrefs[::len(exrefs)//12][:12]
    batches = exrefs_to_batches_iter(iter(exrefs), batch_size=6, device=torch.device('cpu'), dtype=torch.float32)
    with torch.no_grad():
        losses = [float(m.loss(b).nll) for b in batches]
    assert np.mean(losses) == pytest.approx(1.14517, abs=2e-5)


@pytest.mark.parametrize('name', ['flooral', 'flooral_vfourier_rztx'])
def test_memory_mask_drops_padding(name):
    "With mask_memory, the logits are those of a memory without the STOP token and padding"
    m, cfg = tiny_model(name)
    assert m.mask_memory
    contexts = random_contexts(cfg, 1)
    seqs = random_tokens(m, 1, 9)
    with torch.no_grad():
        emb, pos, pad = m.encode_contexts(contexts)
        assert pad is not None and pad.any() and not pad.all()
        masked = m.logits((emb, pos, pad), list(seqs))
        trimmed = m.logits((emb[:, ~pad[0]], None, None), list(seqs))
    assert torch.allclose(masked, trimmed, atol=1e-5)


def test_floorist_has_no_memory_mask():
    m, cfg = tiny_model('floorist')
    assert not m.mask_memory and m.encode_contexts(random_contexts(cfg, 1))[2] is None


def test_memory_mask_keeps_start_vertices_and_stop():
    "With mask_memory, the visible context is START, 2N vertices and STOP, which tells N"
    m, cfg = tiny_model('flooral')
    num_image = None
    for n in (0, 3):
        contexts = random_contexts(cfg, 1, num_segments=n)
        with torch.no_grad():
            emb, _, pad = m.encode_contexts(contexts)
            num_image = num_image or int(emb.shape[1] - m.context_segemb.max_num_tokens)
            assert int((~pad[0, num_image:]).sum()) == 1 + 2*n + 1
            stop = emb[0, num_image + 1 + 2*n]
            assert stop.abs().sum() > 0
