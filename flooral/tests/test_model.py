"""The flooral model: the key/value cache, the memory mask, and the night run's weights."""

from pathlib import Path

import numpy as np
import pytest
import torch

import flooral.train  # noqa: F401  Registers the model type.
from flooral.config import FlooralConfig
from flooral.model import model_from_config
from floorist import config
from floorist.model.sample import sample
from floorist.model.tokenize import NUM_CODE_TOKENS, TOK_START
from floorist.train import VAL_METRICS_FIELDS, load_prefixed, sample_segments, write_val_metrics
from lisa.types import Batch, Example

TINY = [('model.embed_dim', 32),
        ('model.max_num_segments_embed', 40),
        ('model.image_encoder.num_layers', 1),
        ('model.image_encoder.num_heads', 2),
        ('model.image_encoder.hidden_dim', 32),
        ('model.decoder.num_layers', 2),
        ('model.decoder.nhead', 4),
        ('model.decoder.dim_feedforward', 64)]


def tiny_model(seed=0, overrides=()):
    torch.manual_seed(seed)
    cfg = config.load(overrides=[('global.model', 'flooral'), ('global.device', 'cpu'), *TINY, *overrides])
    assert isinstance(cfg.model, FlooralConfig)
    m = model_from_config(cfg.model, device='cpu', dtype=torch.float32)
    # Zero-initialized gates would make every layer the identity.
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith(('gates', 'alpha')):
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


@pytest.mark.parametrize('batch_size', [1, 9])
def test_cached_decoding_matches_full_forward(batch_size):
    m, cfg = tiny_model()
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


def test_memory_mask_drops_padding():
    "The logits are those of a memory without the padding after the context's STOP"
    m, cfg = tiny_model()
    contexts = random_contexts(cfg, 1)
    seqs = random_tokens(m, 1, 9)
    with torch.no_grad():
        emb, pad = m.encode_contexts(contexts)
        assert pad.any() and not pad.all()
        masked = m.logits((emb, pad), list(seqs))
        trimmed = m.logits((emb[:, ~pad[0]], pad[:, ~pad[0]]), list(seqs))
    torch.testing.assert_close(masked, trimmed, atol=1e-5, rtol=1e-5)


def test_memory_keeps_start_vertices_and_stop():
    "The visible context is START, 2N vertices and STOP, which tells N"
    m, cfg = tiny_model()
    num_image = None
    for n in (0, 3):
        contexts = random_contexts(cfg, 1, num_segments=n)
        with torch.no_grad():
            emb, pad = m.encode_contexts(contexts)
        num_image = num_image or int(emb.shape[1] - m.context_segemb.max_num_tokens)
        assert int((~pad[0, num_image:]).sum()) == 1 + 2*n + 1
        assert emb[0, num_image + 1 + 2*n].abs().sum() > 0


def test_context_order_does_not_matter():
    m, cfg = tiny_model()
    contexts = random_contexts(cfg, 1, num_segments=9)
    shuffled = Batch.Modalities(image=contexts.image,
                                segments=[contexts.segments[0][torch.randperm(9)].flip(1)])
    seqs = random_tokens(m, 1, 9)
    with torch.no_grad():
        torch.testing.assert_close(m.logits(contexts, list(seqs)), m.logits(shuffled, list(seqs)))


def test_sampling():
    m, cfg = tiny_model()
    torch.manual_seed(0)
    with torch.no_grad():
        segments = sample(m, random_contexts(cfg, 3), max_num_segments=4)
    assert len(segments) == 3
    assert all(s.shape[1:] == (2, 2) and len(s) <= 4 for s in segments)


def test_grid_only_model():
    # Without context_segments the contexts carry no segments at all.
    m, cfg = tiny_model(overrides=[('model.modalities', ['context_gridmap', 'target_segments'])])
    contexts = random_contexts(cfg, 2)
    contexts.segments = None
    with torch.no_grad():
        logits = m.logits(contexts, random_tokens(m, 2, 9))
        segments = sample(m, contexts, max_num_segments=4)
    assert logits.shape[0] == 2 and torch.all(torch.isfinite(logits[:, :9]))
    assert len(segments) == 2


def test_grid_only_training_samples(tmp_path):
    # The samples written during training draw no visible walls, not crash.
    m, cfg = tiny_model(overrides=[('model.modalities', ['context_gridmap', 'target_segments']),
                                   ('model.max_num_segments_embed', 4)])
    ctx = random_contexts(cfg, 2)
    examples = [Example(context=Example.Modalities(image=im),
                        target=Example.Modalities(segments=segs))
                for im, segs in zip(ctx.image, ctx.segments)]
    torch.manual_seed(0)
    with torch.no_grad():
        sample_segments(m, Batch.from_examples(examples), str(tmp_path/'out_{i:02d}.{ext}'), cfg)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['out_00.svg', 'out_01.svg']


def test_constants_are_not_parameters():
    m, _ = tiny_model()
    for key in m.state_dict():
        assert not key.endswith(('mask', 'features', 'vertex_grid_size', 'proto_pixel')), key


# The night run's weights (not published), trained with the code at the
# pre_restructure tag, without canonical_order.
NIGHT = Path(__file__).parents[2] / 'runs/night/flooral_mask/model.pt'


@pytest.mark.skipif(not NIGHT.exists(), reason='night run weights missing')
def test_night_run_weights_load():
    cfg = config.load(overrides=[('global.model', 'flooral'), ('global.device', 'cpu')])
    assert isinstance(cfg.model, FlooralConfig)
    m = model_from_config(cfg.model, device='cpu', dtype=torch.float32)
    m.load_state_dict(torch.load(NIGHT, map_location='cpu'), strict=True)


def test_legacy_keys():
    "Old flooral sections load if they are this flooral, and say why if not"
    import tomllib
    base = tomllib.loads(config.DEFAULT_PATH.read_text())
    old = {'base': 'floorist', 'type': 'flooral', 'vertex_embedding': 'fourier',
           'canonical_endpoints': True, 'canonical_order': True, 'mask_memory': True,
           'decoder': {'layer': 'prenorm', 'rope2d': False}}
    tables = {**base, 'global': {**base['global'], 'model': 'old'}, 'models': {**base['models'], 'old': old}}
    assert config.resolve(tables).model == config.load(overrides=[('global.model', 'flooral')]).model
    del old['canonical_order']
    with pytest.raises(config.ConfigError, match='canonical_order'):
        config.resolve(tables)
    old.update(canonical_order=True)
    del old['decoder']
    with pytest.raises(config.ConfigError, match='layer'):
        config.resolve(tables)


def test_validation_metrics(tmp_path):
    m, cfg = tiny_model(overrides=[('model.max_num_segments_embed', 4), ('training.num_metric_batches', 1)])
    ctx = random_contexts(cfg, 2, num_segments=3)
    examples = [Example(context=Example.Modalities(image=im, segments=segs),
                        target=Example.Modalities(segments=segs))
                for im, segs in zip(ctx.image, ctx.segments)]
    batches = [Batch.from_examples(examples), Batch.from_examples(examples[::-1])]
    out = tmp_path/'val_metrics.csv'
    torch.manual_seed(0)
    losses = [m.loss(b) for b in batches]
    write_val_metrics(0, m, cfg, batches, losses, append=False, filename=str(out))
    write_val_metrics(10, m, cfg, batches, losses, append=True, filename=str(out))
    header, *rows = out.read_text().splitlines()
    assert header.split(',') == list(VAL_METRICS_FIELDS)
    assert [r.split(',')[0] for r in rows] == ['0', '10']
    row = dict(zip(header.split(','), rows[0].split(',')))
    assert float(row['lv_blank_grid']) > 0
    # The role losses average back to the validation loss (equal-length batches).
    n = {'first': 3, 'second': 3, 'stop': 1}
    mean = sum(n[r]*float(row[f'bits_{r}']) for r in n)/7
    assert mean == pytest.approx(np.mean([loss.nll.item() for loss in losses]), rel=1e-4)
    assert 0 <= float(row['precision']) <= 1 and float(row['walls']) <= 4
    assert row['target_walls'] == '3.0'


def test_load_prefixed():
    a, _ = tiny_model(seed=0)
    b, _ = tiny_model(seed=1)
    state, before = a.state_dict(), {k: v.clone() for k, v in b.state_dict().items()}
    load_prefixed(b, state, 'image_encoder.')
    for k, v in b.state_dict().items():
        assert torch.equal(v, state[k] if k.startswith('image_encoder.') else before[k]), k
    assert not torch.equal(before['image_encoder.1.patch_embedding.proj.weight'],
                           state['image_encoder.1.patch_embedding.proj.weight'])
    with pytest.raises(ValueError, match='not in the file'):
        load_prefixed(b, {k: v for k, v in state.items() if 'patch_embedding' not in k}, 'image_encoder.')
    with pytest.raises(ValueError, match='no weights'):
        load_prefixed(b, state, 'nonexistent.')


def test_without_vertex_residual():
    "Tables from the Fourier features alone: fewer parameters, same interface"
    full, cfg = tiny_model()
    m, _ = tiny_model(overrides=[('model.per_vertex_residual', False)])
    assert not any('residual' in k for k in m.state_dict())
    n = sum(p.numel() for p in full.parameters()) - sum(p.numel() for p in m.parameters())
    assert n == 3*full.proj.vertex_table.residual.numel()
    torch.manual_seed(0)
    with torch.no_grad():
        segments = sample(m, random_contexts(cfg, 2), max_num_segments=3)
    assert len(segments) == 2
    # A model with the residuals loads into one without, once they are dropped.
    m.load_state_dict({k: v for k, v in full.state_dict().items() if 'residual' not in k}, strict=True)


def test_data_order():
    "segment_order='data' keeps the walls as given; 'spiral' sorts them"
    m, cfg = tiny_model(overrides=[('model.segment_order', 'data')])
    s, _ = tiny_model()
    segs = random_contexts(cfg, 1, num_segments=9).segments[0]
    flipped = segs.flip(0)
    data = m.target_segemb.sequence
    spiral = s.target_segemb.sequence
    assert not torch.equal(data(segs), data(flipped))
    assert torch.equal(spiral(segs), spiral(flipped))
    # Data order reversed is the reversed sequence of walls.
    walls = data(segs)[1:-1].reshape(-1, 2)
    assert torch.equal(data(flipped)[1:-1].reshape(-1, 2), walls.flip(0))
    torch.manual_seed(0)
    with torch.no_grad():
        assert len(sample(m, random_contexts(cfg, 2), max_num_segments=3)) == 2


def test_vertex_table_inference_cache():
    "The eval-mode table cache gives the uncached rows and follows weight changes"
    from flooral.embed import FourierVertexTable
    t = FourierVertexTable((9, 9), 2, 8, std=1.0)
    assert t.residual is not None
    with torch.no_grad():
        t.residual.normal_()
    verts = torch.tensor([0, 5, 80])
    want_all, want = t().detach(), t(verts).detach()
    t.eval()
    with torch.no_grad():
        assert torch.allclose(t(), want_all) and torch.allclose(t(verts), want)  # rows indexed vs gathered: float rounding
        assert t() is t()
        t.linear.weight.add_(1.0)
        assert torch.allclose(t(), t.linear(t.features) + t.residual)
        t.load_state_dict({k: torch.zeros_like(v) for k, v in t.state_dict().items()})
        assert torch.count_nonzero(t()) == 0
    assert t().requires_grad
