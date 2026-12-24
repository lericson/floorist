"""Saving in Hub layout, ONNX export, and a few training steps."""

from pathlib import Path

import numpy as np
import pytest
import torch

from flooral.tokenize import TOK_START
from lisa.types import Batch, Example
from .test_model import TINY, random_contexts, random_tokens, tiny_model


def test_hub_round_trip(tmp_path):
    pytest.importorskip('safetensors')
    from flooral import hub
    m, cfg = tiny_model()
    hub.save_pretrained(m, cfg, tmp_path)
    m2, cfg2 = hub.from_pretrained(tmp_path, device='cpu')
    assert cfg2.model == cfg.model and cfg2.dataset == cfg.dataset
    contexts = random_contexts(cfg, 2)
    seqs = random_tokens(m, 2, 9)
    with torch.no_grad():
        assert torch.equal(m.logits(contexts, list(seqs)), m2.logits(contexts, list(seqs)))


@pytest.mark.parametrize('dtype', ['fp32', 'int8'])
def test_onnx_export_matches_torch(tmp_path, dtype):
    ort = pytest.importorskip('onnxruntime')
    pytest.importorskip('onnx')
    from flooral.onnx_export import context_tokens, export
    m, cfg = tiny_model()
    export(m, cfg, tmp_path, dtype=dtype)
    contexts = random_contexts(cfg, 1)
    image, segments = contexts.image[0], contexts.segments[0]
    g = torch.Generator().manual_seed(3)
    seq = torch.randint(2, m.vocab_size, (11,), generator=g)
    seq[0] = TOK_START
    ex = Example(context=Example.Modalities(image=image, segments=segments, sequence=None))
    with torch.no_grad():
        want = m.logits(Batch[torch.Tensor].from_examples([ex]).contexts, [seq])[0, :len(seq)].numpy()

    enc = ort.InferenceSession(str(tmp_path / 'encoder.onnx'))
    dec = ort.InferenceSession(str(tmp_path / 'decoder.onnx'))
    *cross, memory_bias = [np.asarray(a) for a in enc.run(None, {'gridmap': image.numpy()[None],
                                                                 'context_tokens': context_tokens(m, segments.numpy())})]
    L = len(m.decoder.layers)
    H, Dh = cross[0].shape[1], cross[0].shape[3]
    past = [np.zeros((1, H, 0, Dh), np.float32) for _ in range(2*L)]
    got = []
    for pos, tok in enumerate(seq.tolist()):
        feeds = {'token': np.array([[tok]], np.int64), 'position': np.array([pos], np.int64),
                 'memory_bias': memory_bias}
        feeds.update({f'past_{kv}_{l}': past[2*l + j] for l in range(L) for j, kv in enumerate('kv')})
        feeds.update({f'cross_{kv}_{l}': cross[2*l + j] for l in range(L) for j, kv in enumerate('kv')})
        logits, *past = (np.asarray(a) for a in dec.run(None, feeds))
        got.append(logits[0] - np.logaddexp.reduce(logits[0].astype(np.float64)))
    tol = 1e-4 if dtype == 'fp32' else 5e-2
    np.testing.assert_allclose(np.array(got), want, atol=tol)
    import json
    model_cfg = json.loads((tmp_path / 'config.json').read_text())['model']
    assert model_cfg['mask_memory'] and model_cfg['canonical_order']


TRAIN_PLAN = Path(__file__).parents[2] / 'ds/test1/A0043004_0510035341_A_40_1_103.arrow'


@pytest.mark.skipif(not TRAIN_PLAN.exists(), reason='test data missing')
def test_a_few_training_steps(tmp_path, monkeypatch):
    from flooral.train import main
    monkeypatch.chdir(tmp_path)
    # Real examples have more segments than the tiny models' max_num_segments_embed.
    tiny = [(k, v) for k, v in TINY if k != 'model.max_num_segments_embed']
    main(['--model=flooral', '--device=cpu', *(f'--{k}={v}' for k, v in tiny),
          '--training.batch_size=2', '--training.training_steps=4', '--training.report_steps=2',
          '--training.validate_steps=2', '--training.sample_steps=2', '--training.save_steps=4',
          '--training.num_validate_batches=1', '--training.num_sample_batches=1',
          '--training.validation_split=0.5', str(TRAIN_PLAN)])
    assert (tmp_path / 'model.pt').exists()
    assert list((tmp_path / 'output').glob('*.svg'))
    lines = (tmp_path / 'loss.csv').read_text().splitlines()
    assert len(lines) >= 2
