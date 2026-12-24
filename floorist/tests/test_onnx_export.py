"""ONNX export for the browser demo: encoder + cached decoder steps give the PyTorch logits."""

import numpy as np
import pytest
import torch

ort = pytest.importorskip('onnxruntime')
pytest.importorskip('onnx')

from floorist.model.tokenize import TOK_START
from floorist.onnx_export import context_tokens, export
from lisa.types import Batch, Example
from .test_decoder import random_contexts, tiny_model


@pytest.mark.parametrize('name, mask_memory', [('floorist', False), ('flooral', False), ('flooral', True)])
@pytest.mark.parametrize('dtype', ['fp32', 'int8'])
def test_export_matches_torch(tmp_path, name, mask_memory, dtype):
    m, cfg = tiny_model(name)
    m.mask_memory = mask_memory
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
    cross = [np.asarray(a) for a in enc.run(None, {'gridmap': image.numpy()[None],
                                                   'context_tokens': context_tokens(m, segments.numpy())})]
    L = len(m.decoder.layers)
    H, Dh = cross[0].shape[1], cross[0].shape[3]
    past = [np.zeros((1, H, 0, Dh), np.float32) for _ in range(2*L)]
    got = []
    for pos, tok in enumerate(seq.tolist()):
        feeds = {'token': np.array([[tok]], np.int64), 'position': np.array([pos], np.int64)}
        feeds.update({f'past_{kv}_{l}': past[2*l + j] for l in range(L) for j, kv in enumerate('kv')})
        feeds.update({f'cross_{kv}_{l}': cross[2*l + j] for l in range(L) for j, kv in enumerate('kv')})
        if mask_memory:
            feeds['memory_bias'] = cross[2*L]
        logits, *past = (np.asarray(a) for a in dec.run(None, feeds))
        got.append(logits[0] - np.logaddexp.reduce(logits[0].astype(np.float64)))
    tol = 1e-4 if dtype == 'fp32' else 5e-2
    np.testing.assert_allclose(np.array(got), want, atol=tol)
    assert (tmp_path / 'config.json').exists()
