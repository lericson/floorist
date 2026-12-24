"""Saving and loading in Hugging Face Hub layout."""

import pytest
import torch

pytest.importorskip('safetensors')

from floorist import hub
from .test_decoder import random_contexts, random_tokens, tiny_model


@pytest.mark.parametrize('name', ['floorist', 'floorist_nowindow'])
def test_round_trip(tmp_path, name):
    m, cfg = tiny_model(name)
    hub.save_pretrained(m, cfg, tmp_path)
    m2, cfg2 = hub.from_pretrained(tmp_path, device='cpu')
    assert cfg2.model == cfg.model and cfg2.dataset == cfg.dataset
    contexts = random_contexts(cfg, 2)
    seqs = random_tokens(m, 2, 9)
    with torch.no_grad():
        assert torch.equal(m.logits(contexts, list(seqs)), m2.logits(contexts, list(seqs)))


def test_legacy_keys_in_saved_configs(tmp_path):
    "Configs written before the restructure, as the published config.json, load with Floorist's values only"
    import json
    from floorist.config import ConfigError
    m, cfg = tiny_model('floorist')
    hub.save_pretrained(m, cfg, tmp_path)
    path = tmp_path / hub.CONFIG_NAME
    obj = json.loads(path.read_text())
    model = obj['config']['models']['floorist']
    model.update(vertex_embedding='table', vertex_features=['row', 'col', 'radius', 'dice'],
                 vertex_residual=True, canonical_endpoints=False, dicing_factor=6)
    model['decoder'].update(layer='rztx', rope2d=False)
    for training in obj['config']['trainings'].values():
        training['timings_steps'] = 600
    path.write_text(json.dumps(obj))
    assert hub.from_pretrained(tmp_path, device='cpu')[1].model == cfg.model
    model['canonical_endpoints'] = True
    path.write_text(json.dumps(obj))
    with pytest.raises(ConfigError, match='canonical_endpoints'):
        hub.from_pretrained(tmp_path, device='cpu')
