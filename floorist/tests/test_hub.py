"""Saving and loading in Hugging Face Hub layout."""

import pytest
import torch

pytest.importorskip('safetensors')

from floorist import hub
from .test_decoder import random_contexts, random_tokens, tiny_model


@pytest.mark.parametrize('name', ['floorist', 'flooral'])
def test_round_trip(tmp_path, name):
    m, cfg = tiny_model(name)
    hub.save_pretrained(m, cfg, tmp_path)
    m2, cfg2 = hub.from_pretrained(tmp_path, device='cpu')
    assert cfg2.model == cfg.model and cfg2.dataset == cfg.dataset
    contexts = random_contexts(cfg, 2)
    seqs = random_tokens(m, 2, 9)
    with torch.no_grad():
        assert torch.equal(m.logits(contexts, list(seqs)), m2.logits(contexts, list(seqs)))
