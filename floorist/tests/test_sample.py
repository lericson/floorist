"""Nucleus (top-p) filtering. Formerly import-time asserts in floorist.model.sample."""

import pytest
import torch

from floorist.model.sample import top_p_logits

inf = torch.inf


@pytest.mark.parametrize('logits, top_p, expected', [
    ([100.0, -100.0, -100.0], 0.9, [100.0, -inf, -inf]),
    ([-10.0, -10.0, -10.0],   0.0, [-10.0, -inf, -inf]),
    ([-10.0, -10.0, -10.0],   1.0, [-10.0, -10.0, -10.0]),
    ([-10.0, -10.0, -10.0],   0.9, [-10.0, -10.0, -10.0]),
    ([-10.0, -10.0, 1.0],     0.9, [-inf, -inf, 1.0]),
    ([-10.0, -10.0, 1.0],     0.0, [-inf, -inf, 1.0]),
    ([-10.0,  1.0, 1.0],      0.6, [-inf, 1.0, 1.0]),
])
def test_top_p_logits(logits, top_p, expected):
    assert torch.all(top_p_logits(torch.tensor([logits]), top_p) == torch.tensor([expected]))
