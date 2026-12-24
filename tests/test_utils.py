"""Bit chromatization of occupancy codes and the EMA time series. Formerly
import-time self-tests."""

import numpy as np
import torch

from floorist.g2.model import BitChromatization
from floorist.g2.ts import EMA


def test_bit_chromatization():
    bc = BitChromatization(nbits=3)
    im = torch.ByteTensor([[1, 2], [3, 4]])
    ch = bc(im[None])[0]
    assert ch[:, 0, 0].tolist() == [1.0, 0.0, 0.0]
    assert ch[:, 0, 1].tolist() == [0.0, 1.0, 0.0]
    assert ch[:, 1, 0].tolist() == [1.0, 1.0, 0.0]
    assert ch[:, 1, 1].tolist() == [0.0, 0.0, 1.0]


def test_ema():
    assert np.allclose(list(map(float, map(EMA(0.0, alpha=1.0), np.arange(10)))), 0*np.arange(10))
    assert np.allclose(list(map(float, map(EMA(0.0, alpha=0.0), np.arange(10)))), 1*np.arange(10))





