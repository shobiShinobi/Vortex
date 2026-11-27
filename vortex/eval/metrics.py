"""Image quality metrics: how much did hiding change the image?"""

from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio in dB. Higher = more similar. inf = identical."""
    if np.array_equal(a, b):
        return float("inf")
    return float(peak_signal_noise_ratio(a, b, data_range=255))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural Similarity (0..1). 1 = identical."""
    if a.ndim == 3:
        return float(structural_similarity(a, b, data_range=255, channel_axis=2))
    return float(structural_similarity(a, b, data_range=255))


def changed_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of channel values that changed."""
    return float(np.mean(a != b))
