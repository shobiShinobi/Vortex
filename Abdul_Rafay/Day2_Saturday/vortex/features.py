"""
Feature extraction for the machine-learning detector.

We use first-order SPAM features (Pevny, Bas & Fridrich, 2010) with T = 4:
  1. Take differences between neighbouring pixels in 8 directions.
  2. Clip them to [-T, T].
  3. Build a Markov transition matrix (how one difference leads to the next).
  4. Average horizontal/vertical directions into one group and diagonal
     directions into another -> 2 x 81 = 162 features.

LSB embedding adds tiny +-1 noise, which changes these transition statistics.

We also add 2 hand-made features from the statistical tests:
  - RS estimate of the embedding rate
  - Chi-square p-value of the whole image
Total = 164 features. Colour images: features are averaged over R, G, B.
"""

from __future__ import annotations

import numpy as np

from .detection import chi_square_pvalue, rs_analysis

T = 4
K = 2 * T + 1
FEATURE_NAMES = (
    [f"spam_hv_{i}_{j}" for i in range(K) for j in range(K)]
    + [f"spam_diag_{i}_{j}" for i in range(K) for j in range(K)]
    + ["rs_estimate", "chi2_p_full"]
)


def _transition(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Transition matrix P(d2 | d1) for clipped differences."""
    a = (np.clip(d1, -T, T) + T).ravel()
    b = (np.clip(d2, -T, T) + T).ravel()
    joint = np.bincount(a * K + b, minlength=K * K).reshape(K, K).astype(np.float64)
    row = joint.sum(axis=1, keepdims=True)
    row[row == 0] = 1.0
    return joint / row


def spam_features(ch: np.ndarray) -> np.ndarray:
    x = ch.astype(np.int32)
    mats_hv, mats_d = [], []

    # horizontal: right and left
    d = x[:, :-1] - x[:, 1:]
    mats_hv.append(_transition(d[:, :-1], d[:, 1:]))
    d = x[:, 1:] - x[:, :-1]
    mats_hv.append(_transition(d[:, 1:], d[:, :-1]))
    # vertical: down and up
    d = x[:-1, :] - x[1:, :]
    mats_hv.append(_transition(d[:-1, :], d[1:, :]))
    d = x[1:, :] - x[:-1, :]
    mats_hv.append(_transition(d[1:, :], d[:-1, :]))
    # main diagonal (both ways)
    d = x[:-1, :-1] - x[1:, 1:]
    mats_d.append(_transition(d[:-1, :-1], d[1:, 1:]))
    d = x[1:, 1:] - x[:-1, :-1]
    mats_d.append(_transition(d[1:, 1:], d[:-1, :-1]))
    # anti-diagonal (both ways)
    d = x[:-1, 1:] - x[1:, :-1]
    mats_d.append(_transition(d[:-1, 1:], d[1:, :-1]))
    d = x[1:, :-1] - x[:-1, 1:]
    mats_d.append(_transition(d[1:, :-1], d[:-1, 1:]))

    f_hv = np.mean(mats_hv, axis=0).ravel()
    f_d = np.mean(mats_d, axis=0).ravel()
    return np.concatenate([f_hv, f_d])


def extract_features(img: np.ndarray) -> np.ndarray:
    """164-dimensional feature vector for one image."""
    if img.ndim == 2:
        spam = spam_features(img)
    else:
        spam = np.mean([spam_features(img[:, :, c]) for c in range(img.shape[2])], axis=0)
    rs = rs_analysis(img)["estimate"]
    chi = chi_square_pvalue(img.reshape(-1))
    return np.concatenate([spam, [rs, chi]]).astype(np.float32)
