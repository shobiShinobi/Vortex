"""
Statistical steganalysis: Chi-square attack and RS analysis.

Chi-square attack (Westfeld & Pfitzmann, 1999)
----------------------------------------------
LSB embedding with random bits makes the counts of each "pair of values"
(2k, 2k+1) become almost equal. The test checks how close the histogram is to
this "equalised" state. A p-value near 1 means "looks like embedding".
It is strongest when data is written sequentially from the start of the image.

RS analysis (Fridrich, Goljan & Du, 2001)
-----------------------------------------
Splits the image into small groups of pixels and measures how "smooth" they
are before and after flipping LSBs. Natural images react differently to the
two kinds of flipping, LSB embedding destroys this difference. Gives an
estimate of the embedding rate (0 .. 1).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2 as chi2_dist


# ====================================================================== chi-square
def chi_square_pvalue(values: np.ndarray, min_expected: float = 4.0) -> float:
    """Chi-square attack p-value on a 1-D array of 0..255 values."""
    h = np.bincount(values.astype(np.int64).ravel(), minlength=256).astype(np.float64)
    even, odd = h[0::2], h[1::2]
    expected = (even + odd) / 2.0
    mask = expected > min_expected
    if mask.sum() < 2:
        return 0.0
    stat = np.sum((even[mask] - expected[mask]) ** 2 / expected[mask])
    df = int(mask.sum()) - 1
    return float(chi2_dist.sf(stat, df))


def chi_square_curve(img: np.ndarray, steps: int = 100):
    """p-value for growing prefixes of the image (5%, 10%, ... 100%).

    Returns (fractions, pvalues). For sequential embedding, the p-value stays
    near 1 for the part that holds data, then drops.
    """
    flat = img.reshape(-1)
    fr = np.linspace(1.0 / steps, 1.0, steps)
    pv = np.array([chi_square_pvalue(flat[: max(64, int(f * flat.size))]) for f in fr])
    return fr, pv


def chi_square_attack(img: np.ndarray, steps: int = 100, threshold: float = 0.5) -> dict:
    """Run the chi-square attack and return a simple report.

    - p_start:        p-value on the first 5% of the image (sequential test)
    - p_full:         p-value on the whole image
    - est_fraction:   estimated part of the image carrying data (sequential)
    - suspicious:     True if either p-value is above the threshold
    """
    fr, pv = chi_square_curve(img, steps)
    p_start = pv[max(0, int(0.05 * steps) - 1)]
    p_full = pv[-1]
    # Estimated length: how far from the start the p-value stays high.
    above = np.where(pv > threshold)[0]
    est = float(fr[above[-1]]) if p_start > threshold and len(above) else 0.0
    return {
        "p_start": float(p_start),
        "p_full": float(p_full),
        "est_fraction": est,
        "score": float(max(p_start, p_full)),
        "suspicious": bool(max(p_start, p_full) > threshold),
        "curve_x": fr,
        "curve_p": pv,
    }


# ====================================================================== RS analysis
_MASK = np.array([0, 1, 1, 0], dtype=bool)


def _flip_pos(x):      # F1:  0<->1, 2<->3, ...
    return x ^ 1


def _flip_neg(x):      # F-1: -1<->0, 1<->2, ...
    return ((x + 1) ^ 1) - 1


def _smoothness(g):
    return np.abs(np.diff(g, axis=1)).sum(axis=1)


def _rs_counts(ch: np.ndarray):
    """Return (Rm, Sm, R-m, S-m) as fractions for one channel."""
    h, w = ch.shape
    w4 = (w // 4) * 4
    g = ch[:, :w4].astype(np.int32).reshape(-1, 4)
    f0 = _smoothness(g)

    gp = g.copy()
    gp[:, _MASK] = _flip_pos(gp[:, _MASK])
    fp = _smoothness(gp)

    gn = g.copy()
    gn[:, _MASK] = _flip_neg(gn[:, _MASK])
    fn = _smoothness(gn)

    n = len(g)
    return (np.sum(fp > f0) / n, np.sum(fp < f0) / n,
            np.sum(fn > f0) / n, np.sum(fn < f0) / n)


def rs_estimate_channel(ch: np.ndarray) -> float:
    """Estimated embedding rate (0..1) for a single 2-D channel."""
    r_m, s_m, r_nm, s_nm = _rs_counts(ch)
    r_m1, s_m1, r_nm1, s_nm1 = _rs_counts(ch ^ 1)   # all LSBs flipped

    d0 = r_m - s_m
    d1 = r_m1 - s_m1
    dn0 = r_nm - s_nm
    dn1 = r_nm1 - s_nm1

    a = 2.0 * (d1 + d0)
    b = dn0 - dn1 - d1 - 3.0 * d0
    c = d0 - dn0
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return 0.0
        z = -c / b
    else:
        disc = b * b - 4 * a * c
        if disc < 0:
            disc = 0.0
        r1 = (-b + np.sqrt(disc)) / (2 * a)
        r2 = (-b - np.sqrt(disc)) / (2 * a)
        z = r1 if abs(r1) < abs(r2) else r2
    if abs(z - 0.5) < 1e-12:
        return 1.0
    p = float(np.clip(z / (z - 0.5), 0.0, 1.0))
    # Near 100% embedding the equation becomes degenerate (both measurements
    # are taken at the same point). Then R_M ~ S_M while R_-M >> S_-M, so we
    # fall back to the simple ratio estimate.
    if dn0 > 1e-6 and d0 / dn0 < 0.15:
        p = max(p, float(np.clip(1.0 - d0 / dn0, 0.0, 1.0)))
    return p


def rs_analysis(img: np.ndarray, threshold: float = 0.05) -> dict:
    """RS analysis for grayscale or colour images (averaged over channels)."""
    if img.ndim == 2:
        ests = [rs_estimate_channel(img), rs_estimate_channel(img.T.copy())]
    else:
        ests = []
        for c in range(img.shape[2]):
            ch = np.ascontiguousarray(img[:, :, c])
            ests += [rs_estimate_channel(ch), rs_estimate_channel(ch.T.copy())]
    est = float(np.mean(ests))
    return {"estimate": est, "suspicious": est > threshold}
