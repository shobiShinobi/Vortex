"""Shared helpers for the experiment scripts (feature caching, parallel work)."""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vortex import stego  # noqa: E402
from vortex.dataset import load_gray  # noqa: E402
from vortex.features import extract_features  # noqa: E402


def _seed_for(path: Path, rate: float) -> int:
    return zlib.crc32(path.name.encode()) ^ int(rate * 1_000_003)


def _features_one(path, size, rates, random_order):
    img = load_gray(path, size)
    rows = [extract_features(img)]
    for r in rates:
        rng = np.random.default_rng(_seed_for(Path(path), r))
        rows.append(extract_features(stego.embed_random_rate(img, r, rng, random_order)))
    return np.stack(rows)


def compute_features(files, size, rates, random_order=True, n_jobs=-1, cache: Path | None = None):
    """Returns array F of shape (n_images, 1 + n_rates, n_features).

    F[:, 0]   = clean (cover) features
    F[:, i+1] = stego features at rates[i]
    """
    key = f"{len(files)}_{size}_{'-'.join(map(str, rates))}_{int(random_order)}"
    if cache is not None:
        cache = Path(cache)
        if cache.exists():
            d = np.load(cache, allow_pickle=True)
            if str(d["key"]) == key and list(d["files"]) == [str(f) for f in files]:
                print(f"Loaded cached features from {cache}")
                return d["F"]
    print(f"Extracting features for {len(files)} images x {1 + len(rates)} versions ...")
    out = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_features_one)(str(f), size, rates, random_order) for f in files)
    F = np.stack(out)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, F=F, key=key, files=np.array([str(f) for f in files]))
    return F


def split_indices(n, test_frac=0.3, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    k = int(round(n * test_frac))
    return np.sort(idx[k:]), np.sort(idx[:k])
