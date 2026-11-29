"""Loading image folders (e.g. BOSSbase .pgm files) for experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".png", ".bmp", ".pgm", ".ppm", ".tif", ".tiff", ".jpg", ".jpeg"}


def list_images(folder: str | Path, limit: int | None = None, seed: int = 0) -> list[Path]:
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")
    if limit and limit < len(files):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(files), size=limit, replace=False)
        files = [files[i] for i in sorted(idx)]
    return files


def load_gray(path: str | Path, size: int | None = None) -> np.ndarray:
    """Load as 8-bit grayscale. Optionally centre-crop to size x size.

    Cropping (not resizing) keeps the original pixel noise, which matters for
    steganalysis. Resizing would smooth the image and make detection unrealistic.
    """
    arr = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    if size:
        h, w = arr.shape
        if h >= size and w >= size:
            t, l = (h - size) // 2, (w - size) // 2
            arr = arr[t:t + size, l:l + size]
    return arr
