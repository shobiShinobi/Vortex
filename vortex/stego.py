"""
LSB (Least Significant Bit) embedding engine.

How it works
------------
Every pixel channel value (0..255) has a lowest bit. Changing it changes the
value by at most 1, which the eye cannot see. We write our data bits into these
lowest bits.

Layout of the hidden bit-stream:

    LENGTH (32 bits, big endian, number of data bytes) | DATA bits

Pixel order
-----------
- "sequential": channel values are used in normal order (row by row).
- "random":     a password-keyed random permutation decides the order.
                Without the password, an attacker does not know which pixels
                carry data, and the changes are spread across the whole image.

Only lossless formats (PNG / BMP / PGM / TIFF) keep the hidden data.
JPEG compression destroys it.
"""

from __future__ import annotations

import hashlib
import io
from typing import Optional

import numpy as np
from PIL import Image

LENGTH_BITS = 32
ORDER_SALT = b"vortex-pixel-order-v1"
LOSSLESS_EXT = {".png", ".bmp", ".pgm", ".tif", ".tiff", ".ppm"}


class CapacityError(Exception):
    pass


class ExtractionError(Exception):
    pass


# ----------------------------------------------------------------- image I/O
def load_image(src) -> np.ndarray:
    """Load an image (path, bytes or file-like) as uint8 array.

    Grayscale -> (H, W), colour -> (H, W, 3). Alpha is dropped (it is often
    fully opaque and edits there are easy to spot).
    """
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    img = Image.open(src)
    if img.mode in ("L", "I;16", "I", "1"):
        img = img.convert("L")
    else:
        img = img.convert("RGB")
    return np.array(img, dtype=np.uint8)


def save_image(arr: np.ndarray, path_or_buf, fmt: str = "PNG") -> None:
    Image.fromarray(arr).save(path_or_buf, format=fmt)


def image_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    save_image(arr, buf, "PNG")
    return buf.getvalue()


# ----------------------------------------------------------------- helpers
def capacity_bytes(arr: np.ndarray) -> int:
    """How many data bytes fit in this image (1 bit per channel value)."""
    return max(0, (arr.size - LENGTH_BITS) // 8)


def _order(n: int, password: Optional[str]) -> np.ndarray:
    """Positions to use. Random permutation keyed by password, or 0..n-1."""
    if not password:
        return np.arange(n)
    # PBKDF2 with a fixed salt gives a stable seed from the password.
    seed_bytes = hashlib.pbkdf2_hmac("sha256", password.encode(), ORDER_SALT, 100_000)
    seed = int.from_bytes(seed_bytes[:8], "big")
    rng = np.random.default_rng(seed)
    return rng.permutation(n)


def _bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits.astype(np.uint8)).tobytes()


# ----------------------------------------------------------------- embed / extract
def embed(cover: np.ndarray, data: bytes, order_password: Optional[str] = None) -> np.ndarray:
    """Hide `data` in the LSBs of `cover`. Returns a new stego image array.

    order_password: if given, use password-keyed random pixel order.
    """
    flat = cover.reshape(-1).copy()
    cap = capacity_bytes(cover)
    if len(data) > cap:
        raise CapacityError(
            f"Data is {len(data)} bytes but this image can hold only {cap} bytes. "
            f"Use a bigger image or a smaller message."
        )
    header = len(data).to_bytes(4, "big")
    bits = _bytes_to_bits(header + data)
    pos = _order(flat.size, order_password)[: bits.size]
    flat[pos] = (flat[pos] & 0xFE) | bits
    return flat.reshape(cover.shape)


def extract(stego: np.ndarray, order_password: Optional[str] = None) -> bytes:
    """Read hidden data back from the LSBs."""
    flat = stego.reshape(-1)
    order = _order(flat.size, order_password)
    len_bits = flat[order[:LENGTH_BITS]] & 1
    n = int.from_bytes(_bits_to_bytes(len_bits), "big")
    if n <= 0 or n > capacity_bytes(stego):
        raise ExtractionError("No hidden data found (or wrong password / pixel-order setting)")
    pos = order[LENGTH_BITS: LENGTH_BITS + n * 8]
    return _bits_to_bytes(flat[pos] & 1)


# ----------------------------------------------------------------- experiments
def embed_random_rate(cover: np.ndarray, rate: float, rng: np.random.Generator,
                      random_order: bool = True) -> np.ndarray:
    """Embed random bits in a fraction `rate` (0..1) of all channel values.

    Used for experiments: rate is "bits per channel value" (bpp for grayscale).
    Random bits look exactly like AES ciphertext, so this is a fair simulation.
    """
    flat = cover.reshape(-1).copy()
    k = int(round(rate * flat.size))
    if k == 0:
        return cover.copy()
    if random_order:
        pos = rng.choice(flat.size, size=k, replace=False)
    else:
        pos = np.arange(k)
    bits = rng.integers(0, 2, size=k, dtype=np.uint8)
    flat[pos] = (flat[pos] & 0xFE) | bits
    return flat.reshape(cover.shape)
