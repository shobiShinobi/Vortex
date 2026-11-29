"""
High-level API that joins the layers together:

    message -> AES-256-GCM encrypt -> LSB embed -> stego image
    stego image -> LSB extract -> AES-256-GCM decrypt -> message
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import crypto, stego
from .detection import chi_square_attack, rs_analysis
from .metrics import changed_fraction, psnr, ssim


def _order_pw(password: str, random_order: bool) -> Optional[str]:
    return password if random_order else None


def hide_text(cover: np.ndarray, message: str, password: str, random_order: bool = True):
    blob = crypto.encrypt_text(message, password)
    out = stego.embed(cover, blob, _order_pw(password, random_order))
    return out, _report(cover, out, len(blob))


def hide_file(cover: np.ndarray, name: str, data: bytes, password: str, random_order: bool = True):
    blob = crypto.encrypt_file(name, data, password)
    out = stego.embed(cover, blob, _order_pw(password, random_order))
    return out, _report(cover, out, len(blob))


def reveal(img: np.ndarray, password: str, random_order: bool = True) -> crypto.Payload:
    """Extract and decrypt. Raises ExtractionError / DecryptionError on failure."""
    blob = stego.extract(img, _order_pw(password, random_order))
    return crypto.decrypt_payload(blob, password)


def _report(cover, out, n_bytes) -> dict:
    cap = stego.capacity_bytes(cover)
    return {
        "payload_bytes": n_bytes,
        "capacity_bytes": cap,
        "used_percent": 100.0 * (n_bytes + 4) / max(1, cap + 4),
        "psnr_db": psnr(cover, out),
        "ssim": ssim(cover, out),
        "changed_percent": 100.0 * changed_fraction(cover, out),
    }


def scan(img: np.ndarray, detector=None) -> dict:
    """Run every available detector on an image."""
    chi = chi_square_attack(img)
    rs = rs_analysis(img)
    res = {"chi_square": chi, "rs": rs, "ml_probability": None}
    if detector is not None:
        res["ml_probability"] = detector.predict_image(img)

    votes = [chi["suspicious"], rs["suspicious"]]
    if res["ml_probability"] is not None:
        votes.append(res["ml_probability"] > 0.5)
    res["votes"] = int(sum(votes))
    res["total_tests"] = len(votes)
    res["verdict"] = "LIKELY STEGO" if res["votes"] * 2 > len(votes) else (
        "SUSPICIOUS" if res["votes"] > 0 else "LIKELY CLEAN")
    return res
