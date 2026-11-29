"""Run with:  pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vortex import core, crypto, stego  # noqa: E402
from vortex.detection import chi_square_attack, rs_analysis  # noqa: E402
from vortex.features import FEATURE_NAMES, extract_features  # noqa: E402


@pytest.fixture
def gray():
    from skimage import data
    return data.camera()


@pytest.fixture
def rgb():
    from skimage import data
    return data.astronaut()


# ---------------------------------------------------------------- crypto
def test_encrypt_decrypt_roundtrip():
    blob = crypto.encrypt(b"hello", "pw")
    assert crypto.decrypt(blob, "pw") == b"hello"


def test_wrong_password_fails():
    blob = crypto.encrypt(b"hello", "pw")
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt(blob, "wrong")


def test_tamper_detected():
    blob = bytearray(crypto.encrypt(b"hello world", "pw"))
    blob[-5] ^= 1
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt(bytes(blob), "pw")


def test_same_message_gives_different_ciphertext():
    assert crypto.encrypt(b"x", "pw") != crypto.encrypt(b"x", "pw")   # random salt + nonce


# ---------------------------------------------------------------- stego
@pytest.mark.parametrize("random_order", [True, False])
def test_text_roundtrip(rgb, random_order):
    out, rep = core.hide_text(rgb, "secret message ✓", "pw", random_order)
    assert core.reveal(out, "pw", random_order).text == "secret message ✓"
    assert rep["psnr_db"] > 50
    assert np.max(np.abs(out.astype(int) - rgb.astype(int))) <= 1


def test_file_roundtrip_gray(gray):
    data = bytes(range(256)) * 20
    out, _ = core.hide_file(gray, "a.bin", data, "pw")
    p = core.reveal(out, "pw")
    assert p.kind == crypto.KIND_FILE and p.name == "a.bin" and p.data == data


def test_png_save_load_keeps_data(rgb, tmp_path):
    out, _ = core.hide_text(rgb, "persist", "pw")
    f = tmp_path / "s.png"
    stego.save_image(out, f)
    assert core.reveal(stego.load_image(f), "pw").text == "persist"


def test_capacity_error(gray):
    small = gray[:16, :16]
    with pytest.raises(stego.CapacityError):
        core.hide_text(small, "x" * 1000, "pw")


def test_wrong_password_on_image(rgb):
    out, _ = core.hide_text(rgb, "hi", "pw")
    with pytest.raises((stego.ExtractionError, crypto.DecryptionError)):
        core.reveal(out, "nope")


def test_clean_image_has_nothing(rgb):
    with pytest.raises((stego.ExtractionError, crypto.DecryptionError)):
        core.reveal(rgb, "pw", random_order=False)


# ---------------------------------------------------------------- detection
def test_chi_square_flags_full_sequential(gray):
    rng = np.random.default_rng(0)
    assert not chi_square_attack(gray)["suspicious"]
    s = stego.embed_random_rate(gray, 1.0, rng, random_order=False)
    assert chi_square_attack(s)["suspicious"]


def test_rs_estimate_tracks_rate(rgb):
    rng = np.random.default_rng(0)
    assert rs_analysis(rgb)["estimate"] < 0.05
    for r in (0.2, 0.5):
        est = rs_analysis(stego.embed_random_rate(rgb, r, rng))["estimate"]
        assert abs(est - r) < 0.1


def test_feature_length(gray, rgb):
    assert extract_features(gray).shape == (len(FEATURE_NAMES),)
    assert extract_features(rgb).shape == (len(FEATURE_NAMES),)
