"""
Vortex - Streamlit web interface.

Run with:   streamlit run app.py
"""

import io

import numpy as np
import pandas as pd
import streamlit as st

from vortex import crypto, stego
from vortex.core import hide_file, hide_text, reveal, scan
from vortex.detector import DEFAULT_MODEL_PATH, StegoDetector

st.set_page_config(page_title="Vortex", page_icon="🌀", layout="wide")


@st.cache_resource
def get_detector():
    if StegoDetector.exists(DEFAULT_MODEL_PATH):
        return StegoDetector.load(DEFAULT_MODEL_PATH)
    return None


def lsb_plane(img: np.ndarray) -> np.ndarray:
    """Show the lowest bit of every pixel as black/white (great for demos)."""
    return ((img & 1) * 255).astype(np.uint8)


def diff_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = (a != b)
    if d.ndim == 3:
        d = d.any(axis=2)
    return (d * 255).astype(np.uint8)


st.title("🌀 Vortex")
st.caption("Hide AES-256-GCM encrypted messages inside images, and detect images that hide data.")

tab_hide, tab_reveal, tab_scan, tab_about = st.tabs(
    ["🔒 Hide", "🔓 Recover", "🔍 Scan", "ℹ️ About"])

# ======================================================================== HIDE
with tab_hide:
    c1, c2 = st.columns(2)
    with c1:
        up = st.file_uploader("Cover image (PNG / BMP / any)", type=["png", "bmp", "jpg", "jpeg", "pgm", "tif", "tiff"],
                              key="cover")
        mode = st.radio("What to hide", ["Text message", "File"], horizontal=True)
        msg, fup = None, None
        if mode == "Text message":
            msg = st.text_area("Secret message", height=120)
        else:
            fup = st.file_uploader("File to hide", key="payload")
        pw = st.text_input("Password", type="password", key="pw_hide")
        rnd = st.checkbox("Random pixel order (recommended)", value=True,
                          help="Password-keyed random positions. Harder to detect and to extract without the password.")
        go = st.button("Hide", type="primary")

    if up is not None:
        cover = stego.load_image(up.getvalue())
        cap = stego.capacity_bytes(cover)
        with c1:
            st.info(f"Image {cover.shape[1]}×{cover.shape[0]} — can hold **{cap:,} bytes** "
                    f"(~{cap - crypto.overhead_bytes():,} bytes of text after encryption).")
            if up.name.lower().endswith((".jpg", ".jpeg")):
                st.warning("JPEG cover: that's fine as input, but the output will be saved as PNG. "
                           "Never re-save the stego image as JPEG - it destroys the hidden data.")
        if go:
            if not pw:
                st.error("Please enter a password.")
            elif mode == "Text message" and not msg:
                st.error("Please type a message.")
            elif mode == "File" and fup is None:
                st.error("Please choose a file.")
            else:
                try:
                    with st.spinner("Encrypting and embedding..."):
                        if mode == "Text message":
                            out, rep = hide_text(cover, msg, pw, rnd)
                        else:
                            out, rep = hide_file(cover, fup.name, fup.getvalue(), pw, rnd)
                    with c2:
                        st.success("Done! Download the stego image below (PNG).")
                        a, b = st.columns(2)
                        a.image(cover, caption="Original", width="stretch")
                        b.image(out, caption="With hidden data", width="stretch")
                        m = st.columns(4)
                        m[0].metric("Payload", f"{rep['payload_bytes']:,} B")
                        m[1].metric("Capacity used", f"{rep['used_percent']:.2f}%")
                        m[2].metric("PSNR", "∞" if np.isinf(rep['psnr_db']) else f"{rep['psnr_db']:.1f} dB")
                        m[3].metric("SSIM", f"{rep['ssim']:.5f}")
                        st.download_button("⬇️ Download stego image", stego.image_to_png_bytes(out),
                                           file_name="vortex_stego.png", mime="image/png")
                        with st.expander("Show which pixels changed"):
                            st.image(diff_map(cover, out), caption=f"White = changed "
                                     f"({rep['changed_percent']:.2f}% of values)", width="stretch")
                except stego.CapacityError as e:
                    st.error(str(e))

# ======================================================================== REVEAL
with tab_reveal:
    up2 = st.file_uploader("Stego image (PNG / BMP)", type=["png", "bmp", "pgm", "tif", "tiff"], key="stego")
    pw2 = st.text_input("Password", type="password", key="pw_reveal")
    rnd2 = st.checkbox("Random pixel order was used", value=True, key="rnd2")
    if st.button("Recover", type="primary") and up2 is not None:
        img = stego.load_image(up2.getvalue())
        try:
            p = reveal(img, pw2, rnd2)
            st.success("Message decrypted and verified (AES-GCM tag OK).")
            if p.kind == crypto.KIND_TEXT:
                st.text_area("Hidden message", p.text, height=150)
            else:
                st.write(f"Hidden file: **{p.name}** ({len(p.data):,} bytes)")
                st.download_button("⬇️ Download file", p.data, file_name=p.name or "recovered.bin")
        except stego.ExtractionError as e:
            st.error(f"❌ {e}")
        except crypto.DecryptionError as e:
            st.error(f"❌ {e}")

# ======================================================================== SCAN
with tab_scan:
    det = get_detector()
    if det is None:
        st.warning("No trained ML model found (models/detector.joblib). "
                   "Run `python scripts/train_detector.py ...` first. Statistical tests still work.")
    up3 = st.file_uploader("Image to check", type=["png", "bmp", "jpg", "jpeg", "pgm", "tif", "tiff"], key="scan")
    if up3 is not None:
        img = stego.load_image(up3.getvalue())
        with st.spinner("Analysing..."):
            r = scan(img, det)
        colour = {"LIKELY STEGO": "🔴", "SUSPICIOUS": "🟠", "LIKELY CLEAN": "🟢"}[r["verdict"]]
        st.subheader(f"{colour} {r['verdict']}  ({r['votes']}/{r['total_tests']} tests flagged)")

        m = st.columns(3)
        c = r["chi_square"]
        m[0].metric("Chi-square p-value", f"{c['score']:.3f}",
                    help="Near 1 = LSB pairs look equalised (sign of embedding). Threshold 0.5")
        m[1].metric("RS estimated rate", f"{r['rs']['estimate']*100:.1f}%",
                    help="Estimated share of pixels carrying data. Threshold 5%")
        m[2].metric("ML P(stego)", "n/a" if r["ml_probability"] is None else f"{r['ml_probability']:.3f}",
                    help="SVM on SPAM features. Threshold 0.5")

        a, b = st.columns(2)
        with a:
            st.markdown("**Chi-square p-value along the image** (sequential scan)")
            st.line_chart(pd.DataFrame({"p-value": c["curve_p"]},
                                       index=pd.Index((c["curve_x"] * 100).round(0), name="% of image")))
            if c["est_fraction"] > 0:
                st.caption(f"If data was written sequentially, it fills roughly the first "
                           f"{c['est_fraction']*100:.0f}% of the image.")
        with b:
            st.markdown("**LSB plane** (lowest bit of each pixel)")
            st.image(lsb_plane(img), width="stretch",
                     caption="Natural images show shapes here. Pure noise can mean hidden data.")
        if img.ndim == 3 and up3.name.lower().endswith((".jpg", ".jpeg")):
            st.info("Note: this is a JPEG. LSB stego does not survive JPEG, and these detectors "
                    "are designed for lossless images.")

# ======================================================================== ABOUT
with tab_about:
    st.markdown("""
### How Vortex works
1. **Encrypt** – your message is encrypted with **AES-256-GCM**. The key comes from your
   password using **scrypt** (with a random salt). GCM also adds a tag, so any change to
   the data is detected.
2. **Embed** – the encrypted bytes are written into the **least significant bit** of pixel
   values. Each value changes by at most 1, so the image looks the same.
   With *random pixel order*, a password-keyed shuffle decides which pixels are used.
3. **Detect** – the Scan tab runs three detectors:
   - **Chi-square attack** (Westfeld & Pfitzmann, 1999)
   - **RS analysis** (Fridrich, Goljan & Du, 2001)
   - **ML classifier** – SVM on SPAM features (Pevný, Bas & Fridrich, 2010)

### Important
- Always save stego images as **PNG or BMP**. JPEG destroys the hidden bits.
- Lower embedding rates are harder to detect. Hiding a short message in a big image is safest.
""")
    if (m := get_detector()) is not None and m.meta.get("test_report"):
        st.markdown("### Trained model test accuracy")
        st.table(pd.DataFrame(m.meta["test_report"]).T.rename_axis("rate (bpp)"))
