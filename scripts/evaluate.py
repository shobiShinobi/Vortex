"""
Run all experiments from the proposal (Goal 5) and save tables + charts.

  1. Capacity and distortion (PSNR, SSIM) vs embedding rate
  2. Detection accuracy / AUC vs embedding rate for:
        - Chi-square attack on SEQUENTIAL embedding
        - Chi-square attack on RANDOM-ORDER embedding
        - RS analysis (random order)
        - ML detector (random order) - needs a model from train_detector.py
  3. Robustness to JPEG compression (real AES-GCM message)

    python scripts/evaluate.py --images data/BOSSbase_1.01 --limit 500 --size 256
Results go to results/ (CSV files, PNG charts and results.md).
"""

import argparse
import csv
import io
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve  # noqa: E402

from common import ROOT  # noqa: E402

from vortex import core, stego  # noqa: E402
from vortex.crypto import DecryptionError  # noqa: E402
from vortex.dataset import list_images, load_gray  # noqa: E402
from vortex.detection import chi_square_attack, rs_analysis  # noqa: E402
from vortex.detector import DEFAULT_MODEL_PATH, StegoDetector  # noqa: E402
from vortex.features import extract_features  # noqa: E402
from vortex.metrics import psnr, ssim  # noqa: E402

RATES = [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
JPEG_Q = [100, 95, 90, 75, 50]


# ------------------------------------------------------------------ per image
def process_image(path, size, rates, want_ml_features):
    img = load_gray(path, size)
    seed = zlib.crc32(Path(path).name.encode())
    rng = np.random.default_rng(seed)
    out = {"clean": _scores(img, want_ml_features), "rand": {}, "seq": {}}
    for r in rates:
        s_rand = stego.embed_random_rate(img, r, rng, True)
        s_seq = stego.embed_random_rate(img, r, rng, False)
        d = _scores(s_rand, want_ml_features)
        d["psnr"] = psnr(img, s_rand)
        d["ssim"] = ssim(img, s_rand)
        out["rand"][r] = d
        out["seq"][r] = {"chi": chi_square_attack(s_seq)["score"]}
    out["clean"]["chi_seq"] = out["clean"]["chi"]
    return out


def _scores(img, want_ml):
    d = {"chi": chi_square_attack(img)["score"], "rs": rs_analysis(img)["estimate"]}
    if want_ml:
        d["feat"] = extract_features(img)
    return d


def jpeg_test(path, size, password="vortex-test"):
    img = load_gray(path, size)
    cap = stego.capacity_bytes(img)
    msg = "A" * max(1, int(cap * 0.1) - 80)      # about 10% of capacity
    st, _ = core.hide_text(img, msg, password)
    res = {"png": _try_reveal(_roundtrip(st, "PNG"), password, msg)}
    for q in JPEG_Q:
        back = _roundtrip(st, "JPEG", q)
        ber = float(np.mean((back & 1) != (st & 1)))
        res[q] = (_try_reveal(back, password, msg), ber)
    return res


def _roundtrip(arr, fmt, q=None):
    buf = io.BytesIO()
    kw = {"quality": q, "subsampling": 0} if fmt == "JPEG" else {}
    Image.fromarray(arr).save(buf, format=fmt, **kw)
    buf.seek(0)
    return np.array(Image.open(buf).convert("L"), dtype=np.uint8)


def _try_reveal(img, pw, msg):
    try:
        return core.reveal(img, pw).text == msg
    except (stego.ExtractionError, DecryptionError):
        return False


# ------------------------------------------------------------------ helpers
def acc_auc(clean_scores, stego_scores, thr):
    y = np.r_[np.zeros(len(clean_scores)), np.ones(len(stego_scores))]
    s = np.r_[clean_scores, stego_scores]
    try:
        auc = roc_auc_score(y, s)
    except ValueError:
        auc = float("nan")
    return accuracy_score(y, s > thr), auc


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    size = args.size or None

    det = StegoDetector.load(args.model) if Path(args.model).exists() else None
    if det is not None and det.meta.get("test_files"):
        # Use ONLY images the model never saw in training.
        files = [Path(f) for f in det.meta["test_files"] if Path(f).exists()][: args.limit]
        print(f"Using {len(files)} held-out test images from the trained model.")
    else:
        files = list_images(args.images, args.limit)
        print("No trained model found - ML detector will be skipped." if det is None else "")
    if not files:
        raise SystemExit("No images to evaluate")

    print(f"Running detection experiments on {len(files)} images ...")
    res = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(process_image)(str(f), size, RATES, det is not None) for f in files)

    # ---------------- 1. distortion
    n_pix = load_gray(files[0], size).size
    dist_rows = []
    for r in RATES:
        ps = [x["rand"][r]["psnr"] for x in res]
        ss = [x["rand"][r]["ssim"] for x in res]
        dist_rows.append([r, int(r * n_pix / 8), round(np.mean(ps), 2), round(np.mean(ss), 5)])
    write_csv(out / "distortion.csv", ["rate_bpp", "bytes_hidden", "psnr_db", "ssim"], dist_rows)

    # ---------------- 2. detection
    clean = {k: np.array([x["clean"][k] for x in res]) for k in ("chi", "rs")}
    ml_clean = det.predict_proba_features(np.stack([x["clean"]["feat"] for x in res])) if det else None
    det_rows = []
    curves = {"chi_seq": [], "chi_rand": [], "rs": [], "ml": []}
    roc_data = {}
    for r in RATES:
        chi_seq = np.array([x["seq"][r]["chi"] for x in res])
        chi_rand = np.array([x["rand"][r]["chi"] for x in res])
        rs_r = np.array([x["rand"][r]["rs"] for x in res])
        a1 = acc_auc(clean["chi"], chi_seq, 0.5)
        a2 = acc_auc(clean["chi"], chi_rand, 0.5)
        a3 = acc_auc(clean["rs"], rs_r, 0.05)
        row = [r, *map(lambda v: round(v, 3), (*a1, *a2, *a3))]
        curves["chi_seq"].append(a1[0]); curves["chi_rand"].append(a2[0]); curves["rs"].append(a3[0])
        if det:
            ml_st = det.predict_proba_features(np.stack([x["rand"][r]["feat"] for x in res]))
            a4 = acc_auc(ml_clean, ml_st, 0.5)
            row += [round(a4[0], 3), round(a4[1], 3)]
            curves["ml"].append(a4[0])
            roc_data[r] = (np.r_[np.zeros(len(ml_clean)), np.ones(len(ml_st))], np.r_[ml_clean, ml_st])
        det_rows.append(row)
    header = ["rate_bpp", "chi_seq_acc", "chi_seq_auc", "chi_rand_acc", "chi_rand_auc",
              "rs_acc", "rs_auc"] + (["ml_acc", "ml_auc"] if det else [])
    write_csv(out / "detection.csv", header, det_rows)

    # ---------------- 3. JPEG robustness
    jfiles = files[: min(50, len(files))]
    print(f"Running JPEG robustness test on {len(jfiles)} images ...")
    jr = Parallel(n_jobs=args.jobs)(delayed(jpeg_test)(str(f), size) for f in jfiles)
    jpeg_rows = [["PNG (lossless)", round(100 * np.mean([x["png"] for x in jr]), 1), 0.0]]
    for q in JPEG_Q:
        jpeg_rows.append([f"JPEG q={q}", round(100 * np.mean([x[q][0] for x in jr]), 1),
                          round(100 * np.mean([x[q][1] for x in jr]), 2)])
    write_csv(out / "jpeg_robustness.csv", ["format", "recovery_success_%", "lsb_bit_error_%"], jpeg_rows)

    # ---------------- charts
    _charts(out, dist_rows, curves, roc_data, jpeg_rows)
    _markdown(out, len(files), size, dist_rows, header, det_rows, jpeg_rows, det)
    print(f"\nDone. See {out / 'results.md'}")


def _charts(out, dist_rows, curves, roc_data, jpeg_rows):
    r = [x[0] for x in dist_rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(r, [x[2] for x in dist_rows], "o-"); ax[0].set_xlabel("embedding rate (bpp)")
    ax[0].set_ylabel("PSNR (dB)"); ax[0].set_title("Distortion: PSNR"); ax[0].grid(alpha=.3)
    ax[1].plot(r, [x[3] for x in dist_rows], "o-", color="tab:green"); ax[1].set_xlabel("embedding rate (bpp)")
    ax[1].set_ylabel("SSIM"); ax[1].set_title("Distortion: SSIM"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "distortion.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = {"chi_seq": "Chi-square (sequential embedding)", "chi_rand": "Chi-square (random order)",
              "rs": "RS analysis (random order)", "ml": "ML detector (random order)"}
    for k, v in curves.items():
        if v:
            ax.plot(r, v, "o-", label=labels[k])
    ax.axhline(0.5, color="gray", ls="--", lw=1, label="random guess")
    ax.set_xlabel("embedding rate (bpp)"); ax.set_ylabel("detection accuracy")
    ax.set_ylim(0.4, 1.02); ax.set_title("Detection accuracy vs embedding rate")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "detection_vs_rate.png", dpi=150); plt.close(fig)

    if roc_data:
        fig, ax = plt.subplots(figsize=(5, 5))
        for rate in [x for x in (0.05, 0.1, 0.2, 0.4) if x in roc_data]:
            y, s = roc_data[rate]
            fpr, tpr, _ = roc_curve(y, s)
            ax.plot(fpr, tpr, label=f"rate {rate} (AUC {roc_auc_score(y, s):.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
        ax.set_title("ML detector ROC"); ax.legend(fontsize=8); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / "ml_roc.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([x[0] for x in jpeg_rows], [x[1] for x in jpeg_rows], color="tab:purple")
    ax.set_ylabel("message recovered (%)"); ax.set_title("Robustness to JPEG compression")
    ax.set_ylim(0, 105); plt.setp(ax.get_xticklabels(), rotation=20)
    fig.tight_layout(); fig.savefig(out / "jpeg_robustness.png", dpi=150); plt.close(fig)


def _md_table(header, rows):
    s = "| " + " | ".join(map(str, header)) + " |\n"
    s += "|" + "---|" * len(header) + "\n"
    for r in rows:
        s += "| " + " | ".join(map(str, r)) + " |\n"
    return s


def _markdown(out, n, size, dist_rows, header, det_rows, jpeg_rows, det):
    crop = f"centre crop {size}px" if size else "full size"
    md = f"# Vortex evaluation results\n\nImages: {n} (grayscale, {crop})\n\n"
    md += "## 1. Capacity and distortion (random-order LSB)\n\n"
    md += _md_table(["rate (bpp)", "bytes hidden", "PSNR (dB)", "SSIM"], dist_rows)
    md += "\n![distortion](distortion.png)\n\n## 2. Detection vs embedding rate\n\n"
    md += "acc = accuracy on a balanced clean/stego set, auc = ROC area (0.5 = guessing).\n\n"
    md += _md_table(header, det_rows)
    md += "\n![detection](detection_vs_rate.png)\n"
    if det:
        md += "\n![roc](ml_roc.png)\n"
    md += "\n## 3. Robustness to JPEG compression (message at ~10% capacity)\n\n"
    md += _md_table(["format", "recovered %", "LSB bit errors %"], jpeg_rows)
    md += "\n![jpeg](jpeg_robustness.png)\n"
    (out / "results.md").write_text(md)


if __name__ == "__main__":
    main()
