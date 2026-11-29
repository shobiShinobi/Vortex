"""
Train the ML steganalysis detector.

Each cover image gives one CLEAN sample and one STEGO sample per embedding
rate. The train/test split is done BY COVER IMAGE, so the same picture never
appears in both training and testing (this avoids fake high accuracy).

    python scripts/train_detector.py --images data/BOSSbase_1.01 --limit 2000 --size 256
    python scripts/train_detector.py --images data/demo   # quick demo
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from common import ROOT, compute_features, split_indices

from vortex.dataset import list_images
from vortex.detector import StegoDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with cover images")
    ap.add_argument("--limit", type=int, default=2000, help="max number of cover images")
    ap.add_argument("--size", type=int, default=256, help="centre crop size (0 = full image)")
    ap.add_argument("--rates", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4],
                    help="embedding rates used for training (bits per pixel)")
    ap.add_argument("--model", default="svm", choices=["svm", "rf", "gb"])
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--out", default=str(ROOT / "models" / "detector.joblib"))
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    files = list_images(args.images, args.limit)
    size = args.size or None
    F = compute_features(files, size, args.rates, True, args.jobs,
                         cache=ROOT / "cache" / f"feat_{Path(args.images).name}.npz")
    tr, te = split_indices(len(files), args.test_frac)

    def stack(idx):
        X = [F[idx, 0]]
        y = [np.zeros(len(idx))]
        for i in range(len(args.rates)):
            X.append(F[idx, i + 1])
            y.append(np.ones(len(idx)))
        # balance: repeat clean samples once per rate
        X[0] = np.repeat(X[0], len(args.rates), axis=0)
        y[0] = np.zeros(len(X[0]))
        return np.concatenate(X), np.concatenate(y)

    Xtr, ytr = stack(tr)
    print(f"Training {args.model} on {len(Xtr)} samples ({len(tr)} cover images) ...")
    det = StegoDetector().fit(Xtr, ytr, args.model, meta={
        "rates": args.rates, "size": size, "images": str(args.images),
        "test_files": [str(files[i]) for i in te]})

    print("\nTest results (held-out cover images):")
    print(f"{'rate':>6} | {'accuracy':>8} | {'AUC':>6}")
    report = {}
    clean_p = det.predict_proba_features(F[te, 0])
    for i, r in enumerate(args.rates):
        st_p = det.predict_proba_features(F[te, i + 1])
        y = np.r_[np.zeros(len(te)), np.ones(len(te))]
        p = np.r_[clean_p, st_p]
        acc = accuracy_score(y, p > 0.5)
        auc = roc_auc_score(y, p)
        report[r] = {"accuracy": acc, "auc": auc}
        print(f"{r:>6} | {acc:8.3f} | {auc:6.3f}")
    det.meta["test_report"] = report
    det.save(args.out)
    print(f"\nModel saved to {args.out}")
    Path(args.out).with_suffix(".json").write_text(json.dumps(
        {k: v for k, v in det.meta.items() if k not in ("test_files", "feature_names")}, indent=2))


if __name__ == "__main__":
    main()
