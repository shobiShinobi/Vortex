"""
Build a SMALL demo dataset from the sample photos that ship with scikit-image.

Use this only to test that the pipeline runs. For the real results in your
report, use BOSSbase 1.01 (see README). The demo images are few and some were
JPEG-compressed in the past, so numbers will differ from BOSSbase.

    python scripts/make_demo_dataset.py --out data/demo --size 128
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import data
from skimage.color import rgb2gray

NAMES = ["astronaut", "camera", "coffee", "chelsea", "rocket", "coins", "moon", "grass",
         "gravel", "brick", "cell", "hubble_deep_field", "immunohistochemistry", "retina",
         "clock"]


def to_gray_u8(a):
    if a.ndim == 3:
        a = (rgb2gray(a[..., :3]) * 255).round()
    return a.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--stride", type=int, default=None, help="default = size (no overlap, avoids train/test leakage)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stride = args.stride or args.size
    n = 0
    for name in NAMES:
        try:
            img = to_gray_u8(getattr(data, name)())
        except Exception as e:  # some images need a download
            print(f"skip {name}: {e}")
            continue
        h, w = img.shape
        for y in range(0, h - args.size + 1, stride):
            for x in range(0, w - args.size + 1, stride):
                patch = img[y:y + args.size, x:x + args.size]
                if patch.std() < 3:      # skip flat areas (no texture)
                    continue
                Image.fromarray(patch).save(out / f"{name}_{y}_{x}.png")
                n += 1
    print(f"Saved {n} patches to {out}")


if __name__ == "__main__":
    main()
