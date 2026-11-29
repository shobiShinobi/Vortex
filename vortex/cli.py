"""
Command-line interface.

    python -m vortex.cli hide   cover.png out.png --text "secret" -p mypass
    python -m vortex.cli hide   cover.png out.png --file report.pdf -p mypass
    python -m vortex.cli reveal out.png -p mypass [--save-dir recovered/]
    python -m vortex.cli scan   suspect.png [--model models/detector.joblib]
    python -m vortex.cli capacity cover.png
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

from . import crypto, stego
from .core import hide_file, hide_text, reveal, scan
from .detector import DEFAULT_MODEL_PATH, StegoDetector


def _pw(args) -> str:
    return args.password or getpass.getpass("Password: ")


def cmd_hide(args):
    cover = stego.load_image(args.cover)
    pw = _pw(args)
    if args.text is not None:
        out, rep = hide_text(cover, args.text, pw, not args.sequential)
    elif args.file:
        p = Path(args.file)
        out, rep = hide_file(cover, p.name, p.read_bytes(), pw, not args.sequential)
    else:
        sys.exit("Give --text or --file")
    if Path(args.output).suffix.lower() not in stego.LOSSLESS_EXT:
        print("WARNING: output is not a lossless format. Saving as PNG is recommended.")
    stego.save_image(out, args.output, fmt=_fmt(args.output))
    print(f"Saved: {args.output}")
    for k, v in rep.items():
        print(f"  {k:16s}: {v:.4f}" if isinstance(v, float) else f"  {k:16s}: {v}")


def _fmt(path):
    ext = Path(path).suffix.lower()
    return {".bmp": "BMP", ".pgm": "PPM", ".ppm": "PPM", ".tif": "TIFF", ".tiff": "TIFF"}.get(ext, "PNG")


def cmd_reveal(args):
    img = stego.load_image(args.image)
    try:
        payload = reveal(img, _pw(args), not args.sequential)
    except (stego.ExtractionError, crypto.DecryptionError) as e:
        sys.exit(f"Failed: {e}")
    if payload.kind == crypto.KIND_TEXT:
        print("Hidden message:\n" + payload.text)
    else:
        d = Path(args.save_dir)
        d.mkdir(parents=True, exist_ok=True)
        out = d / Path(payload.name).name
        out.write_bytes(payload.data)
        print(f"Recovered file: {out} ({len(payload.data)} bytes)")


def cmd_scan(args):
    img = stego.load_image(args.image)
    det = StegoDetector.load(args.model) if Path(args.model).exists() else None
    if det is None:
        print("(No trained ML model found - running statistical tests only.)")
    r = scan(img, det)
    c = r["chi_square"]
    print(f"Chi-square : p_start={c['p_start']:.3f}  p_full={c['p_full']:.3f}  "
          f"est. seq. length={c['est_fraction']*100:.0f}%  -> {'SUSPICIOUS' if c['suspicious'] else 'ok'}")
    print(f"RS analysis: est. rate={r['rs']['estimate']:.3f}  -> "
          f"{'SUSPICIOUS' if r['rs']['suspicious'] else 'ok'}")
    if r["ml_probability"] is not None:
        print(f"ML model   : P(stego)={r['ml_probability']:.3f}")
    print(f"VERDICT    : {r['verdict']} ({r['votes']}/{r['total_tests']} tests flagged)")


def cmd_capacity(args):
    img = stego.load_image(args.image)
    cap = stego.capacity_bytes(img)
    print(f"Image {img.shape}: can hide {cap} bytes total, "
          f"about {cap - crypto.overhead_bytes()} bytes of text after encryption overhead.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vortex", description="Vortex steganography toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("hide", help="Hide encrypted text or a file in an image")
    h.add_argument("cover")
    h.add_argument("output")
    h.add_argument("--text")
    h.add_argument("--file")
    h.add_argument("-p", "--password")
    h.add_argument("--sequential", action="store_true", help="Use sequential pixel order (weaker)")
    h.set_defaults(func=cmd_hide)

    r = sub.add_parser("reveal", help="Recover hidden data")
    r.add_argument("image")
    r.add_argument("-p", "--password")
    r.add_argument("--sequential", action="store_true")
    r.add_argument("--save-dir", default="recovered")
    r.set_defaults(func=cmd_reveal)

    s = sub.add_parser("scan", help="Check if an image hides data")
    s.add_argument("image")
    s.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    s.set_defaults(func=cmd_scan)

    c = sub.add_parser("capacity", help="Show how much data fits")
    c.add_argument("image")
    c.set_defaults(func=cmd_capacity)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
