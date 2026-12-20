"""Check input files, raster dimensions, DPI and optional exact pixel equality."""
import argparse
from pathlib import Path
import hashlib
import json

from PIL import Image

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--inputs-only", action="store_true")
    parser.add_argument("--exact", action="store_true", help="Require matching RGB pixels.")
    args = parser.parse_args()
    entries = (ROOT / "data.sha256").read_text(encoding="utf8").splitlines()
    for entry in entries:
        digest, path = entry.split("  ", 1)
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input checksum mismatch in {path}")
    print(f"Verified {len(entries)} plotting inputs.")
    if args.inputs_only:
        return
    manifest = json.loads((ROOT / "reference.json").read_text(encoding="utf8"))
    changed = []
    for name, spec in manifest.items():
        with Image.open(args.output / name) as im:
            if im.size != (spec["width"], spec["height"]):
                raise ValueError(f"Dimensions differ for {name}")
            if any(abs(x - 600) > 0.1 for x in im.info.get("dpi", (0, 0))):
                raise ValueError(f"Unexpected resolution for {name}")
            digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
            if digest != spec["rgb_sha256"]:
                changed.append(name)
    print(f"Verified dimensions and 600 dpi for {len(manifest)} figures.")
    if changed:
        print("RGB differences (check fonts, rendering libraries and data):", *changed)
        if args.exact:
            raise SystemExit(1)
    else:
        print("All RGB pixels match the manuscript.")


if __name__ == "__main__":
    main()

