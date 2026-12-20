"""Regenerate all manuscript figures or a group of related panels."""

from pathlib import Path
import argparse
import os
import subprocess
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "01": [1],
    "02_09_10": [2, 9, 10],
    "03_05": [3, 4, 5],
    "06_08": [6, 7, 8],
    "11_14": [11, 12, 13, 14],
    "15_17": [15, 16, 17],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, help="Script group to draw (default: all).")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "figures", help="PNG output directory."
    )
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ENSO_FIGURE_DIR=str(out), PYTHONUTF8="1", MPLBACKEND="Agg")
    for group, indices in GROUPS.items():
        if args.group and group != args.group:
            continue
        script = ROOT / "scripts" / f"fig{group}.py"
        print(f"Drawing {script.name}", flush=True)
        subprocess.run([sys.executable, str(script)], env=env, check=True)
        for number in indices:
            path = out / f"f{number}.png"
            with Image.open(path) as im:
                if any(abs(v - 600) > 0.1 for v in im.info.get("dpi", (0, 0))):
                    raise ValueError(f"Incorrect DPI for {path}")
                print(f"  {path.name}: {im.width} x {im.height}, 600 dpi", flush=True)
                im.verify()
    print("Output directory", out)


if __name__ == "__main__":
    main()
