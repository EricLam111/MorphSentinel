"""Fetch public datasets for cold-start training.

    python -m monitor.training.download_public            # clone Minds-R-Lab repo (README/links only)
    python -m monitor.training.download_public --zenodo Warping.zip No_Warping.zip   # opt-in, large

FINDING: the Minds-R-Lab GitHub repo contains only a README (images are not in the repo; follow the
links in its README). Its images are white-background crops of finished parts shot with a phone, so they
are a weak match for an in-printer camera: use them only to initialise a classifier, never for evaluation.

Zenodo 10.5281/zenodo.19200472 (PLA/ABS warping, stringing, cracking; Delta printer, fixed camera) is ~400 GB
in total. File names below came from the record listing and are NOT verified; check the record page.
Roboflow Universe datasets need your own API key; download them in YOLO format and point
`prepare_dataset --folder` at the result.
"""
from __future__ import annotations

import argparse
import subprocess
import urllib.request
from pathlib import Path

from ..config import REPO_ROOT

PUBLIC = REPO_ROOT / "data" / "public"
ZENODO_RECORD = "19200472"


def clone_minds() -> None:
    dest = PUBLIC / "minds-r-lab"
    if dest.exists():
        print(f"{dest} already exists")
        return
    PUBLIC.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Minds-R-Lab/3D-Printing-Dataset",
                    str(dest)], check=True)
    print("Cloned. Read its README.md: images are linked from there, not stored in the repo.")


def fetch_zenodo(files: list[str]) -> None:
    dest = PUBLIC / "zenodo"
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        url = f"https://zenodo.org/records/{ZENODO_RECORD}/files/{f}?download=1"
        out = dest / f
        print(f"Downloading {url} -> {out} (can be tens of GB)")
        urllib.request.urlretrieve(url, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo", nargs="*", default=None, help="opt-in: Zenodo zip names to download")
    args = ap.parse_args()
    clone_minds()
    if args.zenodo:
        fetch_zenodo(args.zenodo)
    else:
        print("Zenodo skipped (~400 GB total). Use --zenodo <file.zip> ... to fetch selected archives.")
        print("Roboflow Universe: search 'FDM failures stringing', '3D print defects'; export YOLOv8 format.")


if __name__ == "__main__":
    main()
