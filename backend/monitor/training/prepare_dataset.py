"""Build an Ultralytics classification dataset (train/ and val/ class folders).

Sources:
  * Own Print Sessions: frames are labeled from labels.json timestamps
      before onset            -> normal
      [onset, unrecoverable)  -> labels["precursor_class"] (default "warping")
      >= unrecoverable        -> labels["failure_class"] (default "spaghetti")
      quality_defect sessions -> "stringing" from labels["defect_onset_ts"] (if set), else normal
    Split strictly by Print Session using data/splits.json; the test split is never included (ADR 0003).
  * Public image folders (cold start): --folder DIR --map "Warping=warping,Okay=normal,..." ; class folders
    are matched case-insensitively and unmapped folders are ignored. Public images go to train only.

    python -m monitor.training.prepare_dataset --out data/datasets/cls --folder data/public/x --map "Warping=warping"
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Optional

from ..config import REPO_ROOT, load_config, resolve_path
from ..eval.splits import load_splits
from ..sessions.store import Session

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def frame_label(ts: float, labels: dict) -> Optional[str]:
    outcome = labels.get("outcome")
    if outcome == "failure" and labels.get("onset_ts") is not None:
        onset, unrec = labels["onset_ts"], labels.get("unrecoverable_ts")
        if ts < onset:
            return "normal"
        if unrec is None or ts < unrec:
            return labels.get("precursor_class", "warping")
        return labels.get("failure_class", "spaghetti")
    if outcome == "quality_defect":
        d = labels.get("defect_onset_ts")
        return "stringing" if d is not None and ts >= d else "normal"
    if outcome == "success":
        return "normal"
    return None


def parse_map(s: str) -> dict[str, str]:
    return {k.strip().lower(): v.strip() for k, v in (p.split("=") for p in s.split(",") if p)}


def build(out: Path, folders: list[Path], mapping: dict[str, str], include_synthetic: bool = False,
          every: int = 2) -> dict[str, int]:
    cfg = load_config()
    splits = load_splits(resolve_path(cfg, "splits"))
    sessions_dir = resolve_path(cfg, "sessions")
    counts: dict[str, int] = {}
    if out.exists():
        shutil.rmtree(out)
    for part in ("train", "val"):
        for sid in splits.get(part, []):
            s = Session(sessions_dir / sid)
            if not (s.root / "session.json").exists():
                continue
            if s.meta.get("synthetic") and not include_synthetic:
                continue
            labels = s.labels()
            for i, name in enumerate(s.frame_names()):
                if i % every:
                    continue
                from ..sessions.store import parse_frame_name
                lab = frame_label(parse_frame_name(name), labels)
                if lab is None:
                    continue
                d = out / part / lab
                d.mkdir(parents=True, exist_ok=True)
                shutil.copy(s.frames_dir / name, d / f"{sid}_{name}")
                counts[f"{part}/{lab}"] = counts.get(f"{part}/{lab}", 0) + 1
    rng = random.Random(0)
    for folder in folders:
        for cls_dir in folder.iterdir():
            tgt = mapping.get(cls_dir.name.lower())
            if not cls_dir.is_dir() or tgt is None:
                continue
            files = [p for p in cls_dir.rglob("*") if p.suffix.lower() in IMG_EXT]
            rng.shuffle(files)
            d = out / "train" / tgt
            d.mkdir(parents=True, exist_ok=True)
            for p in files:
                shutil.copy(p, d / f"pub_{p.name}")
            counts[f"train/{tgt}"] = counts.get(f"train/{tgt}", 0) + len(files)
    # Ultralytics needs val/ with the same classes; if no val sessions exist, hold out public images
    # is NOT done here: the user must record val sessions (see handbook). Warn instead.
    if not (out / "val").exists():
        print("WARNING: no val data. Put recorded Print Sessions in the 'val' split of data/splits.json.")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "datasets" / "cls"))
    ap.add_argument("--folder", action="append", default=[])
    ap.add_argument("--map", default="", help='e.g. "Warping=warping,Spaghetti=spaghetti,Okay=normal"')
    ap.add_argument("--include-synthetic", action="store_true",
                    help="include SYNTHETIC sessions (pipeline smoke tests only)")
    args = ap.parse_args()
    counts = build(Path(args.out), [Path(f) for f in args.folder], parse_map(args.map), args.include_synthetic)
    for k in sorted(counts):
        print(f"{k}: {counts[k]}")


if __name__ == "__main__":
    main()
