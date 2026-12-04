"""Train a cold-start model and export ONNX. Requires `pip install -e backend[train]` (lazy import).

    python -m monitor.training.train --data data/datasets/cls --task cls
    python -m monitor.training.train --dry-run
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..config import REPO_ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description="Train YOLO classifier/detector and export ONNX")
    ap.add_argument("--data", default=str(REPO_ROOT / "data" / "datasets" / "cls"))
    ap.add_argument("--task", choices=["cls", "detect"], default="cls",
                    help="cls: folder dataset from prepare_dataset; detect: YOLO data.yaml with boxes")
    ap.add_argument("--model", default=None, help="default yolo11n-cls.pt / yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--device", default="0", help="GPU index or 'cpu'")
    ap.add_argument("--project", default=str(REPO_ROOT / "data" / "runs"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    model_name = args.model or ("yolo11n-cls.pt" if args.task == "cls" else "yolo11n.pt")
    plan = (f"task={args.task} model={model_name} data={args.data} epochs={args.epochs} "
            f"imgsz={args.imgsz} device={args.device}")
    if args.dry_run:
        print("DRY RUN:", plan)
        print("Remember: hold-out test sessions are never part of the dataset (data/splits.json).")
        return
    from ultralytics import YOLO  # lazy
    model = YOLO(model_name)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, device=args.device,
                project=args.project, name=f"monitor_{args.task}")
    path = model.export(format="onnx")
    print(f"Exported {path}. Set detector_weights in config/user.yaml to use it.")


if __name__ == "__main__":
    main()
