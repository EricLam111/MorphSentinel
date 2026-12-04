"""Detectors: YOLO (lazy import) and a scripted detector for synthetic demos."""
from __future__ import annotations

import bisect
from pathlib import Path
from typing import Protocol

from ..domain import Detection, Frame
from ..sessions.store import Session


class Detector(Protocol):
    def detect(self, frame: Frame) -> list[Detection]: ...


class NullDetector:
    """Recording-only mode: no model yet, so no detections (and no alerts)."""

    def detect(self, frame: Frame) -> list[Detection]:
        return []


class YoloDetector:
    """Wraps an Ultralytics model (.pt or .onnx). Classification models yield one Detection per class
    (bbox=None); detection models yield boxes. Requires `pip install -e backend[train]`."""

    def __init__(self, weights: str, classes: set[str], imgsz: int = 640, conf: float = 0.05):
        from ultralytics import YOLO  # lazy: heavy optional dependency
        self.model = YOLO(weights)
        self.classes, self.imgsz, self.conf = classes, imgsz, conf

    def detect(self, frame: Frame) -> list[Detection]:
        res = self.model.predict(frame.image, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        names = res.names
        out: list[Detection] = []
        if getattr(res, "probs", None) is not None:
            for i, p in enumerate(res.probs.data.tolist()):
                if names[i] in self.classes:
                    out.append(Detection(names[i], float(p), None))
        elif getattr(res, "boxes", None) is not None:
            h, w = frame.image.shape[:2]
            for b in res.boxes:
                name = names[int(b.cls)]
                if name in self.classes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    out.append(Detection(name, float(b.conf), (x1 / w, y1 / h, x2 / w, y2 / h)))
        return out


class ScriptedDetector:
    """Reads `mock_detections.jsonl` (ts, detections[{cls, conf}]) from a session; nearest earlier ts."""

    def __init__(self, session: Session):
        rows = session.read_jsonl("mock_detections.jsonl")
        self.ts = [r["ts"] for r in rows]
        self.rows = rows

    def detect(self, frame: Frame) -> list[Detection]:
        if not self.ts:
            return []
        i = bisect.bisect_right(self.ts, frame.ts + 1e-6) - 1
        if i < 0:
            return []
        return [Detection(d["cls"], d["conf"], tuple(d["bbox"]) if d.get("bbox") else None)
                for d in self.rows[i]["detections"]]
