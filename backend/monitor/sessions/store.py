"""Session package: one folder per Print Session.

session.json, video.mp4, frames/, telemetry.jsonl, labels.json, events.jsonl, alerts/, mock_detections.jsonl
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2
import numpy as np

from ..domain import TelemetrySnapshot


def frame_name(ts: float) -> str:
    ms = int(round(ts * 1000))
    return f"{ms // 1000:06d}_{ms % 1000:03d}.jpg"


def parse_frame_name(name: str) -> float:
    stem = Path(name).stem
    sec, ms = stem.split("_")
    return int(sec) + int(ms) / 1000.0


DEFAULT_LABELS: dict[str, Any] = {
    "outcome": None,  # success | quality_defect | failure
    "onset_ts": None,
    "unrecoverable_ts": None,
    "notes": "",
    "boxes": [],
}


class Session:
    def __init__(self, root: Path):
        self.root = Path(root)

    # ---- paths
    @property
    def id(self) -> str:
        return self.root.name

    @property
    def frames_dir(self) -> Path:
        return self.root / "frames"

    @classmethod
    def create(cls, sessions_dir: Path, session_id: str, meta: dict[str, Any]) -> "Session":
        root = Path(sessions_dir) / session_id
        (root / "frames").mkdir(parents=True, exist_ok=True)
        (root / "alerts").mkdir(exist_ok=True)
        s = cls(root)
        base = {"id": session_id, "printer_model": None, "filament": None, "object": None,
                "intervention_level": "shadow", "source": None, "synthetic": False,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        base.update(meta)
        s.write_json("session.json", base)
        if not (root / "labels.json").exists():
            s.write_json("labels.json", DEFAULT_LABELS)
        return s

    # ---- json helpers
    def read_json(self, name: str, default: Any = None) -> Any:
        p = self.root / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    def write_json(self, name: str, data: Any) -> None:
        (self.root / name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def append_jsonl(self, name: str, obj: dict[str, Any]) -> None:
        with (self.root / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")

    def read_jsonl(self, name: str) -> list[dict[str, Any]]:
        p = self.root / name
        if not p.exists():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    # ---- content
    @property
    def meta(self) -> dict[str, Any]:
        return self.read_json("session.json", {})

    def labels(self) -> dict[str, Any]:
        return {**DEFAULT_LABELS, **self.read_json("labels.json", {})}

    def save_labels(self, labels: dict[str, Any]) -> None:
        self.write_json("labels.json", {**DEFAULT_LABELS, **labels})

    def save_frame(self, ts: float, image: np.ndarray) -> None:
        cv2.imwrite(str(self.frames_dir / frame_name(ts)), image, [cv2.IMWRITE_JPEG_QUALITY, 85])

    def frame_names(self) -> list[str]:
        return sorted(p.name for p in self.frames_dir.glob("*.jpg"))

    def iter_frames(self) -> Iterator[tuple[float, np.ndarray]]:
        for n in self.frame_names():
            img = cv2.imread(str(self.frames_dir / n))
            if img is not None:
                yield parse_frame_name(n), img

    def telemetry(self) -> list[TelemetrySnapshot]:
        return [TelemetrySnapshot.from_dict(d) for d in self.read_jsonl("telemetry.jsonl")]

    def duration(self) -> float:
        names = self.frame_names()
        return parse_frame_name(names[-1]) if names else 0.0

    def summary(self) -> dict[str, Any]:
        m = self.meta
        lab = self.labels()
        return {**m, "outcome": lab["outcome"], "duration_s": self.duration(),
                "n_frames": len(self.frame_names())}


class TelemetryTimeline:
    """Latest-snapshot-at-or-before lookup over a session's telemetry."""

    def __init__(self, snaps: list[TelemetrySnapshot]):
        self.snaps = sorted(snaps, key=lambda s: s.ts)
        self._i = 0

    def at(self, ts: float) -> Optional[TelemetrySnapshot]:
        if not self.snaps:
            return None
        if self._i and self.snaps[self._i].ts > ts:
            self._i = 0
        while self._i + 1 < len(self.snaps) and self.snaps[self._i + 1].ts <= ts:
            self._i += 1
        return self.snaps[self._i] if self.snaps[self._i].ts <= ts else None


def list_sessions(sessions_dir: Path) -> list[Session]:
    d = Path(sessions_dir)
    if not d.exists():
        return []
    return [Session(p) for p in sorted(d.iterdir()) if (p / "session.json").exists()]
