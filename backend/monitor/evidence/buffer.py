"""Ring buffer of recent frames + Evidence Strip capture."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..domain import Alert, Frame
from ..sessions.store import Session


class RingBuffer:
    def __init__(self, seconds: float = 60.0):
        self.seconds = seconds
        self.buf: deque[Frame] = deque()

    def add(self, frame: Frame) -> None:
        self.buf.append(frame)
        while self.buf and self.buf[0].ts < frame.ts - self.seconds - 1e-9:
            self.buf.popleft()

    def nearest(self, ts: float) -> Frame | None:
        best, bd = None, 1e9
        for f in self.buf:
            d = abs(f.ts - ts)
            if d < bd:
                best, bd = f, d
        return best


class EvidenceCollector:
    """Schedules strip captures: frames at alert_ts + offsets; finalizes once the last offset has passed."""

    def __init__(self, session: Session, buffer: RingBuffer, offsets: list[float]):
        self.session, self.buffer, self.offsets = session, buffer, offsets
        self.pending: list[Alert] = []

    def schedule(self, alert: Alert) -> None:
        self.pending.append(alert)

    def tick(self, now_ts: float) -> list[dict[str, Any]]:
        done = []
        for a in list(self.pending):
            if now_ts >= a.ts + max(self.offsets) - 1e-9:
                self.pending.remove(a)
                done.append(self._finalize(a))
        return done

    def flush(self) -> list[dict[str, Any]]:
        out = [self._finalize(a) for a in self.pending]
        self.pending.clear()
        return out

    def _finalize(self, alert: Alert) -> dict[str, Any]:
        d = self.session.root / "alerts" / alert.id
        d.mkdir(parents=True, exist_ok=True)
        files = []
        for off in self.offsets:
            f = self.buffer.nearest(alert.ts + off)
            if f is None:
                continue
            name = f"t{off:+.0f}s.jpg"
            cv2.imwrite(str(d / name), f.image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            files.append({"offset_s": off, "ts": f.ts, "file": name})
        info = {"alert": alert.to_dict(), "frames": files}
        (d / "evidence.json").write_text(__import__("json").dumps(info, indent=2), encoding="utf-8")
        return info
