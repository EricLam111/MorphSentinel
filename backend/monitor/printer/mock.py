"""Mock printer for replay and tests. Records pause calls; has no stop capability."""
from __future__ import annotations

from typing import Optional

from ..domain import TelemetrySnapshot
from ..sessions.store import TelemetryTimeline


class MockPrinter:
    def __init__(self, snaps: Optional[list[TelemetrySnapshot]] = None):
        self.timeline = TelemetryTimeline(snaps or [])
        self.pause_calls: list[float] = []
        self.resume_calls: list[float] = []
        self._now = 0.0

    def set_time(self, ts: float) -> None:
        self._now = ts

    def snapshot(self, ts: Optional[float] = None) -> Optional[TelemetrySnapshot]:
        return self.timeline.at(self._now if ts is None else ts)

    def pause(self) -> None:
        self.pause_calls.append(self._now)

    def resume(self) -> None:
        self.resume_calls.append(self._now)
