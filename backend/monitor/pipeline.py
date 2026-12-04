"""Orchestration: live Monitor and fast offline replay."""
from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2

from .config import resolve_path
from .detection.detectors import Detector, ScriptedDetector
from .diagnosis.diagnose import VlmProvider, diagnose_alert
from .domain import Frame, InterventionLevel, TelemetrySnapshot
from .evidence.buffer import EvidenceCollector, RingBuffer
from .intervention.policy import InterventionPolicy, load_gate
from .risk.engine import RiskEngine
from .sessions.store import Session, TelemetryTimeline
from .sources import FrameSource


def get_detector(session: Session, cfg: dict, weights: Optional[str] = None) -> Detector:
    """Scripted detections if the session has them; otherwise YOLO weights."""
    if (session.root / "mock_detections.jsonl").exists():
        return ScriptedDetector(session)
    if weights:
        from .detection.detectors import YoloDetector
        return YoloDetector(weights, set(cfg["classes"].keys()))
    raise RuntimeError(f"No detections for session {session.id}: provide model weights "
                       "(see docs/recording-handbook.md and monitor.training).")


def load_session_profile(session: Session):
    """The Print Risk Profile bound to a recorded session (risk_profile.json), or None."""
    p = session.root / "risk_profile.json"
    if not p.exists():
        return None
    from preprint.domain import PrintRiskProfile
    return PrintRiskProfile.from_dict(json.loads(p.read_text(encoding="utf-8")))


def run_offline(session: Session, detector: Detector, engine: RiskEngine) -> dict[str, Any]:
    """Run the risk engine over a recorded session as fast as possible."""
    tl = TelemetryTimeline(session.telemetry())
    points, alerts = [], []
    for ts, img in session.iter_frames():
        dets = detector.detect(Frame(ts, img, session.id))
        state = engine.update(ts, dets, tl.at(ts), frame_size=(img.shape[1], img.shape[0]))
        points.append({"ts": ts, "risk": state.risk, "level": state.level.value,
                       "per_class": state.per_class, "suspicions": state.suspicions, "prior": state.prior})
        alerts.extend(a.to_dict() for a in state.alerts)
    return {"points": points, "alerts": alerts, "duration_s": session.duration()}


class Monitor:
    def __init__(self, cfg: dict, source: FrameSource, detector: Detector, printer: Any,
                 level: InterventionLevel, session: Session, provider: Optional[VlmProvider] = None,
                 ablation: str = "full", risk_profile: Any = None):
        self.cfg, self.source, self.detector, self.printer = cfg, source, detector, printer
        self.session, self.provider = session, provider
        self.engine = RiskEngine.from_config(cfg, ablation, risk_profile)
        gate = load_gate(resolve_path(cfg, "reports"))
        self.policy = InterventionPolicy(level, printer, gate)
        ev = cfg["evidence"]
        self.buffer = RingBuffer(ev["ring_buffer_s"])
        self.evidence = EvidenceCollector(session, self.buffer, ev["offsets_s"])
        self.subscribers: list[asyncio.Queue] = []
        self.running = False
        self.last: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self._alert_cls: dict[str, str] = {}
        self._alert_hs: dict[str, list[str]] = {}

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.subscribers.append(q)
        return q

    def _publish(self, msg: dict[str, Any]) -> None:
        for q in list(self.subscribers):
            if q.full():
                try: q.get_nowait()
                except Exception: pass
            q.put_nowait(msg)

    def _event(self, ev: dict[str, Any]) -> None:
        self.events.append(ev)
        self.session.append_jsonl("events.jsonl", ev)
        self._publish({"type": "event", "event": ev})

    async def run(self) -> None:
        self.running = True
        sampling = self.cfg["sampling_fps"]
        last_saved = -1e9
        try:
            async for frame in self.source.frames():
                if not self.running:
                    break
                if hasattr(self.printer, "set_time"):
                    self.printer.set_time(frame.ts)
                tel = self.printer.snapshot(frame.ts) if self.printer is not None else None
                if tel is not None:
                    tdict = {**tel.to_dict(), "ts": frame.ts}
                    self.session.append_jsonl("telemetry.jsonl", tdict)
                if frame.ts - last_saved >= 1.0 / sampling - 1e-9:
                    self.session.save_frame(frame.ts, frame.image)
                    last_saved = frame.ts
                self.buffer.add(frame)
                dets = await asyncio.to_thread(self.detector.detect, frame)
                state = self.engine.update(frame.ts, dets, tel, frame_size=(frame.image.shape[1], frame.image.shape[0]))
                for a in state.alerts:
                    self._alert_cls[a.id] = a.cls
                    self._alert_hs[a.id] = list(state.prior_hotspots.get(a.cls, []))
                    self._event({"type": a.kind, **a.to_dict()})
                    self.evidence.schedule(a)
                    iv = self.policy.handle(a)
                    if iv:
                        self._event(iv)
                for info in self.evidence.tick(frame.ts):
                    await self._diagnose(info, tel)
                h, w = frame.image.shape[:2]
                thumb = frame.image if w <= 480 else cv2.resize(frame.image, (480, int(h * 480 / w)))
                ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
                vis_dets = [
                    {"cls": d.cls, "conf": round(d.conf, 3), "bbox": list(d.bbox) if d.bbox else None}
                    for d in dets if d.conf >= 0.30
                ]
                self.last = {"type": "state", **state.to_dict(), "thumb": base64.b64encode(buf.tobytes()).decode(),
                             "telemetry": tel.to_dict() if tel else None,
                             "detections": vis_dets,
                             "frame_size": [w, h],
                             "mode": self.policy.level.value}
                self._publish(self.last)
            for info in self.evidence.flush():
                await self._diagnose(info, None)
        finally:
            self.running = False
            self._publish({"type": "stopped"})

    async def _diagnose(self, info: dict[str, Any], tel: Optional[TelemetrySnapshot]) -> None:
        a = info["alert"]
        alert_dir = self.session.root / "alerts" / a["id"]
        res = await asyncio.to_thread(diagnose_alert, alert_dir, a["cls"], tel,
                                      resolve_path(self.cfg, "rulebook"), self.provider, True,
                                      self.engine.profile, self._alert_hs.get(a["id"], []))
        self._event({"type": "diagnosis", "alert_id": a["id"], "diagnosis": res})

    def stop(self) -> None:
        self.running = False
        self.source.close()
