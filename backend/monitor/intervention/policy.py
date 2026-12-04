"""Intervention policy. Pause only; the system has no stop/cancel capability (ADR 0002)."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Optional, Protocol

from ..domain import Alert, Category, InterventionLevel


class Pausable(Protocol):
    def pause(self) -> None: ...


def load_gate(reports_dir: Path) -> dict[str, Any]:
    """Return per-class gate verdicts from the newest eval report, or {}."""
    files = sorted(Path(reports_dir).glob("eval_*.json"))
    if not files:
        return {}
    try:
        rep = json.loads(files[-1].read_text(encoding="utf-8"))
        if rep.get("synthetic"):
            return {}  # synthetic results must never open the Auto-Pause Gate
        return rep.get("gate", {})
    except Exception:
        return {}


class InterventionPolicy:
    def __init__(self, level: InterventionLevel, printer: Optional[Pausable] = None,
                 gate: Optional[dict[str, Any]] = None):
        self.level = level
        self.printer = printer
        self.gate = gate or {}
        self.pending: dict[str, dict[str, Any]] = {}

    def handle(self, alert: Alert) -> Optional[dict[str, Any]]:
        if alert.category == Category.QUALITY_DEFECT or alert.kind == "quality_alert":
            return None  # Quality Defects never drive intervention
        ev: dict[str, Any] = {"alert_id": alert.id, "ts": alert.ts, "cls": alert.cls}
        if self.level == InterventionLevel.SHADOW:
            ev["type"] = "would_pause"
            return ev
        if self.level == InterventionLevel.AUTO_PAUSE:
            verdict = self.gate.get(alert.cls)
            if verdict and verdict.get("pass") and self.printer is not None:
                self.printer.pause()
                ev["type"] = "auto_paused"
                return ev
            ev["fallback_reason"] = ("no passing Auto-Pause Gate for class " + alert.cls
                                     if not (verdict and verdict.get("pass")) else "no printer")
        iid = uuid.uuid4().hex[:8]
        ev.update({"type": "pending_confirmation", "intervention_id": iid})
        self.pending[iid] = ev
        return ev

    def confirm(self, intervention_id: str) -> dict[str, Any]:
        ev = self.pending.pop(intervention_id, None)
        if ev is None:
            raise KeyError(intervention_id)
        if self.printer is None:
            return {**ev, "type": "confirm_failed", "reason": "no printer connected"}
        self.printer.pause()
        return {**ev, "type": "paused_after_confirmation"}

    def dismiss(self, intervention_id: str) -> dict[str, Any]:
        ev = self.pending.pop(intervention_id, None)
        if ev is None:
            raise KeyError(intervention_id)
        return {**ev, "type": "dismissed"}
