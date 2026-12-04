"""Bambu Lab local MQTT client. Requires LAN-Only + Developer Mode for write commands.

Deliberately exposes pause/resume only. There is NO stop/cancel command (ADR 0002).
EXPERIMENTAL: not verified on hardware.
"""
from __future__ import annotations

import json
import ssl
import threading
from typing import Any, Callable, Optional

from ..domain import TelemetrySnapshot


def pushall_payload() -> dict:
    return {"pushing": {"sequence_id": "0", "command": "pushall"}}


def pause_payload() -> dict:
    return {"print": {"sequence_id": "0", "command": "pause", "param": ""}}


def resume_payload() -> dict:
    return {"print": {"sequence_id": "0", "command": "resume", "param": ""}}


def merge_print_delta(state: dict, message: dict) -> dict:
    """Merge a partial report (`{"print": {...}}`) into the accumulated state."""
    delta = message.get("print")
    if isinstance(delta, dict):
        state.update(delta)
    return state


def snapshot_from_state(state: dict, ts: float = 0.0) -> TelemetrySnapshot:
    filament = None
    vt = state.get("vt_tray")
    if isinstance(vt, dict):
        filament = vt.get("tray_type")
    ams = state.get("ams")
    if not filament and isinstance(ams, dict):
        try:
            cur = state.get("tray_now")
            for unit in ams.get("ams", []):
                for tray in unit.get("tray", []):
                    if cur is None or str(tray.get("id")) == str(cur)[-1:]:
                        filament = filament or tray.get("tray_type")
        except Exception:
            pass

    def f(key):
        v = state.get(key)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    layer = state.get("layer_num")
    total = state.get("total_layer_num")
    return TelemetrySnapshot(
        ts=ts, nozzle_temper=f("nozzle_temper"), nozzle_target_temper=f("nozzle_target_temper"),
        bed_temper=f("bed_temper"), bed_target_temper=f("bed_target_temper"),
        chamber_temper=f("chamber_temper"), cooling_fan_speed=f("cooling_fan_speed"),
        layer_num=int(layer) if layer is not None else None,
        total_layer_num=int(total) if total is not None else None,
        mc_percent=f("mc_percent"), gcode_state=state.get("gcode_state"),
        subtask_name=state.get("subtask_name"), filament_type=filament,
    )


class BambuPrinter:
    def __init__(self, host: str, access_code: str, serial: str):
        self.host, self.access_code, self.serial = host, access_code, serial
        self.state: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._client = None
        self.on_update: Optional[Callable[[], None]] = None

    @property
    def report_topic(self) -> str:
        return f"device/{self.serial}/report"

    @property
    def request_topic(self) -> str:
        return f"device/{self.serial}/request"

    def connect(self) -> None:
        import paho.mqtt.client as mqtt
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        c.username_pw_set("bblp", self.access_code)
        c.tls_set(cert_reqs=ssl.CERT_NONE)
        c.tls_insecure_set(True)
        c.on_connect = lambda cl, *a: (cl.subscribe(self.report_topic), self.pushall())
        c.on_message = self._on_message
        c.connect(self.host, 8883, 60)
        c.loop_start()
        self._client = c

    def disconnect(self) -> None:
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()

    def _on_message(self, client, userdata, msg) -> None:
        try:
            data = json.loads(msg.payload)
        except Exception:
            return
        with self._lock:
            merge_print_delta(self.state, data)
        if self.on_update:
            self.on_update()

    def _publish(self, payload: dict) -> None:
        if not self._client:
            raise RuntimeError("not connected")
        self._client.publish(self.request_topic, json.dumps(payload))

    def pushall(self) -> None:
        self._publish(pushall_payload())

    def pause(self) -> None:
        self._publish(pause_payload())

    def resume(self) -> None:
        self._publish(resume_payload())

    def snapshot(self, ts: float = 0.0) -> TelemetrySnapshot:
        with self._lock:
            return snapshot_from_state(dict(self.state), ts)
