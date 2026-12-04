"""FastAPI app: monitor control, live WebSocket, sessions, labeling, evaluation, settings."""
from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import REPO_ROOT, load_config, resolve_path, save_user_config
from ..diagnosis.diagnose import build_provider
from ..domain import InterventionLevel
from ..eval.evaluate import evaluate
from ..pipeline import Monitor, get_detector, run_offline
from ..printer.bambu_mqtt import BambuPrinter
from ..printer.mock import MockPrinter
from ..risk.engine import ABLATIONS, RiskEngine
from ..sessions.store import Session, list_sessions
from ..sources import build_source

SAFE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class MonitorStart(BaseModel):
    source: dict[str, Any]          # {type: usb|session|video|bambu_rtsps|bambu_jpeg, ...}
    printer: dict[str, Any] = {"type": "none"}   # {type: none|mock|bambu}
    level: Optional[str] = None
    speed: Optional[float] = 1.0


class SettingsBody(BaseModel):
    intervention_level: Optional[str] = None
    vlm_provider: Optional[str] = None
    vlm_openai_model: Optional[str] = None
    vlm_qwen_model: Optional[str] = None
    printer_host: Optional[str] = None
    printer_serial: Optional[str] = None
    printer_access_code: Optional[str] = None
    camera_index: Optional[int] = None


def create_app() -> FastAPI:
    app = FastAPI(title="PrintSentinel")
    state: dict[str, Any] = {"monitor": None, "task": None, "hub": [], "printer": None}

    def cfg() -> dict:
        return load_config()

    def sessions_dir() -> Path:
        return resolve_path(cfg(), "sessions")

    def get_session(sid: str) -> Session:
        if not SAFE.match(sid):
            raise HTTPException(400, "bad session id")
        s = Session(sessions_dir() / sid)
        if not (s.root / "session.json").exists():
            raise HTTPException(404, "session not found")
        return s

    # ------------------------------------------------------------ monitor
    @app.post("/api/monitor/start")
    async def monitor_start(body: MonitorStart):
        if state["monitor"] and state["monitor"].running:
            raise HTTPException(409, "monitor already running")
        c = cfg()
        src_cfg = dict(body.source)
        replay_of: Optional[Session] = None
        if src_cfg.get("type") == "session":
            replay_of = get_session(src_cfg["session_id"])
            src_cfg["path"] = str(replay_of.root)
            src_cfg["speed"] = body.speed
        source = build_source(src_cfg, c["sampling_fps"])
        ptype = body.printer.get("type", "none")
        printer: Any = None
        if ptype == "mock" and replay_of is not None:
            printer = MockPrinter(replay_of.telemetry())
        elif ptype == "bambu":
            p = c.get("printer", {})
            bp = BambuPrinter(body.printer.get("host") or p.get("host", ""),
                              body.printer.get("access_code") or p.get("access_code", ""),
                              body.printer.get("serial") or p.get("serial", ""))
            await asyncio.to_thread(bp.connect)
            printer = bp
        level = InterventionLevel(body.level or c["intervention"]["level"])
        sid = "live_" + time.strftime("%Y%m%d_%H%M%S")
        meta = {"source": source.source_id, "intervention_level": level.value,
                "synthetic": bool(replay_of and replay_of.meta.get("synthetic")),
                "replay_of": replay_of.id if replay_of else None,
                "printer_model": (replay_of.meta.get("printer_model") if replay_of else None),
                "filament": (replay_of.meta.get("filament") if replay_of else None)}
        session = Session.create(sessions_dir(), sid, meta)
        if replay_of is not None:
            src_det = replay_of
        recording_only = False
        try:
            detector = get_detector(replay_of or session, c, c.get("detector_weights"))
        except RuntimeError as e:
            if replay_of is not None:
                raise HTTPException(409, str(e))
            from ..detection.detectors import NullDetector
            detector, recording_only = NullDetector(), True  # no model yet: record only
        mon = Monitor(c, source, detector, printer, level, session, build_provider(c))
        mon.subscribers = state["hub"]
        state["monitor"], state["printer"] = mon, printer
        state["task"] = asyncio.create_task(mon.run())
        return {"session_id": sid, "level": level.value, "recording_only": recording_only}

    @app.post("/api/monitor/stop")
    async def monitor_stop():
        mon: Optional[Monitor] = state["monitor"]
        if mon:
            mon.stop()
        return {"stopped": True}

    @app.get("/api/monitor/status")
    async def monitor_status():
        mon: Optional[Monitor] = state["monitor"]
        return {"running": bool(mon and mon.running), "session_id": mon.session.id if mon else None,
                "events": mon.events[-50:] if mon else [],
                "pending": list(mon.policy.pending.values()) if mon else []}

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        state["hub"].append(q)
        try:
            while True:
                msg = await q.get()
                await ws.send_text(json.dumps(msg))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if q in state["hub"]:
                state["hub"].remove(q)

    @app.post("/api/interventions/{iid}/{action}")
    async def intervention(iid: str, action: str):
        mon: Optional[Monitor] = state["monitor"]
        if not mon:
            raise HTTPException(404, "no monitor")
        try:
            ev = mon.policy.confirm(iid) if action == "confirm" else mon.policy.dismiss(iid) \
                if action == "dismiss" else None
        except KeyError:
            raise HTTPException(404, "unknown intervention")
        if ev is None:
            raise HTTPException(400, "action must be confirm or dismiss")
        mon._event(ev)
        return ev

    # ------------------------------------------------------------ sessions
    @app.get("/api/sessions")
    async def sessions():
        return [s.summary() for s in list_sessions(sessions_dir())]

    @app.get("/api/sessions/{sid}")
    async def session_detail(sid: str):
        s = get_session(sid)
        alerts = []
        for d in sorted((s.root / "alerts").glob("*")):
            ev = d / "evidence.json"
            if ev.exists():
                info = json.loads(ev.read_text(encoding="utf-8"))
                info["diagnosis"] = json.loads((d / "diagnosis.json").read_text(encoding="utf-8")) \
                    if (d / "diagnosis.json").exists() else None
                alerts.append(info)
        return {**s.summary(), "labels": s.labels(), "events": s.read_jsonl("events.jsonl"), "alerts": alerts}

    @app.get("/api/sessions/{sid}/frames")
    async def frames(sid: str):
        from ..sessions.store import parse_frame_name
        return [{"name": n, "ts": parse_frame_name(n)} for n in get_session(sid).frame_names()]

    @app.get("/api/sessions/{sid}/frames/{name}")
    async def frame(sid: str, name: str):
        s = get_session(sid)
        if not SAFE.match(name):
            raise HTTPException(400, "bad name")
        p = s.frames_dir / name
        if not p.exists():
            raise HTTPException(404)
        return FileResponse(p, media_type="image/jpeg")

    @app.get("/api/sessions/{sid}/alerts/{aid}/{name}")
    async def alert_file(sid: str, aid: str, name: str):
        s = get_session(sid)
        if not (SAFE.match(aid) and SAFE.match(name)):
            raise HTTPException(400, "bad name")
        p = s.root / "alerts" / aid / name
        if not p.exists():
            raise HTTPException(404)
        return FileResponse(p)

    @app.get("/api/sessions/{sid}/labels")
    async def get_labels(sid: str):
        return get_session(sid).labels()

    @app.put("/api/sessions/{sid}/labels")
    async def put_labels(sid: str, labels: dict[str, Any]):
        s = get_session(sid)
        if labels.get("outcome") not in (None, "success", "quality_defect", "failure"):
            raise HTTPException(400, "bad outcome")
        s.save_labels(labels)
        return s.labels()

    @app.get("/api/sessions/{sid}/timeline")
    async def timeline(sid: str, ablation: str = "full"):
        s = get_session(sid)
        if ablation not in ABLATIONS:
            raise HTTPException(400, "bad ablation")
        c = cfg()
        try:
            det = get_detector(s, c, c.get("detector_weights"))
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        res = await asyncio.to_thread(run_offline, s, det, RiskEngine.from_config(c, ablation))
        res["labels"] = s.labels()
        res["events"] = s.read_jsonl("events.jsonl")
        return res

    # ------------------------------------------------------------ eval
    @app.post("/api/eval/run")
    async def eval_run():
        c = cfg()
        try:
            rep = await asyncio.to_thread(evaluate, c, "test", c.get("detector_weights"))
        except (RuntimeError, FileNotFoundError) as e:
            raise HTTPException(409, str(e))
        return rep

    @app.get("/api/eval/reports")
    async def eval_reports():
        d = resolve_path(cfg(), "reports")
        files = sorted(d.glob("eval_*.json"), reverse=True) if d.exists() else []
        return [{"name": f.name, **json.loads(f.read_text(encoding="utf-8"))} for f in files[:10]]

    @app.post("/api/eval/diagnosis")
    async def eval_diag():
        from ..eval.diagnosis_eval import run
        return await asyncio.to_thread(run, cfg())

    # ------------------------------------------------------------ settings
    @app.get("/api/settings")
    async def get_settings():
        c = cfg()
        p = c.get("printer", {})
        return {"intervention_level": c["intervention"]["level"], "vlm_provider": c["vlm"]["provider"],
                "vlm_openai_model": c["vlm"]["openai_model"], "vlm_qwen_model": c["vlm"]["qwen_model"],
                "printer_host": p.get("host", ""), "printer_serial": p.get("serial", ""),
                "printer_access_code_set": bool(p.get("access_code")),
                "camera_index": c.get("camera", {}).get("index", 0)}

    @app.put("/api/settings")
    async def put_settings(b: SettingsBody):
        o: dict[str, Any] = {}
        if b.intervention_level:
            InterventionLevel(b.intervention_level)
            o.setdefault("intervention", {})["level"] = b.intervention_level
        for k, key in (("vlm_provider", "provider"), ("vlm_openai_model", "openai_model"),
                       ("vlm_qwen_model", "qwen_model")):
            v = getattr(b, k)
            if v:
                o.setdefault("vlm", {})[key] = v
        for k, key in (("printer_host", "host"), ("printer_serial", "serial"),
                       ("printer_access_code", "access_code")):
            v = getattr(b, k)
            if v is not None and v != "":
                o.setdefault("printer", {})[key] = v
        if b.camera_index is not None:
            o["camera"] = {"index": b.camera_index}
        save_user_config(o)
        return await get_settings()

    # ------------------------------------------------------------ frontend
    dist = REPO_ROOT / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
