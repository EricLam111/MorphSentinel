"""Unified MorphSentinel FastAPI server: Pre-Print Mechanics + Live Print Monitoring + WebSocket + static UI."""
from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy import ndimage

from monitor.config import REPO_ROOT, load_config, resolve_path, save_user_config
from monitor.diagnosis.diagnose import build_provider
from monitor.domain import InterventionLevel
from monitor.eval.evaluate import evaluate
from monitor.pipeline import Monitor, get_detector, load_session_profile, run_offline
from monitor.printer.bambu_mqtt import BambuPrinter
from monitor.printer.mock import MockPrinter
from monitor.risk.engine import ABLATIONS, RiskEngine
from monitor.sessions.store import Session, list_sessions
from monitor.sources import build_source
from preprint.analyze import AnalysisResult, analyze_mesh, analyze_preset, load_engine
from preprint.archetypes import PRESETS
from preprint.domain import PrintRiskProfile, ProcessContext
from preprint.ingest import infer_process_context, load_mesh
from preprint.visibility import BedCalibration
from preprint.voxelizer import solid_indices

SAFE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class MonitorStart(BaseModel):
    source: dict[str, Any]
    printer: dict[str, Any] = {"type": "none"}
    level: Optional[str] = None
    speed: Optional[float] = 1.0
    ablation: str = "full"
    risk_profile_id: Optional[str] = None
    calibration_id: Optional[str] = None


class SettingsBody(BaseModel):
    intervention_level: Optional[str] = None
    vlm_provider: Optional[str] = None
    vlm_openai_model: Optional[str] = None
    vlm_qwen_model: Optional[str] = None
    printer_host: Optional[str] = None
    printer_serial: Optional[str] = None
    printer_access_code: Optional[str] = None
    camera_index: Optional[int] = None


class CalibrationBody(BaseModel):
    corners_px: list[list[float]]
    image_size: list[int] = [1280, 720]
    bed_size_mm: Optional[list[float]] = None


def _surface_voxels_payload(res: AnalysisResult) -> dict[str, Any]:
    """Extract exposed surface voxels for fast 3D instanced rendering in Three.js."""
    vm = res.vm
    solid = vm.solid
    eroded = ndimage.binary_erosion(solid, structure=ndimage.generate_binary_structure(3, 1), border_value=False)
    surf_grid = solid & ~eroded
    idx = solid_indices(vm)
    ii, jj, kk = idx[:, 0], idx[:, 1], idx[:, 2]
    keep = surf_grid[ii, jj, kk]
    s_idx = idx[keep]
    centers = vm.origin_mm[None, :] + (s_idx + 0.5) * vm.pitch_mm
    lh = res.ctx.layer_height_mm
    layers = [vm.layer_of_z(float(k) * vm.pitch_mm, lh) for k in s_idx[:, 2]]
    return {
        "count": int(keep.sum()),
        "total_solid": int(len(idx)),
        "model_voxels": int(vm.occ.sum()),
        "pitch_mm": round(vm.pitch_mm, 3),
        "height_mm": round(vm.height_mm, 2),
        "centers": np.round(centers.ravel(), 2).tolist(),
        "peel": np.round(res.peel[keep], 3).tolist(),
        "cant": np.round(res.cant[keep], 3).tolist(),
        "overhang": vm.overhang[s_idx[:, 0], s_idx[:, 1], s_idx[:, 2]].astype(int).tolist(),
        "brim": vm.brim[s_idx[:, 0], s_idx[:, 1], s_idx[:, 2]].astype(int).tolist(),
        "support": vm.support[s_idx[:, 0], s_idx[:, 1], s_idx[:, 2]].astype(int).tolist(),
        "layer": layers,
    }


def create_app() -> FastAPI:
    app = FastAPI(title="MorphSentinel")
    state: dict[str, Any] = {
        "monitor": None,
        "task": None,
        "hub": [],
        "printer": None,
        "profiles_mem": {},  # pid -> {profile, voxels, camera, decision, peaks, timings, source}
    }

    def cfg() -> dict:
        return load_config()

    def sessions_dir() -> Path:
        return resolve_path(cfg(), "sessions")

    def profiles_dir() -> Path:
        p = resolve_path(cfg(), "profiles")
        p.mkdir(parents=True, exist_ok=True)
        return p

    def cal_path() -> Path:
        p = REPO_ROOT / "data" / "calibration.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def resolve_calibration(cal_id: Optional[str]) -> Optional[BedCalibration]:
        if cal_id == "none":
            return None
        if cal_id == "saved" and cal_path().exists():
            return BedCalibration.from_dict(json.loads(cal_path().read_text(encoding="utf-8")))
        if cal_path().exists() and cal_id in (None, "auto"):
            return BedCalibration.from_dict(json.loads(cal_path().read_text(encoding="utf-8")))
        return BedCalibration.default()

    def load_profile_by_id(pid: str) -> Optional[PrintRiskProfile]:
        if not SAFE.match(pid):
            raise HTTPException(400, "bad profile id")
        if pid in state["profiles_mem"]:
            return PrintRiskProfile.from_dict(state["profiles_mem"][pid]["profile"])
        fp = profiles_dir() / f"{pid}.json"
        if fp.exists():
            raw = json.loads(fp.read_text(encoding="utf-8"))
            return PrintRiskProfile.from_dict(raw.get("profile", raw))
        return None

    def get_session(sid: str) -> Session:
        if not SAFE.match(sid):
            raise HTTPException(400, "bad session id")
        s = Session(sessions_dir() / sid)
        if not (s.root / "session.json").exists():
            raise HTTPException(404, "session not found")
        return s

    # ------------------------------------------------------------ pre-print & calibration
    @app.get("/api/preprint/presets")
    async def preprint_presets():
        eng = load_engine()
        presets = [{"id": k, **v} for k, v in PRESETS.items()]
        return {
            "presets": presets,
            "surrogate": {
                "loaded": eng is not None,
                "checkpoint": eng.name if eng else None,
                "device": str(eng.ensemble.device) if eng else "cpu",
            },
            "bed_size_mm": cfg()["preprint"]["bed_size_mm"],
        }

    @app.post("/api/preprint/analyze")
    async def preprint_analyze(
        request: Request,
        file: Optional[UploadFile] = File(default=None),
        payload: Optional[str] = Form(default=None),
    ):
        ct = request.headers.get("content-type", "")
        if "application/json" in ct:
            body = await request.json()
        else:
            body = json.loads(payload) if payload else {}

        ctx_dict = body.get("process_context") or {}
        rotation_deg = float(body.get("rotation_deg", 0.0))
        force_fea = bool(body.get("force_fea", False))
        cal = resolve_calibration(body.get("calibration_id"))
        eng = load_engine()

        def _run() -> dict[str, Any]:
            if file is not None and file.filename:
                raw = file.file.read()
                ext = Path(file.filename).suffix.lstrip(".").lower()
                inferred = infer_process_context(raw, ext)
                merged = inferred.to_dict()
                merged.update({k: v for k, v in ctx_dict.items() if v is not None})
                ctx = ProcessContext.from_dict(merged)
                if ext in ("gcode", "gco", "g"):
                    raise HTTPException(400, "Upload a 3D mesh (.stl / .3mf); G-code alone has no volumetric mesh.")
                mesh = load_mesh(raw, ext)
                res = analyze_mesh(mesh, ctx, name=file.filename, rotation_deg=rotation_deg,
                                   calibration=cal, force_fea=force_fea, engine=eng)
            else:
                preset_id = body.get("preset_id") or "abs_warp_box"
                if preset_id not in PRESETS:
                    raise HTTPException(404, f"unknown preset {preset_id}")
                base_ctx = dict(PRESETS[preset_id]["context"])
                base_ctx.update({k: v for k, v in ctx_dict.items() if v is not None})
                ctx = ProcessContext.from_dict(base_ctx)
                res = analyze_preset(preset_id, ctx=ctx, overrides=body.get("preset_params"),
                                     rotation_deg=rotation_deg, calibration=cal, force_fea=force_fea, engine=eng)
            voxels = _surface_voxels_payload(res)
            bundle = {
                "profile": res.profile.to_dict(),
                "voxels": voxels,
                "source": res.source,
                "surrogate_loaded": eng is not None,
                "checkpoint": eng.name if eng else None,
                "decision": res.decision,
                "peaks": res.peaks,
                "timings": {"gnn_ms": res.gnn_ms, "fea_ms": res.fea_ms},
                "visible_fraction": res.visibility.visible_fraction,
                "rotation_scores": {str(int(k)): round(v, 3) for k, v in res.rotation_scores.items()},
                "camera": res.camera,
            }
            state["profiles_mem"][res.profile.id] = bundle
            return bundle

        return await asyncio.to_thread(_run)

    @app.post("/api/preprint/profiles/{pid}/save")
    async def preprint_save_profile(pid: str):
        if not SAFE.match(pid):
            raise HTTPException(400, "bad profile id")
        bundle = state["profiles_mem"].get(pid)
        if not bundle:
            raise HTTPException(404, "profile not in memory; run /api/preprint/analyze first")
        fp = profiles_dir() / f"{pid}.json"
        fp.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        return {"saved": True, "id": pid, "profile": bundle["profile"]}

    @app.get("/api/preprint/profiles")
    async def preprint_list_profiles():
        seen: dict[str, dict] = {}
        for fp in sorted(profiles_dir().glob("*.json")):
            raw = json.loads(fp.read_text(encoding="utf-8"))
            prof = raw.get("profile", raw)
            seen[prof["id"]] = prof
        for pid, b in state["profiles_mem"].items():
            seen.setdefault(pid, b["profile"])
        return list(seen.values())

    @app.get("/api/preprint/profiles/{pid}")
    async def preprint_get_profile(pid: str):
        if not SAFE.match(pid):
            raise HTTPException(400, "bad profile id")
        if pid in state["profiles_mem"]:
            return state["profiles_mem"][pid]
        fp = profiles_dir() / f"{pid}.json"
        if fp.exists():
            return json.loads(fp.read_text(encoding="utf-8"))
        raise HTTPException(404, "profile not found")

    @app.get("/api/preprint/benchmark")
    async def preprint_benchmark():
        rep_dir = resolve_path(cfg(), "reports")
        for candidate in (rep_dir / "preprint_benchmark.json", rep_dir / "demo" / "preprint_benchmark.json"):
            if candidate.exists():
                return json.loads(candidate.read_text(encoding="utf-8"))
        return None

    @app.get("/api/calibration")
    async def get_calibration():
        if cal_path().exists():
            return {"mode": "saved", "calibration": json.loads(cal_path().read_text(encoding="utf-8"))}
        return {"mode": "default", "calibration": BedCalibration.default().to_dict()}

    @app.post("/api/calibration")
    async def post_calibration(body: CalibrationBody):
        if len(body.corners_px) != 4:
            raise HTTPException(400, "provide 4 bed corners [front-left, front-right, back-right, back-left]")
        try:
            cal = BedCalibration.from_corners(
                body.corners_px, tuple(body.image_size), body.bed_size_mm, synthetic=False
            )
        except ValueError as e:
            raise HTTPException(400, str(e))
        cal_path().write_text(json.dumps(cal.to_dict(), indent=2), encoding="utf-8")
        return {"mode": "saved", "calibration": cal.to_dict()}

    @app.delete("/api/calibration")
    async def delete_calibration():
        if cal_path().exists():
            cal_path().unlink()
        return {"mode": "default", "calibration": BedCalibration.default().to_dict()}

    # ------------------------------------------------------------ monitor
    @app.post("/api/monitor/start")
    async def monitor_start(body: MonitorStart):
        if state["monitor"] and state["monitor"].running:
            raise HTTPException(409, "monitor already running")
        if body.ablation not in ABLATIONS:
            raise HTTPException(400, "bad ablation")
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

        prof: Optional[PrintRiskProfile] = None
        if body.risk_profile_id:
            prof = load_profile_by_id(body.risk_profile_id)
            if prof is None:
                raise HTTPException(404, f"risk profile {body.risk_profile_id} not found")
        elif replay_of is not None:
            prof = load_session_profile(replay_of)
        if body.calibration_id == "none" and prof is not None:
            prof = PrintRiskProfile.from_dict({**prof.to_dict(), "rois": {}, "calibrated": False})

        level = InterventionLevel(body.level or c["intervention"]["level"])
        sid = "live_" + time.strftime("%Y%m%d_%H%M%S")
        meta = {
            "source": source.source_id,
            "intervention_level": level.value,
            "ablation": body.ablation,
            "risk_profile_id": prof.id if prof else None,
            "synthetic": bool(replay_of and replay_of.meta.get("synthetic")),
            "replay_of": replay_of.id if replay_of else None,
            "printer_model": (replay_of.meta.get("printer_model") if replay_of else None),
            "filament": (replay_of.meta.get("filament") if replay_of else None),
            "preset_id": (replay_of.meta.get("preset_id") if replay_of else None),
        }
        session = Session.create(sessions_dir(), sid, meta)
        if prof is not None:
            (session.root / "risk_profile.json").write_text(json.dumps(prof.to_dict(), indent=2), encoding="utf-8")

        recording_only = False
        try:
            detector = get_detector(replay_of or session, c, c.get("detector_weights"))
        except RuntimeError as e:
            if replay_of is not None:
                raise HTTPException(409, str(e))
            from monitor.detection.detectors import NullDetector
            detector, recording_only = NullDetector(), True

        mon = Monitor(c, source, detector, printer, level, session, build_provider(c),
                      ablation=body.ablation, risk_profile=prof)
        mon.subscribers = state["hub"]
        state["monitor"], state["printer"] = mon, printer
        state["task"] = asyncio.create_task(mon.run())
        return {
            "session_id": sid,
            "level": level.value,
            "ablation": body.ablation,
            "risk_profile_id": prof.id if prof else None,
            "recording_only": recording_only,
        }

    @app.post("/api/monitor/stop")
    async def monitor_stop():
        mon: Optional[Monitor] = state["monitor"]
        if mon:
            mon.stop()
        return {"stopped": True}

    @app.get("/api/monitor/status")
    async def monitor_status():
        mon: Optional[Monitor] = state["monitor"]
        prof = mon.engine.profile.to_dict() if (mon and mon.engine.profile) else None
        return {
            "running": bool(mon and mon.running),
            "session_id": mon.session.id if mon else None,
            "ablation": mon.engine.ablation if mon else None,
            "risk_profile": prof,
            "events": mon.events[-50:] if mon else [],
            "pending": list(mon.policy.pending.values()) if mon else [],
        }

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
        out = []
        for s in list_sessions(sessions_dir()):
            sm = s.summary()
            sm["has_profile"] = (s.root / "risk_profile.json").exists()
            sm["scenario"] = s.meta.get("scenario")
            sm["preset_id"] = s.meta.get("preset_id")
            out.append(sm)
        return out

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
        prof = load_session_profile(s)
        return {
            **s.summary(),
            "labels": s.labels(),
            "events": s.read_jsonl("events.jsonl"),
            "alerts": alerts,
            "risk_profile": prof.to_dict() if prof else None,
        }

    @app.get("/api/sessions/{sid}/risk_profile")
    async def session_risk_profile(sid: str):
        s = get_session(sid)
        prof = load_session_profile(s)
        if prof is None:
            return {"profile": None, "voxels": None}
        if prof.id in state["profiles_mem"]:
            return state["profiles_mem"][prof.id]
        preset_id = s.meta.get("preset_id")
        if preset_id and preset_id in PRESETS:
            def _load_vox():
                res = analyze_preset(preset_id, ctx=prof.process_context, rotation_deg=prof.rotation_deg,
                                     calibration=BedCalibration.default(), force_fea=True, search_rotation=False)
                return _surface_voxels_payload(res)
            vox = await asyncio.to_thread(_load_vox)
            return {"profile": prof.to_dict(), "voxels": vox}
        return {"profile": prof.to_dict(), "voxels": None}

    @app.get("/api/sessions/{sid}/frames")
    async def frames(sid: str):
        from monitor.sessions.store import parse_frame_name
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
        prof = load_session_profile(s)
        res = await asyncio.to_thread(run_offline, s, det, RiskEngine.from_config(c, ablation, prof))
        res["labels"] = s.labels()
        res["events"] = s.read_jsonl("events.jsonl")
        res["risk_profile"] = prof.to_dict() if prof else None
        return res

    # ------------------------------------------------------------ eval & settings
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
        from monitor.eval.diagnosis_eval import run
        return await asyncio.to_thread(run, cfg())

    @app.get("/api/settings")
    async def get_settings():
        c = cfg()
        p = c.get("printer", {})
        return {
            "intervention_level": c["intervention"]["level"],
            "vlm_provider": c["vlm"]["provider"],
            "vlm_openai_model": c["vlm"]["openai_model"],
            "vlm_qwen_model": c["vlm"]["qwen_model"],
            "printer_host": p.get("host", ""),
            "printer_serial": p.get("serial", ""),
            "printer_access_code_set": bool(p.get("access_code")),
            "camera_index": c.get("camera", {}).get("index", 0),
        }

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

    dist = REPO_ROOT / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
