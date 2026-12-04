"""End-to-end pre-print analysis: voxelize -> GNN -> conformal gate -> (FEA) -> hotspots -> visibility -> profile."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

from .archetypes import PRESETS, make_occupancy
from .config import ROOT, preprint_cfg
from .domain import PrintRiskProfile, ProcessContext, VoxelModel, hash_array
from .fea_solver import PrintFEAResult, solve_print_fea
from .hotspots import extract_hotspots
from .visibility import BedCalibration, VisibilityResult, analyze_visibility, recommend_rotation
from .voxelizer import build_voxel_model, rotate_grid, solid_indices, voxelize_mesh


class Engine:
    """Loaded surrogate: GNN ensemble + conformal gate. Absent -> FEA-only analysis."""

    def __init__(self, ensemble, gate, name: str):
        self.ensemble, self.gate, self.name = ensemble, gate, name


_ENGINE: dict[str, Optional[Engine]] = {}


def load_engine(ckpt_root: Optional[Path] = None, prefer: tuple[str, ...] = ("full", "demo")) -> Optional[Engine]:
    key = str(ckpt_root or "default")
    if key in _ENGINE:
        return _ENGINE[key]
    root = Path(ckpt_root) if ckpt_root else ROOT / preprint_cfg().get("ckpt_dir", "checkpoints")
    eng = None
    try:
        from .conformal import ConformalGate, ConformalParams
        from .gnn_ensemble import PrintGNNEnsemble
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for name in prefer:
            d = root / name
            if (d / "ensemble.pt").exists() and (d / "conformal_params.json").exists():
                eng = Engine(PrintGNNEnsemble.load(d / "ensemble.pt", dev),
                             ConformalGate(ConformalParams.load(d / "conformal_params.json")), name)
                break
    except ImportError:
        eng = None
    _ENGINE[key] = eng
    return eng


@dataclass
class AnalysisResult:
    vm: VoxelModel
    ctx: ProcessContext
    profile: PrintRiskProfile
    peel: np.ndarray
    cant: np.ndarray
    source: str                       # "gnn" | "fea"
    decision: Optional[dict]
    gnn_ms: Optional[float]
    fea_ms: Optional[float]
    visibility: VisibilityResult
    clusters: dict
    rotation_scores: dict = field(default_factory=dict)
    camera: dict = field(default_factory=dict)
    fea: Optional[PrintFEAResult] = None
    peaks: dict = field(default_factory=dict)


def _profile_id(occ_hash: str, ctx: ProcessContext, rotation: float) -> str:
    raw = occ_hash + json.dumps(ctx.to_dict(), sort_keys=True) + f"{rotation:.1f}"
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


def analyze_voxel_model(vm: VoxelModel, ctx: ProcessContext, name: str = "model", rotation_deg: float = 0.0,
                        calibration: Optional[BedCalibration] = None, force_fea: bool = False,
                        engine: Optional[Engine] = None, search_rotation: bool = True) -> AnalysisResult:
    cfg = preprint_cfg()
    decision, gnn_ms, fea_ms, fea = None, None, None, None
    use_fea = force_fea or engine is None
    peel = cant = None
    gnn_pred = None
    if engine is not None:
        gnn_pred = engine.ensemble.predict(vm, ctx)
        gnn_ms = gnn_pred.inference_ms
        dec = engine.gate.decide(gnn_pred)
        decision = dec.to_dict()
        if dec.escalate:
            use_fea = True
        else:
            peel, cant = gnn_pred.node_peel, gnn_pred.node_cant
    reasons = list(decision["reasons"]) if decision else ["no_surrogate_loaded"]
    if force_fea and "forced" not in reasons:
        reasons.append("forced_by_user")
    if use_fea:
        fea = solve_print_fea(vm, ctx)
        fea_ms = fea.solve_ms
        peel, cant = fea.peel_index, fea.cant_index
    source = "fea" if use_fea else "gnn"
    hotspots, clusters = extract_hotspots(vm, ctx, np.asarray(peel), np.asarray(cant), cfg)
    vis = analyze_visibility(vm, hotspots, clusters, calibration, 0.0) if hotspots else VisibilityResult()
    best, scores = (None, {})
    if hotspots and search_rotation:
        best, scores = recommend_rotation(vm, hotspots, clusters, calibration)
    occ_hash = hash_array(vm.occ)
    rec = None if best is None else float((rotation_deg + best) % 360.0)
    profile = PrintRiskProfile(
        id=_profile_id(occ_hash, ctx, rotation_deg), model_name=name, model_hash=occ_hash, process_context=ctx,
        rotation_deg=float(rotation_deg), escalated=use_fea, escalation_reasons=reasons if use_fea else [],
        hotspots=hotspots, rois=vis.rois, occluded=vis.occluded, recommended_rotation_deg=rec,
        total_layers=vm.total_layers(ctx.layer_height_mm), calibrated=calibration is not None, synthetic=True)
    cam = (calibration or BedCalibration.default())
    idx = solid_indices(vm)
    is_occ = vm.occ[idx[:, 0], idx[:, 1], idx[:, 2]]
    bed = is_occ & (idx[:, 2] == 0)
    peel_a, cant_a = np.asarray(peel), np.asarray(cant)
    peaks = {"peel": float(peel_a[bed].max()) if bed.any() else 0.0, "cant": float(cant_a[is_occ].max())}
    camera = {"position_mm": cam.camera_center_mm.tolist(), "target_mm": [0.0, 0.0, 30.0],
              "hfov_deg": cam.hfov_deg, "calibration": cam.to_dict()}
    return AnalysisResult(vm, ctx, profile, peel_a, cant_a, source, decision, gnn_ms, fea_ms,
                          vis, clusters, scores, camera, fea, peaks)


def analyze_mesh(mesh: trimesh.Trimesh, ctx: ProcessContext, name: str = "model", rotation_deg: float = 0.0,
                 **kw) -> AnalysisResult:
    vm = voxelize_mesh(mesh, ctx, rotation_deg)
    return analyze_voxel_model(vm, ctx, name, rotation_deg, **kw)


def occupancy_rotated(occ: np.ndarray, pitch: float, deg: float) -> np.ndarray:
    if deg % 360.0 == 0:
        return occ
    nx, ny, nz = occ.shape
    origin = np.array([-nx * pitch / 2, -ny * pitch / 2, 0.0])
    out, _ = rotate_grid(occ, origin, pitch, deg)
    return out


def analyze_occupancy(occ: np.ndarray, pitch: float, ctx: ProcessContext, name: str = "model",
                      rotation_deg: float = 0.0, **kw) -> AnalysisResult:
    vm = build_voxel_model(occupancy_rotated(occ, pitch, rotation_deg), pitch, ctx)
    return analyze_voxel_model(vm, ctx, name, rotation_deg, **kw)


def analyze_preset(preset_id: str, ctx: Optional[ProcessContext] = None, overrides: Optional[dict] = None,
                   rotation_deg: float = 0.0, **kw) -> AnalysisResult:
    pr = PRESETS[preset_id]
    occ, pitch = make_occupancy(pr["family"], {**pr["params"], **(overrides or {})})
    ctx = ctx or ProcessContext.from_dict(pr["context"])
    return analyze_occupancy(occ, pitch, ctx, preset_id, rotation_deg, **kw)
