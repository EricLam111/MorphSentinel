"""Generate paired 3D-projected SYNTHETIC Print Sessions (pair_*) bound to real PrintRiskProfiles.

Covers the four validation scenarios:
  1. subtle_hotspot_warp     : early low-confidence corner lift inside Hotspot window + ROI
  2. occluded_unrotated      : warp at back occluded corner (0 deg) -> precursor hidden until failure
     occluded_rotated        : same model rotated to recommended_rotation_deg -> precursor visible early
  3. background_glare_success: clean print with sporadic glare reflections outside ROI -> FAPH stays 0
  4. dirty_bed_safe_cube     : geometrically safe model (0 hotspots) warping from bed contamination -> baseline recall intact
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from monitor.config import load_config, resolve_path
from monitor.detection.detectors import ScriptedDetector
from monitor.domain import Frame
from monitor.eval.splits import write_splits
from monitor.evidence.buffer import EvidenceCollector, RingBuffer
from monitor.risk.engine import RiskEngine
from monitor.sessions.store import Session, TelemetryTimeline
from preprint.analyze import AnalysisResult, analyze_preset, load_engine
from preprint.visibility import BedCalibration
from preprint.voxelizer import solid_indices

W, H = 640, 360
FPS = 2.0


def _make_cal() -> BedCalibration:
    d = BedCalibration.default()
    scale_x, scale_y = W / d.image_size[0], H / d.image_size[1]
    corners = d.corners_px * np.array([scale_x, scale_y])
    return BedCalibration((W, H), d.bed_size_mm, d.hfov_deg, d.rvec, d.tvec, corners, synthetic=True)


def _bed_poly(cal: BedCalibration) -> np.ndarray:
    bx, by = cal.bed_size_mm[0] / 2.0, cal.bed_size_mm[1] / 2.0
    pts = np.array([[-bx, -by, 0], [bx, -by, 0], [bx, by, 0], [-bx, by, 0]], dtype=np.float64)
    return np.round(cal.project(pts)).astype(np.int32)


def _precompute_voxel_proj(res: AnalysisResult, cal: BedCalibration) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Project model voxels once (back-to-front sorted) for fast frame rendering."""
    vm = res.vm
    idx = solid_indices(vm)
    occ = vm.occ[idx[:, 0], idx[:, 1], idx[:, 2]]
    idx = idx[occ]
    centers = vm.origin_mm[None, :] + (idx + 0.5) * vm.pitch_mm
    cam = cal.camera_center_mm
    dist = np.linalg.norm(centers - cam[None, :], axis=1)
    order = np.argsort(-dist)  # painter's order: far -> near
    centers = centers[order]
    layers = np.array([vm.layer_of_z(z, res.ctx.layer_height_mm) for z in centers[:, 2]], dtype=np.int32)
    px = np.round(cal.project(centers)).astype(np.int32)
    rad = max(2, int(round(vm.pitch_mm * 1.9)))
    return px, layers, centers[:, 2], rad


def _render_frame(bed_px: np.ndarray, vox_px: np.ndarray, vox_layer: np.ndarray, vox_z: np.ndarray, rad: int,
                  cur_layer: int, roi: Optional[list[float]], lift_frac: float, spaghetti: bool,
                  glare_box: Optional[list[float]], rng: np.random.Generator) -> np.ndarray:
    img = np.full((H, W, 3), 26, dtype=np.uint8)
    cv2.fillPoly(img, [bed_px], (58, 62, 68))
    cv2.polylines(img, [bed_px], True, (110, 120, 132), 2, cv2.LINE_AA)

    mask = vox_layer <= cur_layer
    pts = vox_px[mask]
    zs = vox_z[mask]
    if len(pts):
        zmax = max(float(zs.max()), 1.0)
        for (u, v), z in zip(pts[::2], zs[::2]):  # stride 2 keeps 640x360 crisp & fast
            if 0 <= u < W and 0 <= v < H:
                shade = int(130 + 95 * (z / zmax))
                cv2.circle(img, (int(u), int(v)), rad, (shade // 2, int(shade * 0.78), shade), -1)

    if roi is not None and lift_frac > 0:
        u1, v1, u2, v2 = int(roi[0] * W), int(roi[1] * H), int(roi[2] * W), int(roi[3] * H)
        lift_px = max(2, int(lift_frac * 18))
        tri = np.array([[u1, v2], [u2, v2], [u1, v2 - lift_px]], dtype=np.int32)
        cv2.fillPoly(img, [tri], (30, 90, 235))

    if spaghetti:
        r = np.random.default_rng(int(cur_layer * 17 + 3))
        cx, cy = W // 2, int(H * 0.52)
        for _ in range(36):
            p1 = (cx + int(r.integers(-90, 90)), cy + int(r.integers(-55, 45)))
            p2 = (p1[0] + int(r.integers(-35, 35)), p1[1] + int(r.integers(-30, 30)))
            cv2.line(img, p1, p2, (20, 150, 255), 1, cv2.LINE_AA)

    if glare_box is not None:
        u1, v1, u2, v2 = int(glare_box[0] * W), int(glare_box[1] * H), int(glare_box[2] * W), int(glare_box[3] * H)
        overlay = img.copy()
        cv2.rectangle(overlay, (u1, v1), (u2, v2), (215, 225, 235), -1)
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    return img


def _telemetry(ts: float, D: float, cur_layer: int, total_layers: int, material: str, bed_drop: bool = False) -> dict:
    bed_target = 100 if material == "ABS" else (80 if material == "PETG" else 60)
    noz_target = {"ABS": 260, "PETG": 245, "PLA": 220, "ASA": 260}[material]
    bed = bed_target + float(0.4 * np.sin(ts / 15.0))
    if bed_drop and ts >= 0.18 * D:
        bed -= min(12.0, (ts - 0.18 * D) / 6.0)
    return {
        "ts": ts,
        "nozzle_temper": round(noz_target + float(0.6 * np.sin(ts / 7.0)), 2),
        "nozzle_target_temper": noz_target,
        "bed_temper": round(bed, 2),
        "bed_target_temper": bed_target,
        "chamber_temper": 27.0 if material in ("ABS", "ASA") else 30.0,
        "cooling_fan_speed": 25 if material in ("ABS", "ASA") else 100,
        "layer_num": cur_layer,
        "total_layer_num": total_layers,
        "mc_percent": round(min(100.0, ts / D * 100.0), 1),
        "gcode_state": "RUNNING",
        "subtask_name": "paired_print",
        "filament_type": material,
    }


def _pick_hotspot_roi(res: AnalysisResult, want_occluded: Optional[bool] = None) -> tuple[list[float], Optional[str]]:
    for h in res.profile.hotspots:
        occ = res.profile.occluded.get(h.id, False)
        roi = res.profile.rois.get(h.id)
        if roi and (want_occluded is None or occ == want_occluded):
            cx, cy = 0.5 * (roi[0] + roi[2]), 0.5 * (roi[1] + roi[3])
            w, hgt = max(0.06, 0.6 * (roi[2] - roi[0])), max(0.06, 0.6 * (roi[3] - roi[1]))
            return [round(cx - w / 2, 4), round(cy - hgt / 2, 4), round(cx + w / 2, 4), round(cy + hgt / 2, 4)], h.id
    return [0.44, 0.58, 0.56, 0.70], None


# (session_id, split, scenario, preset_id, use_recommended_rot, duration_s, seed)
PAIR_SPECS = [
    # Scenario 1: subtle early hotspot warp (3 test, 1 train, 1 val)
    ("pair_01", "train", "subtle_hotspot_warp", "abs_warp_box", True, 220, 201),
    ("pair_02", "val",   "subtle_hotspot_warp", "abs_warp_box", True, 230, 202),
    ("pair_03", "test",  "subtle_hotspot_warp", "abs_warp_box", True, 220, 203),
    ("pair_04", "test",  "subtle_hotspot_warp", "abs_warp_box", True, 240, 204),
    ("pair_05", "test",  "subtle_hotspot_warp", "ood_staircase", True, 230, 205),
    # Scenario 2a & 2b: occluded back corner (0 deg) vs rotated to recommended angle
    ("pair_06", "train", "occluded_unrotated",  "abs_warp_box", False, 220, 206),
    ("pair_07", "test",  "occluded_unrotated",  "abs_warp_box", False, 220, 207),
    ("pair_08", "test",  "occluded_rotated",    "abs_warp_box", True,  220, 208),
    # Scenario 3: success prints with sporadic out-of-ROI glare reflections
    ("pair_09", "train", "background_glare_success", "abs_warp_box", True, 200, 209),
    ("pair_10", "val",   "background_glare_success", "overhang_arch", False, 200, 210),
    ("pair_11", "test",  "background_glare_success", "abs_warp_box", True, 210, 211),
    ("pair_12", "test",  "background_glare_success", "overhang_arch", False, 200, 212),
    # Scenario 4: geometrically safe model (0 hotspots) failing due to dirty bed
    ("pair_13", "train", "dirty_bed_safe_cube", "safe_bracket", False, 200, 213),
    ("pair_14", "test",  "dirty_bed_safe_cube", "safe_bracket", False, 210, 214),
    ("pair_15", "test",  "dirty_bed_safe_cube", "safe_bracket", False, 200, 215),
]


def generate_paired(cfg: Optional[dict] = None) -> dict:
    cfg = cfg or load_config()
    sessions_dir = resolve_path(cfg, "sessions")
    sessions_dir.mkdir(parents=True, exist_ok=True)
    cal = _make_cal()
    bed_px = _bed_poly(cal)
    eng = load_engine()

    # Cache preset analyses so we don't re-solve identical geometry+rotation pairs
    analysis_cache: dict[tuple[str, float], AnalysisResult] = {}

    def get_analysis(preset_id: str, use_rec: bool) -> AnalysisResult:
        base = analysis_cache.get((preset_id, 0.0))
        if base is None:
            base = analyze_preset(preset_id, rotation_deg=0.0, calibration=cal, engine=eng, force_fea=(eng is None))
            analysis_cache[(preset_id, 0.0)] = base
        if not use_rec or not base.profile.recommended_rotation_deg:
            return base
        rot = float(base.profile.recommended_rotation_deg)
        if (preset_id, rot) not in analysis_cache:
            analysis_cache[(preset_id, rot)] = analyze_preset(
                preset_id, rotation_deg=rot, calibration=cal, engine=eng, force_fea=(eng is None)
            )
        return analysis_cache[(preset_id, rot)]

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for sid, split, scenario, preset_id, use_rec, D, seed in PAIR_SPECS:
        splits[split].append(sid)
        root = sessions_dir / sid
        if root.exists():
            shutil.rmtree(root)
        rng = np.random.default_rng(seed)
        res = get_analysis(preset_id, use_rec)
        prof = res.profile
        mat = res.ctx.material
        total_layers = max(60, prof.total_layers)
        vox_px, vox_layer, vox_z, rad = _precompute_voxel_proj(res, cal)

        is_fail = scenario != "background_glare_success"
        # Place onset inside the peel hotspot window (~layer 18-28)
        onset = round(0.14 * D, 1)
        unrec = round(0.68 * D, 1)

        if scenario == "occluded_unrotated":
            defect_box, hid = _pick_hotspot_roi(res, want_occluded=True)
        elif scenario in ("subtle_hotspot_warp", "occluded_rotated"):
            defect_box, hid = _pick_hotspot_roi(res, want_occluded=False)
        else:
            defect_box, hid = [0.43, 0.58, 0.55, 0.70], None

        s = Session.create(sessions_dir, sid, {
            "printer_model": "SYNTHETIC_PAIRED",
            "filament": mat,
            "object": preset_id,
            "preset_id": preset_id,
            "rotation_deg": prof.rotation_deg,
            "scenario": scenario,
            "risk_profile_id": prof.id,
            "hotspot_target": hid,
            "source": "synthetic_paired",
            "synthetic": True,
        })
        (s.root / "risk_profile.json").write_text(json.dumps(prof.to_dict(), indent=2), encoding="utf-8")
        (s.root / "calibration.json").write_text(json.dumps(cal.to_dict(), indent=2), encoding="utf-8")

        labels: dict = {"outcome": "failure" if is_fail else "success", "notes": f"SYNTHETIC paired ({scenario})"}
        if is_fail:
            labels.update({"onset_ts": onset, "unrecoverable_ts": unrec})
        s.save_labels(labels)

        n = int(D * FPS)
        glare_starts = [int(x) for x in rng.integers(15, n - 25, 4)]
        glare_windows = {g + j for g in glare_starts for j in range(5)}
        glare_roi = [0.05, 0.08, 0.16, 0.22]  # upper-left background away from bed center

        for i in range(n):
            ts = i / FPS
            cur_layer = min(total_layers, max(1, int(ts / D * total_layers) + 1))
            dets = [{"cls": c, "conf": float(np.clip(rng.normal(0.05, 0.03), 0.0, 0.22))}
                    for c in ("warping", "part_shift", "spaghetti", "detachment", "stringing")]

            lift_frac = 0.0
            spag = False
            gbox = glare_roi if (scenario == "background_glare_success" and i in glare_windows) else None

            if scenario in ("subtle_hotspot_warp", "occluded_rotated") and ts >= onset:
                subtle_end = onset + 48.0
                if ts < subtle_end:
                    # Subtle early corner lift: conf ~0.41-0.47 (below 0.50 baseline, above 0.38 prior-boosted)
                    conf = float(np.clip(rng.normal(0.435, 0.022), 0.39, 0.485))
                    lift_frac = 0.25 + 0.25 * (ts - onset) / 48.0
                else:
                    prog = min(1.0, (ts - subtle_end) / max(1.0, unrec - subtle_end))
                    conf = float(np.clip(0.55 + 0.30 * prog + rng.normal(0, 0.04), 0.51, 0.92))
                    lift_frac = 0.5 + 0.5 * prog
                dets[0] = {"cls": "warping", "conf": conf, "bbox": defect_box}
                if ts >= unrec + 6.0:
                    spag = True
                    dets[2] = {"cls": "spaghetti", "conf": float(np.clip(rng.normal(0.84, 0.05), 0.65, 0.96)),
                               "bbox": [0.35, 0.35, 0.65, 0.70]}

            elif scenario == "occluded_unrotated" and ts >= onset:
                # Warping happens behind the front wall: camera cannot see the corner lift!
                if ts < unrec + 3.0:
                    conf = float(np.clip(rng.normal(0.11, 0.03), 0.02, 0.20))
                    dets[0] = {"cls": "warping", "conf": conf, "bbox": defect_box}
                else:
                    # Only after the part detaches and spaghetti spills above the wall does camera see failure
                    spag = True
                    dets[2] = {"cls": "spaghetti", "conf": float(np.clip(rng.normal(0.85, 0.05), 0.70, 0.96)),
                               "bbox": [0.35, 0.35, 0.65, 0.70]}
                    dets[3] = {"cls": "detachment", "conf": float(np.clip(rng.normal(0.78, 0.06), 0.60, 0.94)),
                               "bbox": [0.35, 0.40, 0.65, 0.75]}

            elif scenario == "background_glare_success":
                if gbox is not None:
                    # 5-frame glare reflection at ~0.44 outside any Hotspot ROI
                    dets[0] = {"cls": "warping", "conf": float(np.clip(rng.normal(0.44, 0.02), 0.40, 0.48)),
                               "bbox": gbox}
                elif rng.random() < 0.015:
                    # Single-frame spike
                    dets[0] = {"cls": "warping", "conf": float(rng.uniform(0.62, 0.82)), "bbox": glare_roi}

            elif scenario == "dirty_bed_safe_cube" and ts >= onset:
                # Non-geometric contamination warp on a 0-hotspot safe part: visible at normal >0.55 conf
                prog = min(1.0, (ts - onset) / max(1.0, unrec - onset))
                lift_frac = 0.35 + 0.65 * prog
                conf = float(np.clip(0.58 + 0.28 * prog + rng.normal(0, 0.04), 0.52, 0.92))
                dets[0] = {"cls": "warping", "conf": conf, "bbox": defect_box}
                if ts >= unrec + 5.0:
                    spag = True
                    dets[3] = {"cls": "detachment", "conf": 0.82, "bbox": defect_box}

            img = _render_frame(bed_px, vox_px, vox_layer, vox_z, rad, cur_layer,
                                defect_box if lift_frac > 0 else None, lift_frac, spag, gbox, rng)
            s.save_frame(ts, img)
            s.append_jsonl("mock_detections.jsonl", {"ts": ts, "detections": dets})
            if i % 4 == 0:
                s.append_jsonl("telemetry.jsonl", _telemetry(
                    ts, D, cur_layer, total_layers, mat, bed_drop=(scenario == "dirty_bed_safe_cube")
                ))

        # Pre-populate Evidence Strip on first alert in failure sessions so Replay UI can inspect immediately
        if is_fail:
            eng_r = RiskEngine.from_config(cfg, "full", prof)
            det_s, tl = ScriptedDetector(s), TelemetryTimeline(s.telemetry())
            buf = RingBuffer(max(cfg["evidence"]["ring_buffer_s"], 60))
            coll = EvidenceCollector(s, buf, cfg["evidence"]["offsets_s"])
            first = None
            for ts, frame_img in s.iter_frames():
                f = Frame(ts, frame_img, sid)
                buf.add(f)
                st = eng_r.update(ts, det_s.detect(f), tl.at(ts), frame_size=(W, H))
                if first is None and st.alerts:
                    first = st.alerts[0]
                    coll.schedule(first)
                coll.tick(ts)
            coll.flush()

    splits_out = write_splits(resolve_path(cfg, "splits"), splits["train"], splits["val"], splits["test"])
    print(f"Generated {len(PAIR_SPECS)} paired SYNTHETIC sessions; held-out test = {splits_out['test']}")
    return splits_out


def main() -> None:
    generate_paired(load_config())


if __name__ == "__main__":
    main()
