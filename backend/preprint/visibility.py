"""Bed Calibration, occlusion (Occlusion Zone) analysis and Hotspot ROI projection."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from scipy import ndimage

from .config import preprint_cfg
from .domain import Hotspot, VoxelModel
from .voxelizer import solid_indices, rotate_grid as _rotate_grid


def _intrinsics(w: int, h: int, hfov_deg: float) -> np.ndarray:
    f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])


def _bed_corners_mm(bed_size_mm) -> np.ndarray:
    bx, by = bed_size_mm[0] / 2.0, bed_size_mm[1] / 2.0
    # front-left, front-right, back-right, back-left ; z = 0 ; camera sits on the -y side
    return np.array([[-bx, -by, 0], [bx, -by, 0], [bx, by, 0], [-bx, by, 0]], dtype=np.float64)


@dataclass
class BedCalibration:
    image_size: tuple[int, int]
    bed_size_mm: tuple[float, float]
    hfov_deg: float
    rvec: np.ndarray
    tvec: np.ndarray
    corners_px: np.ndarray            # (4,2) clicked / synthetic bed corners
    synthetic: bool = False

    @property
    def K(self) -> np.ndarray:
        return _intrinsics(self.image_size[0], self.image_size[1], self.hfov_deg)

    @property
    def camera_center_mm(self) -> np.ndarray:
        R, _ = cv2.Rodrigues(self.rvec)
        return (-R.T @ self.tvec.reshape(3, 1)).ravel()

    def project(self, pts_mm: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 3)
        px, _ = cv2.projectPoints(pts, self.rvec, self.tvec, self.K, None)
        return px.reshape(-1, 2)

    @classmethod
    def from_corners(cls, corners_px, image_size, bed_size_mm=None, hfov_deg=None, synthetic=False) -> "BedCalibration":
        cfg = preprint_cfg()
        bed = tuple(bed_size_mm or cfg["bed_size_mm"])
        hfov = float(hfov_deg or cfg["camera"]["hfov_deg"])
        cp = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
        K = _intrinsics(image_size[0], image_size[1], hfov)
        ok, rvec, tvec = cv2.solvePnP(_bed_corners_mm(bed), cp, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            raise ValueError("bed calibration failed: could not solve camera pose from the four corners")
        return cls(tuple(image_size), bed, hfov, rvec.reshape(3), tvec.reshape(3), cp, synthetic)

    @classmethod
    def default(cls) -> "BedCalibration":
        """Synthetic camera in front of the bed at bed level, looking toward +y."""
        cfg = preprint_cfg()
        w, h = cfg["camera"]["image_size"]
        pos = np.array(cfg["camera"]["position_mm"], dtype=np.float64)
        target = np.array([0.0, 0.0, 30.0])
        f = target - pos
        f /= np.linalg.norm(f)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(f, right)
        R = np.stack([right, down, f])
        rvec, _ = cv2.Rodrigues(R)
        tvec = -R @ pos
        bed = tuple(cfg["bed_size_mm"])
        K = _intrinsics(w, h, cfg["camera"]["hfov_deg"])
        corners, _ = cv2.projectPoints(_bed_corners_mm(bed), rvec, tvec, K, None)
        return cls((w, h), bed, float(cfg["camera"]["hfov_deg"]), rvec.reshape(3), tvec.reshape(3),
                   corners.reshape(4, 2), synthetic=True)

    def to_dict(self) -> dict:
        return {"image_size": list(self.image_size), "bed_size_mm": list(self.bed_size_mm),
                "hfov_deg": self.hfov_deg, "rvec": self.rvec.tolist(), "tvec": self.tvec.tolist(),
                "corners_px": self.corners_px.tolist(), "synthetic": self.synthetic}

    @classmethod
    def from_dict(cls, d: dict) -> "BedCalibration":
        return cls(tuple(d["image_size"]), tuple(d["bed_size_mm"]), float(d["hfov_deg"]),
                   np.array(d["rvec"], dtype=np.float64), np.array(d["tvec"], dtype=np.float64),
                   np.array(d["corners_px"], dtype=np.float64), bool(d.get("synthetic", False)))


@dataclass
class VisibilityResult:
    visible_fraction: dict[str, float] = field(default_factory=dict)
    occluded: dict[str, bool] = field(default_factory=dict)
    rois: dict[str, Optional[list[float]]] = field(default_factory=dict)


def _rot_pts(pts: np.ndarray, deg: float) -> np.ndarray:
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    out = pts.copy()
    out[:, 0] = c * pts[:, 0] - s * pts[:, 1]
    out[:, 1] = s * pts[:, 0] + c * pts[:, 1]
    return out


def _visible_fraction(solid: np.ndarray, origin: np.ndarray, pitch: float, cam: np.ndarray,
                      targets: np.ndarray, ignore: np.ndarray) -> float:
    """Fraction of target points seen from `cam`; ray sampled every half voxel (equivalent to a voxel DDA)."""
    nx, ny, nz = solid.shape
    seen = 0
    for T in targets:
        d = T - cam
        L = float(np.linalg.norm(d))
        n = max(2, int(math.ceil(L / (0.5 * pitch))))
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        pts = cam[None, :] + t * d[None, :]
        keep = (L * (1 - t[:, 0])) > 2.0 * pitch           # ignore the last two voxels before the target
        pts = pts[keep]
        idx = np.floor((pts - origin[None, :]) / pitch).astype(int)
        inb = (idx[:, 0] >= 0) & (idx[:, 0] < nx) & (idx[:, 1] >= 0) & (idx[:, 1] < ny) & \
              (idx[:, 2] >= 0) & (idx[:, 2] < nz)
        idx = idx[inb]
        if len(idx) == 0:
            seen += 1
            continue
        hit = solid[idx[:, 0], idx[:, 1], idx[:, 2]] & ~ignore[idx[:, 0], idx[:, 1], idx[:, 2]]
        seen += 0 if hit.any() else 1
    return seen / max(1, len(targets))


def _ignore_mask(shape, origin, pitch, cluster_pts: np.ndarray) -> np.ndarray:
    g = np.zeros(shape, dtype=bool)
    idx = np.floor((cluster_pts - origin[None, :]) / pitch).astype(int)
    ok = (idx[:, 0] >= 0) & (idx[:, 0] < shape[0]) & (idx[:, 1] >= 0) & (idx[:, 1] < shape[1]) & \
         (idx[:, 2] >= 0) & (idx[:, 2] < shape[2])
    idx = idx[ok]
    g[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return ndimage.binary_dilation(g, structure=np.ones((3, 3, 3), bool))


def _cluster_points(vm: VoxelModel, rows: np.ndarray, max_pts: int = 24) -> np.ndarray:
    idx = solid_indices(vm)[rows]
    pts = vm.origin_mm[None, :] + (idx + 0.5) * vm.pitch_mm
    if len(pts) > max_pts:
        pts = pts[np.linspace(0, len(pts) - 1, max_pts).astype(int)]
    return pts


def analyze_visibility(vm: VoxelModel, hotspots: list[Hotspot], clusters: dict[str, np.ndarray],
                       cal: Optional[BedCalibration], extra_rotation_deg: float = 0.0,
                       occluded_below: float = 0.3) -> VisibilityResult:
    """Occlusion and ROI for the model rotated by extra_rotation_deg relative to its placed pose."""
    res = VisibilityResult()
    cam_cal = cal or BedCalibration.default()
    cam = cam_cal.camera_center_mm
    solid, origin = _rotate_grid(vm.solid, vm.origin_mm, vm.pitch_mm, extra_rotation_deg)
    for h in hotspots:
        rows = clusters[h.id]
        pts_all = _rot_pts(_cluster_points(vm, rows, 10_000), extra_rotation_deg)
        pts = pts_all[np.linspace(0, len(pts_all) - 1, min(24, len(pts_all))).astype(int)]
        ign = _ignore_mask(solid.shape, origin, vm.pitch_mm, pts_all)
        frac = _visible_fraction(solid, origin, vm.pitch_mm, cam, pts, ign)
        res.visible_fraction[h.id] = round(frac, 4)
        res.occluded[h.id] = frac < occluded_below
        if cal is None:
            res.rois[h.id] = None
            continue
        half = vm.pitch_mm / 2.0
        offs = np.array([[sx, sy, sz] for sx in (-half, half) for sy in (-half, half) for sz in (-half, half)])
        corners = (pts_all[:, None, :] + offs[None, :, :]).reshape(-1, 3)
        px = cal.project(corners)
        w, hgt = cal.image_size
        u0, v0 = px.min(axis=0)
        u1, v1 = px.max(axis=0)
        pad_u, pad_v = 0.1 * (u1 - u0), 0.1 * (v1 - v0)
        roi = [(u0 - pad_u) / w, (v0 - pad_v) / hgt, (u1 + pad_u) / w, (v1 + pad_v) / hgt]
        res.rois[h.id] = [float(np.clip(x, 0.0, 1.0)) for x in roi]
    return res


def recommend_rotation(vm: VoxelModel, hotspots: list[Hotspot], clusters: dict[str, np.ndarray],
                       cal: Optional[BedCalibration], step_deg: Optional[float] = None
                       ) -> tuple[float, dict[float, float]]:
    """Best extra rotation (deg, 0..345) maximizing sum(prior_strength * visible fraction)."""
    step = float(step_deg or preprint_cfg()["rotation_step_deg"])
    scores: dict[float, float] = {}
    for deg in np.arange(0.0, 360.0, step):
        r = analyze_visibility(vm, hotspots, clusters, cal, float(deg))
        scores[float(deg)] = float(sum(h.prior_strength * r.visible_fraction[h.id] for h in hotspots))
    best = max(scores.values())
    cands = [d for d, s in scores.items() if s >= best - 1e-9]
    best_deg = min(cands, key=lambda d: min(d, 360.0 - d))
    return best_deg, scores

