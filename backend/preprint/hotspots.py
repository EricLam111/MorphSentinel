"""Cluster per-voxel risk fields into Hotspots with Critical Layer Windows."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .config import preprint_cfg
from .domain import Hotspot, ProcessContext, VoxelModel
from .voxelizer import solid_indices

KIND_CLASS = {"peel": "warping", "cantilever": "part_shift", "overhang": "spaghetti"}


def extract_hotspots(vm: VoxelModel, ctx: ProcessContext, peel: np.ndarray, cant: np.ndarray,
                     cfg: dict | None = None) -> tuple[list[Hotspot], dict[str, np.ndarray]]:
    """Returns (hotspots, clusters) where clusters maps hotspot id -> rows into solid_indices(vm)."""
    cfg = cfg or preprint_cfg()
    thr, watch = cfg["risk_threshold"], cfg["watch_threshold"]
    lh = ctx.layer_height_mm
    pitch = vm.pitch_mm
    idx = solid_indices(vm)
    V = len(idx)
    ii, jj, kk = idx[:, 0], idx[:, 1], idx[:, 2]
    row_of = -np.ones(vm.shape, dtype=np.int64)
    row_of[ii, jj, kk] = np.arange(V)
    is_occ = vm.occ[ii, jj, kk]
    total_layers = vm.total_layers(lh)
    H = vm.height_mm

    def layer_of_k(k: int) -> int:
        return vm.layer_of_z(k * pitch, lh)

    def cluster(mask_rows: np.ndarray, structure) -> list[np.ndarray]:
        grid = np.zeros(vm.shape, dtype=bool)
        grid[ii[mask_rows], jj[mask_rows], kk[mask_rows]] = True
        lab, n = ndimage.label(grid, structure=structure)
        out = []
        for c in range(1, n + 1):
            cells = np.argwhere(lab == c)
            out.append(row_of[cells[:, 0], cells[:, 1], cells[:, 2]])
        return out

    def make(kind: str, rows: np.ndarray, field: np.ndarray | None, level: str, n: int) -> tuple[Hotspot, np.ndarray]:
        cells = idx[rows]
        lo = vm.origin_mm + cells.min(axis=0) * pitch
        hi = vm.origin_mm + (cells.max(axis=0) + 1) * pitch
        if field is not None:
            peak_row = rows[int(np.argmax(field[rows]))]
            peak = float(field[peak_row])
            center = (vm.origin_mm + (idx[peak_row] + 0.5) * pitch).tolist()
        else:
            peak = float(len(rows))
            center = ((lo + hi) / 2).tolist()
        k_lo = int(cells[:, 2].min())
        if kind == "peel":
            ls, le = 1, max(1, math.ceil(0.3 * H / lh))
        elif kind == "cantilever":
            ls, le = layer_of_k(k_lo), total_layers
        else:
            ls = layer_of_k(k_lo)
            le = min(total_layers, ls + max(1, math.ceil(3 * pitch / lh)))
        le = max(le, ls)
        if kind == "overhang":
            strength = float(np.clip(len(rows) / 10.0, 0.3, 1.0))
        else:
            strength = float(np.clip(peak - 0.5, 0.0, 1.0))
        hs = Hotspot(id="", kind=kind, anomaly_class=KIND_CLASS[kind], center_mm=center,
                     bbox_mm=[*lo.tolist(), *hi.tolist()], layer_start=int(ls), layer_end=int(le),
                     peak_index=round(peak, 4), prior_strength=round(strength, 4), n_voxels=int(len(rows)),
                     level=level)
        return hs, rows

    found: list[tuple[Hotspot, np.ndarray]] = []
    bed = is_occ & (kk == 0)
    for kind, field, domain in (("peel", peel, bed), ("cantilever", cant, is_occ)):
        rows = np.flatnonzero(domain & (field >= thr))
        level = "hotspot"
        if len(rows) == 0:
            rows = np.flatnonzero(domain & (field >= watch))
            level = "watch"
        if len(rows) == 0:
            continue
        cl = cluster(rows, ndimage.generate_binary_structure(3, 2))
        cl.sort(key=lambda r: -float(field[r].max()))
        for r in cl[:3]:
            found.append(make(kind, r, field, level, len(r)))

    ov_rows = np.flatnonzero(vm.overhang[ii, jj, kk])
    if len(ov_rows):
        for r in cluster(ov_rows, np.ones((3, 3, 3), bool)):
            if len(r) >= 2:
                found.append(make("overhang", r, None, "hotspot", len(r)))

    hotspots: list[Hotspot] = []
    clusters: dict[str, np.ndarray] = {}
    for n, (hs, rows) in enumerate(found, 1):
        hs.id = f"H{n}-{hs.kind}"
        hotspots.append(hs)
        clusters[hs.id] = rows
    return hotspots, clusters
