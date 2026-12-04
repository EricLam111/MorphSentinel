"""Voxel graph construction and sample loading for the pre-print GNN."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import preprint_cfg
from .domain import ProcessContext, VoxelModel
from .voxelizer import solid_indices

NODE_DIM = 17
EDGE_DIM = 4
_DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])


@dataclass
class Graph:
    node: np.ndarray        # (V, NODE_DIM) float32
    edge: np.ndarray        # (E, EDGE_DIM) float32
    src: np.ndarray         # (E,) int64
    dst: np.ndarray         # (E,) int64
    occ: np.ndarray         # (V,) bool model voxels
    bed: np.ndarray         # (V,) bool model voxels on the bed layer
    n: int


def build_graph(vm: VoxelModel, ctx: ProcessContext) -> Graph:
    cfg = preprint_cfg()
    mat = cfg["materials"][ctx.material]
    idx = solid_indices(vm)
    V = len(idx)
    ii, jj, kk = idx[:, 0], idx[:, 1], idx[:, 2]
    p = vm.pitch_mm
    pos = vm.origin_mm[None, :] + (idx + 0.5) * p
    occ = vm.occ[ii, jj, kk]
    is_brim = vm.brim[ii, jj, kk]
    is_sup = vm.support[ii, jj, kk]
    is_ovh = vm.overhang[ii, jj, kk]

    H = max(vm.height_mm, p)
    occ_idx = idx[occ]
    ext_xy = (occ_idx[:, :2].max(axis=0) - occ_idx[:, :2].min(axis=0) + 1) * p
    L = float(max(ext_xy.max(), p))
    foot = vm.occ[:, :, 0]
    layer_area = vm.occ.sum(axis=(0, 1)).astype(float)
    contact_ratio = float(foot.sum()) / max(1.0, float(layer_area.max()))
    area_expansion = min(50.0, float(layer_area.max()) / max(1.0, float(foot.sum())))
    min_foot = max(float(ext_xy.min()), p)
    slender = H / min_foot
    beam_flex = min(25.0, (H ** 3) / max(1.0, mat["E_MPa"] * (min_foot ** 4)) * 2000.0)
    centroid = pos[occ].mean(axis=0)

    row_of = -np.ones(vm.shape, dtype=np.int64)
    row_of[ii, jj, kk] = np.arange(V)
    src_l, dst_l, dvec = [], [], []
    for d in _DIRS:
        nb = idx + d[None, :]
        ok = (nb >= 0).all(axis=1) & (nb[:, 0] < vm.shape[0]) & (nb[:, 1] < vm.shape[1]) & (nb[:, 2] < vm.shape[2])
        nbr = np.full(V, -1, dtype=np.int64)
        nbr[ok] = row_of[nb[ok, 0], nb[ok, 1], nb[ok, 2]]
        m = nbr >= 0
        src_l.append(np.flatnonzero(m))
        dst_l.append(nbr[m])
        dvec.append(np.repeat(d[None, :], int(m.sum()), axis=0))
    src = np.concatenate(src_l)
    dst = np.concatenate(dst_l)
    dv = np.concatenate(dvec).astype(np.float32)
    deg = np.bincount(dst, minlength=V).astype(np.float32)

    node = np.column_stack([
        pos[:, 0] / L, pos[:, 1] / L, pos[:, 2] / H, pos[:, 2] / 100.0,
        (kk == 0), is_brim, is_sup, is_ovh,
        np.full(V, mat["shrink_strain"] * 100.0), np.full(V, mat["E_MPa"] / 3000.0),
        np.full(V, p / 5.0), np.full(V, contact_ratio), np.full(V, slender / 10.0),
        deg / 6.0, np.linalg.norm((pos - centroid)[:, :2], axis=1) / L,
        np.full(V, area_expansion / 5.0), np.full(V, beam_flex),
    ]).astype(np.float32)
    edge = np.column_stack([dv, np.full(len(dv), p / 5.0, dtype=np.float32)]).astype(np.float32)
    return Graph(node, edge, src, dst, occ, occ & (kk == 0), V)


@dataclass
class Sample:
    vm: VoxelModel
    ctx: ProcessContext
    peel: np.ndarray
    cant: np.ndarray
    peak_peel: float
    peak_cant: float
    solve_ms: float
    family: str
    ood: bool
    graph: Graph

    @property
    def unsafe(self) -> bool:
        return max(self.peak_peel, self.peak_cant) >= preprint_cfg()["risk_threshold"]


def load_sample(path: Path) -> Sample:
    z = np.load(path, allow_pickle=False)
    ctx = ProcessContext.from_dict(json.loads(str(z["ctx"])))
    vm = VoxelModel(occ=z["occ"], pitch_mm=float(z["pitch"]), origin_mm=z["origin"],
                    brim=z["brim"], support=z["support"], overhang=z["overhang"])
    return Sample(vm, ctx, z["peel"], z["cant"], float(z["peak_peel"]), float(z["peak_cant"]),
                  float(z["solve_ms"]), str(z["family"]), bool(z["ood"]), build_graph(vm, ctx))


def load_split(data_dir: Path, split: str) -> list[Sample]:
    d = Path(data_dir) / split
    return [load_sample(p) for p in sorted(d.glob("*.npz"))]
