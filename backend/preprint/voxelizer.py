"""Adaptive bounded voxelization, brim / support / overhang masks and tetrahedral discretization."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import trimesh
from scipy import ndimage

from .config import preprint_cfg
from .domain import ProcessContext, VoxelModel


def rotate_z(mesh: trimesh.Trimesh, rotation_deg: float) -> trimesh.Trimesh:
    m = mesh.copy()
    if rotation_deg % 360.0:
        c = m.bounds.mean(axis=0)
        T = trimesh.transformations.rotation_matrix(math.radians(rotation_deg), [0, 0, 1], point=c)
        m.apply_transform(T)
    return m


def _occupancy_at_pitch(mesh: trimesh.Trimesh, pitch: float) -> np.ndarray:
    vg = trimesh.voxel.creation.voxelize(mesh, pitch=pitch).fill()
    occ = np.asarray(vg.matrix, dtype=bool)
    nz = np.argwhere(occ)
    if len(nz) == 0:
        return occ
    lo, hi = nz.min(axis=0), nz.max(axis=0) + 1
    return occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]


def mesh_to_occupancy(mesh: trimesh.Trimesh, budget: Optional[tuple[int, int]] = None) -> tuple[np.ndarray, float]:
    """Binary-search the pitch so that the filled voxel count lands inside the budget."""
    lo_n, hi_n = budget or tuple(preprint_cfg()["voxel_budget"])
    ext = float(np.max(mesh.extents))
    p_lo, p_hi = ext / 400.0, ext / 3.0   # fine ... coarse
    best = None
    for _ in range(14):
        p = math.sqrt(p_lo * p_hi)
        occ = _occupancy_at_pitch(mesh, p)
        n = int(occ.sum())
        best = (occ, p, n)
        if lo_n <= n <= hi_n:
            return occ, p
        if n > hi_n:
            p_lo = p        # too many voxels -> coarser
        else:
            p_hi = p
    assert best is not None
    return best[0], best[1]


def build_voxel_model(occ: np.ndarray, pitch_mm: float, ctx: ProcessContext) -> VoxelModel:
    """Place an occupancy grid on the bed and derive brim / support / overhang masks."""
    occ = np.asarray(occ, dtype=bool)
    nz = np.argwhere(occ)
    lo, hi = nz.min(axis=0), nz.max(axis=0) + 1
    occ = occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

    margin = 0
    if ctx.brim_enabled:
        margin = int(math.ceil(ctx.brim_width_mm / pitch_mm))
        occ = np.pad(occ, ((margin, margin), (margin, margin), (0, 0)))
    nx, ny, nzz = occ.shape

    # 45-degree voxel rule: a voxel is supported if any of the 3x3 voxels directly beneath is solid.
    below = np.zeros_like(occ)
    below[:, :, 1:] = ndimage.binary_dilation(occ[:, :, :-1], structure=np.ones((3, 3, 1), bool))
    overhang = occ & ~below
    overhang[:, :, 0] = False

    brim = np.zeros_like(occ)
    if ctx.brim_enabled:
        foot = occ[:, :, 0]
        dist = ndimage.distance_transform_edt(~foot)
        ring = (dist <= max(1, margin)) & ~foot
        brim[:, :, 0] = ring

    support = np.zeros_like(occ)
    if ctx.supports_enabled and overhang.any():
        for i, j, k in np.argwhere(overhang):
            kk = k - 1
            while kk >= 0 and not occ[i, j, kk]:
                support[i, j, kk] = True
                kk -= 1
        overhang = np.zeros_like(overhang)

    origin = np.array([-nx * pitch_mm / 2.0, -ny * pitch_mm / 2.0, 0.0])
    return VoxelModel(occ=occ, pitch_mm=float(pitch_mm), origin_mm=origin,
                      brim=brim, support=support, overhang=overhang)


def voxelize_mesh(mesh: trimesh.Trimesh, ctx: ProcessContext, rotation_deg: float = 0.0,
                  budget: Optional[tuple[int, int]] = None) -> VoxelModel:
    m = rotate_z(mesh, rotation_deg)
    m.apply_translation([-m.bounds.mean(axis=0)[0], -m.bounds.mean(axis=0)[1], -m.bounds[0][2]])
    occ, pitch = mesh_to_occupancy(m, budget)
    return build_voxel_model(occ, pitch, ctx)


def solid_indices(vm: VoxelModel) -> np.ndarray:
    """(V,3) integer indices of all solid voxels in row-major order (matches VoxelModel.centers_mm)."""
    return np.argwhere(vm.solid)


# ---- tetrahedral discretization ------------------------------------------------------------

_CORNER_OFFSETS = np.array([[(c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)], dtype=np.int64)
_KUHN_PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
_KUHN_TETS = np.array([[0, 1 << a, (1 << a) | (1 << b), 7] for a, b, _ in _KUHN_PERMS], dtype=np.int64)


def voxel_tets(vm: VoxelModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kuhn 6-tet split of every solid voxel.

    Returns nodes (N,3) in mm, tets (M,4) with positive volume, tet_voxel (M,) -> row in solid_indices.
    """
    idx = solid_indices(vm)
    V = len(idx)
    nx, ny, nz = vm.shape
    corners = idx[:, None, :] + _CORNER_OFFSETS[None, :, :]                   # (V,8,3)
    key = (corners[..., 0] * (ny + 1) + corners[..., 1]) * (nz + 1) + corners[..., 2]
    uniq, inv = np.unique(key.ravel(), return_inverse=True)
    corner_node = inv.reshape(V, 8)
    ck = uniq
    ck_k = ck % (nz + 1)
    ck_j = (ck // (nz + 1)) % (ny + 1)
    ck_i = ck // ((nz + 1) * (ny + 1))
    nodes = vm.origin_mm[None, :] + np.stack([ck_i, ck_j, ck_k], axis=1) * vm.pitch_mm

    tets = corner_node[:, _KUHN_TETS].reshape(V * 6, 4)
    tet_voxel = np.repeat(np.arange(V), 6)
    p = nodes[tets]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) / 6.0
    neg = vol < 0
    tets[neg, 2], tets[neg, 3] = tets[neg, 3].copy(), tets[neg, 2].copy()
    p = nodes[tets]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) / 6.0
    assert np.all(vol > 0), "non-positive tet volume after orientation fix"
    return nodes, tets.astype(np.int64), tet_voxel


def rotate_grid(solid: np.ndarray, origin: np.ndarray, pitch: float, deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample a voxel grid rotated by `deg` about the vertical axis through the origin."""
    if deg % 360.0 == 0:
        return solid, origin
    nx, ny, nz = solid.shape
    corners = np.array([[origin[0], origin[1]], [origin[0] + nx * pitch, origin[1]],
                        [origin[0], origin[1] + ny * pitch], [origin[0] + nx * pitch, origin[1] + ny * pitch]])
    R = float(np.max(np.linalg.norm(corners, axis=1)))
    N = int(math.ceil(2 * R / pitch)) + 2
    new_origin = np.array([-N * pitch / 2.0, -N * pitch / 2.0, origin[2]])
    gx, gy, gz = np.meshgrid(np.arange(N), np.arange(N), np.arange(nz), indexing="ij")
    cx = new_origin[0] + (gx + 0.5) * pitch
    cy = new_origin[1] + (gy + 0.5) * pitch
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    sx = c * cx + s * cy         # inverse rotation
    sy = -s * cx + c * cy
    ix = np.floor((sx - origin[0]) / pitch).astype(int)
    iy = np.floor((sy - origin[1]) / pitch).astype(int)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    out = np.zeros((N, N, nz), dtype=bool)
    out[inside] = solid[ix[inside], iy[inside], gz[inside]]
    return out, new_origin



