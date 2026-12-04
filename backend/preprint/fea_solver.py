"""Voxel-tet linear elastic FEA for in-print failure modes.

Two load cases on the same discretization (see ADR 0001 / 0004):
  * thermal  -> Thermal Peel Risk   (cooling shrink restrained by the bed; supports are NOT clamped)
  * cantilever -> Cantilever Deflection Risk (horizontal nozzle drag on the top layer; supports clamped)
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .config import preprint_cfg
from .domain import ProcessContext, VoxelModel
from .voxelizer import voxel_tets, solid_indices


@dataclass
class PrintFEAResult:
    peel_index: np.ndarray      # (V,) over solid voxels (row-major, see solid_indices)
    cant_index: np.ndarray      # (V,)
    peak_peel: float            # max over model voxels on the bed layer
    peak_cant: float            # max over model voxels
    solve_ms: float
    tet_count: int = 0


def _elasticity_unit(nu: float) -> np.ndarray:
    """Isotropic D for E = 1."""
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1.0 / (2 * (1 + nu))
    c11 = lam + 2 * mu
    return np.array([
        [c11, lam, lam, 0, 0, 0],
        [lam, c11, lam, 0, 0, 0],
        [lam, lam, c11, 0, 0, 0],
        [0, 0, 0, mu, 0, 0],
        [0, 0, 0, 0, mu, 0],
        [0, 0, 0, 0, 0, mu],
    ], dtype=np.float64)


def _b_matrices(nodes: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = nodes[tets]                                            # (M,4,3)
    J = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]], axis=2)
    detJ = np.linalg.det(J)
    vols = detJ / 6.0
    if np.any(vols <= 0):
        raise ValueError("non-positive tet volume")
    grad_ref = np.array([[-1.0, 1, 0, 0], [-1.0, 0, 1, 0], [-1.0, 0, 0, 1]])
    grad_N = np.einsum("mij,jk->mik", np.linalg.inv(J).transpose(0, 2, 1), grad_ref)  # (M,3,4)
    M = tets.shape[0]
    B = np.zeros((M, 6, 12))
    for a in range(4):
        gx, gy, gz = grad_N[:, 0, a], grad_N[:, 1, a], grad_N[:, 2, a]
        c = 3 * a
        B[:, 0, c] = gx
        B[:, 1, c + 1] = gy
        B[:, 2, c + 2] = gz
        B[:, 3, c], B[:, 3, c + 1] = gy, gx
        B[:, 4, c + 1], B[:, 4, c + 2] = gz, gy
        B[:, 5, c], B[:, 5, c + 2] = gz, gx
    return B, vols


def _voxel_mean(tet_vals: np.ndarray, tet_voxel: np.ndarray, vols: np.ndarray, V: int) -> np.ndarray:
    num = np.bincount(tet_voxel, weights=tet_vals * vols, minlength=V)
    den = np.bincount(tet_voxel, weights=vols, minlength=V)
    return num / np.maximum(den, 1e-12)


def solve_print_fea(vm: VoxelModel, ctx: ProcessContext, cfg: Optional[dict] = None) -> PrintFEAResult:
    t0 = time.perf_counter()
    cfg = cfg or preprint_cfg()
    mat = cfg["materials"][ctx.material]
    E0, nu, shrink, allow_peel = mat["E_MPa"], mat["nu"], mat["shrink_strain"], mat["allowable_peel_mpa"]
    allow_defl = cfg["allowable_deflection_mm"]
    force_n = cfg["nozzle_force_n"]
    sup_factor = cfg["support_modulus_factor"]

    nodes, tets, tet_voxel = voxel_tets(vm)
    idx = solid_indices(vm)
    V = len(idx)
    ii, jj, kk = idx[:, 0], idx[:, 1], idx[:, 2]
    is_occ = vm.occ[ii, jj, kk]
    is_brim = vm.brim[ii, jj, kk]
    is_sup = vm.support[ii, jj, kk]

    B, vols = _b_matrices(nodes, tets)
    D1 = _elasticity_unit(nu)
    E_vox = np.where(is_sup, E0 * sup_factor, E0)
    E_e = E_vox[tet_voxel]
    nN = nodes.shape[0]
    ndof = 3 * nN

    DB = np.einsum("ij,mjk->mik", D1, B)
    Ke_unit = np.einsum("mji,mjk,m->mik", B, DB, vols)
    dofs = (3 * tets[:, :, None] + np.arange(3)[None, None, :]).reshape(len(tets), 12)
    rows = np.repeat(dofs, 12, axis=1).ravel()
    cols = np.tile(dofs, (1, 12)).ravel()

    def assemble(E_elem: np.ndarray):
        return sparse.coo_matrix(((Ke_unit * E_elem[:, None, None]).ravel(), (rows, cols)),
                                 shape=(ndof, ndof)).tocsc()

    K = assemble(E_e)
    # Thermal case: supports give no restraint against shrink peel (ADR 0004) -> practically void elements
    E_th = np.where(is_sup[tet_voxel], E0 * 1e-6, E_e)
    K_th = assemble(E_th) if is_sup.any() else K

    def solve(fixed_nodes: np.ndarray, F: np.ndarray, K=K) -> np.ndarray:
        """F: (ndof, r). Returns u (ndof, r)."""
        fixed_dofs = np.concatenate([3 * fixed_nodes, 3 * fixed_nodes + 1, 3 * fixed_nodes + 2])
        free = np.ones(ndof, bool)
        free[fixed_dofs] = False
        fi = np.flatnonzero(free)
        Kff = K[fi, :][:, fi].tocsc()
        Kff = Kff + sparse.identity(Kff.shape[0], format="csc") * (Kff.diagonal().mean() * 1e-10)
        lu = splu(Kff)
        u = np.zeros_like(F)
        u[fi] = lu.solve(F[fi])
        return u

    z0 = nodes[:, 2] < 1e-9
    k0_tet = (kk[tet_voxel] == 0)
    fix_thermal_mask = k0_tet & (is_occ | is_brim)[tet_voxel]
    fix_thermal = np.unique(tets[fix_thermal_mask].ravel())
    fix_thermal = fix_thermal[z0[fix_thermal]]
    fix_cant = np.unique(tets[k0_tet].ravel())
    fix_cant = fix_cant[z0[fix_cant]]

    # ---- thermal (warping) -------------------------------------------------------------------
    eps_th = np.zeros(6)
    eps_th[:3] = -shrink
    th_active = ((is_occ | is_brim)[tet_voxel]).astype(float)           # supports do not shrink
    sig0 = (D1 @ eps_th)[None, :] * (E_e * th_active)[:, None]          # (M,6)
    fe = vols[:, None] * np.einsum("mji,mj->mi", B, sig0)               # (M,12)
    f = np.bincount(dofs.ravel(), weights=fe.ravel(), minlength=ndof)[:, None]
    u = solve(fix_thermal, f, K_th)[:, 0]
    ue = u[dofs]                                                         # (M,12)
    eps = np.einsum("mij,mj->mi", B, ue)
    sigma = (eps @ D1.T) * E_th[:, None] - sig0
    szz = np.maximum(sigma[:, 2], 0.0)
    peel_vox = _voxel_mean(szz, tet_voxel, vols, V) / allow_peel

    # ---- cantilever (part_shift / detachment) ------------------------------------------------------
    occ_k = kk[is_occ]
    top_k = occ_k.max()
    top_tet = (kk[tet_voxel] == top_k) & is_occ[tet_voxel]
    top_nodes = np.unique(tets[top_tet].ravel())
    top_nodes = top_nodes[np.isclose(nodes[top_nodes, 2], (top_k + 1) * vm.pitch_mm)]
    F = np.zeros((ndof, 2))
    F[3 * top_nodes, 0] = force_n / len(top_nodes)
    F[3 * top_nodes + 1, 1] = force_n / len(top_nodes)
    U = solve(fix_cant, F)
    cant_vox = np.zeros(V)
    szz_c = np.zeros(V)
    for r in range(2):
        ur = U[:, r]
        un = np.sqrt(ur[0::3] ** 2 + ur[1::3] ** 2 + ur[2::3] ** 2)
        tet_u = un[tets].mean(axis=1)
        cant_vox = np.maximum(cant_vox, _voxel_mean(tet_u, tet_voxel, vols, V) / allow_defl)
        eps_c = np.einsum("mij,mj->mi", B, ur[dofs])
        sig_c = (eps_c @ D1.T) * E_e[:, None]
        szz_c = np.maximum(szz_c, _voxel_mean(np.abs(sig_c[:, 2]), tet_voxel, vols, V) / allow_peel)
    cant_vox = np.maximum(cant_vox, np.where(kk == 0, szz_c, 0.0))

    peak_peel = float(peel_vox[is_occ & (kk == 0)].max()) if np.any(is_occ & (kk == 0)) else 0.0
    peak_cant = float(cant_vox[is_occ].max())
    return PrintFEAResult(
        peel_index=peel_vox.astype(np.float32),
        cant_index=cant_vox.astype(np.float32),
        peak_peel=peak_peel,
        peak_cant=peak_cant,
        solve_ms=(time.perf_counter() - t0) * 1000.0,
        tet_count=len(tets),
    )
