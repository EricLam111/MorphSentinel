"""Procedural Print Model families (in-distribution training families + out-of-distribution shapes).

Geometry is built directly as voxel occupancy on a grid whose pitch is chosen so the voxel count lands in
the configured budget. Features thinner than one voxel are widened to one voxel.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from .config import preprint_cfg
from .domain import ProcessContext, MATERIALS

ID_FAMILIES = ("l_bracket", "thin_box", "tower", "arch_bridge", "plate")
OOD_FAMILIES = ("ring", "torus", "staircase", "mushroom", "t_shape", "capsule", "ood_thin_box", "ood_tower")
ALL_FAMILIES = ID_FAMILIES + OOD_FAMILIES


def _grid(lx: float, ly: float, lz: float, p: float):
    nx, ny, nz = max(1, round(lx / p)), max(1, round(ly / p)), max(1, round(lz / p))
    x = (np.arange(nx) + 0.5) * p - nx * p / 2
    y = (np.arange(ny) + 0.5) * p - ny * p / 2
    z = (np.arange(nz) + 0.5) * p
    return x[:, None, None], y[None, :, None], z[None, None, :], (nx, ny, nz)


def _box(X, Y, Z, x0, x1, y0, y1, z0, z1):
    return (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1) & (Z >= z0) & (Z <= z1)


def _gen_plate(pr: dict, p: float) -> np.ndarray:
    X, Y, Z, sh = _grid(pr["L"], pr["W"], pr["T"], p)
    return np.broadcast_to(np.ones(1, bool), sh).copy()


def _gen_tower(pr: dict, p: float) -> np.ndarray:
    X, Y, Z, sh = _grid(pr["a"], pr["b"], pr["H"], p)
    return np.broadcast_to(np.ones(1, bool), sh).copy()


def _gen_l_bracket(pr: dict, p: float) -> np.ndarray:
    L, W, H, t = pr["L"], pr["W"], pr["H"], max(pr["t"], p * 1.01)
    X, Y, Z, sh = _grid(L, W, H, p)
    xmin = -sh[0] * p / 2
    base = Z <= t
    wall = X <= xmin + t
    return np.broadcast_to(base | wall, sh).copy()


def _gen_thin_box(pr: dict, p: float) -> np.ndarray:
    L, W, H, w = pr["L"], pr["W"], pr["H"], max(pr["w"], p * 1.01)
    X, Y, Z, sh = _grid(L, W, H, p)
    xm, ym = sh[0] * p / 2, sh[1] * p / 2
    shell = (np.abs(X) >= xm - w) | (np.abs(Y) >= ym - w) | (Z <= w)
    return np.broadcast_to(shell, sh).copy()


def _gen_arch_bridge(pr: dict, p: float) -> np.ndarray:
    S, Wd, Hp, d, pw = pr["span"], pr["W"], pr["Hp"], max(pr["deck"], p * 1.01), pr["pw"]
    X, Y, Z, sh = _grid(S + 2 * pw, Wd, Hp + d, p)
    xm = sh[0] * p / 2
    pillars = ((np.abs(X) >= xm - pw) & (Z <= Hp + d)) | (Z >= Hp)
    return np.broadcast_to(pillars, sh).copy()


def _gen_ring(pr: dict, p: float) -> np.ndarray:
    R, r, H = pr["R"], pr["r"], pr["H"]
    X, Y, Z, sh = _grid(2 * R, 2 * R, H, p)
    rad = np.sqrt(X ** 2 + Y ** 2)
    return np.broadcast_to((rad <= R) & (rad >= max(r, R - 1.01 * p)), sh).copy()


def _gen_torus(pr: dict, p: float) -> np.ndarray:
    R, r = pr["R"], pr["r"]
    X, Y, Z, sh = _grid(2 * (R + r), 2 * (R + r), 2 * r, p)
    d = np.sqrt((np.sqrt(X ** 2 + Y ** 2) - R) ** 2 + (Z - r) ** 2)
    return np.broadcast_to(d <= r, sh).copy()


def _gen_staircase(pr: dict, p: float) -> np.ndarray:
    n, sw, sh_, W = int(pr["steps"]), pr["step_len"], pr["step_h"], pr["W"]
    X, Y, Z, sh = _grid(n * sw, W, n * sh_, p)
    xm = sh[0] * p / 2
    k = np.floor((X + xm) / sw)
    occ = Z <= (k + 1) * sh_ + 1e-9
    return np.broadcast_to(occ, sh).copy()


def _gen_mushroom(pr: dict, p: float) -> np.ndarray:
    Rs, Hs, Rc, Tc = pr["Rs"], pr["Hs"], pr["Rc"], max(pr["Tc"], p * 1.01)
    X, Y, Z, sh = _grid(2 * Rc, 2 * Rc, Hs + Tc, p)
    rad = np.sqrt(X ** 2 + Y ** 2)
    occ = ((rad <= Rs) & (Z <= Hs + Tc)) | ((rad <= Rc) & (Z >= Hs))
    return np.broadcast_to(occ, sh).copy()


def _gen_t_shape(pr: dict, p: float) -> np.ndarray:
    Ws, Hs, Wc, Tc, D = pr["Ws"], pr["Hs"], pr["Wc"], max(pr["Tc"], p * 1.01), pr["D"]
    X, Y, Z, sh = _grid(Wc, D, Hs + Tc, p)
    occ = (np.abs(X) <= Ws / 2) | (Z >= Hs)
    return np.broadcast_to(occ, sh).copy()


def _gen_capsule(pr: dict, p: float) -> np.ndarray:
    R, H = pr["R"], pr["H"]
    X, Y, Z, sh = _grid(2 * R, 2 * R, H, p)
    rad = np.sqrt(X ** 2 + Y ** 2)
    occ = rad <= R
    top = (Z > H - R) & (np.sqrt(X ** 2 + Y ** 2 + (Z - (H - R)) ** 2) > R)
    return np.broadcast_to(occ & ~top, sh).copy()


GENERATORS: dict[str, Callable[[dict, float], np.ndarray]] = {
    "plate": _gen_plate, "tower": _gen_tower, "ood_tower": _gen_tower,
    "l_bracket": _gen_l_bracket, "thin_box": _gen_thin_box, "ood_thin_box": _gen_thin_box,
    "arch_bridge": _gen_arch_bridge, "ring": _gen_ring, "torus": _gen_torus,
    "staircase": _gen_staircase, "mushroom": _gen_mushroom, "t_shape": _gen_t_shape, "capsule": _gen_capsule,
}


def extent_of(family: str, pr: dict) -> float:
    vals = [v for v in pr.values() if isinstance(v, (int, float))]
    if family == "torus":
        return 2 * (pr["R"] + pr["r"])
    if family == "arch_bridge":
        return max(pr["span"] + 2 * pr["pw"], pr["Hp"])
    return float(max(vals) * (2 if family in ("ring", "capsule", "mushroom") else 1))


def fit_pitch(family: str, pr: dict, budget: Optional[tuple[int, int]] = None) -> tuple[np.ndarray, float]:
    lo_n, hi_n = budget or tuple(preprint_cfg()["voxel_budget"])
    gen = GENERATORS[family]
    ext = extent_of(family, pr)
    p_lo, p_hi = ext / 300.0, ext / 3.0
    best = None
    for _ in range(18):
        p = math.sqrt(p_lo * p_hi)
        occ = gen(pr, p)
        n = int(occ.sum())
        best = (occ, p)
        if lo_n <= n <= hi_n:
            return occ, p
        if n > hi_n:
            p_lo = p
        else:
            p_hi = p
    assert best is not None
    return best


def make_occupancy(family: str, params: dict, budget=None) -> tuple[np.ndarray, float]:
    return fit_pitch(family, params, budget)


def _u(rng, a, b):
    return float(rng.uniform(a, b))


def sample_params(rng: np.random.Generator, family: str) -> dict:
    if family == "plate":
        return {"L": _u(rng, 40, 140), "W": _u(rng, 40, 140), "T": _u(rng, 2, 8)}
    if family == "tower":
        a, b = _u(rng, 10, 30), _u(rng, 10, 30)
        slender = _u(rng, 2, 6)
        return {"a": a, "b": b, "H": slender * min(a, b)}
    if family == "l_bracket":
        return {"L": _u(rng, 30, 100), "W": _u(rng, 20, 60), "H": _u(rng, 20, 80), "t": _u(rng, 2.5, 8)}
    if family == "thin_box":
        return {"L": _u(rng, 40, 130), "W": _u(rng, 30, 100), "H": _u(rng, 15, 70), "w": _u(rng, 1.2, 4)}
    if family == "arch_bridge":
        return {"span": _u(rng, 20, 60), "W": _u(rng, 10, 40), "Hp": _u(rng, 10, 40),
                "deck": _u(rng, 3, 8), "pw": _u(rng, 6, 15)}
    # --- out of distribution ---
    if family == "ood_thin_box":
        return {"L": _u(rng, 60, 160), "W": _u(rng, 40, 120), "H": _u(rng, 60, 140), "w": _u(rng, 0.4, 1.0)}
    if family == "ood_tower":
        a = _u(rng, 6, 12)
        return {"a": a, "b": _u(rng, 6, 12), "H": _u(rng, 8, 12) * a}
    if family == "ring":
        R = _u(rng, 15, 45)
        return {"R": R, "r": R * _u(rng, 0.75, 0.93), "H": _u(rng, 10, 90)}
    if family == "torus":
        r = _u(rng, 4, 12)
        return {"R": r * _u(rng, 2, 4), "r": r}
    if family == "staircase":
        return {"steps": float(rng.integers(3, 8)), "step_len": _u(rng, 6, 14), "step_h": _u(rng, 5, 12),
                "W": _u(rng, 15, 40)}
    if family == "mushroom":
        return {"Rs": _u(rng, 3, 7), "Hs": _u(rng, 20, 60), "Rc": _u(rng, 18, 40), "Tc": _u(rng, 3, 8)}
    if family == "t_shape":
        return {"Ws": _u(rng, 4, 10), "Hs": _u(rng, 20, 60), "Wc": _u(rng, 50, 110), "Tc": _u(rng, 3, 8),
                "D": _u(rng, 8, 30)}
    if family == "capsule":
        R = _u(rng, 4, 9)
        return {"R": R, "H": R * _u(rng, 7, 12)}
    raise KeyError(family)


def sample_context(rng: np.random.Generator) -> ProcessContext:
    return ProcessContext(
        material=str(rng.choice(MATERIALS)),
        layer_height_mm=float(rng.choice([0.12, 0.2, 0.28])),
        brim_enabled=bool(rng.random() < 0.5),
        brim_width_mm=float(rng.choice([3.0, 5.0, 8.0])),
        supports_enabled=bool(rng.random() < 0.4),
    )


def sample_archetype(rng: np.random.Generator, ood: bool = False):
    fams = OOD_FAMILIES if ood else ID_FAMILIES
    fam = str(rng.choice(fams))
    pr = sample_params(rng, fam)
    ctx = sample_context(rng)
    occ, pitch = make_occupancy(fam, pr)
    return fam, pr, ctx, occ, pitch


# Presets exposed to the UI --------------------------------------------------------------------------------
PRESETS: dict[str, dict] = {
    "safe_bracket": {
        "label": "常规安全支架", "family": "l_bracket",
        "params": {"L": 60, "W": 40, "H": 35, "t": 6},
        "context": {"material": "PLA", "layer_height_mm": 0.2, "brim_enabled": True, "supports_enabled": False}},
    "abs_warp_box": {
        "label": "ABS 易翘边薄盒（含背向镜头高危角）", "family": "thin_box",
        "params": {"L": 130, "W": 60, "H": 40, "w": 2.4},
        "context": {"material": "ABS", "layer_height_mm": 0.2, "brim_enabled": False, "supports_enabled": False}},
    "slender_tower": {
        "label": "细高塔（易晃动/脱落）", "family": "tower",
        "params": {"a": 10, "b": 10, "H": 85},
        "context": {"material": "PLA", "layer_height_mm": 0.2, "brim_enabled": False, "supports_enabled": False}},
    "overhang_arch": {
        "label": "悬垂拱桥", "family": "arch_bridge",
        "params": {"span": 50, "W": 25, "Hp": 30, "deck": 5, "pw": 10},
        "context": {"material": "PETG", "layer_height_mm": 0.2, "brim_enabled": True, "supports_enabled": False}},
    "ood_mushroom": {
        "label": "分布外：蘑菇悬垂件", "family": "mushroom",
        "params": {"Rs": 5, "Hs": 45, "Rc": 32, "Tc": 5},
        "context": {"material": "ABS", "layer_height_mm": 0.2, "brim_enabled": False, "supports_enabled": False}},
    "ood_staircase": {
        "label": "分布外：阶梯悬臂件", "family": "staircase",
        "params": {"steps": 5, "step_len": 10, "step_h": 9, "W": 24},
        "context": {"material": "PLA", "layer_height_mm": 0.2, "brim_enabled": False, "supports_enabled": False}},
}


def preset_occupancy(preset_id: str, overrides: Optional[dict] = None):
    pr = PRESETS[preset_id]
    params = {**pr["params"], **(overrides or {})}
    occ, pitch = make_occupancy(pr["family"], params)
    return occ, pitch, ProcessContext.from_dict(pr["context"])
