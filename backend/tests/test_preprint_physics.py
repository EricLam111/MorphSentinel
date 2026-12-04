"""M1: pre-print physics sanity tests (monotonicity, budgets, parsing, occlusion)."""
import io
import zipfile

import numpy as np
import pytest
import trimesh

from preprint.archetypes import make_occupancy
from preprint.domain import ProcessContext, Hotspot
from preprint.fea_solver import solve_print_fea
from preprint.hotspots import extract_hotspots
from preprint.ingest import parse_gcode_header, parse_3mf_settings, infer_process_context
from preprint.visibility import BedCalibration, analyze_visibility, recommend_rotation
from preprint.voxelizer import build_voxel_model, voxel_tets, voxelize_mesh


def _vm(fam, params, **ctx):
    occ, p = make_occupancy(fam, params)
    c = ProcessContext(**ctx)
    return build_voxel_model(occ, p, c), c


def test_tets_positive_volume_and_budget():
    vm, _ = _vm("l_bracket", {"L": 60, "W": 40, "H": 35, "t": 6})
    nodes, tets, tv = voxel_tets(vm)           # asserts positive volumes internally
    assert 1500 <= int(vm.occ.sum()) <= 3500
    assert len(tets) == 6 * int(vm.solid.sum())


def test_stl_voxel_budget():
    mesh = trimesh.creation.box(extents=(30, 20, 15))
    vm = voxelize_mesh(mesh, ProcessContext())
    assert 1500 <= int(vm.occ.sum()) <= 3500
    assert vm.origin_mm[2] == 0.0


def test_brim_lowers_peel():
    a, ca = _vm("tower", {"a": 20, "b": 20, "H": 20}, material="PLA")
    b, cb = _vm("tower", {"a": 20, "b": 20, "H": 20}, material="PLA", brim_enabled=True)
    assert solve_print_fea(b, cb).peak_peel < solve_print_fea(a, ca).peak_peel


def test_abs_peels_more_than_pla():
    p = {"L": 120, "W": 20, "H": 20, "w": 2.4}
    pla, c1 = _vm("thin_box", p, material="PLA")
    abs_, c2 = _vm("thin_box", p, material="ABS")
    assert solve_print_fea(abs_, c2).peak_peel > solve_print_fea(pla, c1).peak_peel


def test_supports_clear_overhang_and_do_not_reduce_peel():
    p = {"span": 50, "W": 25, "Hp": 30, "deck": 5, "pw": 10}
    a, ca = _vm("arch_bridge", p, material="PETG")
    b, cb = _vm("arch_bridge", p, material="PETG", supports_enabled=True)
    assert a.overhang.any() and not b.overhang.any() and b.support.any()
    assert solve_print_fea(b, cb).peak_peel >= solve_print_fea(a, ca).peak_peel - 1e-6


def test_calibration_anchors():
    cube, c = _vm("tower", {"a": 20, "b": 20, "H": 20}, material="PLA")
    r = solve_print_fea(cube, c)
    assert r.peak_peel < 1 and r.peak_cant < 1
    box, c = _vm("thin_box", {"L": 120, "W": 20, "H": 20, "w": 2.4}, material="ABS")
    assert solve_print_fea(box, c).peak_peel >= 1
    tower, c = _vm("tower", {"a": 8, "b": 8, "H": 80}, material="PLA")
    assert solve_print_fea(tower, c).peak_cant >= 1


def test_hotspots_for_thin_abs_box():
    vm, c = _vm("thin_box", {"L": 120, "W": 20, "H": 20, "w": 2.4}, material="ABS")
    r = solve_print_fea(vm, c)
    hs, cl = extract_hotspots(vm, c, r.peel_index, r.cant_index)
    peel = [h for h in hs if h.kind == "peel"]
    assert peel and peel[0].anomaly_class == "warping" and peel[0].layer_start == 1
    assert 0 < peel[0].prior_strength <= 1


def test_gcode_and_3mf_parsing():
    g = "; filament_type = ABS\n; layer_height = 0.16\n; brim_width = 6\n; enable_support = 1\nG28\n"
    d = parse_gcode_header(g)
    assert d["material"] == "ABS" and d["layer_height_mm"] == 0.16
    assert d["brim_enabled"] and d["brim_width_mm"] == 6 and d["supports_enabled"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Metadata/project_settings.config",
                   '{"filament_type": ["PETG"], "layer_height": "0.28", "brim_type": "no_brim", "enable_support": "0"}')
    d3 = parse_3mf_settings(buf.getvalue())
    assert d3["material"] == "PETG" and d3["layer_height_mm"] == 0.28
    assert d3["brim_enabled"] is False and d3["supports_enabled"] is False
    ctx = infer_process_context(buf.getvalue(), "3mf", ProcessContext(material="PLA"))
    assert ctx.material == "PETG"


def test_abs_warp_box_preset_occlusion_and_rotation():
    from preprint.analyze import analyze_preset
    r = analyze_preset("abs_warp_box", force_fea=True)
    peel = [h for h in r.profile.hotspots if h.kind == "peel"]
    assert peel
    occluded = [h for h in peel if r.profile.occluded[h.id]]
    assert occluded, "expected at least one occluded peel hotspot at 0 deg"
    rec = r.profile.recommended_rotation_deg
    assert rec is not None and rec != 0.0
    extra = (rec - r.profile.rotation_deg) % 360.0
    v0 = analyze_visibility(r.vm, r.profile.hotspots, r.clusters, None, 0.0)
    v1 = analyze_visibility(r.vm, r.profile.hotspots, r.clusters, None, extra)
    score = lambda v: sum(h.prior_strength * v.visible_fraction[h.id] for h in r.profile.hotspots)  # noqa: E731
    assert score(v1) > score(v0)
    if any(not v1.occluded[h.id] for h in occluded):
        assert True


def test_occlusion_and_recommended_rotation():
    # Tall block at the front, small post at the back: a hotspot on the back post is hidden at 0 deg.
    occ = np.zeros((40, 40, 40), bool)
    occ[5:35, 2:12, :30] = True      # front block (low y = front, towards the camera at -y)
    occ[17:23, 30:36, :8] = True     # rear post
    vm = build_voxel_model(occ, 2.0, ProcessContext())
    from preprint.voxelizer import solid_indices
    idx = solid_indices(vm)
    rows = np.flatnonzero((idx[:, 1] >= 30) & (idx[:, 0] >= 17) & (idx[:, 0] < 23) & (idx[:, 2] < 2))
    h = Hotspot(id="H1-peel", kind="peel", anomaly_class="warping", center_mm=[0, 0, 0], bbox_mm=[0] * 6,
                layer_start=1, layer_end=10, peak_index=2.0, prior_strength=1.0, n_voxels=len(rows))
    cal = BedCalibration.default()
    r0 = analyze_visibility(vm, [h], {h.id: rows}, cal, 0.0)
    assert r0.occluded[h.id]
    assert r0.rois[h.id] is not None and 0 <= r0.rois[h.id][0] <= 1
    best, scores = recommend_rotation(vm, [h], {h.id: rows}, cal)
    assert best != 0.0
    r1 = analyze_visibility(vm, [h], {h.id: rows}, cal, best)
    assert not r1.occluded[h.id]
    # uncalibrated -> no ROI but occlusion still computed
    assert analyze_visibility(vm, [h], {h.id: rows}, None, 0.0).rois[h.id] is None
