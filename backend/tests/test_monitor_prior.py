"""M3: Spatiotemporal Prior (one-way boost), p=0 baseline invariant, hotspot-grounded diagnosis."""
import json
from pathlib import Path

import pytest

from monitor.config import load_config
from monitor.diagnosis.diagnose import validate
from monitor.domain import Detection, TelemetrySnapshot
from monitor.risk.engine import RiskEngine
from preprint.domain import Hotspot, PrintRiskProfile, ProcessContext

CFG = load_config()
GOLDEN = json.loads((Path(__file__).parent / "golden_baseline.json").read_text())


def profile(strength=1.0, roi=(0.3, 0.3, 0.7, 0.7), layers=(1, 50), cls="warping", kind="peel"):
    h = Hotspot(id="H1-peel", kind=kind, anomaly_class=cls, center_mm=[0, 0, 0], bbox_mm=[0] * 6,
                layer_start=layers[0], layer_end=layers[1], peak_index=1.5, prior_strength=strength)
    return PrintRiskProfile(id="p", model_name="m", model_hash="h", process_context=ProcessContext(),
                            rotation_deg=0, escalated=False, escalation_reasons=[], hotspots=[h],
                            rois={"H1-peel": list(roi) if roi else None}, calibrated=roi is not None)


def run(engine, conf=0.42, frames=24, layer=20, box=(0.4, 0.4, 0.6, 0.6), frame_size=(1280, 720), dets=True):
    alerts, last = [], None
    for i in range(frames):
        d = [Detection("warping", conf, box)] if dets else []
        tel = TelemetrySnapshot(layer_num=layer, filament_type="PLA")
        st = engine.update(i / 2.0, d, tel, frame_size=frame_size)
        alerts += st.alerts
        last = st
    return alerts, last


def test_baseline_identical_without_profile_and_with_inactive_profile():
    rows = GOLDEN["series"]
    expected = GOLDEN["expected"]
    inactive = profile(layers=(100000, 100001))      # window never reached -> p = 0 on every frame
    for eng in (RiskEngine.from_config(CFG), RiskEngine.from_config(CFG, "vision_telemetry"),
                RiskEngine.from_config(CFG, "full", inactive)):
        for (ts, dets, tel), exp in zip(rows, expected):
            st = eng.update(ts, [Detection(c, v) for c, v in dets], TelemetrySnapshot(**tel))
            assert st.risk == exp["risk"] and st.level.value == exp["level"] and st.per_class == exp["per_class"]
            got = [(a.cls, a.kind, a.level.value, round(a.risk, 6)) for a in st.alerts]
            assert got == [tuple(x) for x in exp["alerts"]]


def test_weak_precursor_alerts_with_prior_but_not_without():
    prof = profile()
    full, _ = run(RiskEngine.from_config(CFG, "full", prof))
    vt, _ = run(RiskEngine.from_config(CFG, "vision_telemetry", prof))
    vo, _ = run(RiskEngine.from_config(CFG, "vision_only", prof))
    assert full and full[0].kind == "alert" and full[0].cls == "warping"
    assert vt == [] and vo == []


def test_no_boost_outside_layer_window_or_roi():
    prof = profile()
    assert run(RiskEngine.from_config(CFG, "full", prof), layer=100)[0] == []
    assert run(RiskEngine.from_config(CFG, "full", prof), box=(0.05, 0.05, 0.15, 0.15))[0] == []


def test_pixel_boxes_and_uncalibrated_fallback():
    prof = profile()
    assert run(RiskEngine.from_config(CFG, "full", prof), box=(600, 300, 700, 400))[0]            # pixels inside ROI
    assert run(RiskEngine.from_config(CFG, "full", prof), box=(5, 5, 50, 50))[0] == []            # pixels outside ROI
    unc = profile(roi=None)                                                                       # uncalibrated: layer only
    assert run(RiskEngine.from_config(CFG, "full", unc), box=(0.05, 0.05, 0.15, 0.15))[0]


def test_prior_alone_cannot_alert_and_single_frame_never_alerts():
    prof = profile()
    assert run(RiskEngine.from_config(CFG, "full", prof), frames=300, dets=False)[0] == []
    e = RiskEngine.from_config(CFG, "full", prof)
    alerts = []
    for i in range(30):
        c = 0.95 if i == 10 else 0.02
        alerts += e.update(i / 2, [Detection("warping", c, (0.4, 0.4, 0.6, 0.6))],
                           TelemetrySnapshot(layer_num=20)).alerts
    assert alerts == []


def test_prior_reported_in_state_and_never_below_three_frames():
    prof = profile()
    e = RiskEngine.from_config(CFG, "full", prof)
    two = []
    for i in range(20):
        c = 0.45 if i in (3, 4) else 0.02            # only two suspicious frames
        two += e.update(i / 2, [Detection("warping", c, (0.4, 0.4, 0.6, 0.6))],
                        TelemetrySnapshot(layer_num=20)).alerts
    assert two == []
    _, st = run(RiskEngine.from_config(CFG, "full", prof))
    assert st.prior["warping"] == 1.0 and st.prior_hotspots["warping"] == ["H1-peel"]


def test_diagnosis_rejects_unknown_hotspot_ids():
    prof = profile()
    tel = TelemetrySnapshot(layer_num=5, chamber_temper=20, filament_type="ABS")
    good = {"anomaly_class": "warping", "visual_evidence": "x", "abstain": False, "hotspot_ids": ["H1-peel"],
            "telemetry_evidence": [{"field": "chamber_temper", "value": 20}], "confidence": "medium", "checks": []}
    assert not validate(dict(good), tel, 4, prof)["abstain"]
    bad = dict(good, hotspot_ids=["H9-fake"])
    out = validate(bad, tel, 4, prof)
    assert out["abstain"] and "H9-fake" in out["abstain_reason"]
    assert validate(dict(good), tel, 2, prof)["abstain"]                 # <3 frames still abstains
    no_tel = dict(good, telemetry_evidence=[{"field": "bed_temper", "value": 1}])
    assert validate(no_tel, tel, 4, prof)["abstain"]                     # missing telemetry field still abstains
