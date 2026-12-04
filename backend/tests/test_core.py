import json
import warnings

import pytest

from monitor.diagnosis.diagnose import RuleBasedProvider, abstention, validate
from monitor.domain import Alert, Category, InterventionLevel, RiskLevel, TelemetrySnapshot
from monitor.eval.metrics import aggregate, session_metrics
from monitor.eval.splits import check_splits, compute_test_hash, write_splits
from monitor.intervention.policy import InterventionPolicy
from monitor.printer.bambu_mqtt import (BambuPrinter, merge_print_delta, pause_payload,
                                              pushall_payload, resume_payload, snapshot_from_state)
from monitor.printer.mock import MockPrinter
from monitor.sessions.store import Session, frame_name, parse_frame_name
from monitor.sources import build_p1_auth_packet
from monitor.config import REPO_ROOT


def alert(cls="warping", cat=Category.PRECURSOR, kind="alert"):
    return Alert("a1", 10.0, cls, cat, RiskLevel.WARNING, 0.6, kind)


# ---- intervention
def test_no_stop_capability():
    for cls in (BambuPrinter, MockPrinter):
        names = [n for n in dir(cls) if not n.startswith("_")]
        assert not any("stop" in n.lower() or "cancel" in n.lower() for n in names)
    for p in (pause_payload(), resume_payload(), pushall_payload()):
        assert "stop" not in json.dumps(p)


def test_shadow_logs_would_pause_without_acting():
    p = MockPrinter()
    pol = InterventionPolicy(InterventionLevel.SHADOW, p)
    assert pol.handle(alert())["type"] == "would_pause"
    assert p.pause_calls == []


def test_confirm_mode_requires_confirmation():
    p = MockPrinter()
    pol = InterventionPolicy(InterventionLevel.CONFIRM, p)
    ev = pol.handle(alert())
    assert ev["type"] == "pending_confirmation" and p.pause_calls == []
    pol.confirm(ev["intervention_id"])
    assert len(p.pause_calls) == 1


def test_auto_pause_falls_back_without_passing_gate():
    p = MockPrinter()
    pol = InterventionPolicy(InterventionLevel.AUTO_PAUSE, p, gate={})
    ev = pol.handle(alert())
    assert ev["type"] == "pending_confirmation" and "fallback_reason" in ev and p.pause_calls == []


def test_auto_pause_with_passing_gate():
    p = MockPrinter()
    pol = InterventionPolicy(InterventionLevel.AUTO_PAUSE, p, gate={"warping": {"pass": True}})
    assert pol.handle(alert())["type"] == "auto_paused" and len(p.pause_calls) == 1


def test_quality_alert_never_intervenes():
    pol = InterventionPolicy(InterventionLevel.SHADOW, MockPrinter())
    assert pol.handle(alert("stringing", Category.QUALITY_DEFECT, "quality_alert")) is None


def test_synthetic_report_never_opens_gate(tmp_path):
    from monitor.intervention.policy import load_gate
    (tmp_path / "eval_1.json").write_text(json.dumps(
        {"synthetic": True, "gate": {"warping": {"pass": True}}}), encoding="utf-8")
    assert load_gate(tmp_path) == {}
    (tmp_path / "eval_2.json").write_text(json.dumps(
        {"synthetic": False, "gate": {"warping": {"pass": True}}}), encoding="utf-8")
    assert load_gate(tmp_path) == {"warping": {"pass": True}}


# ---- splits
def test_split_overlap_errors():
    with pytest.raises(ValueError):
        check_splits({"train": ["a", "b"], "val": [], "test": ["b"]})


def test_split_hash_warns_on_change():
    d = {"train": ["a"], "val": [], "test": ["b"], "test_hash": compute_test_hash(["b"])}
    check_splits(d)
    d["test"] = ["b", "c"]
    with pytest.warns(UserWarning):
        check_splits(d)


def test_write_splits(tmp_path):
    out = write_splits(tmp_path / "s.json", ["a"], [], ["b"])
    assert out["test_hash"] == compute_test_hash(["b"])


# ---- metrics
def al(ts, kind="alert", cls="warping"):
    return {"ts": ts, "kind": kind, "cls": cls}


def test_metrics_failure_session():
    m = session_metrics({"outcome": "failure", "onset_ts": 100, "unrecoverable_ts": 200},
                        [al(50), al(120), al(150)], 3600)
    assert m["false_alarms"] == 1 and m["detected"]
    assert m["lead_time_s"] == 80 and m["detection_latency_s"] == 20


def test_metrics_late_alert_not_detected():
    m = session_metrics({"outcome": "failure", "onset_ts": 100, "unrecoverable_ts": 200}, [al(210)], 3600)
    assert not m["detected"] and m["lead_time_s"] == -10


def test_metrics_success_session_and_faph():
    s1 = session_metrics({"outcome": "success"}, [al(10), al(20, "quality_alert", "stringing")], 1800)
    s2 = session_metrics({"outcome": "success"}, [], 1800)
    assert s1["false_alarms"] == 1 and s1["quality_alerts"] == 1
    agg = aggregate([s1, s2])
    assert agg["faph"] == pytest.approx(1.0)


# ---- session store
def test_session_roundtrip(tmp_path):
    import numpy as np
    s = Session.create(tmp_path, "s1", {"filament": "PLA"})
    s.save_frame(1.5, np.zeros((10, 10, 3), np.uint8))
    s.append_jsonl("telemetry.jsonl", {"ts": 1.0, "bed_temper": 60.0})
    s.save_labels({"outcome": "success"})
    s2 = Session(tmp_path / "s1")
    assert s2.meta["filament"] == "PLA" and s2.labels()["outcome"] == "success"
    assert [parse_frame_name(n) for n in s2.frame_names()] == [1.5]
    assert s2.telemetry()[0].bed_temper == 60.0
    assert parse_frame_name(frame_name(123.456)) == pytest.approx(123.456)


# ---- bambu
def test_mqtt_payloads_and_delta_merge():
    assert pause_payload()["print"]["command"] == "pause"
    assert pushall_payload()["pushing"]["command"] == "pushall"
    st = {}
    merge_print_delta(st, {"print": {"bed_temper": 55.0, "layer_num": 3}})
    merge_print_delta(st, {"print": {"bed_temper": 56.0, "vt_tray": {"tray_type": "ABS"}}})
    snap = snapshot_from_state(st)
    assert snap.bed_temper == 56.0 and snap.layer_num == 3 and snap.filament_type == "ABS"


def test_p1_auth_packet_layout():
    pkt = build_p1_auth_packet("12345678")
    assert len(pkt) == 80
    assert pkt[16:20] == b"bblp" and pkt[48:56] == b"12345678"


# ---- diagnosis
def test_validator_abstains_with_few_frames():
    r = {"anomaly_class": "warping", "abstain": False, "telemetry_evidence": [{"field": "bed_temper", "value": 50}]}
    assert validate(r, TelemetrySnapshot(bed_temper=50), 1)["abstain"]


def test_validator_abstains_on_missing_telemetry_field():
    r = {"anomaly_class": "warping", "abstain": False, "telemetry_evidence": [{"field": "bed_temper", "value": 50}]}
    assert validate(r, TelemetrySnapshot(), 4)["abstain"]
    assert validate(r, None, 4)["abstain"]


def test_rule_based_grounded_and_abstain():
    rb = RuleBasedProvider(REPO_ROOT / "config" / "rulebook.yaml")
    t = TelemetrySnapshot(bed_temper=80, bed_target_temper=100, layer_num=50, filament_type="PLA")
    r = rb.diagnose("warping", t, 4)
    assert not r["abstain"] and any("Bed temperature" in c for c in r["suspected_causes"])
    assert rb.diagnose("warping", None, 4)["abstain"]
    ok = TelemetrySnapshot(bed_temper=100, bed_target_temper=100, layer_num=50, filament_type="PLA",
                           chamber_temper=40, cooling_fan_speed=30)
    assert rb.diagnose("warping", ok, 4)["abstain"]
