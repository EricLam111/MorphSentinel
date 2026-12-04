from monitor.config import load_config
from monitor.domain import Detection, TelemetrySnapshot
from monitor.risk.engine import RiskEngine


def run(engine, series, tel=None, fps=2.0):
    alerts = []
    for i, confs in enumerate(series):
        dets = [Detection(c, v) for c, v in confs.items()]
        st = engine.update(i / fps, dets, tel)
        alerts.extend(st.alerts)
    return alerts


def test_single_frame_spike_does_not_alert():
    e = RiskEngine.from_config(load_config())
    series = [{"warping": 0.05}] * 10 + [{"warping": 0.9}] + [{"warping": 0.05}] * 10
    assert run(e, series) == []


def test_single_frame_ablation_alerts_on_spike():
    e = RiskEngine.from_config(load_config(), "single_frame")
    series = [{"warping": 0.05}] * 5 + [{"warping": 0.9}]
    assert len(run(e, series)) == 1


def test_persistent_precursor_alerts():
    e = RiskEngine.from_config(load_config())
    alerts = run(e, [{"warping": 0.85}] * 12)
    assert alerts and alerts[0].kind == "alert" and alerts[0].cls == "warping"


def test_telemetry_alone_cannot_alert():
    e = RiskEngine.from_config(load_config())
    tel = TelemetrySnapshot(filament_type="ABS", chamber_temper=20, bed_temper=40,
                            bed_target_temper=100, layer_num=1)
    assert e.telemetry_modifier(tel) > 1.5
    assert run(e, [{}] * 200, tel) == []
    st = e.update(100.0, [], tel)
    assert st.risk == 0.0


def test_telemetry_scales_persistent_risk():
    cfg = load_config()
    tel = TelemetrySnapshot(filament_type="ABS", chamber_temper=20, layer_num=1)
    a = RiskEngine.from_config(cfg)
    b = RiskEngine.from_config(cfg, "no_telemetry")
    for i in range(12):
        sa = a.update(i / 2, [Detection("warping", 0.55)], tel)
        sb = b.update(i / 2, [Detection("warping", 0.55)], tel)
    assert sa.risk > sb.risk


def test_quality_defect_never_danger():
    e = RiskEngine.from_config(load_config())
    alerts = []
    for i in range(30):
        st = e.update(i / 2, [Detection("stringing", 0.95)])
        alerts += st.alerts
        assert st.level.value == "normal"  # does not feed overall risk
    assert alerts and all(a.kind == "quality_alert" and a.level.value != "danger" for a in alerts)


def test_failure_alarm_fires_danger():
    e = RiskEngine.from_config(load_config())
    alerts = run(e, [{"spaghetti": 0.9}] * 8)
    assert alerts and alerts[0].kind == "failure_alarm" and alerts[0].level.value == "danger"
