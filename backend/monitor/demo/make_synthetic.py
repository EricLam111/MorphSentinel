"""Generate SYNTHETIC demo sessions (clearly flagged synthetic=true). They exercise the pipeline only.

    python -m monitor.demo.make_synthetic
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from ..config import REPO_ROOT, load_config, resolve_path
from ..domain import Detection, Frame
from ..evidence.buffer import EvidenceCollector, RingBuffer
from ..eval.splits import write_splits
from ..risk.engine import RiskEngine
from ..sessions.store import Session, TelemetryTimeline
from ..detection.detectors import ScriptedDetector

W, H = 320, 240
FPS = 2.0

# id, outcome, duration_s, material, bed_drop
PLAN = [
    ("syn_01", "success", 300, "PLA", False),
    ("syn_02", "failure", 330, "ABS", False),
    ("syn_03", "success", 280, "PETG", False),
    ("syn_04", "failure", 340, "ABS", True),
    ("syn_05", "quality_defect", 300, "PLA", False),
    ("syn_06", "success", 320, "PLA", False),
    ("syn_07", "failure", 300, "ABS", False),
    ("syn_08", "success", 310, "PETG", False),
    ("syn_09", "failure", 320, "ABS", False),
    ("syn_10", "success", 300, "PLA", False),
]
TEST_IDS = ["syn_02", "syn_04", "syn_06", "syn_08", "syn_10"]


def render(ts: float, D: float, outcome: str, onset: float, unrec: float, rng, flicker: bool, hand) -> np.ndarray:
    img = np.full((H, W, 3), 40, np.uint8)
    cv2.rectangle(img, (0, 190), (W, 205), (120, 120, 120), -1)
    h = int(10 + 100 * ts / D)
    top = 190 - h
    lift = 0
    if outcome == "failure" and ts >= onset:
        lift = int(min(30, (ts - onset) / (D * 0.3) * 30))
    shift = 0
    if outcome == "failure" and ts >= unrec:
        shift = int(min(40, (ts - unrec) * 1.5))
    pts = np.array([(110 + shift, 190 - lift), (210 + shift, 190), (210 + shift, top), (110 + shift, top - lift // 2)])
    cv2.fillPoly(img, [pts], (60, 120, 200))
    if outcome == "failure" and ts >= unrec + 0.05 * D:
        n = int(min(60, (ts - unrec) * 0.8))
        r = np.random.default_rng(int(ts * 10))
        for _ in range(n):
            p = r.integers(60, 260, 2)
            q = p + r.integers(-30, 30, 2)
            cv2.line(img, (int(p[0]), int(min(p[1], 185))), (int(q[0]), int(min(q[1], 185))), (0, 140, 255), 1)
    if flicker:
        img = cv2.add(img, np.full_like(img, 45))
    if hand is not None:
        cv2.circle(img, hand, 28, (150, 170, 220), -1)
    return img


def make_detections(ts, D, outcome, onset, unrec, rng, burst) -> list[dict]:
    dets: dict[str, dict] = {}
    low = lambda: float(np.clip(rng.normal(0.06, 0.04), 0, 0.3))
    for c in ("warping", "part_shift", "spaghetti", "detachment", "stringing"):
        dets[c] = {"cls": c, "conf": low()}
    if outcome == "failure":
        if ts >= onset:
            ramp = np.clip((ts - onset) / (D * 0.25), 0, 1)
            conf = 0.6 + 0.3 * ramp + rng.normal(0, 0.1)
            if rng.random() < 0.1:
                conf = 0.2
            lift = min(30, (ts - onset) / (D * 0.3) * 30)
            dets["warping"] = {"cls": "warping", "conf": float(np.clip(conf, 0, 1)),
                               "bbox": [0.33, 0.7 - lift / 240, 0.33 + 0.1 + lift / 600, 0.8]}
        if ts >= unrec + 0.05 * D:
            dets["spaghetti"] = {"cls": "spaghetti", "conf": float(np.clip(rng.normal(0.8, 0.08), 0, 1))}
            dets["detachment"] = {"cls": "detachment", "conf": float(np.clip(rng.normal(0.7, 0.1), 0, 1))}
    if outcome == "quality_defect" and ts >= 0.5 * D:
        dets["stringing"] = {"cls": "stringing", "conf": float(np.clip(rng.normal(0.75, 0.08), 0, 1))}
    # false spikes (shadows, glare): single frames or bursts of <= 3 frames
    if outcome != "failure" or ts < onset:
        if rng.random() < 0.025 or burst:
            c = "warping" if rng.random() < 0.7 else "part_shift"
            dets[c] = {"cls": c, "conf": float(rng.uniform(0.6, 0.85))}
    return list(dets.values())


def telemetry_row(ts, D, material, bed_drop, onset, outcome) -> dict:
    bed_target = 100 if material == "ABS" else (80 if material == "PETG" else 60)
    noz_target = {"ABS": 260, "PETG": 245, "PLA": 220}[material]
    bed = bed_target + float(np.sin(ts / 20))
    if bed_drop and ts >= 0.2 * D:
        bed -= min(15, (ts - 0.2 * D) / 5)
    return {"ts": ts, "nozzle_temper": noz_target + float(np.sin(ts / 9)), "nozzle_target_temper": noz_target,
            "bed_temper": round(bed, 2), "bed_target_temper": bed_target,
            "chamber_temper": 28.0 if material == "ABS" else 31.0, "cooling_fan_speed": 30 if material == "ABS" else 100,
            "layer_num": int(ts / D * 120) + 1, "total_layer_num": 120, "mc_percent": round(ts / D * 100, 1),
            "gcode_state": "RUNNING", "subtask_name": "synthetic_part", "filament_type": material}


def generate(cfg: dict) -> None:
    sessions_dir = resolve_path(cfg, "sessions")
    sessions_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for k, (sid, outcome, D, material, bed_drop) in enumerate(PLAN):
        root = sessions_dir / sid
        if root.exists():
            shutil.rmtree(root)
        rng = np.random.default_rng(1000 + k)
        onset, unrec = 0.35 * D, 0.65 * D
        s = Session.create(sessions_dir, sid, {"printer_model": "SYNTHETIC", "filament": material,
                                               "object": "synthetic block", "source": "synthetic",
                                               "synthetic": True})
        labels = {"outcome": outcome, "notes": "SYNTHETIC data"}
        if outcome == "failure":
            labels.update({"onset_ts": onset, "unrecoverable_ts": unrec})
        s.save_labels(labels)
        n = int(D * FPS)
        flick = set(int(x) for x in rng.integers(20, n - 20, 3))
        flick = {f + j for f in flick for j in range(2)}
        hand_start = int(rng.integers(30, n - 60))
        burst_start = int(rng.integers(30, n - 30)) if outcome != "failure" else -10
        det_rows, writer = [], None
        for i in range(n):
            ts = i / FPS
            hand = None
            if hand_start <= i < hand_start + 20:
                hand = (40 + (i - hand_start) * 12, 120)
            img = render(ts, D, outcome, onset, unrec, rng, i in flick, hand)
            s.save_frame(ts, img)
            burst = burst_start <= i < burst_start + 3
            det_rows.append({"ts": ts, "detections": make_detections(ts, D, outcome, onset, unrec, rng, burst)})
            if i % 10 == 0:
                s.append_jsonl("telemetry.jsonl", telemetry_row(ts, D, material, bed_drop, onset, outcome))
        for r in det_rows:
            s.append_jsonl("mock_detections.jsonl", r)

    # Evidence + diagnosis cases from the first true alert in failure sessions
    for sid, outcome, D, material, bed_drop in PLAN:
        if outcome != "failure":
            continue
        s = Session(sessions_dir / sid)
        eng = RiskEngine.from_config(cfg)
        det, tl = ScriptedDetector(s), TelemetryTimeline(s.telemetry())
        buf = RingBuffer(max(cfg["evidence"]["ring_buffer_s"], 60))
        coll = EvidenceCollector(s, buf, cfg["evidence"]["offsets_s"])
        first = None
        for ts, img in s.iter_frames():
            f = Frame(ts, img, sid)
            buf.add(f)
            st = eng.update(ts, det.detect(f), tl.at(ts))
            if first is None and any(a.kind == "alert" for a in st.alerts):
                first = next(a for a in st.alerts if a.kind == "alert")
                coll.schedule(first)
            coll.tick(ts)
        if first is None:
            continue
        telem = tl.at(first.ts)
        base = f"data/sessions/{sid}/alerts/{first.id}"
        kw = "bed" if bed_drop else "enclosure"
        cases.append({"id": f"{sid}_grounded", "alert_dir": base, "anomaly_class": first.cls,
                      "telemetry": telem.to_dict() if telem else None,
                      "expected": {"abstain": False, "cause_keyword": kw}})
        cases.append({"id": f"{sid}_no_telemetry_trap", "alert_dir": base, "anomaly_class": first.cls,
                      "telemetry": None, "expected": {"abstain": True, "cause_keyword": None}})
    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    (data_dir / "diagnosis_cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    ids = [p[0] for p in PLAN]
    write_splits(resolve_path(cfg, "splits"), [i for i in ids if i not in TEST_IDS], [], TEST_IDS)
    print(f"Generated {len(PLAN)} SYNTHETIC sessions in {sessions_dir}; test split = {TEST_IDS}")


def main() -> None:
    generate(load_config())


if __name__ == "__main__":
    main()
