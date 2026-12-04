"""Evaluation metrics per GLOSSARY.md: FAPH, Lead Time, Detection Latency, failure recall."""
from __future__ import annotations

from statistics import median
from typing import Any, Optional

TRUE_KINDS = ("alert", "failure_alarm")


def session_metrics(labels: dict[str, Any], alerts: list[dict[str, Any]], duration_s: float) -> dict[str, Any]:
    outcome = labels.get("outcome")
    onset = labels.get("onset_ts")
    unrec = labels.get("unrecoverable_ts")
    intervening = [a for a in alerts if a["kind"] in TRUE_KINDS]
    quality = [a for a in alerts if a["kind"] == "quality_alert"]
    is_failure = outcome == "failure" and onset is not None
    true_alerts, false_alarms = [], []
    for a in intervening:
        if is_failure and a["ts"] >= onset:
            true_alerts.append(a)
        else:
            false_alarms.append(a)
    first = min(true_alerts, key=lambda a: a["ts"]) if true_alerts else None
    m: dict[str, Any] = {
        "outcome": outcome, "hours": duration_s / 3600.0,
        "false_alarms": len(false_alarms), "false_alarm_classes": [a["cls"] for a in false_alarms],
        "quality_alerts": len(quality), "is_failure": is_failure,
        "detected": False, "lead_time_s": None, "detection_latency_s": None,
    }
    if is_failure:
        if first is not None:
            m["detection_latency_s"] = first["ts"] - onset
            if unrec is not None:
                m["lead_time_s"] = unrec - first["ts"]
                m["detected"] = first["ts"] < unrec
            else:
                m["detected"] = True
    return m


def aggregate(per_session: list[dict[str, Any]]) -> dict[str, Any]:
    hours = sum(s["hours"] for s in per_session) or 1e-9
    fa = sum(s["false_alarms"] for s in per_session)
    failures = [s for s in per_session if s["is_failure"]]
    detected = [s for s in failures if s["detected"]]
    leads = [s["lead_time_s"] for s in detected if s["lead_time_s"] is not None]
    lats = [s["detection_latency_s"] for s in failures if s["detection_latency_s"] is not None]
    per_class: dict[str, int] = {}
    for s in per_session:
        for c in s["false_alarm_classes"]:
            per_class[c] = per_class.get(c, 0) + 1
    return {
        "sessions": len(per_session), "hours": hours, "false_alarms": fa, "faph": fa / hours,
        "faph_by_class": {c: n / hours for c, n in per_class.items()},
        "failure_sessions": len(failures), "failure_recall": (len(detected) / len(failures)) if failures else None,
        "median_lead_time_s": median(leads) if leads else None,
        "median_detection_latency_s": median(lats) if lats else None,
        "quality_alerts": sum(s["quality_alerts"] for s in per_session),
    }
