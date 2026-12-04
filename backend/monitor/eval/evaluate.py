"""Evaluate the risk engine on the Held-out Set across Ablations; write reports/eval_<ts>.{json,md}."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

from ..config import load_config, resolve_path
from ..pipeline import get_detector, load_session_profile, run_offline
from ..risk.engine import ABLATIONS, RiskEngine
from ..sessions.store import Session
from .metrics import aggregate, session_metrics
from .splits import load_splits


def evaluate(cfg: dict, split: str = "test", weights: Optional[str] = None,
             write: bool = True) -> dict[str, Any]:
    sessions_dir = resolve_path(cfg, "sessions")
    splits = load_splits(resolve_path(cfg, "splits"))
    ids = splits[split]
    report: dict[str, Any] = {"split": split, "session_ids": ids, "configs": {},
                              "synthetic": False, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    sessions = [Session(sessions_dir / sid) for sid in ids]
    report["synthetic"] = any(s.meta.get("synthetic") for s in sessions)
    for ablation in ABLATIONS:
        per_session = []
        by_scen: dict[str, list[dict[str, Any]]] = {}
        for s in sessions:
            det = get_detector(s, cfg, weights)
            prof = load_session_profile(s)
            res = run_offline(s, det, RiskEngine.from_config(cfg, ablation, prof))
            m = session_metrics(s.labels(), res["alerts"], res["duration_s"])
            m["session_id"] = s.id
            m["scenario"] = s.meta.get("scenario", "default")
            m["has_profile"] = prof is not None
            per_session.append(m)
            by_scen.setdefault(m["scenario"], []).append(m)
        report["configs"][ablation] = {
            "aggregate": aggregate(per_session),
            "by_scenario": {k: aggregate(v) for k, v in by_scen.items()},
            "per_session": per_session,
        }

    max_faph = cfg["intervention"]["auto_pause_gate"]["max_faph"]
    full = report["configs"]["full"]["aggregate"]
    gate = {}
    for cls, cat in cfg["classes"].items():
        if cat == "quality_defect":
            continue
        faph = full["faph_by_class"].get(cls, 0.0)
        ok = faph <= max_faph and full["sessions"] > 0
        gate[cls] = {"faph": faph, "max_faph": max_faph, "pass": ok and not report["synthetic"]}
        if report["synthetic"]:
            gate[cls]["reason"] = "synthetic data cannot open the Auto-Pause Gate"
    report["gate"] = gate
    if write:
        out = resolve_path(cfg, "reports")
        out.mkdir(parents=True, exist_ok=True)
        stem = "eval_" + time.strftime("%Y%m%d_%H%M%S")
        (out / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / f"{stem}.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def _fmt(v: Any, nd: int = 2) -> str:
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def to_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Evaluation ({report['split']} split, {len(report['session_ids'])} sessions)", ""]
    if report["synthetic"]:
        lines += ["> **SYNTHETIC data**: these numbers demonstrate the pipeline only and say nothing about real printers.", ""]
    lines += ["| Config | FAPH | False alarms | Failure recall | Median lead time (s) | Median latency (s) |",
              "|---|---|---|---|---|---|"]
    for name, c in report["configs"].items():
        a = c["aggregate"]
        lines.append(f"| {name} | {_fmt(a['faph'])} | {a['false_alarms']} | {_fmt(a['failure_recall'])} | "
                     f"{_fmt(a['median_lead_time_s'], 1)} | {_fmt(a['median_detection_latency_s'], 1)} |")
    lines += ["", "## Auto-Pause Gate (full config)", "", "| Class | FAPH | Max FAPH | Pass |", "|---|---|---|---|"]
    for cls, g in report["gate"].items():
        lines.append(f"| {cls} | {_fmt(g['faph'])} | {g['max_faph']} | "
                     f"{'yes' if g['pass'] else 'no'}{' (' + g['reason'] + ')' if g.get('reason') else ''} |")
    scens = list(report["configs"]["full"].get("by_scenario", {}).keys())
    if len(scens) > 1 or (scens and scens != ["default"]):
        lines += ["", "## Per-Scenario Breakdown (`full` vs `vision_telemetry`)", "",
                  "| Scenario | Sessions | Recall (full / vt) | Median Lead Time s (full / vt) | False Alarms (full / vt) |",
                  "|---|---|---|---|---|"]
        for sc in scens:
            af = report["configs"]["full"]["by_scenario"][sc]
            av = report["configs"]["vision_telemetry"]["by_scenario"][sc]
            lines.append(
                f"| {sc} | {af['sessions']} | {_fmt(af['failure_recall'])} / {_fmt(av['failure_recall'])} | "
                f"{_fmt(af['median_lead_time_s'], 1)} / {_fmt(av['median_lead_time_s'], 1)} | "
                f"{af['false_alarms']} / {av['false_alarms']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate on the Held-out Set")
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()
    rep = evaluate(load_config(), args.split, args.weights)
    print(to_markdown(rep))


if __name__ == "__main__":
    main()
