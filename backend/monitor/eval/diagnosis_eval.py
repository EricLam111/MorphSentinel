"""Diagnosis ablation: image-only single frame vs Evidence Strip + telemetry. Skips without an API key.

data/diagnosis_cases.json: [{id, alert_dir, anomaly_class, telemetry|null, expected: {abstain: bool, cause_keyword: str|null}}]
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import REPO_ROOT, load_config, resolve_path
from ..diagnosis.diagnose import (SCHEMA_DOC, SYSTEM, _encode, abstention, build_provider, validate)
from ..domain import TelemetrySnapshot


def run(cfg: dict) -> dict[str, Any]:
    provider = build_provider(cfg)
    if provider is None:
        return {"skipped": True, "reason": "No VLM provider/API key configured (see .env.example)."}
    cases_path = REPO_ROOT / "data" / "diagnosis_cases.json"
    if not cases_path.exists():
        return {"skipped": True, "reason": "data/diagnosis_cases.json not found."}
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    out = {"skipped": False, "single_image": [], "strip_telemetry": []}
    for c in cases:
        adir = REPO_ROOT / c["alert_dir"]
        info = json.loads((adir / "evidence.json").read_text(encoding="utf-8"))
        files = [adir / f["file"] for f in info["frames"]]
        tel = TelemetrySnapshot.from_dict(c["telemetry"]) if c.get("telemetry") else None
        for mode, imgs, t in (("single_image", files[-2:-1] or files[:1], None), ("strip_telemetry", files, tel)):
            user = f"Anomaly class: {c['anomaly_class']}\nTelemetry JSON: {json.dumps(t.to_dict() if t else None)}"
            try:
                raw = provider.complete(SYSTEM, user, [_encode(f) for f in imgs])
                raw.setdefault("anomaly_class", c["anomaly_class"])
                res = validate(raw, t, len(imgs)) if mode == "strip_telemetry" else raw
            except Exception as e:
                res = abstention(c["anomaly_class"], str(e))
            exp = c["expected"]
            cause_text = json.dumps(res).lower()
            correct = (res.get("abstain") is True) if exp["abstain"] else (
                not res.get("abstain") and (exp.get("cause_keyword") or "").lower() in cause_text)
            hallucinated = exp["abstain"] and not res.get("abstain")
            out[mode].append({"id": c["id"], "correct": correct, "hallucinated": bool(hallucinated)})
    for mode in ("single_image", "strip_telemetry"):
        rows = out[mode]
        out[mode + "_summary"] = {"accuracy": sum(r["correct"] for r in rows) / max(1, len(rows)),
                                  "hallucination_rate": sum(r["hallucinated"] for r in rows) / max(1, len(rows))}
    return out


if __name__ == "__main__":
    print(json.dumps(run(load_config()), indent=2))
