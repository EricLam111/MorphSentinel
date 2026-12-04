"""Diagnosis: structured, evidence-grounded explanation of an Alert, with Abstention."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Optional, Protocol

import cv2
import yaml

from ..domain import TelemetrySnapshot

TELEMETRY_FIELDS = ["nozzle_temper", "nozzle_target_temper", "bed_temper", "bed_target_temper",
                    "chamber_temper", "cooling_fan_speed", "layer_num", "total_layer_num",
                    "filament_type"]

SCHEMA_DOC = (
    '{"anomaly_class": str, "visual_evidence": str (what changed across the frames), '
    '"telemetry_evidence": [{"field": str, "value": any}] (only fields present in the telemetry JSON), '
    '"confidence": "low"|"medium"|"high", "abstain": bool, "abstain_reason": str|null, '
    '"checks": [str] (ranked troubleshooting checks), '
    '"hotspot_ids": [str] (optional; only ids listed in the Print Risk Profile hotspots)}'
)


def abstention(cls: str, reason: str) -> dict[str, Any]:
    return {"anomaly_class": cls, "visual_evidence": "", "telemetry_evidence": [],
            "confidence": "low", "abstain": True, "abstain_reason": reason, "checks": []}


def validate(result: dict[str, Any], telemetry: Optional[TelemetrySnapshot], n_frames: int,
             profile: Any = None) -> dict[str, Any]:
    """Post-validator: never trust a cause that cites missing telemetry, unknown hotspots or lacks multi-frame evidence."""
    cls = result.get("anomaly_class", "unknown")
    if n_frames < 3:
        return abstention(cls, "Fewer than 3 Evidence Strip frames; refusing to diagnose from a single image.")
    if result.get("abstain"):
        result.setdefault("abstain_reason", "model abstained")
        return result
    known = {h.id for h in profile.hotspots} if profile is not None else set()
    for hid in result.get("hotspot_ids", []) or []:
        if hid not in known:
            return abstention(cls, f"Cited hotspot '{hid}' is not in the Print Risk Profile.")
    tdict = telemetry.to_dict() if telemetry else {}
    for item in result.get("telemetry_evidence", []) or []:
        if tdict.get(item.get("field")) is None:
            return abstention(cls, f"Cited telemetry field '{item.get('field')}' is not available.")
    if not result.get("telemetry_evidence"):
        return abstention(cls, "No telemetry evidence supports a specific cause.")
    return result


class VlmProvider(Protocol):
    def complete(self, system: str, user: str, images_b64: list[str]) -> dict[str, Any]: ...


class OpenAICompatibleProvider:
    """Used for both OpenAI and Qwen (DashScope OpenAI-compatible endpoint)."""

    def __init__(self, api_key: str, model: str, base_url: Optional[str] = None):
        from openai import OpenAI  # lazy
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def complete(self, system: str, user: str, images_b64: list[str]) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        for b in images_b64:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
        resp = self.client.chat.completions.create(
            model=self.model, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}])
        return json.loads(resp.choices[0].message.content)


def _bed_low(t): return t.bed_temper is not None and t.bed_target_temper is not None and t.bed_temper < t.bed_target_temper - 5
def _open_chamber(t): return t.chamber_temper is not None and t.chamber_temper < 35 and (t.filament_type or "").upper() in ("ABS", "ASA", "PETG")
def _fan_high(t): return t.cooling_fan_speed is not None and t.cooling_fan_speed >= 70 and t.layer_num is not None and t.layer_num <= 5
def _early(t): return t.layer_num is not None and t.layer_num <= 5
def _nozzle_hot(t): return t.nozzle_temper is not None and t.nozzle_target_temper is not None and t.nozzle_temper > t.nozzle_target_temper + 5
def _has_filament(t): return bool(t.filament_type)

INDICATORS = {
    "Bed temperature too low": (_bed_low, ["bed_temper", "bed_target_temper"]),
    "Open enclosure": (_open_chamber, ["chamber_temper", "filament_type"]),
    "Cooling fan too strong": (_fan_high, ["cooling_fan_speed", "layer_num"]),
    "First layer did not adhere": (lambda t: _early(t) or _bed_low(t), ["layer_num"]),
    "Nozzle temperature too high": (_nozzle_hot, ["nozzle_temper", "nozzle_target_temper"]),
}


class RuleBasedProvider:
    """Offline fallback: matches the rulebook against telemetry. Abstains when nothing corroborates."""

    def __init__(self, rulebook_path: Path):
        self.rulebook = yaml.safe_load(Path(rulebook_path).read_text(encoding="utf-8"))

    def diagnose(self, cls: str, telemetry: Optional[TelemetrySnapshot], n_frames: int,
                 hotspots: Optional[list] = None) -> dict[str, Any]:
        if telemetry is None:
            return abstention(cls, "No telemetry available; cannot ground a cause.")
        supported, checks = [], []
        tdict = telemetry.to_dict()
        for cause in self.rulebook.get(cls, []):
            for key, (pred, fields) in INDICATORS.items():
                if cause["cause"].startswith(key) and pred(telemetry):
                    supported.append({"cause": cause["cause"], "fields": fields})
                    checks.append(cause["check"])
        if not supported:
            return abstention(cls, "Telemetry does not corroborate any known cause; manual inspection needed.")
        evidence = [{"field": f, "value": tdict[f]} for s in supported for f in s["fields"]
                    if tdict.get(f) is not None]
        out = {"anomaly_class": cls,
               "visual_evidence": "Anomaly persisted across the Evidence Strip (rule-based; no image model used).",
               "telemetry_evidence": evidence, "confidence": "medium", "abstain": False,
               "abstain_reason": None, "checks": checks,
               "suspected_causes": [s["cause"] for s in supported]}
        if hotspots:
            out["hotspot_ids"] = [h.id for h in hotspots]
            out["physics_evidence"] = "; ".join(
                f"pre-print {h.kind} hotspot {h.id} (peak index {h.peak_index:.2f}, layers {h.layer_start}-{h.layer_end})"
                for h in hotspots)
        return out


def _encode(path: Path) -> str:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    if max(h, w) > 768:
        s = 768 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
    ok, buf = cv2.imencode(".jpg", img)
    return base64.b64encode(buf.tobytes()).decode()


SYSTEM = ("You diagnose 3D print anomalies from an ordered Evidence Strip (frames from earlier to later) and "
          "printer telemetry. Never conclude a cause from one image. Only cite telemetry fields that exist in "
          "the JSON. If evidence is insufficient or contradictory, set abstain=true. Reply with JSON: " + SCHEMA_DOC)


def build_provider(cfg: dict) -> Optional[VlmProvider]:
    v = cfg["vlm"]
    p = v.get("provider", "none")
    if p == "openai" and os.getenv("OPENAI_API_KEY"):
        return OpenAICompatibleProvider(os.environ["OPENAI_API_KEY"], v["openai_model"])
    if p == "qwen" and os.getenv("DASHSCOPE_API_KEY"):
        return OpenAICompatibleProvider(os.environ["DASHSCOPE_API_KEY"], v["qwen_model"], v["qwen_base_url"])
    return None


def diagnose_alert(alert_dir: Path, cls: str, telemetry: Optional[TelemetrySnapshot],
                   rulebook_path: Path, provider: Optional[VlmProvider] = None,
                   use_cache: bool = True, profile: Any = None,
                   hotspot_ids: Optional[list[str]] = None) -> dict[str, Any]:
    cache = Path(alert_dir) / "diagnosis.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    info = json.loads((Path(alert_dir) / "evidence.json").read_text(encoding="utf-8"))
    files = [Path(alert_dir) / f["file"] for f in info["frames"]]
    n = len(files)
    matched = [h for h in (profile.hotspots if profile is not None else []) if h.id in (hotspot_ids or [])]
    if n < 3:
        result = abstention(cls, "Fewer than 3 Evidence Strip frames; refusing to diagnose from a single image.")
    elif provider is None:
        result = validate(RuleBasedProvider(rulebook_path).diagnose(cls, telemetry, n, matched), telemetry, n, profile)
    else:
        rb = yaml.safe_load(Path(rulebook_path).read_text(encoding="utf-8")).get(cls, [])
        user = (f"Anomaly class from detector: {cls}\nFrame offsets (s): {[f['offset_s'] for f in info['frames']]}\n"
                f"Telemetry JSON: {json.dumps(telemetry.to_dict() if telemetry else None)}\n"
                f"Print Risk Profile hotspots: {json.dumps([h.to_dict() for h in (profile.hotspots if profile else [])])}\n"
                f"Known causes and checks: {json.dumps(rb)}")
        try:
            raw = provider.complete(SYSTEM, user, [_encode(f) for f in files])
            raw.setdefault("anomaly_class", cls)
            result = validate(raw, telemetry, n, profile)
        except Exception as e:  # network/model failure must not break monitoring
            result = abstention(cls, f"Diagnosis provider failed: {e}")
    cache.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
