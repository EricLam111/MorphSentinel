"""Risk engine: temporal confirmation of Suspicions into Alerts, Risk Score, telemetry modifier and the
Spatiotemporal Prior (one-way sensitivity boost, see backend/monitor/docs/adr/0001)."""
from __future__ import annotations

import uuid
from collections import defaultdict, deque
from typing import Any, Optional

from ..domain import (
    LEVEL_ORDER, Alert, Category, Detection, RiskLevel, RiskState, TelemetrySnapshot,
)

ABLATIONS = ("full", "vision_telemetry", "vision_only", "single_frame", "no_trend", "no_telemetry")

# anomaly class -> anomaly_class of the pre-print Hotspot that can prime it
HOTSPOT_CLASS_FOR = {"warping": "warping", "part_shift": "part_shift", "detachment": "part_shift",
                     "spaghetti": "spaghetti"}


class _ClassState:
    def __init__(self, n: int):
        self.ema = 0.0
        self.susp: deque[bool] = deque(maxlen=n)
        self.pri: deque[float] = deque(maxlen=n)
        self.hist: deque[tuple[float, float]] = deque()  # (ts, ema)
        self.last_alert_ts: Optional[float] = None


def _as_profile(p: Any):
    if p is None:
        return None
    if isinstance(p, dict):
        from preprint.domain import PrintRiskProfile
        return PrintRiskProfile.from_dict(p)
    return p


def _norm_box(box, frame_size) -> Optional[tuple[float, float, float, float]]:
    """bbox as normalized x1,y1,x2,y2; pixel boxes are divided by the frame size."""
    if box is None:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    if max(x1, y1, x2, y2) > 1.5:
        if not frame_size:
            return None
        w, h = frame_size
        x1, x2, y1, y2 = x1 / w, x2 / w, y1 / h, y2 / h
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


class RiskEngine:
    def __init__(self, cfg: dict, ablation: str = "full", risk_profile: Any = None):
        if ablation not in ABLATIONS:
            raise ValueError(f"unknown ablation {ablation}")
        self.ablation = ablation
        r = cfg["risk"]
        self.classes: dict[str, Category] = {k: Category(v) for k, v in cfg["classes"].items()}
        self.alpha = 1.0 if ablation == "single_frame" else r["ema_alpha"]
        self.k = 1 if ablation == "single_frame" else r["persistence_k"]
        self.n = 1 if ablation == "single_frame" else r["persistence_n"]
        self.thr = r["suspicion_threshold"]
        self.levels = r["level_thresholds"]
        self.trend_window = r["trend_window_s"]
        self.trend_bonus_max = 0.0 if ablation in ("no_trend", "single_frame") else r["trend_bonus_max"]
        self.cooldown = r["alert_cooldown_s"]
        self.tm = cfg["telemetry_modifier"]
        self.use_telemetry = ablation not in ("no_telemetry", "vision_only", "single_frame")
        self.profile = _as_profile(risk_profile)
        pc = cfg.get("prior", {})
        self.drop = pc.get("threshold_drop", 0.12)
        self.min_thr = pc.get("min_threshold", 0.38)
        self.relaxed_k = pc.get("relaxed_k", 3)
        self.relaxed_min_strength = pc.get("relaxed_k_min_strength", 0.5)
        self.gain = pc.get("score_gain", 0.4)
        # the prior exists only in the full system and only when a Print Risk Profile is bound
        self.use_prior = ablation == "full" and self.profile is not None
        self.state = {c: _ClassState(self.n) for c in self.classes}

    @classmethod
    def from_config(cls, cfg: dict, ablation: str = "full", risk_profile: Any = None) -> "RiskEngine":
        return cls(cfg, ablation, risk_profile)

    # ---- helpers
    def level_for(self, score: float) -> RiskLevel:
        if score >= self.levels["danger"]:
            return RiskLevel.DANGER
        if score >= self.levels["warning"]:
            return RiskLevel.WARNING
        if score >= self.levels["watch"]:
            return RiskLevel.WATCH
        return RiskLevel.NORMAL

    def telemetry_modifier(self, t: Optional[TelemetrySnapshot]) -> float:
        if t is None or not self.use_telemetry:
            return 1.0
        m = self.tm
        f = 1.0
        mat = (t.filament_type or "").upper()
        if mat in m["enclosure_free_materials"] and t.chamber_temper is not None \
                and t.chamber_temper < m["chamber_temp_min"]:
            f *= m["chamber_factor"]
        if t.bed_temper is not None and t.bed_target_temper and \
                t.bed_temper < t.bed_target_temper - m["bed_drop_margin"]:
            f *= m["bed_factor"]
        if t.layer_num is not None and t.layer_num <= m["early_layers"]:
            f *= m["early_layer_factor"]
        lo, hi = m["clamp"]
        return max(lo, min(hi, f))

    def _trend_delta(self, st: _ClassState, ts: float) -> float:
        for hts, hv in st.hist:
            if hts >= ts - self.trend_window:
                return st.ema - hv
        return 0.0

    def _active_hotspots(self, cls: str, layer: Optional[int]) -> list[tuple[Any, Optional[tuple]]]:
        """Hotspots of the Print Risk Profile that currently prime `cls` (matching class and layer window)."""
        if not self.use_prior or layer is None or cls not in HOTSPOT_CLASS_FOR:
            return []
        want = HOTSPOT_CLASS_FOR[cls]
        out = []
        for h in self.profile.hotspots:
            if h.anomaly_class == want and h.layer_start <= layer <= h.layer_end:
                roi = self.profile.rois.get(h.id)
                out.append((h, tuple(roi) if roi else None))
        return out

    @staticmethod
    def _in_roi(det: Detection, roi: Optional[tuple], frame_size) -> bool:
        """No ROI (uncalibrated) or no bbox -> layer-only match; otherwise the boxes must intersect."""
        if roi is None:
            return True
        box = _norm_box(det.bbox, frame_size)
        if box is None:
            return True
        return not (box[2] < roi[0] or box[0] > roi[2] or box[3] < roi[1] or box[1] > roi[3])

    # ---- main
    def update(self, ts: float, detections: list[Detection],
               telemetry: Optional[TelemetrySnapshot] = None,
               frame_size: Optional[tuple[int, int]] = None) -> RiskState:
        best: dict[str, float] = {}
        by_cls: dict[str, list[Detection]] = defaultdict(list)
        for d in detections:
            if d.cls in self.state:
                best[d.cls] = max(best.get(d.cls, 0.0), d.conf)
                by_cls[d.cls].append(d)
        mod = self.telemetry_modifier(telemetry)
        layer = telemetry.layer_num if telemetry is not None else None

        per_class: dict[str, float] = {}
        alerts: list[Alert] = []
        suspicions: list[str] = []
        prior_out: dict[str, float] = {}
        prior_hs: dict[str, list[str]] = {}
        overall = 0.0
        failure_confirmed = False

        for cls, st in self.state.items():
            conf = best.get(cls, 0.0)
            st.ema = self.alpha * conf + (1 - self.alpha) * st.ema

            # Suspicion, possibly with a lowered threshold inside a matched Hotspot window / ROI
            suspicious = conf >= self.thr
            p_frame = 0.0
            matched: list[str] = []
            active = self._active_hotspots(cls, layer)
            if active:
                suspicious = False
                for d in by_cls.get(cls, []):
                    pd, ids = 0.0, []
                    for h, roi in active:
                        if self._in_roi(d, roi, frame_size):
                            pd = max(pd, h.prior_strength)
                            ids.append(h.id)
                    thr_eff = max(self.min_thr, self.thr - self.drop * pd) if pd > 0 else self.thr
                    if d.conf >= thr_eff:
                        suspicious = True
                        if pd > 0:
                            p_frame = max(p_frame, pd)
                            matched.extend(i for i in ids if i not in matched)
            st.susp.append(suspicious)
            st.pri.append(p_frame)
            p_eff = max(st.pri) if st.pri else 0.0
            prior_out[cls] = round(p_eff, 4)
            prior_hs[cls] = matched
            if suspicious:
                suspicions.append(cls)
            st.hist.append((ts, st.ema))
            while st.hist and st.hist[0][0] < ts - self.trend_window - 1e-9:
                st.hist.popleft()

            k_eff = self.k
            if p_eff >= self.relaxed_min_strength and not (self.n == 1):
                k_eff = min(self.k, self.relaxed_k)   # never below relaxed_k (3): no single-frame trigger

            cat = self.classes[cls]
            persistent = sum(st.susp) >= k_eff and len(st.susp) >= min(k_eff, self.n)
            if persistent:
                bonus = self.trend_bonus_max * max(0.0, min(1.0, self._trend_delta(st, ts) / 0.5))
                score = st.ema + bonus
                if cat == Category.PRECURSOR:
                    score *= mod  # modifier only after persistence: cannot trigger alone
                if p_eff > 0:
                    score *= 1.0 + self.gain * p_eff
                score = max(0.0, min(1.0, score))
            else:
                score = min(st.ema, self.levels["warning"] - 0.01)
            per_class[cls] = round(score, 4)

            if persistent:
                kind = None
                level = self.level_for(score)
                if cat == Category.FAILURE:
                    kind, level = "failure_alarm", RiskLevel.DANGER
                    failure_confirmed = True
                elif cat == Category.QUALITY_DEFECT:
                    if score >= self.levels["warning"]:
                        kind = "quality_alert"
                        if LEVEL_ORDER.index(level) > LEVEL_ORDER.index(RiskLevel.WARNING):
                            level = RiskLevel.WARNING
                elif score >= self.levels["warning"]:
                    kind = "alert"
                if kind and (st.last_alert_ts is None or ts - st.last_alert_ts >= self.cooldown):
                    st.last_alert_ts = ts
                    alerts.append(Alert(id=uuid.uuid4().hex[:8], ts=ts, cls=cls, category=cat,
                                        level=level, risk=score, kind=kind))
            if cat != Category.QUALITY_DEFECT:
                overall = max(overall, score)

        level = RiskLevel.DANGER if failure_confirmed else self.level_for(overall)
        return RiskState(ts=ts, per_class=per_class, risk=round(overall, 4), level=level,
                         alerts=alerts, suspicions=suspicions, prior=prior_out, prior_hotspots=prior_hs)
