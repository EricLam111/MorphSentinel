"""Core domain types (see GLOSSARY.md)."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Optional

import numpy as np


class Category(str, Enum):
    PRECURSOR = "precursor"
    FAILURE = "failure"
    QUALITY_DEFECT = "quality_defect"


class RiskLevel(str, Enum):
    NORMAL = "normal"
    WATCH = "watch"
    WARNING = "warning"
    DANGER = "danger"


class InterventionLevel(str, Enum):
    SHADOW = "shadow"
    CONFIRM = "confirm"
    AUTO_PAUSE = "auto_pause"


LEVEL_ORDER = [RiskLevel.NORMAL, RiskLevel.WATCH, RiskLevel.WARNING, RiskLevel.DANGER]


@dataclass
class Frame:
    ts: float  # seconds since session start
    image: np.ndarray  # BGR
    source_id: str = ""


@dataclass
class Detection:
    cls: str
    conf: float
    bbox: Optional[tuple[float, float, float, float]] = None  # x1,y1,x2,y2 normalized or pixels


@dataclass
class TelemetrySnapshot:
    ts: float = 0.0
    nozzle_temper: Optional[float] = None
    nozzle_target_temper: Optional[float] = None
    bed_temper: Optional[float] = None
    bed_target_temper: Optional[float] = None
    chamber_temper: Optional[float] = None
    cooling_fan_speed: Optional[float] = None
    layer_num: Optional[int] = None
    total_layer_num: Optional[int] = None
    mc_percent: Optional[float] = None
    gcode_state: Optional[str] = None
    subtask_name: Optional[str] = None
    filament_type: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TelemetrySnapshot":
        names = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Alert:
    id: str
    ts: float
    cls: str
    category: Category
    level: RiskLevel
    risk: float
    kind: str  # "alert" | "failure_alarm" | "quality_alert"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        d["level"] = self.level.value
        return d


@dataclass
class RiskState:
    ts: float
    per_class: dict[str, float] = field(default_factory=dict)
    risk: float = 0.0
    level: RiskLevel = RiskLevel.NORMAL
    alerts: list[Alert] = field(default_factory=list)
    suspicions: list[str] = field(default_factory=list)
    prior: dict[str, float] = field(default_factory=dict)              # Spatiotemporal Prior strength per class
    prior_hotspots: dict[str, list[str]] = field(default_factory=dict)  # matched hotspot ids per class

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "per_class": self.per_class,
            "risk": self.risk,
            "level": self.level.value,
            "alerts": [a.to_dict() for a in self.alerts],
            "suspicions": self.suspicions,
            "prior": self.prior,
            "prior_hotspots": self.prior_hotspots,
        }
