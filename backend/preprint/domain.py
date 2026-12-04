"""Pre-print domain types (see backend/preprint/GLOSSARY.md)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import numpy as np

MATERIALS = ("PLA", "PETG", "ABS", "ASA")


@dataclass
class ProcessContext:
    material: str = "PLA"
    layer_height_mm: float = 0.2
    brim_enabled: bool = False
    brim_width_mm: float = 5.0
    supports_enabled: bool = False

    def __post_init__(self) -> None:
        self.material = str(self.material).upper()
        if self.material not in MATERIALS:
            raise ValueError(f"unknown material {self.material}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProcessContext":
        names = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class VoxelModel:
    """Placed voxel grid. Index order (i, j, k) = (x, y, z); k=0 is the bed layer."""

    occ: np.ndarray        # bool (nx, ny, nz): model voxels
    pitch_mm: float
    origin_mm: np.ndarray  # (3,) world coordinate of the corner of voxel (0,0,0)
    brim: np.ndarray       # bool: brim voxels (k=0 only, outside the model footprint)
    support: np.ndarray    # bool: support voxels (outside the model)
    overhang: np.ndarray   # bool: unsupported overhang voxels (subset of occ)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.occ.shape)  # type: ignore[return-value]

    @property
    def solid(self) -> np.ndarray:
        return self.occ | self.brim | self.support

    def centers_mm(self, mask: Optional[np.ndarray] = None) -> np.ndarray:
        m = self.solid if mask is None else mask
        idx = np.argwhere(m)
        return self.origin_mm[None, :] + (idx + 0.5) * self.pitch_mm

    @property
    def height_mm(self) -> float:
        ks = np.flatnonzero(self.occ.any(axis=(0, 1)))
        return float((ks.max() + 1) * self.pitch_mm) if len(ks) else 0.0

    def total_layers(self, layer_height_mm: float) -> int:
        return max(1, int(np.ceil(self.height_mm / layer_height_mm - 1e-9)))

    def layer_of_z(self, z_mm: float, layer_height_mm: float) -> int:
        return int(np.floor(z_mm / layer_height_mm + 1e-9)) + 1


@dataclass
class Hotspot:
    id: str
    kind: str              # peel | cantilever | overhang
    anomaly_class: str     # warping | part_shift | spaghetti  (detachment shares cantilever)
    center_mm: list[float]
    bbox_mm: list[float]   # [x0, y0, z0, x1, y1, z1]
    layer_start: int
    layer_end: int
    peak_index: float
    prior_strength: float
    n_voxels: int = 0
    level: str = "hotspot"  # hotspot | watch

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Hotspot":
        names = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class PrintRiskProfile:
    id: str
    model_name: str
    model_hash: str
    process_context: ProcessContext
    rotation_deg: float
    escalated: bool
    escalation_reasons: list[str]
    hotspots: list[Hotspot]
    rois: dict[str, Optional[list[float]]] = field(default_factory=dict)   # hotspot id -> [u1,v1,u2,v2]
    occluded: dict[str, bool] = field(default_factory=dict)
    recommended_rotation_deg: Optional[float] = None
    total_layers: int = 0
    calibrated: bool = False
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model_name": self.model_name,
            "model_hash": self.model_hash,
            "process_context": self.process_context.to_dict(),
            "rotation_deg": self.rotation_deg,
            "escalated": self.escalated,
            "escalation_reasons": list(self.escalation_reasons),
            "hotspots": [h.to_dict() for h in self.hotspots],
            "rois": self.rois,
            "occluded": self.occluded,
            "recommended_rotation_deg": self.recommended_rotation_deg,
            "total_layers": self.total_layers,
            "calibrated": self.calibrated,
            "synthetic": self.synthetic,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PrintRiskProfile":
        return cls(
            id=d["id"],
            model_name=d.get("model_name", ""),
            model_hash=d.get("model_hash", ""),
            process_context=ProcessContext.from_dict(d.get("process_context", {})),
            rotation_deg=float(d.get("rotation_deg", 0.0)),
            escalated=bool(d.get("escalated", False)),
            escalation_reasons=list(d.get("escalation_reasons", [])),
            hotspots=[Hotspot.from_dict(h) for h in d.get("hotspots", [])],
            rois={k: v for k, v in d.get("rois", {}).items()},
            occluded={k: bool(v) for k, v in d.get("occluded", {}).items()},
            recommended_rotation_deg=d.get("recommended_rotation_deg"),
            total_layers=int(d.get("total_layers", 0)),
            calibrated=bool(d.get("calibrated", False)),
            synthetic=bool(d.get("synthetic", True)),
        )

    def hotspot(self, hid: str) -> Optional[Hotspot]:
        for h in self.hotspots:
            if h.id == hid:
                return h
        return None


def hash_array(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]
