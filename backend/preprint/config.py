"""Config loader for the pre-print context (config/default.yaml + config/user.yaml)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(root: Path | None = None) -> dict[str, Any]:
    root = root or ROOT
    cfg: dict[str, Any] = {}
    for name in ("default.yaml", "user.yaml"):
        p = root / "config" / name
        if p.exists():
            cfg = _merge(cfg, yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    return cfg


@lru_cache(maxsize=1)
def preprint_cfg() -> dict[str, Any]:
    return load_config()["preprint"]
