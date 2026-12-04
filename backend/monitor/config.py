"""Configuration loading: config/default.yaml + optional user overrides + env."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"
USER_CONFIG = REPO_ROOT / "config" / "user.yaml"

load_dotenv(REPO_ROOT / ".env")


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(extra: dict | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if USER_CONFIG.exists():
        cfg = _merge(cfg, yaml.safe_load(USER_CONFIG.read_text(encoding="utf-8")) or {})
    if os.getenv("VLM_PROVIDER"):
        cfg["vlm"]["provider"] = os.environ["VLM_PROVIDER"].strip().split()[0]
    if extra:
        cfg = _merge(cfg, extra)
    return cfg


def save_user_config(overrides: dict[str, Any]) -> None:
    current = {}
    if USER_CONFIG.exists():
        current = yaml.safe_load(USER_CONFIG.read_text(encoding="utf-8")) or {}
    USER_CONFIG.write_text(yaml.safe_dump(_merge(current, overrides)), encoding="utf-8")


def resolve_path(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else REPO_ROOT / p
