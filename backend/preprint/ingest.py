"""Load a Print Model mesh and infer the Process Context from .3mf / .gcode metadata."""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from typing import Optional, Union

import numpy as np
import trimesh

from .domain import ProcessContext, MATERIALS

_MATERIAL_RE = re.compile(r"\b(PLA|PETG|ABS|ASA)\b", re.I)


def load_mesh(path_or_bytes: Union[str, Path, bytes], file_type: Optional[str] = None) -> trimesh.Trimesh:
    if isinstance(path_or_bytes, (str, Path)):
        p = Path(path_or_bytes)
        file_type = file_type or p.suffix.lstrip(".").lower()
        loaded = trimesh.load(str(p), file_type=file_type, force="mesh")
    else:
        loaded = trimesh.load(io.BytesIO(path_or_bytes), file_type=file_type or "stl", force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError("no triangle mesh found in file")
    return loaded


def _to_bool(v) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", "no_brim"):
        return False
    return None


def _apply_kv(ctx: dict, key: str, value) -> None:
    k = key.strip().lower()
    if isinstance(value, list) and value:
        value = value[0]
    if k in ("filament_type", "material"):
        m = _MATERIAL_RE.search(str(value))
        if m:
            ctx["material"] = m.group(1).upper()
    elif k in ("layer_height", "layer_height_mm"):
        try:
            ctx["layer_height_mm"] = float(value)
        except ValueError:
            pass
    elif k in ("brim_width",):
        try:
            w = float(value)
            ctx["brim_width_mm"] = w if w > 0 else ctx.get("brim_width_mm", 5.0)
            ctx.setdefault("brim_enabled", w > 0)
        except ValueError:
            pass
    elif k in ("brim_type",):
        s = str(value).strip().lower()
        ctx["brim_enabled"] = s not in ("no_brim", "none", "0", "")
    elif k in ("enable_support", "support_material", "supports_enabled"):
        b = _to_bool(value)
        if b is not None:
            ctx["supports_enabled"] = b


def parse_gcode_header(text: str) -> dict:
    ctx: dict = {}
    for line in text.splitlines()[:400]:
        if not line.startswith(";"):
            continue
        body = line.lstrip("; ").strip()
        if "=" in body:
            k, v = body.split("=", 1)
            _apply_kv(ctx, k, v.strip())
        elif ":" in body:
            k, v = body.split(":", 1)
            _apply_kv(ctx, k, v.strip())
    return ctx


def parse_3mf_settings(data: bytes) -> dict:
    ctx: dict = {}
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return ctx
    for name in zf.namelist():
        low = name.lower()
        if not (low.startswith("metadata/") and low.endswith((".config", ".json", ".xml"))):
            continue
        raw = zf.read(name).decode("utf-8", errors="ignore")
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _apply_kv(ctx, k, v)
                continue
        except json.JSONDecodeError:
            pass
        for m in re.finditer(r'key="([^"]+)"\s+value="([^"]*)"', raw):
            _apply_kv(ctx, m.group(1), m.group(2))
        for line in raw.splitlines():
            if "=" in line and not line.strip().startswith("<"):
                k, v = line.split("=", 1)
                _apply_kv(ctx, k, v.strip())
    return ctx


def infer_process_context(path_or_bytes: Union[str, Path, bytes], file_type: Optional[str] = None,
                          base: Optional[ProcessContext] = None) -> ProcessContext:
    """Best-effort extraction; anything missing keeps the value from `base` (or defaults)."""
    base = base or ProcessContext()
    if isinstance(path_or_bytes, (str, Path)):
        p = Path(path_or_bytes)
        file_type = file_type or p.suffix.lstrip(".").lower()
        data = p.read_bytes()
    else:
        data = path_or_bytes
    found: dict = {}
    if file_type == "3mf":
        found = parse_3mf_settings(data)
    elif file_type in ("gcode", "gco", "g"):
        found = parse_gcode_header(data.decode("utf-8", errors="ignore"))
    d = base.to_dict()
    d.update({k: v for k, v in found.items() if k in d})
    return ProcessContext.from_dict(d)
