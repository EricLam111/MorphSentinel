"""Session-level splits with a frozen held-out test list (ADR 0003)."""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any


def compute_test_hash(test_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(test_ids)).encode()).hexdigest()[:16]


def write_splits(path: Path, train: list[str], val: list[str], test: list[str]) -> dict[str, Any]:
    data = {"train": sorted(train), "val": sorted(val), "test": sorted(test), "test_hash": compute_test_hash(test)}
    check_splits(data)
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def check_splits(data: dict[str, Any]) -> None:
    seen: dict[str, str] = {}
    for part in ("train", "val", "test"):
        for sid in data.get(part, []):
            if sid in seen:
                raise ValueError(f"Print Session {sid!r} appears in both {seen[sid]} and {part} splits")
            seen[sid] = part
    h = data.get("test_hash")
    if h and h != compute_test_hash(data.get("test", [])):
        warnings.warn("The frozen test list changed since test_hash was recorded; the Held-out Set is no longer frozen.")


def load_splits(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    check_splits(data)
    return data
