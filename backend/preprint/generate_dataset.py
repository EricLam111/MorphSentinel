"""Generate the procedural pre-print benchmark (SYNTHETIC: simulated labels from the in-repo FEA)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from .archetypes import sample_archetype
from .domain import ProcessContext
from .fea_solver import solve_print_fea
from .voxelizer import build_voxel_model

SPLITS = {
    "demo": {"train": 80, "cal": 30, "id_test": 20, "ood": 20},
    "full": {"train": 650, "cal": 200, "id_test": 150, "ood": 150},
}


def make_sample(args: tuple) -> dict:
    seed, ood = args
    rng = np.random.default_rng(seed)
    fam, params, ctx, occ, pitch = sample_archetype(rng, ood=ood)
    vm = build_voxel_model(occ, pitch, ctx)
    res = solve_print_fea(vm, ctx)
    return {
        "occ": vm.occ, "brim": vm.brim, "support": vm.support, "overhang": vm.overhang,
        "pitch": np.float64(vm.pitch_mm), "origin": vm.origin_mm,
        "peel": res.peel_index, "cant": res.cant_index,
        "peak_peel": np.float64(res.peak_peel), "peak_cant": np.float64(res.peak_cant),
        "solve_ms": np.float64(res.solve_ms),
        "family": np.array(fam), "ctx": np.array(json.dumps(ctx.to_dict())),
        "params": np.array(json.dumps(params)), "ood": np.bool_(ood),
    }


def generate(mode: str, out_dir: Path, seed: int = 42, workers: int | None = None) -> dict:
    counts = SPLITS[mode]
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, names, s = [], [], seed * 100_000
    for split, n in counts.items():
        for i in range(n):
            jobs.append((s, split == "ood"))
            names.append((split, i))
            s += 1
    t0 = time.time()
    summary: dict = {"mode": mode, "seed": seed, "synthetic": True, "splits": {}}
    with mp.Pool(workers or max(1, (mp.cpu_count() or 2) - 1)) as pool:
        for n_done, (job, rec) in enumerate(zip(names, pool.imap(make_sample, jobs, chunksize=4)), 1):
            split, i = job
            d = out_dir / split
            d.mkdir(exist_ok=True)
            np.savez_compressed(d / f"{i:04d}.npz", **rec)
            st = summary["splits"].setdefault(split, {"n": 0, "unsafe": 0})
            st["n"] += 1
            st["unsafe"] += int(max(float(rec["peak_peel"]), float(rec["peak_cant"])) >= 1.0)
            if n_done % 50 == 0:
                print(f"[{n_done}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    summary["seconds"] = round(time.time() - t0, 1)
    (out_dir / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(SPLITS), default="demo")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    generate(a.mode, Path(a.out_dir or f"data/preprint/{a.mode}"), a.seed, a.workers)


if __name__ == "__main__":
    main()
