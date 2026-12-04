"""Pre-print benchmark: ID accuracy, escalation rate, OOD Unsafe False Negatives, GNN vs FEA latency.

All labels come from the in-repo FEA on procedurally generated Print Models: SYNTHETIC, not real prints.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .conformal import ConformalGate, ConformalParams
from .config import preprint_cfg
from .fea_solver import solve_print_fea
from .gnn_ensemble import PrintGNNEnsemble
from .graph import load_split


def _r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    den = float(((y - y.mean()) ** 2).sum())
    return float(1 - ((y - p) ** 2).sum() / den) if den > 0 else float("nan")


def run_benchmark(data_dir: Path, ckpt_dir: Path, out_dir: Path, device: str = "cpu") -> dict:
    thr = preprint_cfg()["risk_threshold"]
    ens = PrintGNNEnsemble.load(Path(ckpt_dir) / "ensemble.pt", device)
    gate = ConformalGate(ConformalParams.load(Path(ckpt_dir) / "conformal_params.json"))
    report: dict = {"synthetic": True, "note": "procedural Print Models with in-repo FEA labels; not real prints",
                    "data_dir": str(data_dir), "risk_threshold": thr, "alpha": gate.params.alpha}
    for split in ("id_test", "ood"):
        samples = load_split(Path(data_dir), split)
        if not samples:
            continue
        preds = [ens.predict_graph(s.graph) for s in samples]
        decs = [gate.decide(p) for p in preds]
        true_unsafe = np.array([s.unsafe for s in samples])
        uncal_unsafe = np.array([d.uncalibrated_verdict == "unsafe" for d in decs])
        escalated = np.array([d.escalate for d in decs])
        gated_unsafe_missed = true_unsafe & ~escalated      # approved as safe without Solver Escalation
        uncal_missed = true_unsafe & ~uncal_unsafe
        res = {
            "n": len(samples), "n_unsafe": int(true_unsafe.sum()),
            "escalation_rate": float(escalated.mean()),
            "uncalibrated_unsafe_false_negatives": int(uncal_missed.sum()),
            "morphcheck_unsafe_false_negatives": int(gated_unsafe_missed.sum()),
        }
        tp = np.array([s.peak_peel for s in samples]); tc = np.array([s.peak_cant for s in samples])
        pp = np.array([p.point_peel for p in preds]); pc = np.array([p.point_cant for p in preds])
        res.update({"peel_mae": float(np.abs(tp - pp).mean()), "peel_r2": _r2(tp, pp),
                    "cant_mae": float(np.abs(tc - pc).mean()), "cant_r2": _r2(tc, pc)})
        by_family: dict = {}
        for s, e, u in zip(samples, escalated, true_unsafe):
            f = by_family.setdefault(s.family, {"n": 0, "escalated": 0, "unsafe": 0})
            f["n"] += 1; f["escalated"] += int(e); f["unsafe"] += int(u)
        res["by_family"] = by_family
        report[split] = res

    # latency (batch of 1): GNN ensemble vs FEA on the same samples
    lat = load_split(Path(data_dir), "id_test")[:15]
    ens.predict_graph(lat[0].graph)   # warm-up
    gnn_ms = float(np.median([ens.predict_graph(s.graph).inference_ms for s in lat]))
    fea_ms = float(np.median([solve_print_fea(s.vm, s.ctx).solve_ms for s in lat]))
    report["latency"] = {"gnn_ms": gnn_ms, "fea_ms": fea_ms, "speedup": fea_ms / max(gnn_ms, 1e-6), "device": device,
                         "n": len(lat)}
    report["conformal"] = gate.params.__dict__
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preprint_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "preprint_benchmark.md").write_text(_markdown(report), encoding="utf-8")
    print(_markdown(report))
    return report


def _markdown(r: dict) -> str:
    L = ["# Pre-print benchmark (SYNTHETIC / procedural)", "",
         "> Labels come from the in-repo voxel FEA on procedurally generated Print Models. Not validated on real prints.", ""]
    for split in ("id_test", "ood"):
        if split in r:
            s = r[split]
            L += [f"## {split}", f"- samples: {s['n']} (unsafe by FEA: {s['n_unsafe']})",
                  f"- escalation rate: {s['escalation_rate']:.1%}",
                  f"- Unsafe False Negatives, uncalibrated surrogate: **{s['uncalibrated_unsafe_false_negatives']}**",
                  f"- Unsafe False Negatives, conformal gate + FEA escalation: **{s['morphcheck_unsafe_false_negatives']}**",
                  f"- peel MAE {s['peel_mae']:.3f} (R2 {s['peel_r2']:.3f}); cantilever MAE {s['cant_mae']:.3f} (R2 {s['cant_r2']:.3f})", ""]
    if "latency" in r:
        l = r["latency"]
        L += ["## Latency (batch 1, median)", f"- GNN ensemble: {l['gnn_ms']:.1f} ms ({l['device']})",
              f"- voxel FEA: {l['fea_ms']:.1f} ms", f"- speedup on non-escalated designs: {l['speedup']:.1f}x", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/preprint/demo")
    ap.add_argument("--ckpt-dir", default="checkpoints/demo")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    run_benchmark(Path(a.data_dir), Path(a.ckpt_dir), Path(a.out_dir), a.device)


if __name__ == "__main__":
    main()
