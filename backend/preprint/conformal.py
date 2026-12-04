"""Normalized split conformal prediction + dual-trigger Solver Escalation for the pre-print surrogate."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .config import preprint_cfg
from .gnn_ensemble import GNNPrediction, PrintGNNEnsemble
from .graph import Sample


@dataclass
class ConformalParams:
    alpha: float
    epsilon: float
    q_peel: float
    q_cant: float
    ood_width_peel: float
    ood_width_cant: float
    risk_threshold: float
    n_cal: int

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ConformalParams":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class ConformalDecision:
    point_peel: float
    point_cant: float
    upper_peel: float
    upper_cant: float
    width_peel: float
    width_cant: float
    escalate: bool
    reasons: list[str]
    verdict: str              # safe_fast | escalate_to_solver
    uncalibrated_verdict: str  # safe | unsafe

    def to_dict(self) -> dict:
        return asdict(self)


def _quantile(scores: np.ndarray, alpha: float, min_q: float) -> float:
    n = len(scores)
    k = math.ceil((n + 1) * (1.0 - alpha))
    s = np.sort(scores)
    q = float(s[k - 1]) if k <= n else float(s[-1] * 1.15)
    return max(q, min_q)


class ConformalGate:
    def __init__(self, params: ConformalParams) -> None:
        self.params = params

    def decide(self, pred: GNNPrediction) -> ConformalDecision:
        p = self.params
        w_peel = p.q_peel * (pred.u_peel + p.epsilon)
        w_cant = p.q_cant * (pred.u_cant + p.epsilon)
        up_peel, up_cant = pred.point_peel + w_peel, pred.point_cant + w_cant
        reasons: list[str] = []
        if up_peel >= p.risk_threshold:
            reasons.append("peel_upper_bound_crossed")
        if up_cant >= p.risk_threshold:
            reasons.append("cantilever_upper_bound_crossed")
        if w_peel > p.ood_width_peel:
            reasons.append("peel_uncertainty_exceeded")
        if w_cant > p.ood_width_cant:
            reasons.append("cantilever_uncertainty_exceeded")
        esc = bool(reasons)
        unc = "unsafe" if max(pred.uncal_peel, pred.uncal_cant) >= p.risk_threshold else "safe"
        return ConformalDecision(pred.point_peel, pred.point_cant, float(up_peel), float(up_cant), float(w_peel),
                                 float(w_cant), esc, reasons, "escalate_to_solver" if esc else "safe_fast", unc)

    @classmethod
    def fit(cls, ens: PrintGNNEnsemble, cal: list[Sample], cfg: dict | None = None) -> "ConformalGate":
        cfg = cfg or preprint_cfg()
        c = cfg["conformal"]
        eps = c["epsilon"]
        preds = [ens.predict_graph(s.graph) for s in cal]
        sp = np.array([max(0.0, s.peak_peel - p.point_peel) / (p.u_peel + eps) for s, p in zip(cal, preds)])
        sc = np.array([max(0.0, s.peak_cant - p.point_cant) / (p.u_cant + eps) for s, p in zip(cal, preds)])
        qp, qc = _quantile(sp, c["alpha"], c["min_q"]), _quantile(sc, c["alpha"], c["min_q"])
        wp = qp * (np.array([p.u_peel for p in preds]) + eps)
        wc = qc * (np.array([p.u_cant for p in preds]) + eps)
        params = ConformalParams(c["alpha"], eps, qp, qc, float(np.percentile(wp, c["ood_percentile"])),
                                 float(np.percentile(wc, c["ood_percentile"])), cfg["risk_threshold"], len(cal))
        return cls(params)


def calibrate_and_save(data_dir: Path, ckpt_dir: Path, device: str = "cpu") -> ConformalParams:
    from .graph import load_split
    ens = PrintGNNEnsemble.load(Path(ckpt_dir) / "ensemble.pt", device)
    gate = ConformalGate.fit(ens, load_split(Path(data_dir), "cal"))
    gate.params.save(Path(ckpt_dir) / "conformal_params.json")
    print(f"conformal: n={gate.params.n_cal} q_peel={gate.params.q_peel:.3f} q_cant={gate.params.q_cant:.3f} "
          f"ood_w=({gate.params.ood_width_peel:.3f},{gate.params.ood_width_cant:.3f})")
    return gate.params


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/preprint/demo")
    ap.add_argument("--ckpt-dir", default="checkpoints/demo")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    calibrate_and_save(Path(a.data_dir), Path(a.ckpt_dir), a.device)


if __name__ == "__main__":
    main()
