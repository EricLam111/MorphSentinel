"""5-member MeshGraphNet-style deep ensemble (randomized priors) on variable-size voxel graphs."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .domain import ProcessContext, VoxelModel
from .graph import EDGE_DIM, NODE_DIM, Graph, Sample, build_graph, load_split

OUT_DIM = 2   # log1p(peel_index), log1p(cant_index)


def _mlp(i: int, h: int, o: int, ln: bool = True) -> nn.Sequential:
    layers = [nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o)]
    if ln:
        layers.append(nn.LayerNorm(o))
    return nn.Sequential(*layers)


class MPBlock(nn.Module):
    def __init__(self, h: int) -> None:
        super().__init__()
        self.edge_mlp = _mlp(3 * h, h, h)
        self.node_mlp = _mlp(2 * h, h, h)

    def forward(self, h, e, src, dst, inv_deg):
        e = e + self.edge_mlp(torch.cat([e, h[src], h[dst]], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, e) * inv_deg
        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return h, e


class PriorNet(nn.Module):
    """Frozen non-saturating Randomized Prior Network (Osband et al.) with variance-preserving initialization."""

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NODE_DIM + EDGE_DIM, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, OUT_DIM),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=(2.0 / m.in_features) ** 0.5)
                nn.init.zeros_(m.bias)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, e, dst, inv_deg):
        agg = torch.zeros(x.shape[0], e.shape[1], device=x.device, dtype=x.dtype).index_add_(0, dst, e) * inv_deg
        return self.net(torch.cat([x, agg], dim=-1))


class VoxelGNN(nn.Module):
    def __init__(self, hidden: int = 64, layers: int = 6, prior_scale: float = 0.15) -> None:
        super().__init__()
        self.prior_scale = prior_scale
        self.node_enc = _mlp(NODE_DIM, hidden, hidden)
        self.edge_enc = _mlp(EDGE_DIM, hidden, hidden)
        self.blocks = nn.ModuleList(MPBlock(hidden) for _ in range(layers))
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, OUT_DIM))
        self.prior = PriorNet()

    def forward(self, x, e, src, dst, inv_deg):
        h, ee = self.node_enc(x), self.edge_enc(e)
        for b in self.blocks:
            h, ee = b(h, ee, src, dst, inv_deg)
        # Return unclamped log-space output so negative prior excursions preserve full epistemic variance
        return F.softplus(self.dec(h)) + self.prior_scale * self.prior(x, e, dst, inv_deg)


@dataclass
class NormStats:
    node_mean: np.ndarray
    node_std: np.ndarray
    edge_mean: np.ndarray
    edge_std: np.ndarray

    def to_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("node_mean", "node_std", "edge_mean", "edge_std")}

    @classmethod
    def from_dict(cls, d: dict) -> "NormStats":
        return cls(*(np.array(d[k], dtype=np.float32) for k in ("node_mean", "node_std", "edge_mean", "edge_std")))


def compute_stats(graphs: list[Graph]) -> NormStats:
    nodes = np.concatenate([g.node for g in graphs])
    edges = np.concatenate([g.edge for g in graphs])
    return NormStats(nodes.mean(0).astype(np.float32), np.maximum(nodes.std(0), 1e-3).astype(np.float32),
                     edges.mean(0).astype(np.float32), np.maximum(edges.std(0), 1e-3).astype(np.float32))


def _tensors(g: Graph, st: NormStats, device) -> dict:
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
    return {"x": t((g.node - st.node_mean) / st.node_std), "e": t((g.edge - st.edge_mean) / st.edge_std),
            "src": t(g.src, torch.long), "dst": t(g.dst, torch.long),
            "occ": t(g.occ, torch.bool), "bed": t(g.bed, torch.bool), "n": g.n}


def _batch(items: list[dict]) -> dict:
    off, xs, es, ss, ds, occ, bed, ptr = 0, [], [], [], [], [], [], [0]
    for it in items:
        xs.append(it["x"]); es.append(it["e"])
        ss.append(it["src"] + off); ds.append(it["dst"] + off)
        occ.append(it["occ"]); bed.append(it["bed"])
        off += it["n"]; ptr.append(off)
    dst = torch.cat(ds)
    deg = torch.zeros(off, 1, device=dst.device).index_add_(0, dst, torch.ones(len(dst), 1, device=dst.device))
    return {"x": torch.cat(xs), "e": torch.cat(es), "src": torch.cat(ss), "dst": dst,
            "inv_deg": 1.0 / deg.clamp(min=1.0), "occ": torch.cat(occ), "bed": torch.cat(bed), "ptr": ptr}


@dataclass
class GNNPrediction:
    node_peel: np.ndarray       # (V,) mean over members, index units
    node_cant: np.ndarray
    point_peel: float           # mean over members of per-member peak
    point_cant: float
    u_peel: float               # std over members of per-member peak (Raw Uncertainty)
    u_cant: float
    uncal_peel: float           # member 0 only (uncalibrated baseline)
    uncal_cant: float
    inference_ms: float


class PrintGNNEnsemble:
    def __init__(self, models: list[VoxelGNN], stats: NormStats, device: str = "cpu", meta: Optional[dict] = None):
        self.models = [m.to(device).eval() for m in models]
        self.stats = stats
        self.device = torch.device(device)
        self.meta = meta or {}

    @staticmethod
    def peaks(pred: torch.Tensor, b: dict) -> tuple[list[float], list[float]]:
        out = torch.expm1(pred)
        pp, pc = [], []
        for a, z in zip(b["ptr"][:-1], b["ptr"][1:]):
            bed, occ = b["bed"][a:z], b["occ"][a:z]
            pp.append(float(out[a:z][bed, 0].max()) if bed.any() else 0.0)
            pc.append(float(out[a:z][occ, 1].max()) if occ.any() else 0.0)
        return pp, pc

    @torch.no_grad()
    def predict_graph(self, g: Graph) -> GNNPrediction:
        t0 = time.perf_counter()
        b = _batch([_tensors(g, self.stats, self.device)])
        raw_log = torch.stack([m(b["x"], b["e"], b["src"], b["dst"], b["inv_deg"]) for m in self.models], dim=0)
        # Measure epistemic spread in unclamped space; convert clamped predictions to index units
        stack = torch.expm1(raw_log.clamp(min=0.0))
        raw_idx = torch.expm1(raw_log.abs()) * torch.sign(raw_log)
        mean_f = stack.mean(dim=0)
        std_f = raw_idx.std(dim=0, unbiased=False)
        bed, occ = b["bed"], b["occ"]
        peaks_p = stack[:, bed, 0].max(dim=1).values if bed.any() else torch.zeros(len(self.models), device=self.device)
        peaks_c = stack[:, occ, 1].max(dim=1).values if occ.any() else torch.zeros(len(self.models), device=self.device)
        pt_peel = float(mean_f[bed, 0].max().item()) if bed.any() else 0.0
        pt_cant = float(mean_f[occ, 1].max().item()) if occ.any() else 0.0
        u_peel = float(peaks_p.std(unbiased=False).item() + 0.5 * (std_f[bed, 0].max().item() if bed.any() else 0.0))
        u_cant = float(peaks_c.std(unbiased=False).item() + 0.5 * (std_f[occ, 1].max().item() if occ.any() else 0.0))
        mean = mean_f.cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return GNNPrediction(mean[:, 0], mean[:, 1], pt_peel, pt_cant, u_peel, u_cant,
                             float(peaks_p[0].item()), float(peaks_c[0].item()), ms)

    def predict(self, vm: VoxelModel, ctx: ProcessContext) -> GNNPrediction:
        return self.predict_graph(build_graph(vm, ctx))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": [m.state_dict() for m in self.models], "stats": self.stats.to_dict(),
                    "meta": self.meta}, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "PrintGNNEnsemble":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck.get("meta", {})
        models = []
        for sd in ck["state"]:
            m = VoxelGNN(meta.get("hidden", 64), meta.get("layers", 6), meta.get("prior_scale", 0.25))
            m.load_state_dict(sd)
            models.append(m)
        return cls(models, NormStats.from_dict(ck["stats"]), device, meta)


def train_ensemble(data_dir: Path, ckpt_dir: Path, epochs: int = 200, device: str = "cuda", num_members: int = 5,
                   batch_size: int = 8, hidden: int = 64, layers: int = 6, lr: float = 2e-3, seed: int = 0,
                   prior_scale: float = 0.15) -> PrintGNNEnsemble:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    train = load_split(data_dir, "train")
    stats = compute_stats([s.graph for s in train])
    dev = torch.device(device)
    items = []
    for s in train:
        it = _tensors(s.graph, stats, dev)
        it["y"] = torch.as_tensor(np.log1p(np.stack([s.peel, s.cant], axis=1)), dtype=torch.float32, device=dev)
        items.append(it)
    models, log = [], {}
    for mi in range(num_members):
        torch.manual_seed(seed * 1000 + mi)
        rng = np.random.default_rng(seed * 1000 + mi)
        model = VoxelGNN(hidden, layers, prior_scale).to(dev)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t0 = time.time()
        for ep in range(epochs):
            model.train()
            order = rng.permutation(len(items))
            tot = 0.0
            for s in range(0, len(order), batch_size):
                sel = [items[i] for i in order[s:s + batch_size]]
                b = _batch(sel)
                y = torch.cat([it["y"] for it in sel])
                pred = model(b["x"], b["e"], b["src"], b["dst"], b["inv_deg"])
                w_peel = 1.0 + 4.0 * b["bed"].float()
                w_cant = 1.0 + 3.0 * (torch.expm1(y[:, 1]) > 0.5).float()
                occ = b["occ"].float()
                loss = (occ * (w_peel * (pred[:, 0] - y[:, 0]) ** 2 + w_cant * (pred[:, 1] - y[:, 1]) ** 2)).sum() \
                    / occ.sum().clamp(min=1.0)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tot += float(loss.detach().item()) * len(sel)
            sched.step()
            if ep % 10 == 0 or ep == epochs - 1:
                print(f"member {mi} epoch {ep + 1}/{epochs} loss {tot / len(items):.4f} ({time.time() - t0:.0f}s)",
                      flush=True)
        log[f"member_{mi}"] = {"final_loss": tot / len(items), "seconds": round(time.time() - t0, 1)}
        models.append(model.cpu())
    ens = PrintGNNEnsemble(models, stats, device, {"hidden": hidden, "layers": layers, "prior_scale": prior_scale,
                                                    "epochs": epochs, "train_samples": len(train),
                                                    "synthetic": True})
    ens.save(Path(ckpt_dir) / "ensemble.pt")
    (Path(ckpt_dir) / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    return ens


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/preprint/demo")
    ap.add_argument("--ckpt-dir", default="checkpoints/demo")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-members", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    train_ensemble(Path(a.data_dir), Path(a.ckpt_dir), a.epochs, a.device, a.num_members, a.batch_size)


if __name__ == "__main__":
    main()
