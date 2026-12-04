"""M2: GNN ensemble + conformal gate smoke tests (skipped when torch is not installed)."""
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from preprint.analyze import Engine, analyze_preset  # noqa: E402
from preprint.conformal import ConformalGate, calibrate_and_save  # noqa: E402
from preprint.generate_dataset import generate  # noqa: E402
from preprint.gnn_ensemble import PrintGNNEnsemble, train_ensemble  # noqa: E402
from preprint.conformal import ConformalParams  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from preprint import generate_dataset as gd
    gd.SPLITS["tiny"] = {"train": 10, "cal": 8, "id_test": 4, "ood": 4}
    root = tmp_path_factory.mktemp("tiny")
    data = root / "data"
    gd.generate("tiny", data, seed=3, workers=2)
    ck = root / "ck"
    ens = train_ensemble(data, ck, epochs=2, device="cpu", num_members=2, batch_size=4, hidden=16, layers=2)
    calibrate_and_save(data, ck, "cpu")
    return data, ck, ens


def test_ensemble_predicts_and_roundtrips(tiny):
    data, ck, ens = tiny
    from preprint.graph import load_split
    s = load_split(data, "id_test")[0]
    p = ens.predict_graph(s.graph)
    assert p.node_peel.shape[0] == s.graph.n and np.isfinite(p.point_peel) and p.u_peel >= 0
    ens2 = PrintGNNEnsemble.load(ck / "ensemble.pt", "cpu")
    p2 = ens2.predict_graph(s.graph)
    assert abs(p.point_peel - p2.point_peel) < 1e-4


def test_conformal_decision_fields_and_escalation(tiny):
    data, ck, ens = tiny
    from preprint.graph import load_split
    gate = ConformalGate(ConformalParams.load(ck / "conformal_params.json"))
    s = load_split(data, "ood")[0]
    d = gate.decide(ens.predict_graph(s.graph))
    for k in ("upper_peel", "upper_cant", "width_peel", "width_cant", "escalate", "reasons", "verdict",
              "uncalibrated_verdict"):
        assert hasattr(d, k)
    # an extremely strict gate must escalate everything
    strict = ConformalGate(ConformalParams(**{**gate.params.__dict__, "risk_threshold": 0.0}))
    assert strict.decide(ens.predict_graph(s.graph)).escalate


def test_analyze_preset_with_engine_and_forced_fea(tiny):
    data, ck, ens = tiny
    eng = Engine(ens, ConformalGate(ConformalParams.load(ck / "conformal_params.json")), "tiny")
    r = analyze_preset("safe_bracket", engine=eng)
    assert r.decision is not None and r.gnn_ms is not None
    f = analyze_preset("safe_bracket", engine=eng, force_fea=True)
    assert f.source == "fea" and f.fea_ms is not None and "forced_by_user" in f.profile.escalation_reasons
