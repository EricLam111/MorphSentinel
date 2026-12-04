"""M5: Unified server API tests (preprint analyze/upload/profiles, calibration, paired timeline)."""
import io
import trimesh
import pytest
from fastapi.testclient import TestClient

from server.main import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def test_preprint_presets_and_analyze(client):
    r = client.get("/api/preprint/presets")
    assert r.status_code == 200
    body = r.json()
    assert any(p["id"] == "abs_warp_box" for p in body["presets"])

    a = client.post("/api/preprint/analyze", json={
        "preset_id": "abs_warp_box",
        "rotation_deg": 0.0,
        "force_fea": True,
    })
    assert a.status_code == 200, a.text
    res = a.json()
    assert res["voxels"]["count"] > 100
    assert res["profile"]["hotspots"]
    pid = res["profile"]["id"]

    sv = client.post(f"/api/preprint/profiles/{pid}/save")
    assert sv.status_code == 200 and sv.json()["saved"]
    lst = client.get("/api/preprint/profiles").json()
    assert any(p["id"] == pid for p in lst)


def test_preprint_stl_upload(client):
    mesh = trimesh.creation.box(extents=(45, 30, 18))
    stl_bytes = mesh.export(file_type="stl")
    r = client.post(
        "/api/preprint/analyze",
        files={"file": ("part.stl", io.BytesIO(stl_bytes), "application/sla")},
        data={"payload": '{"process_context": {"material": "PLA", "brim_enabled": true}, "force_fea": true}'},
    )
    assert r.status_code == 200, r.text
    assert r.json()["profile"]["model_name"] == "part.stl"


def test_calibration_roundtrip(client):
    d = client.get("/api/calibration").json()
    corners = d["calibration"]["corners_px"]
    w, h = d["calibration"]["image_size"]
    p = client.post("/api/calibration", json={"corners_px": corners, "image_size": [w, h]})
    assert p.status_code == 200 and p.json()["mode"] == "saved"
    dl = client.delete("/api/calibration")
    assert dl.status_code == 200 and dl.json()["mode"] == "default"


def test_paired_session_timeline_uses_prior(client):
    sessions = client.get("/api/sessions").json()
    paired = [s for s in sessions if s["id"].startswith("pair_03")]
    if not paired:
        pytest.skip("paired sessions not generated")
    t_full = client.get("/api/sessions/pair_03/timeline?ablation=full").json()
    t_vt = client.get("/api/sessions/pair_03/timeline?ablation=vision_telemetry").json()
    assert t_full["risk_profile"] is not None
    assert t_full["alerts"] and t_vt["alerts"]
    assert t_full["alerts"][0]["ts"] < t_vt["alerts"][0]["ts"]
