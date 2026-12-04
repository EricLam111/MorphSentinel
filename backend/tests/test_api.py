import json
import time

import pytest
from fastapi.testclient import TestClient

from monitor.api.app import create_app
from monitor.config import REPO_ROOT

pytestmark = pytest.mark.skipif(not (REPO_ROOT / "data" / "sessions" / "syn_02").exists(),
                                reason="run `python -m monitor.demo.make_synthetic` first")


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def test_sessions_and_timeline(client):
    r = client.get("/api/sessions")
    assert r.status_code == 200 and any(s["id"] == "syn_02" and s["synthetic"] for s in r.json())
    tl = client.get("/api/sessions/syn_02/timeline").json()
    assert tl["points"] and tl["alerts"]
    single = client.get("/api/sessions/syn_06/timeline?ablation=single_frame").json()
    full = client.get("/api/sessions/syn_06/timeline").json()
    assert len(single["alerts"]) > len(full["alerts"])


def test_frames_and_labels(client):
    frames = client.get("/api/sessions/syn_02/frames").json()
    assert len(frames) > 100
    assert client.get(f"/api/sessions/syn_02/frames/{frames[0]['name']}").status_code == 200
    assert client.get("/api/sessions/..%2Fx/frames").status_code in (400, 404)
    lab = client.get("/api/sessions/syn_02/labels").json()
    assert lab["outcome"] == "failure"
    assert client.put("/api/sessions/syn_02/labels", json={**lab, "outcome": "bogus"}).status_code == 400


def test_settings_roundtrip_is_readable(client):
    r = client.get("/api/settings")
    assert r.status_code == 200 and "intervention_level" in r.json()
    assert "printer_access_code" not in r.json()


def test_replay_monitor_confirm_flow(client):
    r = client.post("/api/monitor/start", json={
        "source": {"type": "session", "session_id": "syn_02"}, "printer": {"type": "mock"},
        "level": "confirm", "speed": 1000})
    assert r.status_code == 200, r.text
    deadline = time.time() + 60
    status = {}
    while time.time() < deadline:
        status = client.get("/api/monitor/status").json()
        if not status["running"] and status["events"]:
            break
        time.sleep(0.5)
    assert not status["running"]
    types = {e["type"] for e in status["events"]}
    assert "alert" in types and "pending_confirmation" in types and "diagnosis" in types
    iid = status["pending"][0]["intervention_id"]
    ev = client.post(f"/api/interventions/{iid}/confirm").json()
    assert ev["type"] == "paused_after_confirmation"
