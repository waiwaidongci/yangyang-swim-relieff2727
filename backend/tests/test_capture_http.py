"""End-to-end workflow for the capture ledger against a live PostgreSQL.

The suite is opt-in: set ``TEST_DATABASE_URL`` to a scratch database and these
tests run the real migrations, seed an approved ReliefF run from the fixture,
then drive the HTTP surface with role-overridden users.  Without the variable
the tests skip, so the rest of the suite stays runnable with no database.
"""
import os
import uuid
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from src.app import app
from src.database import migrate, pool
from src.domain.fixture import sample_rows
from src.enums import Role
from src.models import users as users_model
from src.routes import capture as capture_route
from src.schemas.datasets import DatasetInput
from src.security import current_user, password_digest
from src.services import compute
from src.services.datasets import prepare


pytestmark = pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"),
                                reason="TEST_DATABASE_URL is not set")


@pytest.fixture(scope="module")
def database():
    # conftest points DATABASE_URL at TEST_DATABASE_URL before src.database loads,
    # so this is the same pool the whole app uses.
    pool.open(wait=True)
    try:
        migrate()
        yield pool
    finally:
        pool.close()


@pytest.fixture
def seeded(database):
    with pool.connection() as conn:
        conn.execute(
            "TRUNCATE reviews, runs, capture_events, capture_lane_shots, capture_shots, "
            "sync_records, capture_ledgers, datasets, users RESTART IDENTITY CASCADE"
        )
        for role in Role:
            users_model.insert(conn, role.value, role.value, password_digest("Local-swim-2026!"))
        analyst = users_model.by_username(conn, "analyst")
        reviewer = users_model.by_username(conn, "reviewer")
        rows, checksum = prepare(DatasetInput(name="relay-video-exchange-r03", rows=sample_rows()))
        dataset_id = uuid.uuid4()
        conn.execute(
            "INSERT INTO datasets(id,name,checksum,rows,row_count,created_by) "
            "VALUES (%s,%s,%s,%s,%s,%s)",
            (dataset_id, "relay-video-exchange-r03", checksum, Jsonb(rows), len(rows), None),
        )
    run_id = uuid.uuid4()
    with pool.connection() as conn:
        conn.execute(
            "INSERT INTO runs(id,dataset_id,parameters,created_by,request_key) "
            "VALUES (%s,%s,%s,%s,%s)",
            (run_id, dataset_id, Jsonb({"neighbors": 6}), analyst["id"], "seed"),
        )
    compute.process_one()
    with pool.connection() as conn:
        conn.execute(
            "INSERT INTO reviews(run_id,reviewer_id,verdict,note) "
            "VALUES (%s,%s,'approve','fixture baseline')",
            (run_id, reviewer["id"]),
        )
    return {"run_id": run_id, "analyst": analyst, "reviewer": reviewer}


@pytest.fixture
def client(seeded, monkeypatch):
    @asynccontextmanager
    async def silent(_app):
        yield

    monkeypatch.setattr(app.router, "lifespan_context", silent)
    monkeypatch.setattr(capture_route, "write_allowed", lambda *args, **kwargs: True)
    holder = {"user": seeded["analyst"]}
    app.dependency_overrides[current_user] = lambda: holder["user"]
    with TestClient(app) as test_client:
        yield test_client, holder, seeded
    app.dependency_overrides.clear()


def _as(holder, username):
    with pool.connection() as conn:
        holder["user"] = users_model.by_username(conn, username)


def test_capture_lifecycle(client):
    http, holder, seeded = client
    base = f"/api/runs/{seeded['run_id']}/capture"

    response = http.post(f"{base}/ledger", json={})
    assert response.status_code == 201, response.text
    assert response.json()["threshold"] == 0.78

    # A reader cannot book calibration (role enforcement stays live).
    _as(holder, "reader")
    assert http.post(f"{base}/sync", json={
        "station": "side_camera", "lane": "R01", "offset_ms": 1.0, "note": "nope",
    }).status_code == 403
    _as(holder, "analyst")

    plan = http.get(f"{base}/plan").json()
    stations = {station["station"]: station for station in plan["stations"]}
    assert stations["timing_gate"]["fields"] == ["lead_sync_ms"]
    assert stations["timing_gate"]["waiting"] == []
    assert stations["pool_camera"]["stalled"] is True

    synced = http.post(f"{base}/sync", json={
        "station": "side_camera", "lane": "R01", "offset_ms": 3.0, "note": "clock drift",
    })
    assert synced.status_code == 201, synced.text
    assert synced.json()["record"]["seq"] >= 1

    sc = stations["side_camera"]
    if sc["waiting"]:
        blocked = http.post(f"{base}/shots", json={"station": "side_camera", "lanes": sc["waiting"][:1]})
        assert blocked.status_code == 409 and blocked.json()["code"] == "lane_not_shootable"

    shot = http.post(f"{base}/shots", json={"station": "side_camera", "lanes": sc["shootable"]})
    assert shot.status_code == 201, shot.text
    body = shot.json()
    assert body["fields"] == sc["fields"]
    assert {lane["lane"] for lane in body["lanes"]} == set(sc["shootable"])
    for lane in body["lanes"]:
        assert lane["recall"] is not None
    r01 = next((lane for lane in body["lanes"] if lane["lane"] == "R01"), None)
    if r01 is not None:
        assert r01["sync_record"]["offset_ms"] == 3.0

    again = http.post(f"{base}/shots", json={"station": "side_camera", "lanes": sc["shootable"][:1]})
    assert again.status_code == 409

    listed = http.get(f"{base}/shots", params={"station": "side_camera"}).json()
    assert listed and listed[0]["fields"] == sc["fields"]

    assert http.get(f"{base}/events").status_code == 403
    _as(holder, "reviewer")
    events = http.get(f"{base}/events").json()
    actions = [event["action"] for event in events]
    assert actions[0] == "ledger.opened"
    assert "shot.booked" in actions


def test_correction_supersedes_and_only_moves_pending_lanes(client):
    http, holder, seeded = client
    base = f"/api/runs/{seeded['run_id']}/capture"
    http.post(f"{base}/ledger", json={})

    first = http.post(f"{base}/sync", json={
        "station": "side_camera", "lane": "R02", "offset_ms": 4.0, "note": "first reading",
    }).json()
    second = http.post(f"{base}/sync", json={
        "station": "side_camera", "lane": "R02", "offset_ms": 6.0, "note": "corrected reading",
    }).json()
    assert second["record"]["supersedes"] == first["record"]["id"]
    history = http.get(f"{base}/sync", params={"station": "side_camera", "lane": "R02"}).json()
    assert [(row["offset_ms"], row["superseded"]) for row in history] == [(4.0, True), (6.0, False)]


def test_shot_freezes_the_sync_record_it_used(client):
    """A correction after the shoot must not rewrite the frozen readback."""
    http, holder, seeded = client
    base = f"/api/runs/{seeded['run_id']}/capture"
    http.post(f"{base}/ledger", json={})

    plan = http.get(f"{base}/plan").json()
    sc = next(station for station in plan["stations"] if station["station"] == "side_camera")
    lane = sc["shootable"][0]
    booked = http.post(f"{base}/sync", json={
        "station": "side_camera", "lane": lane, "offset_ms": 5.0, "note": "pre-shot reading",
    }).json()["record"]
    shot = http.post(f"{base}/shots", json={"station": "side_camera", "lanes": [lane]}).json()
    frozen = next(item for item in shot["lanes"] if item["lane"] == lane)
    assert frozen["sync_record"]["id"] == booked["id"]
    assert frozen["sync_record"]["offset_ms"] == 5.0

    # A later correction supersedes the effective record but leaves the shot alone.
    http.post(f"{base}/sync", json={
        "station": "side_camera", "lane": lane, "offset_ms": -7.0, "note": "late correction",
    })
    listed = http.get(f"{base}/shots", params={"station": "side_camera"}).json()
    same = next(item for item in listed[0]["lanes"] if item["lane"] == lane)
    assert same["sync_record"]["id"] == booked["id"]
    assert same["offset_ms"] == 5.0


def test_validation_errors_are_structured(client):
    http, holder, seeded = client
    base = f"/api/runs/{seeded['run_id']}/capture"
    http.post(f"{base}/ledger", json={})
    bad_station = http.post(f"{base}/sync", json={
        "station": "no_such_station", "lane": "R01", "offset_ms": 1.0, "note": "bad note",
    })
    assert bad_station.status_code == 422 and bad_station.json()["code"] == "invalid_sync"
    no_timing = http.post(f"{base}/sync", json={
        "station": "pool_camera", "lane": "R01", "offset_ms": 1.0, "note": "bad note",
    })
    assert no_timing.status_code == 422
    unknown_lane = http.post(f"{base}/sync", json={
        "station": "side_camera", "lane": "ZZZ", "offset_ms": 1.0, "note": "bad note",
    })
    assert unknown_lane.status_code == 422 and unknown_lane.json()["code"] == "unknown_lane"
