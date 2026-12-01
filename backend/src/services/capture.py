"""Business workflow for the post-camera-swap dual-angle capture ledger.

Every write takes the ledger row lock first, so a calibration correction and a
shoot are serialised in the order they are booked (``booking_seq``).  If a
correction is booked first the shoot's recompute sees it and uses the new
result; if the shoot is booked first it freezes the sync record and scores it
used, and the correction only moves the lanes that are still pending.
"""
from src.database import pool
from src.domain import capture
from src.domain.decision import RULE
from src.enums import RunState, Verdict
from src.errors import Problem
from src.models import audit, capture as store, datasets, reviews, runs


def _approved_run(conn, run_id):
    run = runs.retrieve(conn, run_id)
    if run is None:
        raise Problem(404, "run_missing", "Run was not found.")
    if run["state"] != RunState.SUCCEEDED:
        raise Problem(409, "run_not_complete", "The ledger requires a successful run.")
    review = reviews.retrieve(conn, run_id)
    if review is None or review["verdict"] != Verdict.APPROVE:
        raise Problem(409, "release_not_approved", "The ledger requires an approved run.")
    return run


def _ledger(conn, run_id, lock=False):
    ledger = store.get_ledger_by_run(conn, run_id, lock=lock)
    if ledger is None:
        raise Problem(404, "ledger_missing", "No capture ledger exists for this run.")
    return ledger


def _rows(conn, ledger):
    dataset = datasets.retrieve(conn, ledger["dataset_id"])
    if dataset is None:
        raise Problem(404, "dataset_missing", "The ledger's observation batch was not found.")
    return dataset["rows"]


def _sync_map(conn, ledger, station):
    records = [record for record in store.effective_sync(conn, ledger["id"])
               if record["station"] == station]
    return {
        record["lane"]: {
            "id": record["id"], "seq": record["seq"], "offset_ms": record["offset_ms"],
            "booked_at": record["created_at"],
        }
        for record in records
    }


def _shot_map(conn, ledger, station):
    return {
        lane["lane"]: {
            "round": lane["round"], "fields": lane["fields"],
            "balanced_accuracy": lane["balanced_accuracy"], "recall": lane["recall"],
            "offset_ms": lane["offset_ms"], "sync_id": lane["sync_record_id"],
            "sync_seq": lane["sync_seq"], "sync_booked_at": lane["sync_created_at"],
        }
        for lane in store.list_lane_shots(conn, ledger["id"], station)
    }


def _station_plan(conn, ledger, rows, station):
    return capture.station_plan(
        rows, station, ledger["max_fields"], ledger["threshold"],
        _sync_map(conn, ledger, station), _shot_map(conn, ledger, station),
    )


def _plan(conn, ledger, rows):
    return [_station_plan(conn, ledger, rows, station) for station in capture.STATIONS]


def create_ledger(run_id, data, actor_id):
    with pool.connection() as conn:
        run = _approved_run(conn, run_id)
        if store.get_ledger_by_run(conn, run_id) is not None:
            raise Problem(409, "ledger_exists", "This run already has a capture ledger.")
        ledger = store.create_ledger(
            conn, run_id, run["dataset_id"], RULE["threshold"], data.max_fields, actor_id,
        )
        seq = store.next_seq(conn, ledger["id"])
        store.add_event(conn, ledger["id"], seq, actor_id, "ledger.opened", str(ledger["id"]),
                        {"max_fields": data.max_fields, "threshold": RULE["threshold"]})
        audit.record(conn, actor_id, "capture.ledger_opened", ledger["id"],
                     {"run_id": str(run_id), "max_fields": data.max_fields})
        return _ledger_detail(ledger)


def _ledger_detail(ledger):
    return {
        "id": ledger["id"], "run_id": ledger["run_id"], "dataset_id": ledger["dataset_id"],
        "threshold": ledger["threshold"], "max_fields": ledger["max_fields"],
        "booking_seq": ledger["booking_seq"], "created_at": ledger["created_at"],
    }


def get_ledger(run_id):
    with pool.connection() as conn:
        return _ledger_detail(_ledger(conn, run_id))


def plan(run_id):
    with pool.connection() as conn:
        ledger = _ledger(conn, run_id)
        rows = _rows(conn, ledger)
        return {
            "ledger_id": ledger["id"], "run_id": ledger["run_id"],
            "dataset_id": ledger["dataset_id"], "threshold": ledger["threshold"],
            "max_fields": ledger["max_fields"],
            "stations": _plan(conn, ledger, rows),
        }


def book_sync(run_id, data, actor_id):
    """Book or correct a lane's calibration record, then return the recompute.

    The first record for a station/lane is a booking; any later one supersedes
    the current effective record and is logged as a correction.  Because the
    ledger is locked for the whole call, the new record is ordered ahead of any
    shoot that has not been booked yet.
    """
    with pool.connection() as conn:
        ledger = _ledger(conn, run_id, lock=True)
        rows = _rows(conn, ledger)
        lanes = set(capture.lanes_for(rows))
        if data.lane not in lanes:
            raise Problem(422, "unknown_lane", "The lane is not a squad in this batch.")
        try:
            data.constrained()
        except ValueError as error:
            raise Problem(422, "invalid_sync", str(error)) from None

        current = store.get_effective_sync(conn, ledger["id"], data.station, data.lane)
        seq = store.next_seq(conn, ledger["id"])
        supersedes = current["id"] if current is not None else None
        if current is not None:
            store.supersede_sync(conn, current["id"])
        record = store.add_sync(
            conn, ledger["id"], seq, data.station, data.lane, data.offset_ms,
            data.note, supersedes, actor_id,
        )
        action = "sync.corrected" if current is not None else "sync.booked"
        store.add_event(conn, ledger["id"], seq, actor_id, action,
                        f"{data.station}:{data.lane}",
                        {"offset_ms": data.offset_ms, "supersedes": str(supersedes) if supersedes else None})
        audit.record(conn, actor_id, f"capture.{action}", record["id"],
                     {"station": data.station, "lane": data.lane, "offset_ms": data.offset_ms})
        recompute = _station_plan(conn, ledger, rows, data.station)
        return {"record": _sync_item(store.get_sync_record(conn, record["id"])), "plan": recompute}


def _sync_item(record):
    return {
        "id": record["id"], "seq": record["seq"], "station": record["station"],
        "lane": record["lane"], "offset_ms": record["offset_ms"], "note": record["note"],
        "supersedes": record["supersedes"], "superseded": record["superseded"],
        "booked_by": record.get("booked_by"), "created_at": record["created_at"],
    }


def list_sync(run_id, station=None, lane=None):
    with pool.connection() as conn:
        ledger = _ledger(conn, run_id)
        records = store.list_sync(conn, ledger["id"], station, lane)
    return [
        {
            "id": record["id"], "seq": record["seq"], "station": record["station"],
            "lane": record["lane"], "offset_ms": record["offset_ms"], "note": record["note"],
            "supersedes": record["supersedes"], "superseded": record["superseded"],
            "booked_by": record["booked_by"], "created_at": record["created_at"],
        }
        for record in records
    ]


def shoot(run_id, data, actor_id):
    """Book a shot for the lanes that clear the current line, freezing a snapshot.

    Only lanes the live plan reports as ``shootable`` may be shot.  The shot is
    stored under the current round's field set, and each lane freezes the field
    set, score and effective sync record it was shot with.
    """
    if data.station not in capture.STATIONS:
        raise Problem(422, "unknown_station", f"Choose a station from {list(capture.STATIONS)}.")
    with pool.connection() as conn:
        ledger = _ledger(conn, run_id, lock=True)
        rows = _rows(conn, ledger)
        lanes = set(capture.lanes_for(rows))
        requested = sorted(set(data.lanes))
        unknown = [lane for lane in requested if lane not in lanes]
        if unknown:
            raise Problem(422, "unknown_lane", f"Not squads in this batch: {unknown}.")

        view = _station_plan(conn, ledger, rows, data.station)
        not_ready = [lane for lane in requested if lane not in view["shootable"]]
        if not_ready:
            raise Problem(409, "lane_not_shootable",
                          f"Lanes do not clear the line this round: {not_ready}.")

        round_number = view["round"]
        fields = view["fields"]
        shot = store.get_shot(conn, ledger["id"], data.station, round_number)
        seq = store.next_seq(conn, ledger["id"])
        if shot is None:
            shot = store.add_shot(conn, ledger["id"], seq, data.station, round_number,
                                  fields, capture.annotation_minutes(fields), actor_id)
        sync = _sync_map(conn, ledger, data.station)
        for lane in requested:
            result = view["lanes"][lane]
            calibration = sync.get(lane)
            store.add_lane_shot(
                conn, shot["id"], ledger["id"], data.station, lane, fields,
                result["balanced_accuracy"], result["recall"],
                calibration["offset_ms"] if calibration else 0.0,
                calibration["id"] if calibration else None,
            )
        store.add_event(conn, ledger["id"], seq, actor_id, "shot.booked",
                        f"{data.station}:{round_number}",
                        {"station": data.station, "round": round_number,
                         "fields": fields, "lanes": requested})
        audit.record(conn, actor_id, "capture.shot_booked", shot["id"],
                     {"station": data.station, "round": round_number, "lanes": requested})
        return _shot_readback(conn, ledger, data.station, shot)


def _shot_readback(conn, ledger, station, shot):
    lanes = store.list_lane_shots(conn, ledger["id"], station)
    lanes = [lane for lane in lanes if lane["round"] == shot["round"]]
    return {
        "id": shot["id"], "seq": shot["seq"], "station": station, "round": shot["round"],
        "fields": shot["fields"], "fields_minutes": shot["fields_minutes"],
        "lanes": [
            {
                "lane": lane["lane"],
                "fields": lane["fields"],
                "balanced_accuracy": lane["balanced_accuracy"],
                "recall": lane["recall"],
                "offset_ms": lane["offset_ms"],
                "sync_record": {
                    "id": lane["sync_record_id"],
                    "seq": lane["sync_seq"],
                    "offset_ms": lane["offset_ms"],
                    "note": lane.get("sync_note"),
                    "booked_at": lane["sync_created_at"],
                } if lane["sync_record_id"] is not None else None,
            }
            for lane in lanes
        ],
    }


def list_shots(run_id, station=None):
    with pool.connection() as conn:
        ledger = _ledger(conn, run_id)
        shots = store.list_shots(conn, ledger["id"], station)
        return [_shot_readback(conn, ledger, shot["station"], shot) for shot in shots]


def list_events(run_id):
    with pool.connection() as conn:
        ledger = _ledger(conn, run_id)
        rows = store.list_events(conn, ledger["id"])
    return [
        {
            "id": row["id"], "seq": row["seq"], "action": row["action"], "target": row["target"],
            "details": row["details"], "actor": row["actor"], "created_at": row["created_at"],
        }
        for row in rows
    ]
