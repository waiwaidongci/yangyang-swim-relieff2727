"""Persistence for the capture ledger: sync records, shots and events."""
from uuid import uuid4

from psycopg.types.json import Jsonb


LEDGER_SUMMARY = (
    "id, run_id, dataset_id, threshold, max_fields, booking_seq, created_by, created_at"
)
SYNC_SUMMARY = (
    "id, ledger_id, seq, station, lane, offset_ms, note, supersedes, superseded, booked_by, created_at"
)
SHOT_SUMMARY = (
    "id, ledger_id, seq, station, round, fields, fields_minutes, booked_by, created_at"
)
LANE_SHOT_SUMMARY = (
    "id, shot_id, ledger_id, station, lane, fields, balanced_accuracy, recall, "
    "offset_ms, sync_record_id, created_at"
)
LANE_SHOT_QUALIFIED = (
    "ls.id, ls.shot_id, ls.ledger_id, ls.station, ls.lane, ls.fields, "
    "ls.balanced_accuracy, ls.recall, ls.offset_ms, ls.sync_record_id, ls.created_at"
)


def create_ledger(conn, run_id, dataset_id, threshold, max_fields, actor):
    return conn.execute(
        f"""INSERT INTO capture_ledgers(id,run_id,dataset_id,threshold,max_fields,created_by)
        VALUES (%s,%s,%s,%s,%s,%s) RETURNING {LEDGER_SUMMARY}""",
        (uuid4(), run_id, dataset_id, threshold, max_fields, actor),
    ).fetchone()


def get_ledger_by_run(conn, run_id, lock=False):
    suffix = " FOR UPDATE" if lock else ""
    return conn.execute(
        f"SELECT * FROM capture_ledgers WHERE run_id=%s{suffix}", (run_id,),
    ).fetchone()


def get_ledger(conn, ledger_id, lock=False):
    suffix = " FOR UPDATE" if lock else ""
    return conn.execute(
        f"SELECT * FROM capture_ledgers WHERE id=%s{suffix}", (ledger_id,),
    ).fetchone()


def next_seq(conn, ledger_id):
    """Bump and return the ledger's booking sequence under the row lock.

    Every write locks the ledger with ``FOR UPDATE`` first, so this value orders
    corrections and shoots by the order they were booked.
    """
    row = conn.execute(
        "UPDATE capture_ledgers SET booking_seq=booking_seq+1 WHERE id=%s RETURNING booking_seq",
        (ledger_id,),
    ).fetchone()
    return row["booking_seq"]


def add_event(conn, ledger_id, seq, actor, action, target, details=None):
    return conn.execute(
        """INSERT INTO capture_events(ledger_id,seq,actor_id,action,target,details)
        VALUES (%s,%s,%s,%s,%s,%s) RETURNING id, seq, created_at""",
        (ledger_id, seq, actor, action, target, Jsonb(details or {})),
    ).fetchone()


def list_events(conn, ledger_id):
    return conn.execute(
        """SELECT e.id, e.seq, e.action, e.target, e.details, e.created_at,
        u.username AS actor
        FROM capture_events e LEFT JOIN users u ON u.id=e.actor_id
        WHERE e.ledger_id=%s ORDER BY e.seq, e.id""",
        (ledger_id,),
    ).fetchall()


def effective_sync(conn, ledger_id):
    """The current calibration record for every station/lane."""
    return conn.execute(
        f"SELECT {SYNC_SUMMARY} FROM sync_records "
        "WHERE ledger_id=%s AND NOT superseded ORDER BY station, lane",
        (ledger_id,),
    ).fetchall()


def get_effective_sync(conn, ledger_id, station, lane):
    return conn.execute(
        f"SELECT {SYNC_SUMMARY} FROM sync_records "
        "WHERE ledger_id=%s AND station=%s AND lane=%s AND NOT superseded",
        (ledger_id, station, lane),
    ).fetchone()


def add_sync(conn, ledger_id, seq, station, lane, offset_ms, note, supersedes, actor):
    return conn.execute(
        f"""INSERT INTO sync_records(id,ledger_id,seq,station,lane,offset_ms,note,supersedes,booked_by)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING {SYNC_SUMMARY}""",
        (uuid4(), ledger_id, seq, station, lane, offset_ms, note, supersedes, actor),
    ).fetchone()


def supersede_sync(conn, record_id):
    conn.execute("UPDATE sync_records SET superseded=true WHERE id=%s", (record_id,))


def get_sync_record(conn, record_id):
    return conn.execute(
        "SELECT sr.id, sr.seq, sr.station, sr.lane, sr.offset_ms, sr.note, sr.supersedes, "
        "sr.superseded, u.username AS booked_by, sr.created_at "
        "FROM sync_records sr LEFT JOIN users u ON u.id=sr.booked_by WHERE sr.id=%s",
        (record_id,),
    ).fetchone()


def list_sync(conn, ledger_id, station=None, lane=None):
    query = (
        "SELECT sr.id, sr.seq, sr.station, sr.lane, sr.offset_ms, sr.note, sr.supersedes, "
        "sr.superseded, u.username AS booked_by, sr.created_at "
        "FROM sync_records sr LEFT JOIN users u ON u.id=sr.booked_by "
        "WHERE sr.ledger_id=%s"
    )
    args = [ledger_id]
    if station is not None:
        query += " AND sr.station=%s"
        args.append(station)
    if lane is not None:
        query += " AND sr.lane=%s"
        args.append(lane)
    return conn.execute(query + " ORDER BY sr.seq", tuple(args)).fetchall()


def get_shot(conn, ledger_id, station, round_number):
    return conn.execute(
        f"SELECT {SHOT_SUMMARY} FROM capture_shots "
        "WHERE ledger_id=%s AND station=%s AND round=%s",
        (ledger_id, station, round_number),
    ).fetchone()


def add_shot(conn, ledger_id, seq, station, round_number, fields, fields_minutes, actor):
    return conn.execute(
        f"""INSERT INTO capture_shots(id,ledger_id,seq,station,round,fields,fields_minutes,booked_by)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING {SHOT_SUMMARY}""",
        (uuid4(), ledger_id, seq, station, round_number, Jsonb(list(fields)),
         fields_minutes, actor),
    ).fetchone()


def list_shots(conn, ledger_id, station=None):
    query = f"SELECT {SHOT_SUMMARY} FROM capture_shots WHERE ledger_id=%s"
    args = [ledger_id]
    if station is not None:
        query += " AND station=%s"
        args.append(station)
    return conn.execute(query + " ORDER BY station, round", tuple(args)).fetchall()


def add_lane_shot(conn, shot_id, ledger_id, station, lane, fields, balanced_accuracy,
                  recall, offset_ms, sync_record_id):
    return conn.execute(
        f"""INSERT INTO capture_lane_shots(id,shot_id,ledger_id,station,lane,fields,
        balanced_accuracy,recall,offset_ms,sync_record_id)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING {LANE_SHOT_SUMMARY}""",
        (uuid4(), shot_id, ledger_id, station, lane, Jsonb(list(fields)), balanced_accuracy,
         Jsonb(recall), offset_ms, sync_record_id),
    ).fetchone()


def list_lane_shots(conn, ledger_id, station=None):
    query = f"""SELECT {LANE_SHOT_QUALIFIED}, s.round, s.seq AS shot_seq,
        u.username AS booked_by,
        sr.seq AS sync_seq, sr.created_at AS sync_created_at, sr.note AS sync_note
        FROM capture_lane_shots ls
        JOIN capture_shots s ON s.id=ls.shot_id
        LEFT JOIN sync_records sr ON sr.id=ls.sync_record_id
        LEFT JOIN users u ON u.id=s.booked_by
        WHERE ls.ledger_id=%s"""
    args = [ledger_id]
    if station is not None:
        query += " AND ls.station=%s"
        args.append(station)
    return conn.execute(query + " ORDER BY ls.station, s.round, ls.lane", tuple(args)).fetchall()


def get_lane_shot(conn, ledger_id, station, lane):
    return conn.execute(
        f"""SELECT {LANE_SHOT_QUALIFIED}, s.round, s.seq AS shot_seq,
        u.username AS booked_by,
        sr.seq AS sync_seq, sr.created_at AS sync_created_at, sr.note AS sync_note
        FROM capture_lane_shots ls
        JOIN capture_shots s ON s.id=ls.shot_id
        LEFT JOIN sync_records sr ON sr.id=ls.sync_record_id
        LEFT JOIN users u ON u.id=s.booked_by
        WHERE ls.ledger_id=%s AND ls.station=%s AND ls.lane=%s""",
        (ledger_id, station, lane),
    ).fetchone()
