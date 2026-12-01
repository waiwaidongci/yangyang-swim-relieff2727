"""Choose per-station capture field sets and score each lane under them.

After swapping a camera the video crew keeps two paired angles per station and
re-checks the capture combination lane by lane with the whole-squad holdout
used by the ReliefF run.  Lanes of one station share a single field set of at
most three measurements; a lane may only be shot once its three-class mean
recall under that set clears the original handoff line.

Clocks are calibrated per station and lane.  A sync record gives a lane's clock
offset at a station; that offset is added to the lane's millisecond timing
readings so the shared training pool is on one timeline.  A lane is scored with
its own correction applied to its held-out rows.

The module is pure and deterministic.  Field sets iterate in contract order;
candidate sets are qualified by clearing the line for a pending lane and then
ranked by annotation minutes, lane coverage, field count and contract order, so
re-running a plan returns the same rows.
"""
from collections import Counter
from heapq import nsmallest
from itertools import combinations
from math import fsum

from src.domain.algorithm import CHANNELS, LABELS


# Station -> measurement fields, preserving contract field order.  A station
# is a camera position; its fields are exactly the measurements it captures.
STATION_FIELDS: dict[str, tuple[str, ...]] = {}
for _field, (_station, _units, _task) in CHANNELS.items():
    STATION_FIELDS.setdefault(_station, []).append(_field)
STATION_FIELDS = {station: tuple(fields) for station, fields in STATION_FIELDS.items()}

STATIONS = tuple(STATION_FIELDS)
# A field is a clock reading when its name carries milliseconds.
TIMING_FIELDS = frozenset(field for field in CHANNELS if field.endswith("_ms"))
FIELD_INDEX = {field: index for index, field in enumerate(CHANNELS)}
MAX_FIELDS = 3
NEIGHBORS = 5


def annotation_minutes(fields):
    """Annotation time for a field set: five-minute blocks from the contract."""
    return sum(CHANNELS[field][1] for field in fields) * 5


def fields_for(station):
    if station not in STATION_FIELDS:
        raise ValueError(f"Unknown station: {station}.")
    return STATION_FIELDS[station]


def station_has_timing(station):
    return any(field in TIMING_FIELDS for field in fields_for(station))


def lanes_for(rows):
    return sorted({row["squad"] for row in rows})


def _value(row, field, offsets):
    value = row[field]
    if field in TIMING_FIELDS:
        value += offsets.get(row["squad"], 0.0)
    return value


def candidates(fields, max_fields=MAX_FIELDS):
    """Every non-empty field subset up to ``max_fields``, smallest width first."""
    return [
        combo
        for width in range(1, min(max_fields, len(fields)) + 1)
        for combo in combinations(fields, width)
    ]


def combo_rank(fields):
    """Cheapest, then smallest, then contract order — a total deterministic order."""
    return (annotation_minutes(fields), len(fields),
            tuple(FIELD_INDEX[field] for field in fields))


def score_lane(rows, station, fields, lane, offsets, threshold):
    """Whole-squad holdout for one lane under one shared station field set.

    Training rows are every other lane, each corrected by its own offset; the
    held-out rows are ``lane``'s own rows, corrected by ``lane``'s offset.
    Features are range-scaled on the training pool only, matching the ReliefF
    holdout.  A lane is not computable when the split would leave a class
    empty on the held-out side or fewer than ``NEIGHBORS`` training rows of a
    class.
    """
    fields = tuple(fields)
    training = [row for row in rows if row["squad"] != lane]
    held = [row for row in rows if row["squad"] == lane]
    training_counts = Counter(row["outcome"] for row in training)
    lane_counts = Counter(row["outcome"] for row in held)
    base = {
        "lane": lane, "station": station, "fields": list(fields),
        "training_by_label": dict(training_counts), "lane_by_label": dict(lane_counts),
    }
    if any(lane_counts[label] == 0 for label in LABELS) or \
            any(training_counts[label] < NEIGHBORS for label in LABELS):
        return {**base, "computable": False, "balanced_accuracy": None, "recall": None,
                "passes": False}

    minimum, scale = [], []
    for field in fields:
        column = [_value(row, field, offsets) for row in training]
        low, high = min(column), max(column)
        minimum.append(low)
        scale.append(high - low if high > low else 1.0)

    def point(row):
        return tuple(
            (_value(row, field, offsets) - low) / span
            for field, low, span in zip(fields, minimum, scale)
        )

    training_points = [point(row) for row in training]
    training_labels = [row["outcome"] for row in training]
    correct = Counter()
    for row in held:
        query = point(row)
        distances = (
            (fsum(abs(query[column] - candidate[column]) for column in range(len(fields))), index)
            for index, candidate in enumerate(training_points)
        )
        ranked = nsmallest(NEIGHBORS, distances)
        votes = Counter(training_labels[index] for _distance, index in ranked)
        top = max(votes.values())
        winner = next(training_labels[index] for _distance, index in ranked
                      if votes[training_labels[index]] == top)
        correct[row["outcome"]] += winner == row["outcome"]

    recall = {label: correct[label] / lane_counts[label] for label in LABELS}
    balanced = fsum(recall[label] for label in LABELS) / len(LABELS)
    return {**base, "computable": True, "balanced_accuracy": round(balanced, 6),
            "recall": {label: round(value, 6) for label, value in recall.items()},
            "passes": balanced >= threshold}


def select_fields(fields, max_fields, evaluate, candidate_lanes):
    """Pick the least-work set under which at least one candidate lane clears.

    ``evaluate(combo, lane)`` returns one lane's :func:`score_lane` result.  A
    set is *qualified* when at least one still-pending lane clears the original
    line under it; the briefing asks for the qualified set with the least
    annotation work.  Qualified sets rank by annotation minutes, then (to break
    ties) by how many pending lanes they clear, then the fewest fields, then
    contract order.  Lanes left out wait for a later round.  When nothing
    qualifies (no lane can clear any set here) the cheapest set overall is
    returned with an empty passing list, which the scheduler reports as stalled.
    """
    scored = []
    for combo in candidates(fields, max_fields):
        per_lane = {lane: evaluate(combo, lane) for lane in candidate_lanes}
        passing = [lane for lane in candidate_lanes if per_lane[lane]["passes"]]
        scored.append((combo, per_lane, passing))
    qualified = [item for item in scored if item[2]]
    pool = qualified or scored
    combo, per_lane, passing = min(
        pool,
        key=lambda item: (annotation_minutes(item[0]), -len(item[2]),
                          len(item[0]), tuple(FIELD_INDEX[field] for field in item[0])),
    )
    return combo, per_lane, passing


def _latest_fields(shot):
    """The field set shared by the most recent shot round at the station.

    Every lane in a round is booked together under one field set, so the latest
    round's fields are the station's current capture set.
    """
    latest_round = max(record["round"] for record in shot.values())
    for record in shot.values():
        if record["round"] == latest_round:
            return tuple(record["fields"])
    return tuple()


def _sync_entry(sync, lane):
    record = sync.get(lane)
    if record is None:
        return {"offset_ms": 0.0, "seq": None, "booked_at": None, "record_id": None}
    return {"offset_ms": record["offset_ms"], "seq": record.get("seq"),
            "booked_at": record.get("booked_at"), "record_id": record.get("id")}


def station_plan(rows, station, max_fields, threshold, sync, shot):
    """Compute the current capture round and every lane's standing at a station.

    ``sync`` maps a lane to its effective calibration record.  ``shot`` maps an
    already-shot lane to ``{"round", "fields", "balanced_accuracy", "recall",
    "offset_ms", "sync_seq", "sync_booked_at"}``.  Shot lanes keep their frozen
    field set and scores.

    While the current round still clears a pending lane, that round stays open
    and the clearing lanes are shootable.  Once no pending lane clears the open
    round its field set is spent, so the remaining lanes get a freshly selected
    set (the next round) — "wait until the station finishes this round, then
    re-select".
    """
    fields = fields_for(station)
    lanes = lanes_for(rows)
    shot = {lane: shot[lane] for lane in lanes if lane in shot}
    pending = [lane for lane in lanes if lane not in shot]
    offsets = {lane: record["offset_ms"] for lane, record in sync.items()}

    cache = {}

    def evaluate(combo, lane):
        key = (tuple(combo), lane)
        if key not in cache:
            cache[key] = score_lane(rows, station, combo, lane, offsets, threshold)
        return cache[key]

    report = {
        "station": station, "threshold": threshold, "max_fields": max_fields,
        "has_timing_fields": station_has_timing(station),
        "lanes": {}, "shot": sorted(shot), "shootable": [], "waiting": [],
        "round": 0, "fields": None, "fields_minutes": None,
        "reselect": False, "stalled": False, "complete": not pending,
    }

    for lane in sorted(shot):
        record = shot[lane]
        report["lanes"][lane] = {
            "lane": lane, "status": "shot", "fields": list(record["fields"]),
            "round": record["round"],
            "balanced_accuracy": record.get("balanced_accuracy"),
            "recall": record.get("recall"), "passes": True,
            "offset_ms": record.get("offset_ms", 0.0),
            "calibration": {"record_id": record.get("sync_id"),
                            "seq": record.get("sync_seq"),
                            "booked_at": record.get("sync_booked_at")},
            "can_pass_any": True, "reason": None,
        }

    if not pending:
        if shot:
            report["round"] = max(record["round"] for record in shot.values())
            report["fields"] = list(_latest_fields(shot))
            report["fields_minutes"] = annotation_minutes(report["fields"])
        return report

    last_round = max((record["round"] for record in shot.values()), default=0)
    current_fields = _latest_fields(shot) if shot else None

    if current_fields is not None:
        live = {lane: evaluate(current_fields, lane) for lane in pending}
        shootable = [lane for lane in pending if live[lane]["passes"]]
        if shootable:
            combo, per_lane, passing = current_fields, live, shootable
            report["round"], report["reselect"] = last_round, False
        else:
            combo, per_lane, passing = select_fields(fields, max_fields, evaluate, pending)
            report["round"], report["reselect"] = last_round + 1, True
    else:
        combo, per_lane, passing = select_fields(fields, max_fields, evaluate, pending)
        report["round"], report["reselect"] = 1, False

    report["fields"] = list(combo)
    report["fields_minutes"] = annotation_minutes(combo)
    report["stalled"] = not passing

    # Distinguish "wrong set this round" from "cannot clear any set at all".
    reachable = {
        lane: any(evaluate(option, lane)["passes"]
                  for option in candidates(fields, max_fields))
        for lane in pending
    }

    for lane in pending:
        result = per_lane[lane]
        if lane in passing:
            status, reason = "shootable", None
        else:
            status = "waiting"
            if not result["computable"]:
                reason = "lane_not_computable"
            elif reachable[lane]:
                reason = "below_line_this_round"
            else:
                reason = "no_passing_combination"
        report["lanes"][lane] = {
            "lane": lane, "status": status, "fields": list(combo), "round": report["round"],
            "balanced_accuracy": result["balanced_accuracy"], "recall": result["recall"],
            "passes": lane in passing, "offset_ms": offsets.get(lane, 0.0),
            "calibration": _sync_entry(sync, lane),
            "can_pass_any": reachable[lane], "reason": reason,
        }
        (report["shootable"] if lane in passing else report["waiting"]).append(lane)

    return report
