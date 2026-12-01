"""Pure domain behaviour for the post-camera-swap capture plan.

These tests never touch PostgreSQL: they drive the fixture and hand-built
observation batches through :mod:`src.domain.capture`.
"""
from src.domain.algorithm import CHANNELS, LABELS
from src.domain.capture import (
    MAX_FIELDS,
    NEIGHBORS,
    STATION_FIELDS,
    annotation_minutes,
    candidates,
    lanes_for,
    score_lane,
    station_plan,
)
from src.domain.fixture import sample_rows

THRESHOLD = 0.78


def _rows():
    return sample_rows()


def test_stations_partition_contract_fields():
    # Every contract field belongs to exactly one station, in contract order.
    seen = [field for fields in STATION_FIELDS.values() for field in fields]
    assert seen == list(CHANNELS)
    assert set(STATION_FIELDS) == {"timing_gate", "side_camera", "pool_camera"}


def test_annotation_minutes_are_five_minute_blocks():
    assert annotation_minutes(("lead_sync_ms",)) == 5
    assert annotation_minutes(("stance_drift_cm", "arm_timing_ms")) == 25
    assert annotation_minutes(("light_index", "splash_area", "approach_speed_mps")) == 25


def test_candidates_respect_field_cap():
    combos = candidates(STATION_FIELDS["side_camera"], MAX_FIELDS)
    assert all(1 <= len(combo) <= MAX_FIELDS for combo in combos)
    assert len(combos) == 7  # 3 choose 1 + 3 choose 2 + 3 choose 3


def test_lane_never_trains_on_itself():
    """Whole-squad isolation: a lane's own rows are never in the training pool."""
    rows = _rows()
    lane = lanes_for(rows)[0]
    result = score_lane(rows, "timing_gate", ("lead_sync_ms",), lane, {}, THRESHOLD)
    assert result["computable"] is True
    held = sum(result["lane_by_label"].values())
    # Training is exactly the rest of the batch; the held lane contributes nothing.
    assert sum(result["training_by_label"].values()) == len(rows) - held


def test_timing_gate_single_field_clears_every_lane():
    rows = _rows()
    plan = station_plan(rows, "timing_gate", MAX_FIELDS, THRESHOLD, {}, {})
    assert plan["fields"] == ["lead_sync_ms"]
    assert set(plan["shootable"]) == set(lanes_for(rows))
    assert plan["waiting"] == []
    assert plan["stalled"] is False


def test_pool_camera_cannot_clear_the_line():
    rows = _rows()
    plan = station_plan(rows, "pool_camera", MAX_FIELDS, THRESHOLD, {}, {})
    assert plan["shootable"] == []
    assert plan["stalled"] is True
    # No set of pool-camera fields can clear any lane here.
    assert all(lane["can_pass_any"] is False for lane in plan["lanes"].values())


def test_plan_is_deterministic_under_reordering():
    """Re-running a plan (or shuffling input) yields the same selection."""

    def snapshot(rows):
        plan = station_plan(rows, "side_camera", MAX_FIELDS, THRESHOLD, {}, {})
        return plan["fields"], plan["round"], plan["shootable"], plan["waiting"]

    rows = _rows()
    first = snapshot(rows)
    shuffled = list(reversed(rows))
    assert snapshot(shuffled) == first


def test_sync_offset_is_applied_per_lane():
    """A lane's clock offset moves only that lane's held-out readings."""
    rows = _rows()
    base = score_lane(rows, "side_camera", ("arm_timing_ms",), "R01", {}, THRESHOLD)
    shifted = score_lane(rows, "side_camera", ("arm_timing_ms",), "R01",
                         {"R01": 60.0}, THRESHOLD)
    # The held-out lane's own readings move, so its recall changes.
    assert shifted["balanced_accuracy"] != base["balanced_accuracy"]
    # Another lane's offset does not touch R01's score.
    other = score_lane(rows, "side_camera", ("arm_timing_ms",), "R01",
                       {"R02": 60.0}, THRESHOLD)
    assert other["balanced_accuracy"] == base["balanced_accuracy"]


def test_shot_lanes_are_frozen_and_unset_lanes_reselect():
    rows = _rows()
    plan = station_plan(rows, "side_camera", MAX_FIELDS, THRESHOLD, {}, {})
    shootable = plan["shootable"]
    round_one_fields = plan["fields"]
    shot = {
        lane: {"round": plan["round"], "fields": round_one_fields,
               "balanced_accuracy": plan["lanes"][lane]["balanced_accuracy"],
               "recall": plan["lanes"][lane]["recall"]}
        for lane in shootable
    }
    after = station_plan(rows, "side_camera", MAX_FIELDS, THRESHOLD, {}, shot)
    # Shot lanes keep their frozen field set and score regardless of later work.
    for lane in shootable:
        assert after["lanes"][lane]["status"] == "shot"
        assert after["lanes"][lane]["fields"] == round_one_fields
    # The open round continues while a pending lane still clears it; otherwise
    # the remaining lanes get a freshly selected set (the next round).
    if after["shootable"] and after["fields"] == round_one_fields:
        assert after["reselect"] is False
    else:
        assert after["reselect"] is True
        assert after["round"] == plan["round"] + 1


def test_complete_when_every_lane_is_shot():
    rows = _rows()
    shot = {
        lane: {"round": 1, "fields": ("lead_sync_ms",), "balanced_accuracy": 1.0,
               "recall": {label: 1.0 for label in LABELS}}
        for lane in lanes_for(rows)
    }
    plan = station_plan(rows, "timing_gate", MAX_FIELDS, THRESHOLD, {}, shot)
    assert plan["complete"] is True
    assert plan["shootable"] == [] and plan["waiting"] == []
    assert plan["round"] == 1


def test_unbalanced_lane_is_not_computable():
    rows = [row for row in _rows() if not (row["squad"] == "R01" and row["outcome"] == "late")]
    result = score_lane(rows, "timing_gate", ("lead_sync_ms",), "R01", {}, THRESHOLD)
    assert result["computable"] is False
    assert result["passes"] is False


def test_neighbor_floor_rejects_thin_training():
    # Hold out R01; leave only three R02 rows per class, below the five-neighbour floor.
    seen = {}
    rows = []
    for row in _rows():
        if row["squad"] == "R01":
            rows.append(row)
        elif row["squad"] == "R02":
            key = row["outcome"]
            seen[key] = seen.get(key, 0) + 1
            if seen[key] <= 3:
                rows.append(row)
    result = score_lane(rows, "timing_gate", ("lead_sync_ms",), "R01", {}, THRESHOLD)
    assert result["computable"] is False
    assert all(count < NEIGHBORS for count in result["training_by_label"].values())
