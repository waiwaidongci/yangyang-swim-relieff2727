-- Capture ledger for the post-camera-swap dual-angle re-capture workflow.
-- A ledger hangs off one approved ReliefF run and reuses its dataset and the
-- original handoff threshold.  All time accounting and bookkeeping is in
-- annotation minutes; calibration offsets are in milliseconds.

CREATE TABLE capture_ledgers (
    id uuid PRIMARY KEY,
    run_id uuid NOT NULL UNIQUE REFERENCES runs(id),
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    threshold double precision NOT NULL CHECK (threshold > 0 AND threshold <= 1),
    max_fields integer NOT NULL DEFAULT 3 CHECK (max_fields BETWEEN 1 AND 3),
    booking_seq bigint NOT NULL DEFAULT 0 CHECK (booking_seq >= 0),
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now()
);

-- One sync record per calibration booking (new reading or correction).  The
-- effective record for a station/lane is the highest ``seq`` that is not
-- superseded; shots freeze the record they were booked under.
CREATE TABLE sync_records (
    id uuid PRIMARY KEY,
    ledger_id uuid NOT NULL REFERENCES capture_ledgers(id) ON DELETE CASCADE,
    seq bigint NOT NULL CHECK (seq > 0),
    station text NOT NULL,
    lane text NOT NULL,
    offset_ms double precision NOT NULL CHECK (offset_ms BETWEEN -300 AND 300),
    note text NOT NULL CHECK (char_length(note) BETWEEN 4 AND 600),
    supersedes uuid REFERENCES sync_records(id),
    superseded boolean NOT NULL DEFAULT false,
    booked_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (ledger_id, seq)
);
CREATE UNIQUE INDEX sync_records_effective ON sync_records (ledger_id, station, lane)
    WHERE NOT superseded;
CREATE INDEX sync_records_lane ON sync_records (ledger_id, station, lane, seq);

CREATE TABLE capture_shots (
    id uuid PRIMARY KEY,
    ledger_id uuid NOT NULL REFERENCES capture_ledgers(id) ON DELETE CASCADE,
    seq bigint NOT NULL CHECK (seq > 0),
    station text NOT NULL,
    round integer NOT NULL CHECK (round >= 1),
    fields jsonb NOT NULL CHECK (jsonb_typeof(fields) = 'array'),
    fields_minutes integer NOT NULL CHECK (fields_minutes >= 0),
    booked_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (ledger_id, station, round)
);

-- A lane is shot at most once per station; its field set, score and the sync
-- record it used are frozen here.
CREATE TABLE capture_lane_shots (
    id uuid PRIMARY KEY,
    shot_id uuid NOT NULL REFERENCES capture_shots(id) ON DELETE CASCADE,
    ledger_id uuid NOT NULL REFERENCES capture_ledgers(id) ON DELETE CASCADE,
    station text NOT NULL,
    lane text NOT NULL,
    fields jsonb NOT NULL CHECK (jsonb_typeof(fields) = 'array'),
    balanced_accuracy double precision NOT NULL,
    recall jsonb NOT NULL CHECK (jsonb_typeof(recall) = 'object'),
    offset_ms double precision NOT NULL,
    sync_record_id uuid REFERENCES sync_records(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (ledger_id, station, lane)
);

CREATE TABLE capture_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ledger_id uuid NOT NULL REFERENCES capture_ledgers(id) ON DELETE CASCADE,
    seq bigint NOT NULL CHECK (seq > 0),
    actor_id uuid REFERENCES users(id),
    action text NOT NULL,
    target text NOT NULL,
    details jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX capture_shots_station ON capture_shots (ledger_id, station, round);
CREATE INDEX capture_lane_shots_station ON capture_lane_shots (ledger_id, station, lane);
CREATE INDEX capture_events_order ON capture_events (ledger_id, seq, id);
