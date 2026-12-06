CREATE TABLE patrol_sessions (
    id uuid PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES runs(id),
    zone text NOT NULL,
    empty_total integer NOT NULL CHECK (empty_total >= 0),
    roster jsonb NOT NULL CHECK (jsonb_typeof(roster) = 'array'),
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (run_id, zone)
);
CREATE TABLE patrol_dispatches (
    id uuid PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES patrol_sessions(id),
    stall_id text NOT NULL,
    strategy text NOT NULL CHECK (strategy IN ('standby','queue')),
    probability double precision NOT NULL CHECK (probability BETWEEN 0 AND 1),
    reason jsonb NOT NULL,
    request_key text NOT NULL,
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (session_id, stall_id),
    UNIQUE (session_id, created_by, request_key)
);
CREATE TABLE patrol_reports (
    id uuid PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES patrol_sessions(id),
    stall_id text NOT NULL,
    empty boolean NOT NULL,
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (session_id, stall_id)
);
CREATE INDEX patrol_sessions_run ON patrol_sessions (run_id, created_at DESC, id DESC);
CREATE INDEX patrol_dispatches_session ON patrol_dispatches (session_id, created_at, id);
CREATE INDEX patrol_reports_session ON patrol_reports (session_id, created_at, id);
