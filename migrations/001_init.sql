-- Schema for the optional PostgreSQL store (idempotent; applied on startup).
CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    suite      TEXT NOT NULL,
    status     TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    data       JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_suite_started ON runs (suite, started_at DESC);

CREATE TABLE IF NOT EXISTS item_results (
    run_id  TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    item_id TEXT NOT NULL,
    data    JSONB NOT NULL,
    PRIMARY KEY (run_id, item_id)
);

CREATE TABLE IF NOT EXISTS result_cache (
    key        TEXT PRIMARY KEY,
    value      JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS prompts (
    name       TEXT NOT NULL,
    version    TEXT NOT NULL,
    sha256     TEXT NOT NULL,
    template   TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (name, version, sha256)
);

CREATE TABLE IF NOT EXISTS baselines (
    suite  TEXT PRIMARY KEY,
    run_id TEXT NOT NULL
);
