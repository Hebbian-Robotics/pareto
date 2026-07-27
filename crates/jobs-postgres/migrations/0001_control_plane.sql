-- The pareto control plane: the dataset catalog and the durable job records.
-- (The apalis transport keeps its own tables via PostgresStorage::setup.)

CREATE TABLE IF NOT EXISTS pareto_datasets (
    id TEXT PRIMARY KEY,
    dataset_root TEXT NOT NULL UNIQUE,
    created_at_unix_secs BIGINT NOT NULL,
    -- Registration order for stable listing.
    seq BIGINT GENERATED ALWAYS AS IDENTITY
);

CREATE TABLE IF NOT EXISTS pareto_jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('ingest', 'export')),
    dataset_id TEXT NOT NULL,
    spec JSONB NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')
    ),
    progress JSONB,
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    actor TEXT NOT NULL,
    created_at_unix_secs BIGINT NOT NULL,
    updated_at_unix_secs BIGINT NOT NULL,
    -- Creation order for stable newest-first listing.
    seq BIGINT GENERATED ALWAYS AS IDENTITY
);

CREATE INDEX IF NOT EXISTS pareto_jobs_by_dataset_and_status
    ON pareto_jobs (dataset_id, status);

-- At most one live ingest per dataset, enforced across every process — the
-- database-level twin of the API's in-memory already_indexing gate.
CREATE UNIQUE INDEX IF NOT EXISTS pareto_jobs_one_live_ingest_per_dataset
    ON pareto_jobs (dataset_id)
    WHERE kind = 'ingest' AND status IN ('queued', 'running');
