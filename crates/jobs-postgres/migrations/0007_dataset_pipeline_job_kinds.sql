-- Acquisition and conversion are first-class durable jobs. They are singleton
-- stages per target dataset while live, matching the existing ingest invariant.
ALTER TABLE pareto_jobs
    DROP CONSTRAINT pareto_jobs_kind_check;

ALTER TABLE pareto_jobs
    ADD CONSTRAINT pareto_jobs_kind_check CHECK (
        kind IN ('acquisition', 'conversion', 'ingest', 'export', 'backfill')
    );

CREATE UNIQUE INDEX pareto_jobs_one_live_acquisition_per_dataset
    ON pareto_jobs (dataset_id)
    WHERE kind = 'acquisition' AND status IN ('queued', 'running');

CREATE UNIQUE INDEX pareto_jobs_one_live_conversion_per_dataset
    ON pareto_jobs (dataset_id)
    WHERE kind = 'conversion' AND status IN ('queued', 'running');
