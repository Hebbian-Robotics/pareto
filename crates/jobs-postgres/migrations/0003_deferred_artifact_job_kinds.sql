-- Deferred artifact work is independently durable and can fan out across
-- workers after the searchable/viewable index build has been published.
ALTER TABLE pareto_jobs
    DROP CONSTRAINT IF EXISTS pareto_jobs_kind_check;

ALTER TABLE pareto_jobs
    ADD CONSTRAINT pareto_jobs_kind_check CHECK (
        kind IN (
            'ingest',
            'export',
            'backfill_previews',
            'backfill_rrd',
            'backfill_vector_index'
        )
    );
