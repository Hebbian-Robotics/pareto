-- An ingest job owns one stable build directory across every worker attempt.
-- NULL is expected before the first claim and for non-ingest jobs.
ALTER TABLE pareto_jobs
    ADD COLUMN IF NOT EXISTS build_dir TEXT;
