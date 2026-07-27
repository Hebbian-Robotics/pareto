-- Persist execution ownership on each job instead of inferring it from the
-- configuration of whichever API or worker process reads the row later.
--
-- Rows created by older releases were all eligible for remote reconciliation,
-- so existing records deliberately migrate to `queue`. This preserves their
-- prior recovery behavior. The default is removed after the backfill so every
-- new record must choose local or queue ownership explicitly at creation; the
-- cutover must therefore stop old writers before applying this migration.
ALTER TABLE pareto_jobs
    ADD COLUMN execution_intent TEXT NOT NULL DEFAULT 'queue';

ALTER TABLE pareto_jobs
    ALTER COLUMN execution_intent DROP DEFAULT;

ALTER TABLE pareto_jobs
    ADD CONSTRAINT pareto_jobs_execution_intent_check
    CHECK (execution_intent IN ('local', 'queue'));

CREATE INDEX pareto_jobs_live_by_execution_intent
    ON pareto_jobs (execution_intent, seq DESC)
    WHERE status IN ('queued', 'running');
