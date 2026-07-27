-- Job delivery moved from apalis (Postgres queue rows in the `apalis` schema)
-- to Temporal. The authoritative `pareto_jobs` records are untouched; the
-- retired transport's schema held only delivery bookkeeping (queue rows,
-- leases, worker heartbeats), which Temporal now owns entirely.
--
-- Safe on databases that never ran apalis (fresh self-host installs).
DROP SCHEMA IF EXISTS apalis CASCADE;
