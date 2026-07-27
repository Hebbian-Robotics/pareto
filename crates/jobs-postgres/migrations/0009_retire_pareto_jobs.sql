-- Job state is now fully owned by the job control plane (Temporal: a job IS a
-- workflow; status/progress/results live on workflow state, memo, and
-- heartbeat details). The catalog (pareto_datasets) remains the only Postgres
-- control-plane table.
DROP TABLE IF EXISTS pareto_jobs;
