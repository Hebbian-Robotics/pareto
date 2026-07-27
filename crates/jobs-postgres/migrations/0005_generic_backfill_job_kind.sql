-- Consolidate the artifact-specific durable job kinds behind one routing kind.
-- The artifact discriminator belongs in the opaque server-owned spec; keeping
-- it out of the control-plane kind prevents every new backfill from requiring
-- another database constraint migration.

-- Abort before changing the constraint if any legacy row cannot be converted
-- into the nested tagged shape expected by the generic backfill executor. This
-- checks terminal history too: completed rows must remain readable after the
-- deployment. Preview and RRD jobs retain the dataset root captured when they
-- were created; only legacy vector-index jobs need the current catalog root
-- because their old spec did not store one.
DO $migration$
DECLARE
    invalid_job_id TEXT;
BEGIN
    SELECT jobs.id
    INTO invalid_job_id
    FROM pareto_jobs AS jobs
    LEFT JOIN pareto_datasets AS datasets
        ON datasets.id = jobs.dataset_id
    WHERE jobs.kind = 'backfill_vector_index'
      AND datasets.id IS NULL
    LIMIT 1;

    IF invalid_job_id IS NOT NULL THEN
        RAISE EXCEPTION
            'cannot migrate backfill job %: dataset_id has no matching pareto_datasets row',
            invalid_job_id;
    END IF;

    SELECT id
    INTO invalid_job_id
    FROM pareto_jobs
    WHERE kind = 'backfill_previews'
      AND (
          jsonb_typeof(spec) IS DISTINCT FROM 'object'
          OR jsonb_typeof(spec -> 'source_ingest_job_id') IS DISTINCT FROM 'string'
          OR jsonb_typeof(spec -> 'dataset_root') IS DISTINCT FROM 'string'
          OR jsonb_typeof(spec -> 'index_build_dir') IS DISTINCT FROM 'string'
          OR jsonb_typeof(spec -> 'episode_index') IS DISTINCT FROM 'number'
          OR jsonb_typeof(spec -> 'preview_heights') IS DISTINCT FROM 'array'
          OR jsonb_typeof(spec -> 'preview_crf') IS DISTINCT FROM 'number'
      )
    LIMIT 1;

    IF invalid_job_id IS NOT NULL THEN
        RAISE EXCEPTION
            'cannot migrate preview backfill job %: legacy spec is not a valid object with the required typed fields',
            invalid_job_id;
    END IF;

    SELECT id
    INTO invalid_job_id
    FROM pareto_jobs
    WHERE kind = 'backfill_rrd'
      AND (
          jsonb_typeof(spec) IS DISTINCT FROM 'object'
          OR jsonb_typeof(spec -> 'source_ingest_job_id') IS DISTINCT FROM 'string'
          OR jsonb_typeof(spec -> 'dataset_root') IS DISTINCT FROM 'string'
          OR jsonb_typeof(spec -> 'index_build_dir') IS DISTINCT FROM 'string'
          OR jsonb_typeof(spec -> 'episode_index') IS DISTINCT FROM 'number'
          OR NOT (spec ? 'rrd_export_command_override')
          OR jsonb_typeof(spec -> 'rrd_export_command_override') NOT IN ('null', 'string')
      )
    LIMIT 1;

    IF invalid_job_id IS NOT NULL THEN
        RAISE EXCEPTION
            'cannot migrate RRD backfill job %: legacy spec is not a valid object with the required typed fields',
            invalid_job_id;
    END IF;

    SELECT id
    INTO invalid_job_id
    FROM pareto_jobs
    WHERE kind = 'backfill_vector_index'
      AND (
          jsonb_typeof(spec) IS DISTINCT FROM 'object'
          OR jsonb_typeof(spec -> 'source_ingest_job_id') IS DISTINCT FROM 'string'
          OR jsonb_typeof(spec -> 'index_build_dir') IS DISTINCT FROM 'string'
      )
    LIMIT 1;

    IF invalid_job_id IS NOT NULL THEN
        RAISE EXCEPTION
            'cannot migrate vector-index backfill job %: legacy spec is not a valid object with the required typed fields',
            invalid_job_id;
    END IF;
END
$migration$;

ALTER TABLE pareto_jobs
    DROP CONSTRAINT pareto_jobs_kind_check;

WITH legacy_backfills AS (
    SELECT
        jobs.id,
        jobs.progress,
        jsonb_build_object(
            'layout', 'published_build',
            'build_dir', jobs.spec -> 'index_build_dir'
        ) AS target,
        CASE jobs.kind
            WHEN 'backfill_previews' THEN jsonb_build_object(
                'artifact', 'previews',
                'scope', jsonb_build_object(
                    'scope', 'episode',
                    'episode_index', jobs.spec -> 'episode_index'
                ),
                'preview_heights', jobs.spec -> 'preview_heights',
                'preview_crf', jobs.spec -> 'preview_crf'
            )
            WHEN 'backfill_rrd' THEN jsonb_build_object(
                'artifact', 'rrd',
                'scope', jsonb_build_object(
                    'scope', 'episode',
                    'episode_index', jobs.spec -> 'episode_index'
                ),
                'rrd_export_command_override',
                    jobs.spec -> 'rrd_export_command_override'
            )
            WHEN 'backfill_vector_index' THEN jsonb_build_object(
                'artifact', 'vector_index'
            )
        END AS operation,
        jsonb_build_object(
            'source', 'ingest',
            'source_ingest_job_id', jobs.spec -> 'source_ingest_job_id'
        ) AS origin,
        CASE jobs.kind
            WHEN 'backfill_previews' THEN jobs.spec ->> 'dataset_root'
            WHEN 'backfill_rrd' THEN jobs.spec ->> 'dataset_root'
            WHEN 'backfill_vector_index' THEN datasets.dataset_root
        END AS dataset_root
    FROM pareto_jobs AS jobs
    LEFT JOIN pareto_datasets AS datasets
        ON datasets.id = jobs.dataset_id
    WHERE jobs.kind IN (
        'backfill_previews',
        'backfill_rrd',
        'backfill_vector_index'
    )
), prepared_backfills AS (
    SELECT
        id,
        jsonb_build_object(
            'origin', origin,
            'dataset_root', dataset_root,
            'target', target,
            'operation', operation
        ) AS migrated_spec,
        CASE
            WHEN jsonb_typeof(progress) = 'object'
              AND progress ->> 'outcome' = 'superseded'
              AND jsonb_typeof(progress -> 'index_build_dir') = 'string'
            THEN jsonb_build_object(
                'completion', 'superseded',
                'operation', operation,
                'target', target
            )
            ELSE progress
        END AS migrated_progress
    FROM legacy_backfills
)
UPDATE pareto_jobs AS jobs
SET kind = 'backfill',
    spec = prepared_backfills.migrated_spec,
    progress = prepared_backfills.migrated_progress
FROM prepared_backfills
WHERE jobs.id = prepared_backfills.id;

ALTER TABLE pareto_jobs
    ADD CONSTRAINT pareto_jobs_kind_check CHECK (
        kind IN ('ingest', 'export', 'backfill')
    );
