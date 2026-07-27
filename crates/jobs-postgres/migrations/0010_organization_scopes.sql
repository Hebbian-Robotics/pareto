ALTER TABLE pareto_datasets
    ADD COLUMN scope_key TEXT DEFAULT 'public';

UPDATE pareto_datasets
SET scope_key = 'public'
WHERE scope_key IS NULL;

ALTER TABLE pareto_datasets
    ALTER COLUMN scope_key SET NOT NULL,
    DROP CONSTRAINT pareto_datasets_pkey,
    DROP CONSTRAINT pareto_datasets_dataset_root_key,
    ADD CONSTRAINT pareto_datasets_scope_key_format CHECK (
        scope_key = 'public'
        OR scope_key ~ '^organization/[A-Za-z0-9_-]{1,128}$'
    ),
    ADD CONSTRAINT pareto_datasets_pkey PRIMARY KEY (scope_key, id),
    ADD CONSTRAINT pareto_datasets_scope_root_unique UNIQUE (scope_key, dataset_root),
    ALTER COLUMN scope_key DROP DEFAULT;
