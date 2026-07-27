# Durable jobs & the control plane

Every `pareto serve` and `pareto worker` process uses a Postgres catalog and
the Temporal job control plane. `PARETO_DATABASE_URL` (or the conventional
`DATABASE_URL`) and a reachable Temporal server
(`TEMPORAL_ADDRESS`/`TEMPORAL_NAMESPACE`/`TEMPORAL_API_KEY`, or a local
`temporal server start-dev` when unset) are required at startup. This applies
consistently to acquisition, conversion, ingest, export, backfill, the
dataset catalog, and the job APIs:

- **catalog** — every registered dataset is stored in `pareto_datasets` (the
  only Postgres control-plane table).
- **jobs** — every acquisition/conversion/ingest/export/backfill IS one
  Temporal workflow (workflow id = job id, deterministic per submission:
  `ingest-{dataset}`, `export-{uuid}`, `backfill-{dataset}-{spec-hash}`, …).
  Status maps from workflow state; spec/actor/results/errors ride the
  workflow memo; live progress rides activity heartbeat details; `GET
  /api/jobs` lists via visibility queries over the registered custom search
  attributes `ParetoJobKind` and `ParetoDatasetId` (Keyword — register them
  on every namespace, see below). Job history is visible for the namespace
  retention window configured for the Temporal namespace.
- **execution** — the serving process never executes jobs itself. One or more
  `pareto worker` processes (same binary, same data root) poll the class task
  queues and run them:

```bash
# API: accepts requests, queues jobs, serves search from the shared data root
PARETO_DATABASE_URL=postgres://… TEMPORAL_ADDRESS=… TEMPORAL_NAMESPACE=… \
  pareto serve --data-dir gs://bucket/prod

# Warm embedding-GPU workers: index builds (queue pareto-gpu-embedding).
# Startup preflight refuses to poll without the embedding/decode/cluster
# endpoints (values: deploy/vm/ingest/.env.example):
PARETO_DATABASE_URL=postgres://… TEMPORAL_ADDRESS=… TEMPORAL_NAMESPACE=… \
PARETO_SIGLIP_URL=… PARETO_GPU_DECODE_URL=… PARETO_CLUSTER_URL=… \
  pareto worker --class gpu-embedding --data-dir gs://bucket/prod

# Preemptible media-GPU workers: video conversion + preview transcode backfills
# (queue pareto-gpu-media)
PARETO_DATABASE_URL=postgres://… TEMPORAL_ADDRESS=… TEMPORAL_NAMESPACE=… \
  pareto worker --class gpu-media --data-dir gs://bucket/prod

# Preemptible CPU workers: acquisition, prepared-LeRobot conversion, export,
# and other backfills (queue pareto-cpu). Ordering backfills call the cluster
# service, so the preflight requires its URL:
PARETO_DATABASE_URL=postgres://… TEMPORAL_ADDRESS=… TEMPORAL_NAMESPACE=… \
PARETO_CLUSTER_URL=… \
  pareto worker --class cpu --data-dir gs://bucket/prod
```

Temporal Cloud and self-hosted Temporal are interchangeable — the choice is
connection configuration only. Keep production connection values in your
deployment platform's secret and configuration system; the compose file below
runs a self-hosted `temporalio/auto-setup` instance.

Queuing is mandatory: `serve` requires at least one `pareto worker` to make
progress on durable jobs. This keeps execution crash-resumable (a
worker crash re-enqueues the job) and correct across multiple API replicas,
which in-process execution could not guarantee without an execution lease.

Direct index, export, and backfill commands are the intentional
zero-infrastructure path. Remote acquisition and conversion require the server
and their dedicated worker classes.

### Delivery semantics

Starting a job is ONE atomic control-plane operation — acceptance is
delivery, so there is no outbox edge and no reconciler. Deterministic ids
make singleton admission (one live ingest/acquisition/conversion per dataset)
and backfill dedupe an `AlreadyExists` start outcome; a SUCCEEDED backfill
for the same (dataset, spec) is never re-executed
(`AllowDuplicateFailedOnly`), and any other terminal id restarts as a fresh
run. Temporal delivers at-least-once and redelivers a job whose worker
stopped heartbeating (30 s); business failures are non-retryable application
errors that fail the job immediately with their message, while transient
infrastructure failures retry with backoff (max 25 attempts). Jobs are
scheduled with per-kind priority (ingest/export above acquisition/conversion
above backfill) and per-dataset fairness, so one dataset's backfill flood
cannot starve another dataset's ingest.

Cancellation: `POST /api/jobs/{id}/cancel` requests workflow cancellation;
the job reports `cancelled` (the in-flight activity deliberately runs to
completion to keep artifacts consistent).

Each ingest RUN owns a stable build directory derived from (job id, run id):
redelivered attempts of one run reopen it with resume enabled when partial
Lance data exists, while a resubmission (fresh run of the same singleton id)
always builds in a fresh directory. A worker that finds a complete manifest
left by an interrupted attempt publishes it and reports success without
rebuilding or requiring the raw dataset to reopen. Publication retains older
builds for rollback; garbage collection is deliberately deferred because
deleting inline would race another publisher. Ordinary returned pipeline
errors are terminal and clean up their failed build.

Temporal's activity lease plus heartbeat timeout is the execution-ownership
fence. This design assumes an orphaned activity's previous process is no
longer executing before it is redelivered. A process that continues writing
through a network partition after its heartbeat expires could overlap the
replacement attempt in the shared resumable build directory. Adding an
attempt-token/lease fence inside the index writer is a follow-up for that
partition model; job-status transitions alone cannot make concurrent Lance
writes safe.

Control-plane migrations run automatically on connect. Temporal owns its own
persistence (Temporal Cloud, or the auto-setup container's schema).

**Per-namespace setup (once):** register the two custom search attributes the
job listing depends on —

```bash
# Temporal Cloud:
temporal cloud namespace search-attribute create \
    --namespace <ns> --name ParetoJobKind --type Keyword
temporal cloud namespace search-attribute create \
    --namespace <ns> --name ParetoDatasetId --type Keyword
# dev server / self-hosted:
temporal operator search-attribute create --name ParetoJobKind --type Keyword
temporal operator search-attribute create --name ParetoDatasetId --type Keyword
```

### Choosing a Postgres

Any supported Postgres works — the control plane is deliberately
cloud-agnostic. Check the SQLx and deployment pins for the currently tested
range:

- **Self-hosted / on-prem**: the compose file below, or your own instance.
- **Managed**: Cloud SQL, RDS/Aurora, Azure Database, Neon, Supabase, …

The database holds only the small dataset catalog; Temporal owns job state.
Index data and media stay on the object store.

## docker-compose (self-hosted reference)

[`docker-compose.yml`](./docker-compose.yml) runs the full split: Postgres +
self-hosted Temporal (auto-setup) + API (queue mode) + media and CPU workers
over one shared volume. The gpu-embedding class is not part of this stack —
it needs the GPU/cluster service endpoints (see the compose file header).

```bash
docker compose -f deploy/jobs/docker-compose.yml up --build
# more CPU-worker throughput:
docker compose -f deploy/jobs/docker-compose.yml up --scale cpu-worker=3
```

## Environment reference

The Temporal client defaults and environment names live in
[`crates/temporal/src/lib.rs`](../../crates/temporal/src/lib.rs), while CLI
overrides live in [`crates/cli/src/args.rs`](../../crates/cli/src/args.rs).
Use [`docker-compose.yml`](./docker-compose.yml) for local values and your
deployment platform's configuration for production values.

Execution-only tool settings such as `PARETO_RRD_EXPORT_CMD` belong on the
worker processes. Keep them identical across a worker pool so a
redelivered job sees the same tool configuration.

Tests use the in-memory control-plane adapters and never need a database.
Exercise Postgres and Temporal connectivity operationally when changing their
deployment configuration.
