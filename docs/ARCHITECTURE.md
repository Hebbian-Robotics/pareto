# pareto — Architecture

Semantic search over robot-learning episode datasets. Type "cat", get back the
episodes (and the exact frames) where a cat is visible — across every camera of
every episode in a LeRobot dataset — then export the selection as a new
LeRobot dataset for training.

The architecture is surprisingly — perhaps embarrassingly — similar to the
classic [Design YouTube system-design
interview](https://bytebytego.com/courses/system-design-interview/design-youtube):
durable media storage feeds asynchronously orchestrated, specialized workers
that produce derived media and metadata for an API to serve. Pareto applies
that familiar shape to robot-learning datasets, semantic episode retrieval,
and training-data export rather than consumer video publishing and streaming.

## Design tenets

1. **The episode is the unit of retrieval.** Frames are evidence; results are
   episodes. Every frame hit carries its episode identity, and ranking pools
   frame scores per episode.
2. **The HTTP API is the product surface.** The reference UI is one consumer of
   the OpenAPI contract; third-party UIs get the same typed contract and
   directly fetchable thumbnails/previews.
3. **No ML runtime in the binary.** Embeddings come from an external service
   behind the `EmbeddingProvider` trait — a self-hosted SigLIP 2 service,
   selected with `PARETO_EMBED_PROVIDER=siglip` + `PARETO_SIGLIP_URL`. GPU
   ingestion uses vLLM's Cohere-compatible image contract; CPU text queries
   use the OpenAI-compatible contract. A deterministic mock provider is the
   offline/test default. Another backend is a new trait impl, not a rewrite.
4. **Stateless server process, explicit durable state.** Index data and derived
   assets live under a URI-addressed data root, the dataset catalog lives in
   Postgres, and job state lives in Temporal. No process-local map is
   authoritative, so API replicas can be replaced independently.
5. **Make optimization earn its keep.** Before automating a routine task or
   tuning a hot path, estimate how often it runs, how much time the change
   saves each run, and how long the system will use it. Timebox the work
   against that lifetime benefit; the xkcd chart [Is It Worth the
   Time?](https://xkcd.com/1205/) is a useful first-pass budget. Correctness,
   reliability, and hard capacity limits can still justify changes that do not
   repay themselves through time savings alone.
6. **Treat compute as cattle, not pets.** Servers and workers are disposable,
   interchangeable members of a fleet: provision them through automation,
   keep authoritative state in durable services, and design work to survive
   their loss. When an instance is unhealthy, replace it instead of depending
   on its identity, local state, or manual repair. See [The History of Pets vs
   Cattle](https://cloudscaling.com/blog/cloud-computing/the-history-of-pets-vs-cattle/)
   for the origin and scope of the analogy.
7. **An index is married to its embedding model.** The manifest records the
   exact model id; mixing embeddings across models is refused at load time.

## Components (cargo workspace)

[`Cargo.toml`](../Cargo.toml) is the canonical crate inventory. The workspace
is organized around these boundaries:

- dataset acquisition and normalization;
- LeRobot reading, media processing, embedding, indexing, and search;
- the Postgres dataset catalog and Temporal job control plane;
- HTTP DTOs, handlers, and server composition; and
- the CLI, including capability-isolated workers and fleet operations.

Keep dependency direction visible in the workspace manifests instead of
mirroring every crate here.

## Durable jobs & the control plane

Every acquisition, conversion, ingest, export, and server-submitted backfill
IS a Temporal workflow behind the `JobControlPlane` port — there is no
separate job table. The workflow id is the job id, deterministic per
submission identity. Public ids remain `ingest-{dataset}`,
`acquisition-{dataset}`, `conversion-{dataset}`, `export-{uuid}`, and
`backfill-{dataset}-{spec-hash}`. Organization dataset keys use the reversible
`organization/{organization_id}/{dataset}` form inside those ids, which makes
singleton admission and
fan-out dedupe an `AlreadyExists` start outcome enforced transactionally by
the control plane. Starting a job is one atomic operation (acceptance =
delivery), so there is no outbox edge and no reconciler. Status maps from
workflow state; spec/actor and terminal results/errors ride the workflow
memo; live progress rides activity heartbeat details (~24 s recording
cadence); listing/filtering rides visibility queries over two registered
custom search attributes (`ParetoJobKind`, `ParetoDatasetId`, Keyword). Job
history is visible for the namespace retention window configured by the
operator.

Worker capability is explicit, and the fleet runs three shapes of machine:
warm embedding-GPU workers (index builds; co-located with the vLLM/SigLIP
stack), preemptible media-GPU workers (video conversion and preview transcode
backfills), and preemptible CPU-only workers (acquisition, prepared-LeRobot
normalization, export, every other backfill). The two preemptible classes run as elastic Google
Batch Spot tasks scaled manually with `pareto fleet scale` — bounded workers
(`--max-jobs`/`--idle-timeout`) that exit 0 when the queue runs dry, so
scale-in is natural task completion.
Each class polls its own stable task queue
(`pareto-gpu-embedding`, `pareto-gpu-media`, `pareto-cpu`); routing is
entirely the task queue's, decided at submission by
`pareto_jobs::worker_class_for_submission` — the job kind for every kind
except backfills, whose serialized spec discriminator sends preview
transcodes (the one NVENC backfill) to the media queue. The executor contract (`pareto_jobs::execution`) is
transport-agnostic: one delivery carries the spec, run id, and attempt; the
executor's return value is the job's terminal result, and failures are typed
by retryability — business outcomes fail immediately as non-retryable
application errors, transient infrastructure failures redeliver with backoff
(max 25 attempts). Temporal's activity lease, 30-second heartbeat timeout,
and retry policy are the execution-ownership authority. Jobs carry per-kind
scheduling priority and per-dataset fairness keys. The remaining
partition-model limitation is a live process continuing index writes after
losing its heartbeat long enough for redelivery; an attempt-token fence
inside the Lance writer is the explicit follow-up because a status-only token
would not make those writes safe.

An ingest RUN maps to a stable per-run build directory
(`build_dir_for_ingest_run(job id, run id)`): attempt redelivery within a run
resumes the same partial artifacts, while a resubmission (fresh run of the
same singleton id) always builds in a fresh directory. Ordinary pipeline
errors are terminal and cleaned up, while a process crash leaves the run's
partial build available to the redelivered attempt. If the crash happens
after the final manifest, the next attempt publishes that build without
reopening the raw dataset; when the run was already activated it revalidates
the active pointer before reporting success. Older build directories are
retained for rollback; pruning is a separate future age-gated/leased
operation so it cannot delete a concurrent winner. The dataset catalog is the
`pareto_datasets` table behind the `Catalog` port — the only Postgres
control-plane table. The in-memory runtime map (live SSE broadcast) is owned
by whichever process executes the build; other processes derive status and
SSE from the control plane's job views. See `deploy/jobs/README.md` for
deployment shapes.

Direct index/export/backfill CLI execution is separate from the server control
plane and remains available without Postgres. Remote acquisition and dataset
conversion are server-only durable jobs so data transfer and normalization have
one resumable path.

The community edition does not bundle a source-specific episode converter.
Operators can supply one through the external media converter contract.

Episode-fragment conversion uses the episode as its durable unit of work. A conversion
first freezes a plan (`_conversion/{config-hash}/plan.json`, create-if-absent
under the dataset destination) fixing the episode order, fps, and converter
configuration. Each episode then becomes an immutable one-episode LeRobot
fragment uploaded under an attempt-scoped staging prefix and sealed by a
`complete.json` marker written create-if-absent AFTER every fragment file —
the marker, not any local file, is the checkpoint, so a retry (or any future
concurrent worker) skips finished episodes and a preemption loses at most the
episodes in flight. Once every plan episode is durably resolved
(converted or skipped), a CPU-only finalize merges the fragments in frozen
plan order — rewriting only the small parquet bookkeeping and relocating every
MP4 with server-side copies — and publishes the conversion manifest last.
Markers and fragments are never deleted on retry; staging cleanup is deferred
until after the final manifest exists.

Prepared LeRobot conversion is CPU-only: it deterministically selects and
normalizes packed source episodes without decoding video, writes
frozen provenance last as its local completion marker, publishes every output
file create-if-absent, and publishes the same whole-conversion manifest last.

Backfills have one typed executor in `pareto-index` and one control-plane kind.
Direct CLI use calls that executor synchronously; `POST /api/backfills` stores
the same operation in the existing job control plane. Post-ingest preview and
RRD work still fans out per episode for retry and concurrency granularity, but
those children are ordinary generic backfill jobs rather than a second
backfill system. Every durable backfill is fenced to the active build captured
when it was created, so publication of a replacement build safely supersedes
stale queued work.

## Data flow

```
LeRobot dataset (parquet + mp4 shards)
        │  pareto-lerobot: enumerate episodes/cameras, map time→video offset
        ▼
frame sampler (pareto-media; sampling policy supplied by index configuration)
        │  RGB frames + JPEG thumbnails + preview clips
        ▼
EmbeddingProvider (pareto-embed, batched)
        │  f32 vectors (dim = model-dependent, read from the service's /health)
        ▼
LanceDB table + manifest.json + assets/   (the "index dir")
        ▲
        │  pareto-search: embed(query) → ANN/flat search → group by episode
        │
axum server ── OpenAPI ──► reference UI / any client
```

## Index directory layout

The path constants and constructors in
[`crates/index-core/src/paths.rs`](../crates/index-core/src/paths.rs), together
with the manifest and episode-metadata modules beside it, are the canonical
layout. Table schemas are defined by their writers in `crates/index-ingest`.
This document intentionally does not mirror the evolving file and column
lists.

Builds checkpoint an incomplete manifest while ingest is running. Before a
checkpoint derives pooled episode vectors it sends a FIFO flush barrier through
the single frame writer, ensuring every completed episode's rows are visible.
First ingests can serve these partial checkpoints; partial opened indexes are
never cached. Rebuilds keep the previous complete build active until the new
one finishes. Cloud publication uses `object_store`'s ETag/version
compare-and-swap; the local backend uses an `fs2` OS file lock and atomic
tempfile rename because `object_store::LocalFileSystem` does not implement
conditional update. A stale concurrent builder cannot replace a newer active
build on either backend.

## Episode aggregation (pareto-search)

1. Embed query text → vector.
2. Vector search the candidate frames with optional SQL filters (camera, task
   substring, episode allowlist). The CLI owns candidate-count defaults.
3. Group hits by `episode_index`; episode score = max frame score blended with
   mean of the strongest frame scores — max alone is noise-sensitive, while a
   full mean dilutes short appearances. Search configuration owns the blend
   and evidence-count defaults.
4. Return ranked episodes, each with its top evidence frames (thumbnail URLs,
   `t_sec`, camera, score).

## HTTP API

[`openapi.json`](../openapi.json) is the checked-in API contract; `pareto
openapi` renders it from the registered routes, and a `server-handlers` test
fails if the checked-in copy drifts from the generator. The UI client is
generated from that contract. Do not maintain a second endpoint list here.

### Tenancy and authentication

Every dataset-backed operation is resolved into either the historical
`public` scope or one organization scope. One WorkOS organization is one
implicit workspace; there is deliberately no workspace table, UUID, slug,
subdomain, or workspace segment in API paths. Catalog identities and roots are
unique within a scope. Existing public index objects stay at
`indexes/{dataset_id}` while organization indexes live at
`organizations/{organization_id}/indexes/{dataset_id}`. Dataset caches,
runtime state, annotations, assets, search, analytics, jobs, warmup, and event
streams use the same scope boundary.

`GET /api/access` reports the resolved scope and capabilities. Anonymous
requests always resolve to public. A verified user principal resolves only to
the organization claim supplied by its authentication adapter. The trusted
legacy CLI operator may select an organization with
`X-Pareto-Organization-Id`; omitting it preserves public behavior. Anonymous
and user principals cannot use that selector. Cross-scope dataset and job
lookups return not found so private-resource existence is not disclosed.
Selection-manifest v1 retains its historical public meaning and is combined
with the CLI organization selector rather than reinterpreted.

Browser organization access is intentionally deferred. The later WorkOS
adapter must verify each access token, construct the authenticated principal,
and derive scope solely from the verified `org_id` claim documented in the
[WorkOS session-token reference](https://workos.com/docs/reference/authkit/session-tokens).
That slice should mount the authenticated experience at `/workspace` on the
same domain, use bearer-authenticated `fetch` for SSE, and issue short-lived
application-signed URLs for private media. It must not trust an organization
identifier from a browser header, route, manifest, or query parameter.

### HTTP admission control

Tower middleware protects the interactive server at two levels:

- all handlers: at most 256 in flight, with a five-minute safety timeout;
- semantic search and analytics together: at most 16 actively executing, with
  a two-minute execution timeout.

The outer limit sheds excess work immediately instead of building an unbounded
in-process queue; requests waiting for the expensive-route budget still occupy
one of those bounded outer slots. Global saturation returns
`503 server_overloaded`; a processing deadline returns `504 request_timeout`.
The limit covers the handler future, not the lifetime of a streaming response
body, so SSE and range-capable media responses release capacity after their
response is constructed.

## Configuration

CLI flags take precedence over environment variables. Use `pareto <command>
--help` for flags and defaults. Environment parsing is authoritative in
`crates/embed`, `crates/server-core`, `crates/server-handlers`, and
`crates/temporal`; deployment values belong to the manifests under `deploy/`.
Direct CLI operations require none of the control-plane settings.

## Stack constraints

Exact versions live in `Cargo.toml` and `ui/package.json` — this section
records only the couplings and contracts a version bump must respect:

- **lancedb pins arrow and lance workspace-wide** (see the workspace
  `Cargo.toml` comments); bumping one means bumping the trio together, and
  `object_store` must stay on the version lance resolves or a second
  incompatible copy compiles in. Needs a `protoc` binary at build time; the
  `gcs` cargo feature is required for `gs://` URIs; the Rust SDK prefilters by
  default; brute-force KNN is fine below ~1M rows.
- **ffmpeg-sidecar** auto-downloads a static ffmpeg next to the executable;
  AV1 decode (libdav1d) is REQUIRED — LeRobot videos are AV1. (The deploy
  images bake their own NVENC-capable ffmpeg whose major version must match
  the GPU VM driver's NVENC API — see
  `services/gpu-decode/Dockerfile`.)
- **axum + utoipa (+-axum, +-scalar) + tower-http** emit OpenAPI 3.1; only
  `routes!()` registrations enter the spec; SSE/static mounted as plain
  routes.
- **SigLIP 2 services**: GPU vLLM handles image ingestion directly and the CPU
  ONNX service handles text queries. Model identity and tokenization constants
  come from the shared manifest package. Both paths preserve the same
  checkpoint contract.
- **UI**: Tailwind is CSS-first (zero config); `@hey-api/openapi-ts` is an
  EXACT pin and the generated client is treated as a build artifact.
