# Contributing

## Code Quality

```bash
rg --files -g '*.md' -0 | xargs -0 lychee -v  # Check repository Markdown links
```

### TypeScript

```bash
pnpm lint       # Biome linting and formatting with auto-fix
pnpm typecheck  # TypeScript type checking
pnpm knip       # Unused files, exports, and dependencies
pnpm check      # Run all checks
```

### Python

Run these commands from each uv-managed Python service or tool directory:

```bash
uv run ruff check --fix  # Linting with auto-fix
uv run ruff format       # Formatting
uv run ty check          # Type checking
```

### Rust

On x86_64 Linux, install `mold` before running Cargo commands (`sudo apt-get install mold` on Debian or Ubuntu).
Install cargo-machete with `cargo install cargo-machete --version 0.9.2 --locked`.

```bash
cargo clippy --all-targets --all-features  # Linting
cargo fmt                                   # Formatting
cargo machete --with-metadata --skip-target-dir  # Unused dependencies
```

Tests are bottom-up by default. Put business rules beside the module that owns
them and test deterministic input/output behavior directly. Focused adapter
tests may use temporary local storage or an in-process protocol peer when the
adapter contract itself is ours. Do not add full CLI/server workflows, real
cloud/database proofs, fixture-dataset pipelines, or tests whose main assertion
is that a third-party tool works.

The default `cargo test` needs no external services, downloaded executables, or
fixture datasets. Production wiring is kept thin and compiler-checked; manually
exercise deployment integrations when changing their operational configuration.

Direct CLI commands also need no database. Running `pareto serve` or
`pareto worker` requires Postgres; use `deploy/jobs/docker-compose.yml` for a
local full-stack control plane.

### Docker

```bash
hadolint Dockerfile*  # Dockerfile linting
```

## Code Style & Philosophy

### Typing & Pattern Matching

- Prefer **explicit types** over raw dicts -- make invalid states unrepresentable where practical
- Prefer **typed variants over string literals** when the set of valid values is known
- Use **exhaustive pattern matching** (`match` in Python and Rust, `ts-pattern` in TypeScript) so the type checker can verify all cases are handled
- Structure types to enable exhaustive matching when handling variants
- Prefer **shared internal functions over factory patterns** when extracting common logic from hooks or functions -- keep each export explicitly defined for better IDE navigation and readability

### Forward Compatibility

- **Unknown values**: Parse to an explicit `Unknown*` variant (never `None`), log at warn level, preserve raw data, gracefully ignore instead of raising exception

### Self-Documenting Code

- **Verbose naming**: Variable and function naming should read like documentation
- **Strategic comments**: Only for non-obvious logic or architectural decisions; avoid restating what code shows

### Documentation

- **Never restate what another file already declares** (versions, enum
  values, defaults, resource lists): copies go stale silently. Point at the
  authoritative file/symbol instead, and let docs carry only what code
  cannot — rationale, couplings, contracts, and operational context
- **A doc that must track a code value earns a marker**: pair both sides
  with a `COORDINATE:` comment so a change to one flags the other
