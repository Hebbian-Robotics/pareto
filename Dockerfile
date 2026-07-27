# syntax=docker/dockerfile:1.7

# pareto server image: Rust API server + static ffmpeg. The UI is served
# separately by the operator. Postgres is an external required service for
# `pareto serve`.
# Build:  docker build -t pareto .
# Run:    docker run -p 4800:4800 -v pareto-data:/data \
#           -e PARETO_DATABASE_URL=postgres://... -e PARETO_GCP_PROJECT=<id> pareto

FROM debian:bookworm-slim AS sccache-fetcher
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG SCCACHE_VERSION=0.16.0
ARG SCCACHE_SHA256=aec995a83ad3dff3d14b6314e08858b7b73d35ca85a5bcf3d3a9ec07dee35588
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates=20230311* \
        curl=7.88.* \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL \
        "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl.tar.gz" \
        -o /tmp/sccache.tar.gz \
    && echo "${SCCACHE_SHA256}  /tmp/sccache.tar.gz" | sha256sum --check --strict \
    && tar -xzf /tmp/sccache.tar.gz -C /tmp \
    && install -m 0755 \
        "/tmp/sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl/sccache" \
        /usr/local/bin/sccache

FROM lukemathwalker/cargo-chef:0.1.77-rust-1.96-bookworm AS rust-base
# libprotobuf-dev supplies the google/protobuf well-known .proto files that
# lance-encoding's build script imports; protobuf-compiler alone lacks them.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libprotobuf-dev=3.21.* \
        mold=1.10.* \
        protobuf-compiler=3.21.* \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY .cargo/config.toml ./.cargo/config.toml
COPY --from=sccache-fetcher /usr/local/bin/sccache /usr/local/bin/sccache
ENV CARGO_INCREMENTAL=0 \
    RUSTC_WRAPPER=/usr/local/bin/sccache \
    SCCACHE_CACHE_SIZE=10G \
    SCCACHE_DIR=/var/cache/sccache

FROM rust-base AS rust-planner
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
# `crates/embed/build.rs` bakes in packages/pareto-siglip-model-manifest's
# manifest.json at compile time, so the packages/ tree must be in the context.
COPY packages ./packages
RUN cargo chef prepare --recipe-path recipe.json

FROM rust-base AS rust-builder
COPY --from=rust-planner /src/recipe.json recipe.json
RUN --mount=type=cache,id=pareto-cargo-registry,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,id=pareto-cargo-git,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,id=pareto-rust-sccache,target=/var/cache/sccache,sharing=locked \
    cargo chef cook --release --locked --package pareto-cli --recipe-path recipe.json \
    && sccache --show-stats \
    && sccache --stop-server
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
# `crates/embed/build.rs` bakes in packages/pareto-siglip-model-manifest's
# manifest.json at compile time, so the packages/ tree must be in the context.
COPY packages ./packages
RUN --mount=type=cache,id=pareto-cargo-registry,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,id=pareto-cargo-git,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,id=pareto-rust-sccache,target=/var/cache/sccache,sharing=locked \
    cargo build --release --locked --package pareto-cli \
    && sccache --show-stats \
    && sccache --stop-server

# Bake the static ffmpeg build so first boot needs no network and the app dir
# can stay read-only (ffmpeg-sidecar looks next to the executable first).
FROM debian:bookworm-slim AS ffmpeg-fetcher
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates=20230311* \
        curl=7.88.* \
        xz-utils=5.4.* \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz -o /tmp/ffmpeg.tar.xz \
    && mkdir /tmp/ffmpeg && tar -xf /tmp/ffmpeg.tar.xz -C /tmp/ffmpeg --strip-components=1 \
    && install -d /usr/local/lib/pareto-ffmpeg \
    && install -m 0755 /tmp/ffmpeg/ffmpeg /tmp/ffmpeg/ffprobe /usr/local/lib/pareto-ffmpeg/

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates=20230311* \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --create-home pareto
WORKDIR /app
COPY --from=rust-builder /src/target/release/pareto /app/pareto
COPY --from=ffmpeg-fetcher /usr/local/lib/pareto-ffmpeg/ffmpeg /usr/local/lib/pareto-ffmpeg/ffprobe /app/
USER pareto
EXPOSE 4800
VOLUME /data
# Index data and derived assets live under /data (mount a persistent volume).
# The UI is served separately by the operator; this server is API-only.
# No ENTRYPOINT: a single full-argv CMD is straightforward to override in any
# container runtime.
CMD ["/app/pareto", "serve", "--port", "4800", "--data-dir", "/data"]
