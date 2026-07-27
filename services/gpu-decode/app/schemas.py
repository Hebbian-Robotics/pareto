"""HTTP request and response schemas for GPU video decoding."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MAX_REGULAR_FRAMES_PER_CLIP = 4_096


class ClipSamplingPlanRequest(BaseModel):
    # COORDINATE: decoder.MAX_REGULAR_FRAMES_PER_CLIP and the Rust sampling
    # contract enforce the same wire limit.
    # EMPTY regular sets are valid: a clip shorter than one sample interval
    # is represented by its endpoint frame alone (CPU-path parity).
    regular_source_timestamps: list[float] = Field(max_length=MAX_REGULAR_FRAMES_PER_CLIP)
    regular_selection_timestamps: list[float] = Field(max_length=MAX_REGULAR_FRAMES_PER_CLIP)
    last_episode_timestamp: float


class DecodeClipRequest(BaseModel):
    video_path: str
    start_sec: float
    end_sec: float
    max_dim: int
    sampling_plan: ClipSamplingPlanRequest


class AlignedTranscodeRequest(BaseModel):
    video_path: str
    output_annex_b_path: str
    source_frame_indices: list[int] = Field(min_length=1, max_length=100_000)
    target_width: int
    target_height: int
    fps: int
    gpu_id: int = 0
    constant_quality: int = 23
    preset: str = "P1"
    batch_size: int = 64


class AlignedTranscodeResponse(BaseModel):
    output_annex_b_path: str
    output_frame_count: int
    unique_source_frame_count: int
    encoded_bytes: int
    wall_time_seconds: float


class EncodedFrameResponse(BaseModel):
    t_sec: float
    jpeg_b64: str


class DecodeClipResponse(BaseModel):
    frames: list[EncodedFrameResponse]
    last_frame: EncodedFrameResponse


class ClusterRequest(BaseModel):
    index_uri: str = Field(min_length=1)
    # Optional per-episode task label keyed by episode_index. When present,
    # clustering is scoped within each task so no cluster spans tasks; absent (or
    # empty) means cluster the whole build together (single-task datasets).
    episode_tasks: dict[int, str] | None = None


class EpisodeOrderResponse(BaseModel):
    episode_index: int
    order_index: int
    mean_knn_distance: float
    cluster_id: int | None
    dist_to_midpoint: float | None


class OrderingSidecarResponse(BaseModel):
    method: Literal["hdbscan_v1"]
    k_neighbors: int
    episode_count: int
    cluster_histogram: list[int] | None
    noise_fraction: float | None
    episodes: list[EpisodeOrderResponse]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    gpu_count: int
    workers_per_gpu: int
    worker_count: int
    queued_jobs: int
    transcode_ready: bool
