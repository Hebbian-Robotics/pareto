"""FastAPI application for the persistent GPU decode worker pool."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from pareto_episode_ordering import EpisodeClusteringError, OrderingSidecar

from app.binary_wire import (
    DECODED_CLIP_CONTENT_TYPE,
    BinaryEncodedFrame,
    encode_decoded_clip,
)
from app.clustering import cluster_index
from app.config import DecoderServiceConfig
from app.decoder import (
    ClipSamplingPlan,
    DecodeClipCommand,
    DecodedClip,
    DecoderPoolUnavailable,
    DecoderQueueFull,
    DecoderSessionFactory,
    InvalidDecodeRequest,
    PersistentDecoderPool,
    VideoDecodeFailure,
)
from app.schemas import (
    AlignedTranscodeRequest,
    AlignedTranscodeResponse,
    ClusterRequest,
    DecodeClipRequest,
    DecodeClipResponse,
    EncodedFrameResponse,
    HealthResponse,
    OrderingSidecarResponse,
)
from app.transcode import (
    AlignedTranscodeCommand,
    AlignedTranscodeResult,
    InvalidTranscodeRequest,
    TransientVideoTranscodeFailure,
    VideoTranscodeFailure,
    transcode_aligned_video,
    validate_aligned_transcode_command,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

type EpisodeClusterer = Callable[[str, dict[int, str] | None], OrderingSidecar]
type AlignedVideoTranscoder = Callable[[AlignedTranscodeCommand], AlignedTranscodeResult]


def create_app(
    *,
    config: DecoderServiceConfig | None = None,
    decoder_session_factory: DecoderSessionFactory | None = None,
    episode_clusterer: EpisodeClusterer = cluster_index,
    aligned_video_transcoder: AlignedVideoTranscoder = transcode_aligned_video,
    transcode_output_root: Path | None = None,
) -> FastAPI:
    """Build the service with injectable native boundaries for contract tests."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        resolved_config = config or DecoderServiceConfig.from_environment()
        decoder_pool = PersistentDecoderPool(resolved_config, decoder_session_factory)
        decoder_pool.start()
        application.state.decoder_pool = decoder_pool
        configured_transcode_root = transcode_output_root
        if configured_transcode_root is None:
            configured_root_value = os.environ.get("GPU_DECODE_TRANSCODE_ROOT")
            configured_transcode_root = (
                Path(configured_root_value) if configured_root_value else None
            )
        if configured_transcode_root is not None:
            configured_transcode_root = configured_transcode_root.resolve(strict=True)
            if not configured_transcode_root.is_dir():
                raise RuntimeError(
                    "GPU_DECODE_TRANSCODE_ROOT must name an existing directory: "
                    f"{configured_transcode_root}"
                )
        application.state.transcode_output_root = configured_transcode_root
        application.state.gpu_count = resolved_config.gpu_count
        try:
            yield
        finally:
            await asyncio.to_thread(decoder_pool.close)

    application = FastAPI(
        title="Pareto GPU Decode Service",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health(
        decoder_pool: PersistentDecoderPool = Depends(require_decoder_pool),
        configured_transcode_root: Path | None = Depends(optional_transcode_output_root),
    ) -> HealthResponse:
        pool_config = decoder_pool.config
        return HealthResponse(
            status="ok",
            gpu_count=pool_config.gpu_count,
            workers_per_gpu=pool_config.workers_per_gpu,
            worker_count=pool_config.worker_count,
            queued_jobs=decoder_pool.queued_job_count,
            transcode_ready=configured_transcode_root is not None,
        )

    @application.post("/decode/clip", response_model=None)
    async def decode_clip(
        request: Request,
        request_body: DecodeClipRequest,
        decoder_pool: PersistentDecoderPool = Depends(require_decoder_pool),
    ) -> DecodeClipResponse | Response:
        command = _decode_clip_command(request_body)
        try:
            decoded_clip = await asyncio.wrap_future(decoder_pool.submit(command))
        except InvalidDecodeRequest as request_error:
            raise HTTPException(status_code=400, detail=str(request_error)) from request_error
        except (DecoderPoolUnavailable, DecoderQueueFull) as availability_error:
            raise HTTPException(
                status_code=503, detail=str(availability_error)
            ) from availability_error
        except VideoDecodeFailure as decode_error:
            raise HTTPException(status_code=422, detail=str(decode_error)) from decode_error
        if request.headers.get("accept") == DECODED_CLIP_CONTENT_TYPE:
            return _binary_decoded_clip_response(decoded_clip)
        return _decoded_clip_response(decoded_clip)

    @application.post("/transcode/aligned")
    async def transcode_aligned(
        request_body: AlignedTranscodeRequest,
        configured_output_root: Path = Depends(require_transcode_output_root),
        gpu_count: int = Depends(require_gpu_count),
    ) -> AlignedTranscodeResponse:
        command = _aligned_transcode_command(request_body)
        if command.gpu_id >= gpu_count:
            raise HTTPException(
                status_code=400,
                detail=f"gpu_id {command.gpu_id} is outside the visible GPU range 0..{gpu_count - 1}",
            )
        try:
            validate_aligned_transcode_command(command, configured_output_root)
            result = await asyncio.to_thread(aligned_video_transcoder, command)
        except InvalidTranscodeRequest as request_error:
            raise HTTPException(status_code=400, detail=str(request_error)) from request_error
        except TransientVideoTranscodeFailure as availability_error:
            raise HTTPException(
                status_code=503, detail=str(availability_error)
            ) from availability_error
        except VideoTranscodeFailure as transcode_error:
            raise HTTPException(status_code=422, detail=str(transcode_error)) from transcode_error
        return AlignedTranscodeResponse.model_validate(asdict(result))

    @application.post("/cluster")
    async def cluster_episodes(request_body: ClusterRequest) -> OrderingSidecarResponse:
        try:
            ordering_sidecar = await asyncio.to_thread(
                episode_clusterer,
                request_body.index_uri,
                request_body.episode_tasks or None,
            )
        except EpisodeClusteringError as clustering_error:
            raise HTTPException(status_code=422, detail=str(clustering_error)) from clustering_error
        return OrderingSidecarResponse.model_validate(asdict(ordering_sidecar))

    return application


def require_decoder_pool(request: Request) -> PersistentDecoderPool:
    decoder_pool = getattr(request.app.state, "decoder_pool", None)
    if not isinstance(decoder_pool, PersistentDecoderPool):
        raise HTTPException(status_code=503, detail="GPU decoder pool is not ready")
    return decoder_pool


def optional_transcode_output_root(request: Request) -> Path | None:
    configured_output_root = getattr(request.app.state, "transcode_output_root", None)
    return configured_output_root if isinstance(configured_output_root, Path) else None


def require_transcode_output_root(request: Request) -> Path:
    configured_output_root = optional_transcode_output_root(request)
    if configured_output_root is None:
        raise HTTPException(
            status_code=503,
            detail="aligned transcode is disabled; set GPU_DECODE_TRANSCODE_ROOT",
        )
    return configured_output_root


def require_gpu_count(request: Request) -> int:
    gpu_count = getattr(request.app.state, "gpu_count", None)
    if not isinstance(gpu_count, int):
        raise HTTPException(status_code=503, detail="GPU configuration is not ready")
    return gpu_count


def _decode_clip_command(request_body: DecodeClipRequest) -> DecodeClipCommand:
    return DecodeClipCommand(
        video_path=request_body.video_path,
        start_sec=request_body.start_sec,
        end_sec=request_body.end_sec,
        max_dim=request_body.max_dim,
        sampling_plan=ClipSamplingPlan(
            regular_source_timestamps=tuple(request_body.sampling_plan.regular_source_timestamps),
            regular_selection_timestamps=tuple(
                request_body.sampling_plan.regular_selection_timestamps
            ),
            last_episode_timestamp=request_body.sampling_plan.last_episode_timestamp,
        ),
    )


def _aligned_transcode_command(
    request_body: AlignedTranscodeRequest,
) -> AlignedTranscodeCommand:
    return AlignedTranscodeCommand(
        video_path=request_body.video_path,
        output_annex_b_path=request_body.output_annex_b_path,
        source_frame_indices=tuple(request_body.source_frame_indices),
        target_width=request_body.target_width,
        target_height=request_body.target_height,
        fps=request_body.fps,
        gpu_id=request_body.gpu_id,
        constant_quality=request_body.constant_quality,
        preset=request_body.preset,
        batch_size=request_body.batch_size,
    )


def _decoded_clip_response(decoded_clip: DecodedClip) -> DecodeClipResponse:
    regular_frames = [
        EncodedFrameResponse(
            t_sec=frame.t_sec,
            jpeg_b64=base64.b64encode(frame.jpeg).decode("ascii"),
        )
        for frame in decoded_clip.frames
    ]
    last_frame = EncodedFrameResponse(
        t_sec=decoded_clip.last_frame.t_sec,
        jpeg_b64=base64.b64encode(decoded_clip.last_frame.jpeg).decode("ascii"),
    )
    return DecodeClipResponse(frames=regular_frames, last_frame=last_frame)


def _binary_decoded_clip_response(decoded_clip: DecodedClip) -> Response:
    regular_frames = [
        BinaryEncodedFrame(timestamp_seconds=frame.t_sec, jpeg=frame.jpeg)
        for frame in decoded_clip.frames
    ]
    last_frame = BinaryEncodedFrame(
        timestamp_seconds=decoded_clip.last_frame.t_sec,
        jpeg=decoded_clip.last_frame.jpeg,
    )
    return Response(
        content=encode_decoded_clip(regular_frames, last_frame),
        media_type=DECODED_CLIP_CONTENT_TYPE,
    )


app = create_app()
