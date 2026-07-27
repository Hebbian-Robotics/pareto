"""End-to-end CPU ffmpeg versus persistent GPU sidecar throughput benchmark."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import IO, cast


@dataclass(frozen=True)
class ClipJob:
    video_path: Path
    start_sec: float
    end_sec: float


@dataclass(frozen=True)
class ThroughputResult:
    backend: str
    clip_count: int
    frame_count: int
    wall_time_seconds: float
    sampled_frames_per_second: float


def build_clip_jobs(
    video_directory: Path, *, clip_duration_seconds: float, clips_per_video: int
) -> list[ClipJob]:
    video_paths = sorted(
        path for path in video_directory.iterdir() if path.is_file() and path.suffix == ".mp4"
    )
    if not video_paths:
        raise ValueError(f"no .mp4 files found in {video_directory}")
    return [
        ClipJob(
            video_path=video_path.resolve(),
            start_sec=clip_ordinal * clip_duration_seconds,
            end_sec=(clip_ordinal + 1) * clip_duration_seconds,
        )
        for video_path in video_paths
        for clip_ordinal in range(clips_per_video)
    ]


def _count_cpu_frames(
    job: ClipJob,
    *,
    ffmpeg_executable: str,
    sample_fps: float,
    max_dim: int,
) -> int:
    scaling_expression = (
        f"scale=w='min({max_dim},iw)':h='min({max_dim},ih)':"
        "force_original_aspect_ratio=decrease:force_divisible_by=2"
    )
    with tempfile.TemporaryDirectory(prefix="gpu-decode-benchmark-") as temporary_directory:
        output_directory = Path(temporary_directory)
        regular_pattern = output_directory / "frame_%06d.jpg"
        regular_command = [
            ffmpeg_executable,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            str(job.start_sec),
            "-t",
            str(job.end_sec - job.start_sec),
            "-i",
            str(job.video_path),
            "-vf",
            f"fps={sample_fps},{scaling_expression}",
            "-f",
            "image2",
            "-q:v",
            "3",
            "-y",
            str(regular_pattern),
        ]
        subprocess.run(regular_command, check=True, capture_output=True)
        last_frame_path = output_directory / "last.jpg"
        last_window_start_sec = max(job.end_sec - 1.0, job.start_sec)
        last_command = [
            ffmpeg_executable,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            str(last_window_start_sec),
            "-t",
            str(job.end_sec - last_window_start_sec),
            "-i",
            str(job.video_path),
            "-vf",
            f"reverse,{scaling_expression}",
            "-frames:v",
            "1",
            "-f",
            "image2",
            "-q:v",
            "3",
            "-y",
            str(last_frame_path),
        ]
        subprocess.run(last_command, check=True, capture_output=True)
        regular_frame_count = sum(
            1 for path in output_directory.iterdir() if path.name.startswith("frame_")
        )
        return regular_frame_count + int(last_frame_path.is_file())


def _count_sidecar_frames(
    job: ClipJob,
    *,
    endpoint: str,
    sample_fps: float,
    max_dim: int,
    dataset_fps: float,
) -> int:
    parsed_endpoint = urllib.parse.urlparse(endpoint)
    if parsed_endpoint.scheme not in {"http", "https"}:
        raise ValueError("sidecar endpoint must use http or https")

    request_payload = json.dumps(
        {
            "video_path": str(job.video_path),
            "start_sec": job.start_sec,
            "end_sec": job.end_sec,
            "sample_fps": sample_fps,
            "max_dim": max_dim,
            "dataset_fps": dataset_fps,
        },
        separators=(",", ":"),
    ).encode()
    request = urllib.request.Request(  # noqa: S310 -- endpoint scheme is allowlisted above.
        f"{endpoint.rstrip('/')}/decode/clip",
        data=request_payload,
        method="POST",
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(  # noqa: S310 -- request scheme is allowlisted above.
            request, timeout=300.0
        ) as response:
            response_payload = cast(dict[str, object], json.load(response))
    except urllib.error.HTTPError as response_error:
        response_body = response_error.read().decode(errors="replace")
        raise RuntimeError(
            f"sidecar returned HTTP {response_error.code}: {response_body[:1000]}"
        ) from response_error
    regular_frames = response_payload.get("frames")
    last_frame = response_payload.get("last_frame")
    if not isinstance(regular_frames, list) or not isinstance(last_frame, dict):
        raise ValueError("sidecar response did not contain frames and last_frame")
    return len(regular_frames) + 1


def _measure_concurrently(
    backend_name: str,
    jobs: Sequence[ClipJob],
    *,
    concurrency: int,
    count_frames: Callable[[ClipJob], int],
) -> ThroughputResult:
    started_at = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        frame_counts = list(executor.map(count_frames, jobs))
    wall_time_seconds = time.perf_counter() - started_at
    frame_count = sum(frame_counts)
    return ThroughputResult(
        backend=backend_name,
        clip_count=len(jobs),
        frame_count=frame_count,
        wall_time_seconds=wall_time_seconds,
        sampled_frames_per_second=frame_count / wall_time_seconds,
    )


def _warm_up_concurrently(
    jobs: Sequence[ClipJob],
    *,
    warmup_clip_count: int,
    concurrency: int,
    count_frames: Callable[[ClipJob], int],
) -> None:
    if warmup_clip_count <= 0:
        return
    warmup_jobs = [jobs[job_index % len(jobs)] for job_index in range(warmup_clip_count)]
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        list(executor.map(count_frames, warmup_jobs))


@contextmanager
def capture_nvdec_utilization(output_path: Path | None) -> Iterator[None]:
    if output_path is None:
        yield
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_file: IO[str] = output_path.open("w")
    monitor_process = subprocess.Popen(
        ["nvidia-smi", "dmon", "-s", "u", "-d", "1"],
        stdout=output_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        yield
    finally:
        monitor_process.terminate()
        try:
            monitor_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            monitor_process.kill()
            monitor_process.wait()
        output_file.close()


def _parse_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--video-directory", type=Path, required=True)
    argument_parser.add_argument("--endpoint", default="http://127.0.0.1:8010")
    argument_parser.add_argument("--ffmpeg", default="ffmpeg")
    argument_parser.add_argument("--clip-duration", type=float, default=16.0)
    argument_parser.add_argument("--clips-per-video", type=int, default=1)
    argument_parser.add_argument("--sample-fps", type=float, default=6.5)
    argument_parser.add_argument("--dataset-fps", type=float, default=30.0)
    argument_parser.add_argument("--max-dim", type=int, default=384)
    argument_parser.add_argument("--cpu-concurrency", type=int, default=32)
    argument_parser.add_argument("--sidecar-concurrency", type=int, default=32)
    argument_parser.add_argument("--warmup-clips", type=int, default=16)
    argument_parser.add_argument("--dmon-output", type=Path)
    argument_parser.add_argument("--output", type=Path)
    return argument_parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    jobs = build_clip_jobs(
        arguments.video_directory,
        clip_duration_seconds=arguments.clip_duration,
        clips_per_video=arguments.clips_per_video,
    )
    count_cpu_frames = partial(
        _count_cpu_frames,
        ffmpeg_executable=arguments.ffmpeg,
        sample_fps=arguments.sample_fps,
        max_dim=arguments.max_dim,
    )
    count_sidecar_frames = partial(
        _count_sidecar_frames,
        endpoint=arguments.endpoint,
        sample_fps=arguments.sample_fps,
        max_dim=arguments.max_dim,
        dataset_fps=arguments.dataset_fps,
    )
    _warm_up_concurrently(
        jobs,
        warmup_clip_count=arguments.warmup_clips,
        concurrency=arguments.cpu_concurrency,
        count_frames=count_cpu_frames,
    )
    cpu_result = _measure_concurrently(
        "cpu-ffmpeg",
        jobs,
        concurrency=arguments.cpu_concurrency,
        count_frames=count_cpu_frames,
    )
    _warm_up_concurrently(
        jobs,
        warmup_clip_count=arguments.warmup_clips,
        concurrency=arguments.sidecar_concurrency,
        count_frames=count_sidecar_frames,
    )
    with capture_nvdec_utilization(arguments.dmon_output):
        sidecar_result = _measure_concurrently(
            "gpu-sidecar",
            jobs,
            concurrency=arguments.sidecar_concurrency,
            count_frames=count_sidecar_frames,
        )
    if cpu_result.frame_count != sidecar_result.frame_count:
        raise RuntimeError(
            f"frame-count mismatch: CPU={cpu_result.frame_count}, "
            f"sidecar={sidecar_result.frame_count}"
        )
    report = {
        "warmup_clips_per_backend": arguments.warmup_clips,
        "cpu": asdict(cpu_result),
        "sidecar": asdict(sidecar_result),
        "speedup": sidecar_result.sampled_frames_per_second / cpu_result.sampled_frames_per_second,
    }
    rendered_report = json.dumps(report, indent=2)
    print(rendered_report)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(f"{rendered_report}\n")


if __name__ == "__main__":
    main()
