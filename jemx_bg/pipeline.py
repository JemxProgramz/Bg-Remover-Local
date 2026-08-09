"""Validated, memory-aware background-removal and enhancement pipeline."""

from __future__ import annotations

import os
import time
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from PIL import Image

from .config import (
    ENHANCE_PRESETS,
    IMAGE_EXTENSIONS,
    MODEL_CACHE_DIR,
    JobConfig,
    ResolvedPipeline,
    resolve_pipeline,
)
from .image_ops import enhance_image, load_image, remove_background, resize_if_needed, save_png
from .runtime import (
    GpuInfo,
    RuntimeSelection,
    create_session,
    detect_gpu_info,
    fallback_pipeline,
    is_cuda_memory_error,
    provider_label,
    release_session,
    select_runtime,
    provider_names,
)


class Reporter(Protocol):
    def activity(self, message: str, spinner: str = "dots") -> AbstractContextManager[None]: ...
    def ok(self, message: str) -> None: ...
    def info(self, message: str) -> None: ...
    def warn(self, message: str) -> None: ...


@dataclass(frozen=True)
class ExecutionPlan:
    config: JobConfig
    pipeline: ResolvedPipeline
    gpu: GpuInfo
    runtime: RuntimeSelection


@dataclass(frozen=True)
class JobResult:
    output_path: Path
    output_size: tuple[int, int]
    output_bytes: int
    elapsed_seconds: float
    pipeline: ResolvedPipeline
    fallback_used: bool


def validate_config(config: JobConfig) -> None:
    if config.provider_mode not in {"auto", "gpu", "cpu"}:
        raise ValueError("Provider mode must be auto, gpu, or cpu.")
    if config.max_dimension is not None and config.max_dimension < 0:
        raise ValueError("Max dimension must be 0 or greater.")
    if config.vram_limit_mb is not None and config.vram_limit_mb < 0:
        raise ValueError("VRAM limit must be 0 or greater.")
    if config.enhance_preset not in ENHANCE_PRESETS:
        raise ValueError(f"Unknown enhancement preset: {config.enhance_preset}")
    if config.upscale not in {1, 2, 4}:
        raise ValueError("Upscale must be 1, 2, or 4.")
    if not config.input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {config.input_path}")
    if config.input_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image type: {config.input_path.suffix}")
    if config.output_path.suffix.lower() != ".png":
        raise ValueError("Output must use .png to preserve transparency.")
    if not config.remove_background and config.enhance_preset == "none" and config.upscale == 1:
        raise ValueError("Enhance-only mode requires a preset or upscale value.")


def prepare_job(config: JobConfig) -> ExecutionPlan:
    validate_config(config)
    gpu = detect_gpu_info()
    pipeline = resolve_pipeline(config, gpu.total_memory_mb)
    runtime = (
        select_runtime(config.provider_mode, pipeline.vram_limit_mb)
        if config.remove_background
        else RuntimeSelection([], [], ())
    )
    if (
        config.profile != "auto"
        and gpu.total_memory_mb is not None
        and "CUDAExecutionProvider" in provider_names(runtime.requested)
        and gpu.total_memory_mb < pipeline.profile.recommended_vram_mb
    ):
        warning = (
            f"{pipeline.profile.label} recommends at least "
            f"{pipeline.profile.recommended_vram_mb // 1024} GB total VRAM; "
            f"this GPU reports {gpu.total_memory_mb / 1024:.1f} GB."
        )
        runtime = RuntimeSelection(runtime.available, runtime.requested, (*runtime.warnings, warning))
    return ExecutionPlan(config=config, pipeline=pipeline, gpu=gpu, runtime=runtime)


def _extract(
    source: Image.Image,
    pipeline: ResolvedPipeline,
    provider_mode: str,
    reporter: Reporter,
) -> Image.Image:
    runtime = select_runtime(provider_mode, pipeline.vram_limit_mb)
    image, resized_to = resize_if_needed(source, pipeline.max_dimension)
    if resized_to:
        reporter.info(f"Working resolution: {resized_to[0]}x{resized_to[1]}")

    model_path = MODEL_CACHE_DIR / f"{pipeline.model}.onnx"
    if not model_path.exists():
        reporter.info(f"First use: downloading {pipeline.model} once.")

    session = None
    try:
        with reporter.activity(
            f"[bold cyan]Starting {provider_label(runtime.requested)} inference engine...[/]",
            spinner="bouncingBar",
        ):
            session = create_session(pipeline.model, runtime.requested)
        reporter.ok(f"Inference engine ready: {pipeline.model}")

        edge_label = "refined alpha edges" if pipeline.alpha_matting else "fast mask edges"
        with reporter.activity(
            f"[bold bright_magenta]Extracting subject with {edge_label}...[/]",
            spinner="aesthetic",
        ):
            return remove_background(image, session, pipeline.alpha_matting)
    finally:
        release_session(session)
        if session is not None:
            reporter.ok("Inference session released from GPU memory")


def execute_job(plan: ExecutionPlan, reporter: Reporter) -> JobResult:
    started = time.perf_counter()
    config = plan.config

    with reporter.activity("[bold cyan]Loading source image...[/]", spinner="dots"):
        source = load_image(config.input_path)
    reporter.ok(
        f"Loaded {source.width}x{source.height} "
        f"({config.input_path.stat().st_size / (1024 * 1024):.1f} MB)"
    )

    pipeline = plan.pipeline
    fallback_used = False
    if config.remove_background:
        try:
            output = _extract(source, pipeline, config.provider_mode, reporter)
        except Exception as error:
            can_fallback = (
                config.allow_memory_fallback
                and pipeline.profile.key != "balanced"
                and is_cuda_memory_error(error)
            )
            if not can_fallback:
                raise
            pipeline = fallback_pipeline()
            fallback_used = True
            reporter.warn(
                "CUDA memory budget was insufficient; retrying with Balanced "
                "ISNet at 2048 MB."
            )
            output = _extract(source, pipeline, config.provider_mode, reporter)
    else:
        output = source

    if config.enhance_preset != "none" or config.upscale > 1:
        description = f"{config.enhance_preset} preset at {config.upscale}x"
        with reporter.activity(
            f"[bold bright_magenta]Enhancing image: {description}...[/]",
            spinner="dots12",
        ):
            output = enhance_image(output, config.enhance_preset, config.upscale)
        reporter.ok(f"Enhancement complete: {description}")

    with reporter.activity("[bold cyan]Optimizing PNG export...[/]", spinner="dots"):
        save_png(output, config.output_path)

    return JobResult(
        output_path=config.output_path,
        output_size=output.size,
        output_bytes=os.path.getsize(config.output_path),
        elapsed_seconds=time.perf_counter() - started,
        pipeline=pipeline,
        fallback_used=fallback_used,
    )


def with_output(config: JobConfig, output_path: Path) -> JobConfig:
    return replace(config, output_path=output_path)
