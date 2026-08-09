"""ONNX Runtime provider selection and GPU memory controls."""

from __future__ import annotations

import gc
import os
import subprocess
from dataclasses import dataclass
from typing import Any

from .config import ResolvedPipeline

import onnxruntime as ort
from rembg import new_session


if hasattr(ort, "preload_dlls"):
    ort.preload_dlls(directory="")
ort.set_default_logger_severity(4)


ProviderSpec = str | tuple[str, dict[str, str]]


@dataclass(frozen=True)
class GpuInfo:
    name: str | None
    total_memory_mb: int | None
    cuda_available: bool


@dataclass(frozen=True)
class RuntimeSelection:
    available: list[str]
    requested: list[ProviderSpec]
    warnings: tuple[str, ...]


def _subprocess_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def detect_gpu_info() -> GpuInfo:
    available = ort.get_available_providers()
    cuda_available = "CUDAExecutionProvider" in available
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=_subprocess_flags(),
        )
        first_line = result.stdout.strip().splitlines()[0]
        name, memory = first_line.rsplit(",", 1)
        return GpuInfo(name=name.strip(), total_memory_mb=int(memory.strip()), cuda_available=cuda_available)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return GpuInfo(name=None, total_memory_mb=None, cuda_available=cuda_available)


def provider_name(provider: ProviderSpec) -> str:
    return provider[0] if isinstance(provider, tuple) else provider


def provider_names(providers: list[ProviderSpec]) -> list[str]:
    return [provider_name(provider) for provider in providers]


def provider_label(providers: list[ProviderSpec]) -> str:
    names = provider_names(providers)
    if "CUDAExecutionProvider" in names:
        return "NVIDIA CUDA"
    if names == ["CPUExecutionProvider"]:
        return "CPU"
    return ", ".join(names) if names else "Not required"


def select_runtime(provider_mode: str, vram_limit_mb: int) -> RuntimeSelection:
    available = ort.get_available_providers()
    warnings: list[str] = []

    if provider_mode == "cpu":
        return RuntimeSelection(available, ["CPUExecutionProvider"], tuple(warnings))

    if "CUDAExecutionProvider" in available:
        if vram_limit_mb > 0:
            cuda_options = {
                "device_id": "0",
                "gpu_mem_limit": str(vram_limit_mb * 1024 * 1024),
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_use_max_workspace": "0",
                "do_copy_in_default_stream": "1",
            }
            requested: list[ProviderSpec] = [
                ("CUDAExecutionProvider", cuda_options),
                "CPUExecutionProvider",
            ]
        else:
            requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            warnings.append("CUDA memory limiting is disabled.")
        return RuntimeSelection(available, requested, tuple(warnings))

    if provider_mode == "gpu":
        raise RuntimeError(
            "CUDA was requested but CUDAExecutionProvider is unavailable.\n"
            "Install the GPU requirements and run System Check."
        )

    warnings.append("CUDA is unavailable; background removal will use CPU.")
    return RuntimeSelection(available, ["CPUExecutionProvider"], tuple(warnings))


def create_session(model: str, providers: list[ProviderSpec]) -> Any:
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return new_session(model, sess_opts=options, providers=providers)


def release_session(session: Any | None) -> None:
    if session is not None and hasattr(session, "inner_session"):
        session.inner_session = None
    del session
    gc.collect()


def is_cuda_memory_error(error: BaseException) -> bool:
    message = str(error).lower()
    signatures = (
        "available memory",
        "failed to allocate memory",
        "cuda out of memory",
        "cudnn_status_alloc_failed",
        "bfc_arena",
    )
    return any(signature in message for signature in signatures)


def fallback_pipeline() -> ResolvedPipeline:
    from .config import PROFILES

    profile = PROFILES["balanced"]
    return ResolvedPipeline(
        profile=profile,
        model=profile.model,
        max_dimension=profile.max_dimension,
        vram_limit_mb=profile.vram_limit_mb,
        alpha_matting=profile.alpha_matting,
    )
