"""Application configuration and memory-aware processing profiles."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_CACHE_DIR = PROJECT_DIR / ".u2net"
NUMBA_CACHE_DIR = PROJECT_DIR / ".numba_cache"

os.environ.setdefault("NUMBA_CACHE_DIR", str(NUMBA_CACHE_DIR))
os.environ.setdefault("U2NET_HOME", str(MODEL_CACHE_DIR))

APP_NAME = "JEMX BG REMOVER / ENHANCER"
DEFAULT_INPUT = Path("input.png")
DEFAULT_OUTPUT = Path("output.png")
DEFAULT_PROFILE = "auto"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ENHANCE_PRESETS = ("none", "natural", "studio", "vivid")


@dataclass(frozen=True)
class RemovalProfile:
    key: str
    label: str
    model: str
    vram_limit_mb: int
    recommended_vram_mb: int
    max_dimension: int
    alpha_matting: bool
    description: str


PROFILES = {
    "balanced": RemovalProfile(
        key="balanced",
        label="Balanced",
        model="isnet-general-use",
        vram_limit_mb=2048,
        recommended_vram_mb=4096,
        max_dimension=4096,
        alpha_matting=True,
        description="Clean edges with low VRAM use",
    ),
    "accurate": RemovalProfile(
        key="accurate",
        label="Accurate",
        model="birefnet-general-lite",
        vram_limit_mb=6144,
        recommended_vram_mb=12288,
        max_dimension=4096,
        alpha_matting=True,
        description="Higher-detail BiRefNet Lite extraction",
    ),
    "portrait": RemovalProfile(
        key="portrait",
        label="Portrait",
        model="birefnet-portrait",
        vram_limit_mb=7168,
        recommended_vram_mb=12288,
        max_dimension=4096,
        alpha_matting=True,
        description="People, hair, and clothing",
    ),
    "ultra": RemovalProfile(
        key="ultra",
        label="Ultra",
        model="birefnet-general",
        vram_limit_mb=10240,
        recommended_vram_mb=16384,
        max_dimension=0,
        alpha_matting=True,
        description="Full BiRefNet; high VRAM and large download",
    ),
    "fast": RemovalProfile(
        key="fast",
        label="Fast",
        model="isnet-general-use",
        vram_limit_mb=1536,
        recommended_vram_mb=3072,
        max_dimension=2048,
        alpha_matting=False,
        description="Fast extraction with simplified edges",
    ),
}


@dataclass
class JobConfig:
    input_path: Path = DEFAULT_INPUT
    output_path: Path = DEFAULT_OUTPUT
    profile: str = DEFAULT_PROFILE
    model: str | None = None
    max_dimension: int | None = None
    vram_limit_mb: int | None = None
    provider_mode: str = "auto"
    remove_background: bool = True
    alpha_matting: bool | None = None
    enhance_preset: str = "none"
    upscale: int = 1
    allow_memory_fallback: bool = True
    dry_run: bool = False
    confirm: bool = False


@dataclass(frozen=True)
class ResolvedPipeline:
    profile: RemovalProfile
    model: str
    max_dimension: int
    vram_limit_mb: int
    alpha_matting: bool


def select_auto_profile(total_vram_mb: int | None) -> RemovalProfile:
    """Choose a conservative profile for GPUs from 4 GB upward."""
    if total_vram_mb is not None and total_vram_mb >= 12288:
        return PROFILES["accurate"]
    if total_vram_mb is not None and total_vram_mb < 4096:
        return PROFILES["fast"]
    return PROFILES["balanced"]


def resolve_pipeline(config: JobConfig, total_vram_mb: int | None) -> ResolvedPipeline:
    if config.profile == "auto":
        profile = select_auto_profile(total_vram_mb)
    else:
        try:
            profile = PROFILES[config.profile]
        except KeyError as error:
            choices = ", ".join(["auto", *PROFILES])
            raise ValueError(f"Unknown profile '{config.profile}'. Choose: {choices}.") from error

    return ResolvedPipeline(
        profile=profile,
        model=config.model or profile.model,
        max_dimension=profile.max_dimension if config.max_dimension is None else config.max_dimension,
        vram_limit_mb=(
            profile.vram_limit_mb if config.vram_limit_mb is None else config.vram_limit_mb
        ),
        alpha_matting=(
            profile.alpha_matting if config.alpha_matting is None else config.alpha_matting
        ),
    )


def resolve_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    return resolved if resolved.is_absolute() else PROJECT_DIR / resolved


def display_path(path: Path) -> Path:
    try:
        return path.relative_to(PROJECT_DIR)
    except ValueError:
        return path
