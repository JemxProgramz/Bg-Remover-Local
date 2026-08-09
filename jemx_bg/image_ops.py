"""Pure image loading, segmentation, enhancement, and export operations."""

from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path
from typing import Any

from .config import ENHANCE_PRESETS

from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from rembg import remove


PYMATTING_PERFORMANCE_WARNING = re.compile(
    r"PERFORMANCE WARNING:\r?\n"
    r"Thresholded incomplete Cholesky decomposition failed due to insufficient "
    r"positive-definiteness of matrix A with parameters:\r?\n"
    r"\s*discard_threshold = [^\r\n]+\r?\n"
    r"\s*shift = [^\r\n]+\r?\n"
    r"Try decreasing discard_threshold or start with a larger shift\r?\n?"
    r"(?:\r?\n)?"
)


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGBA")


def resize_if_needed(image: Image.Image, max_dimension: int) -> tuple[Image.Image, tuple[int, int] | None]:
    if max_dimension <= 0 or max(image.size) <= max_dimension:
        return image.copy(), None

    scale = max_dimension / max(image.size)
    new_size = (
        max(1, round(image.width * scale)),
        max(1, round(image.height * scale)),
    )
    return image.resize(new_size, Image.Resampling.LANCZOS), new_size


def remove_background(
    image: Image.Image,
    session: Any,
    alpha_matting: bool,
) -> Image.Image:
    options: dict[str, Any] = {
        "session": session,
        "alpha_matting": alpha_matting,
    }
    if alpha_matting:
        options.update(
            {
                "alpha_matting_foreground_threshold": 245,
                "alpha_matting_background_threshold": 5,
                "alpha_matting_erode_size": 10,
            }
        )

    if not alpha_matting:
        return remove(image, **options)

    library_output = io.StringIO()
    with contextlib.redirect_stdout(library_output):
        result = remove(image, **options)

    remaining = PYMATTING_PERFORMANCE_WARNING.sub("", library_output.getvalue())
    if remaining.strip():
        sys.stdout.write(remaining)
        if not remaining.endswith("\n"):
            sys.stdout.write("\n")
    return result


def enhance_image(image: Image.Image, preset: str, upscale: int) -> Image.Image:
    if preset not in ENHANCE_PRESETS:
        raise ValueError(f"Unknown enhancement preset: {preset}")
    if upscale not in {1, 2, 4}:
        raise ValueError("Upscale must be 1, 2, or 4.")

    image = image.convert("RGBA")
    if upscale > 1:
        image = image.resize(
            (image.width * upscale, image.height * upscale),
            Image.Resampling.LANCZOS,
        )
    if preset == "none":
        return image

    settings = {
        "natural": (1.03, 1.03, 1.15, 70),
        "studio": (1.08, 1.06, 1.30, 105),
        "vivid": (1.13, 1.18, 1.42, 135),
    }
    contrast, color, sharpness, unsharp_percent = settings[preset]
    alpha = image.getchannel("A")
    rgb = ImageOps.autocontrast(image.convert("RGB"), cutoff=0.5, preserve_tone=True)
    rgb = ImageEnhance.Contrast(rgb).enhance(contrast)
    rgb = ImageEnhance.Color(rgb).enhance(color)
    rgb = ImageEnhance.Sharpness(rgb).enhance(sharpness)
    rgb = rgb.filter(
        ImageFilter.UnsharpMask(radius=1.2, percent=unsharp_percent, threshold=3)
    )
    result = rgb.convert("RGBA")
    result.putalpha(alpha)
    return result


def save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)


def format_size(size: int) -> str:
    units = ("B", "KB", "MB", "GB")
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} {unit}"
        value /= 1024
    return f"{size} B"


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}m {rest:.1f}s"
