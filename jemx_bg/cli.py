"""Command-line and interactive entry points for Jemx BG."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import onnxruntime as ort
from rich import box
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from .config import (
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    ENHANCE_PRESETS,
    MODEL_CACHE_DIR,
    NUMBA_CACHE_DIR,
    PROFILES,
    PROJECT_DIR,
    JobConfig,
    display_path,
    resolve_path,
    select_auto_profile,
)
from .image_ops import format_duration, format_size
from .pipeline import ExecutionPlan, JobResult, execute_job, prepare_job
from .runtime import detect_gpu_info, provider_label, provider_names
from .ui import (
    ExitRequested,
    Terminal,
    choose_enhancement,
    choose_input,
    choose_output,
    choose_profile,
    choose_provider,
    confirm_job,
    main_menu,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jemx-bg",
        description="Memory-aware GPU background removal and image enhancement.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", default=DEFAULT_INPUT, help="Input image path.")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="Output PNG path.")
    parser.add_argument(
        "--profile",
        choices=["auto", *PROFILES],
        default="auto",
        help="Removal profile. Auto adapts to detected VRAM.",
    )
    parser.add_argument("--model", help="Advanced rembg model override.")
    parser.add_argument(
        "--max-dimension",
        type=int,
        help="Override the profile's longest-side limit; 0 disables resizing.",
    )
    parser.add_argument(
        "--vram-limit",
        type=int,
        metavar="MB",
        help="Override the profile's ONNX CUDA arena limit; 0 disables it.",
    )
    engine = parser.add_mutually_exclusive_group()
    engine.add_argument("--cpu", action="store_true", help="Force CPU removal.")
    engine.add_argument("--gpu", action="store_true", help="Require CUDA removal.")
    parser.add_argument("--enhance-only", action="store_true", help="Enhance without removal.")
    parser.add_argument(
        "--enhance",
        choices=ENHANCE_PRESETS,
        default="none",
        help="Color and detail enhancement preset.",
    )
    parser.add_argument("--upscale", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--no-alpha-matting", action="store_true", help="Use mask edges only.")
    parser.add_argument(
        "--no-memory-fallback",
        action="store_true",
        help="Do not retry CUDA OOM failures with Balanced.",
    )
    parser.add_argument("--menu", action="store_true", help="Open the dashboard.")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation.")
    parser.add_argument("--dry-run", action="store_true", help="Validate without processing.")
    parser.add_argument("--no-color", action="store_true", help="Disable colors.")
    parser.add_argument("--no-animation", action="store_true", help="Disable live animation.")
    parser.add_argument("--no-clear", action="store_true", help="Keep previous menu screens visible.")
    return parser


def config_from_args(args: argparse.Namespace) -> JobConfig:
    provider_mode = "cpu" if args.cpu else "gpu" if args.gpu else "auto"
    preset = args.enhance
    if args.enhance_only and preset == "none" and args.upscale == 1:
        preset = "natural"
    return JobConfig(
        input_path=resolve_path(args.input),
        output_path=resolve_path(args.output),
        profile=args.profile,
        model=args.model,
        max_dimension=args.max_dimension,
        vram_limit_mb=args.vram_limit,
        provider_mode=provider_mode,
        remove_background=not args.enhance_only,
        alpha_matting=False if args.no_alpha_matting else None,
        enhance_preset=preset,
        upscale=args.upscale,
        allow_memory_fallback=not args.no_memory_fallback,
        dry_run=args.dry_run,
        confirm=not args.yes and sys.stdin.isatty() and len(sys.argv) > 1,
    )


def _kv_table(rows: list[tuple[str, object, str]]) -> Table:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="dim", width=18, no_wrap=True)
    table.add_column(style="white", overflow="fold")
    for label, value, style in rows:
        table.add_row(label, Text(str(value), style=style))
    return table


def _workflow_label(config: JobConfig) -> str:
    if config.remove_background and config.enhance_preset != "none":
        return "Studio: remove + enhance"
    return "Background removal" if config.remove_background else "Image enhancement"


def print_manifest(term: Terminal, plan: ExecutionPlan) -> None:
    config = plan.config
    pipeline = plan.pipeline
    gpu_memory = f"{plan.gpu.total_memory_mb} MB" if plan.gpu.total_memory_mb else "Unknown"
    rows = [
        ("WORKFLOW", _workflow_label(config), "bold bright_magenta"),
        ("INPUT", display_path(config.input_path), "white"),
        ("OUTPUT", display_path(config.output_path), "bright_green"),
        ("PROFILE", pipeline.profile.label, "bright_magenta"),
        ("GPU", plan.gpu.name or "Not detected", "white"),
        ("GPU MEMORY", gpu_memory, "white"),
        ("ENGINE", provider_label(plan.runtime.requested), "bright_cyan"),
        ("VRAM ARENA", f"{pipeline.vram_limit_mb} MB", "bright_cyan"),
        ("MODEL", pipeline.model, "white"),
        ("ALPHA MATTING", "Enabled" if pipeline.alpha_matting else "Disabled", "white"),
        ("ENHANCER", config.enhance_preset.title(), "white"),
        ("OUTPUT SCALE", f"{config.upscale}x", "white"),
    ]
    term.console.print(
        Panel(_kv_table(rows), title="[bold]JOB MANIFEST[/]", border_style="grey50", box=box.ROUNDED)
    )
    if config.remove_background:
        active = set(provider_names(plan.runtime.requested))
        chips = Text()
        for provider in plan.runtime.available:
            style = "bold green on grey11" if provider in active else "dim on grey11"
            chips.append(f" {provider.replace('ExecutionProvider', '')} ", style=style)
        term.console.print(Text("RUNTIME PROVIDERS\n", style="dim"), chips)
    for warning in plan.runtime.warnings:
        term.warn(warning)


def print_result(term: Terminal, result: JobResult) -> None:
    rows = [
        ("STATUS", "SUCCESS", "bold bright_green"),
        ("SAVED TO", display_path(result.output_path), "bright_green"),
        ("RESOLUTION", f"{result.output_size[0]}x{result.output_size[1]}", "white"),
        ("FILE SIZE", format_size(result.output_bytes), "white"),
        ("FINAL PROFILE", result.pipeline.profile.label, "bright_magenta"),
        ("ELAPSED", format_duration(result.elapsed_seconds), "bright_cyan"),
    ]
    if result.fallback_used:
        rows.append(("MEMORY FALLBACK", "Used", "yellow"))
    term.console.print(
        Panel(
            _kv_table(rows),
            title="[bold bright_green]EXPORT COMPLETE[/]",
            border_style="green",
            box=box.HEAVY,
        )
    )


def run_config(config: JobConfig, term: Terminal) -> JobResult | None:
    plan = prepare_job(config)
    term.banner(_workflow_label(config))
    print_manifest(term, plan)
    if config.dry_run:
        term.ok("Validation passed. No files were written.")
        return None
    if config.confirm and not confirm_job(term, config.output_path):
        term.warn("Job canceled.")
        return None
    result = execute_job(plan, term)
    print_result(term, result)
    return result


def guided_remove(term: Terminal, studio: bool = False) -> None:
    term.new_view()
    term.banner("Guided studio workflow" if studio else "Guided background removal")
    input_path = choose_input(term)
    output_path = choose_output(term, input_path, "studio" if studio else "transparent")
    provider = choose_provider(term)
    profile = choose_profile(term)
    enhance, upscale = choose_enhancement(term) if studio else ("none", 1)
    run_config(
        JobConfig(
            input_path=input_path,
            output_path=output_path,
            profile=profile,
            provider_mode=provider,
            enhance_preset=enhance,
            upscale=upscale,
            confirm=True,
        ),
        term,
    )


def guided_enhance(term: Terminal) -> None:
    term.new_view()
    term.banner("Standalone image enhancement")
    input_path = choose_input(term)
    output_path = choose_output(term, input_path, "enhanced")
    preset, upscale = choose_enhancement(term)
    if preset == "none" and upscale == 1:
        preset = "natural"
        term.info("Natural enhancement selected because no change was requested.")
    run_config(
        JobConfig(
            input_path=input_path,
            output_path=output_path,
            remove_background=False,
            enhance_preset=preset,
            upscale=upscale,
            confirm=True,
        ),
        term,
    )


def system_check(term: Terminal) -> None:
    term.new_view()
    term.banner("System diagnostics")
    gpu = detect_gpu_info()
    providers = ort.get_available_providers()
    models = sorted(MODEL_CACHE_DIR.glob("*.onnx")) if MODEL_CACHE_DIR.exists() else []
    rows = [
        ("GPU STATUS", "READY" if gpu.cuda_available else "UNAVAILABLE", "green" if gpu.cuda_available else "yellow"),
        ("GPU", gpu.name or "Not detected", "white"),
        ("GPU MEMORY", f"{gpu.total_memory_mb} MB" if gpu.total_memory_mb else "Unknown", "white"),
        ("AUTO PROFILE", select_auto_profile(gpu.total_memory_mb).label, "bright_magenta"),
        ("PYTHON", sys.version.split()[0], "white"),
        ("ONNX RUNTIME", ort.__version__, "white"),
        ("PROVIDERS", ", ".join(providers), "bright_cyan"),
        ("CACHED MODELS", len(models), "white"),
        ("MODEL CACHE", MODEL_CACHE_DIR, "dim"),
        ("NUMBA CACHE", NUMBA_CACHE_DIR, "dim"),
    ]
    term.console.print(
        Panel(_kv_table(rows), title="[bold]SYSTEM REPORT[/]", border_style="green" if gpu.cuda_available else "yellow")
    )


def command_reference(term: Terminal) -> None:
    term.new_view()
    term.banner("Command reference")
    table = Table(box=box.ROUNDED, header_style="bold cyan", expand=True)
    table.add_column("TASK", style="bold bright_magenta", width=20)
    table.add_column("COMMAND", overflow="fold")
    table.add_row("Dashboard", "python -m jemx_bg")
    table.add_row("Adaptive GPU", "python remove_bg.py --gpu --input input.png --output output.png --yes")
    table.add_row("4 GB GPU", "python remove_bg.py --gpu --profile balanced --yes")
    table.add_row("Accurate", "python remove_bg.py --gpu --profile accurate --yes")
    table.add_row("Enhance", "python remove_bg.py --enhance-only --enhance studio --yes")
    table.add_row("Custom memory", "python remove_bg.py --gpu --vram-limit 3072 --yes")
    table.add_row("Validate", "python remove_bg.py --gpu --dry-run")
    term.console.print(table)


def interactive_menu(term: Terminal) -> None:
    while True:
        term.new_view()
        term.banner()
        term.console.print(
            Panel(main_menu(), title="[bold]COMMAND CENTER[/]", border_style="bright_magenta")
        )
        choice = Prompt.ask(
            "[bold bright_cyan]Select module[/]",
            choices=["1", "2", "3", "4", "5", "6", "01", "02", "03", "04", "05", "06", "q"],
            default="1",
            show_choices=False,
            console=term.console,
        ).lower().lstrip("0")
        try:
            if choice == "q":
                raise ExitRequested
            if choice == "1":
                guided_remove(term)
            elif choice == "2":
                guided_enhance(term)
            elif choice == "3":
                guided_remove(term, studio=True)
            elif choice == "4":
                run_config(
                    JobConfig(
                        input_path=resolve_path(DEFAULT_INPUT),
                        output_path=resolve_path(DEFAULT_OUTPUT),
                        provider_mode="auto",
                        profile="auto",
                        enhance_preset="studio",
                        confirm=True,
                    ),
                    term,
                )
            elif choice == "5":
                system_check(term)
            elif choice == "6":
                command_reference(term)
            term.pause()
        except ExitRequested:
            term.console.print("[bold bright_cyan]Jemx BG session closed.[/] [dim]Exited cleanly.[/]")
            return
        except Exception as error:
            term.error(str(error))
            term.pause()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    term = Terminal(
        colors=not args.no_color,
        animations=not args.no_animation,
        clear_views=not args.no_clear,
    )
    if args.menu or (argv is None and len(sys.argv) == 1 and sys.stdin.isatty()):
        interactive_menu(term)
        return 0
    run_config(config_from_args(args), term)
    return 0


def entrypoint() -> None:
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCanceled.")
        raise SystemExit(130) from None
    except ExitRequested:
        print("Jemx BG session closed.")
        raise SystemExit(0) from None
    except Exception as error:
        Terminal().error(str(error))
        raise SystemExit(1) from None
