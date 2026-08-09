"""Rich terminal UI and native Windows file selection."""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from . import __version__
from .config import (
    APP_NAME,
    IMAGE_EXTENSIONS,
    PROFILES,
    PROJECT_DIR,
    display_path,
    resolve_path,
)
from .image_ops import format_size


class ExitRequested(Exception):
    """Raised when Q is selected from an interactive screen."""


class Terminal:
    def __init__(
        self,
        colors: bool = True,
        animations: bool = True,
        clear_views: bool = True,
    ):
        no_color = not colors or bool(os.environ.get("NO_COLOR"))
        self.animations = animations and not bool(os.environ.get("JEMX_NO_ANIMATION"))
        self.clear_views = clear_views and not bool(os.environ.get("JEMX_NO_CLEAR"))
        self.console = Console(
            file=sys.stdout,
            no_color=no_color,
            color_system=None if no_color else "auto",
            highlight=False,
        )
        self.error_console = Console(
            file=sys.stderr,
            no_color=no_color,
            color_system=None if no_color else "auto",
            highlight=False,
        )

    def new_view(self) -> None:
        if self.console.is_terminal:
            if self.clear_views:
                self.console.clear()
            else:
                self.console.print()

    @contextlib.contextmanager
    def activity(self, message: str, spinner: str = "dots"):
        if self.animations and self.console.is_terminal:
            with self.console.status(
                message,
                spinner=spinner,
                speed=0.7,
                refresh_per_second=4,
            ):
                yield
            return
        self.status("RUN", Text.from_markup(message).plain, "bold cyan")
        yield

    def banner(self, subtitle: str = "GPU image production suite") -> None:
        logo = Text(
            "     _ ______ __  __ __   __\n"
            "    | |  ____|  \\/  |\\ \\ / /\n"
            "    | | |__  | \\  / | \\ V / \n"
            " _  | |  __| | |\\/| |  > <  \n"
            "| |_| | |____| |  | | / . \\ \n"
            " \\___/|______|_|  |_|/_/ \\_\\",
            style="bold bright_cyan",
            no_wrap=True,
        )
        product = Text("BG REMOVER / ENHANCER", style="bold bright_magenta", justify="center")
        product.append(f"  v{__version__}", style="dim white")
        copy = Text(subtitle.upper(), style="white", justify="center")
        copy.append("\nREMOVE  /  ENHANCE  /  EXPORT", style="dim cyan")
        self.console.print(
            Panel(
                Align.center(Group(logo, product, copy)),
                border_style="bright_cyan",
                box=box.HEAVY,
                padding=(1, 2),
            )
        )

    def status(self, label: str, message: str, style: str = "cyan") -> None:
        self.console.print(f"[{style}][{label}][/] {message}")

    def ok(self, message: str) -> None:
        self.status("DONE", message, "bold green")

    def info(self, message: str) -> None:
        self.status("INFO", message, "bold cyan")

    def warn(self, message: str) -> None:
        self.status("WARN", message, "bold yellow")

    def error(self, message: str) -> None:
        self.error_console.print(
            Panel(message, title="[bold red]ERROR[/]", border_style="red", box=box.ROUNDED)
        )

    def pause(self) -> None:
        value = Prompt.ask(
            "\n[dim]Press Enter for dashboard or Q to exit[/]",
            default="",
            console=self.console,
        ).strip().lower()
        if value in {"q", "quit", "exit"}:
            raise ExitRequested


def prompt_exit(value: str) -> str:
    value = value.strip().strip('"')
    if value.lower() in {"q", "quit", "exit"}:
        raise ExitRequested
    return value


def find_source_images() -> list[Path]:
    generated_suffixes = ("_transparent", "_enhanced", "_studio", "_2x", "_4x")
    return sorted(
        path
        for path in PROJECT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.stem.lower().startswith("output")
        and not path.stem.lower().endswith(generated_suffixes)
    )


def _dialog_root():
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.update()
    return root


def browse_input(term: Terminal) -> Path | None:
    try:
        from tkinter import filedialog

        root = _dialog_root()
        try:
            term.info("File Explorer opened. Choose an image to continue.")
            selected = filedialog.askopenfilename(
                parent=root,
                title=f"{APP_NAME} - Open Image",
                initialdir=str(PROJECT_DIR),
                filetypes=[
                    ("Supported images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"),
                    ("All files", "*.*"),
                ],
            )
        finally:
            root.destroy()
        return Path(selected) if selected else None
    except Exception as error:
        term.warn(f"Windows image browser could not open: {error}")
        return None


def browse_output(term: Terminal, default: Path) -> Path | None:
    try:
        from tkinter import filedialog

        root = _dialog_root()
        try:
            term.info("Save As opened. Choose where the PNG should go.")
            selected = filedialog.asksaveasfilename(
                parent=root,
                title=f"{APP_NAME} - Save Result",
                initialdir=str(default.parent),
                initialfile=default.name,
                defaultextension=".png",
                filetypes=[("PNG image", "*.png")],
                confirmoverwrite=True,
            )
        finally:
            root.destroy()
        return Path(selected) if selected else None
    except Exception as error:
        term.warn(f"Windows Save As browser could not open: {error}")
        return None


def choose_input(term: Terminal) -> Path:
    images = find_source_images()
    table = Table(box=box.SIMPLE, header_style="bold cyan", expand=True)
    table.add_column("#", justify="right", width=3)
    table.add_column("SOURCE IMAGE")
    table.add_column("SIZE", justify="right")
    for index, image in enumerate(images, 1):
        table.add_row(str(index), image.name, format_size(image.stat().st_size))
    table.add_row("B", "[bold bright_magenta]BROWSE COMPUTER[/]", "[dim]Open File Explorer[/]")
    table.add_row("Q", "[bold red]EXIT JEMX[/]", "[dim]Close application[/]")
    term.console.print(Panel(table, title="[bold]MEDIA BIN[/]", border_style="grey50"))

    while True:
        value = prompt_exit(
            Prompt.ask(
                "[bold bright_cyan]Select image or browse[/]",
                default="B",
                console=term.console,
            )
        )
        if value.lower() in {"b", "browse"}:
            selected = browse_input(term)
            if selected:
                return selected
            term.warn("No image selected.")
            continue
        if value.isdigit() and 1 <= int(value) <= len(images):
            return images[int(value) - 1]
        candidate = resolve_path(value)
        if candidate.is_file():
            return candidate
        term.warn("Choose Browse, a listed number, or an existing image path.")


def choose_output(term: Terminal, source: Path, suffix: str) -> Path:
    default = source.with_name(f"{source.stem}_{suffix}.png")
    term.console.print(
        f"[dim]Default output:[/] [bright_green]{default.name}[/] [dim]beside source[/]"
    )
    while True:
        value = prompt_exit(
            Prompt.ask(
                "[bold bright_cyan]Output: [A]uto / [B]rowse / [Q] exit[/]",
                default="A",
                console=term.console,
            )
        )
        if value.lower() in {"a", "auto"}:
            return default
        if value.lower() in {"b", "browse"}:
            selected = browse_output(term, default)
            if selected:
                return selected.with_suffix(".png")
            term.warn("No output selected.")
            continue
        return resolve_path(value).with_suffix(".png")


def choose_provider(term: Terminal) -> str:
    value = Prompt.ask(
        "[bold bright_cyan]Compute engine (Q exits)[/]",
        choices=["auto", "gpu", "cpu", "q"],
        default="auto",
        console=term.console,
    )
    return prompt_exit(value)


def choose_profile(term: Terminal) -> str:
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_column(style="bold bright_magenta", width=12)
    table.add_column(style="white")
    table.add_row("AUTO", "Fast under 4 GB; Balanced on 4-8 GB; Accurate on 12 GB+")
    for profile in PROFILES.values():
        arena = f"{profile.vram_limit_mb / 1024:g} GB arena"
        recommended = f"{profile.recommended_vram_mb / 1024:g} GB GPU"
        table.add_row(
            profile.label.upper(),
            f"{profile.description} ({arena}; {recommended} recommended)",
        )
    table.add_row("Q", "Exit Jemx")
    term.console.print(table)
    value = Prompt.ask(
        "[bold bright_cyan]Removal profile[/]",
        choices=["auto", *PROFILES, "q"],
        default="auto",
        console=term.console,
    )
    return prompt_exit(value)


def choose_enhancement(term: Terminal, default: str = "studio") -> tuple[str, int]:
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_column(style="bold bright_magenta", width=9)
    table.add_column()
    table.add_row("NONE", "No color or detail adjustment")
    table.add_row("NATURAL", "Gentle realistic correction")
    table.add_row("STUDIO", "Balanced product and portrait polish")
    table.add_row("VIVID", "Stronger color, contrast, and detail")
    table.add_row("Q", "Exit Jemx")
    term.console.print(table)
    preset = prompt_exit(
        Prompt.ask(
            "[bold bright_cyan]Enhancement preset[/]",
            choices=["none", "natural", "studio", "vivid", "q"],
            default=default,
            console=term.console,
        )
    )
    scale = prompt_exit(
        Prompt.ask(
            "[bold bright_cyan]Output scale (Q exits)[/]",
            choices=["1", "2", "4", "q"],
            default="1",
            console=term.console,
        )
    )
    return preset, int(scale)


def confirm_job(term: Terminal, output_path: Path) -> bool:
    if output_path.exists():
        term.warn(f"Existing file will be replaced: {display_path(output_path)}")
    answer = prompt_exit(
        Prompt.ask(
            "[bold bright_cyan]Launch this job?[/] [dim]([Q] exit)[/]",
            choices=["y", "n", "q"],
            default="y",
            show_choices=False,
            console=term.console,
        )
    )
    return answer.lower() == "y"


def main_menu() -> Table:
    table = Table(box=box.SIMPLE_HEAVY, show_header=False, expand=True, padding=(0, 2))
    table.add_column(style="bold bright_cyan", width=5, justify="center")
    table.add_column(style="bold white", width=25)
    table.add_column(style="dim")
    table.add_row("01", "REMOVE BACKGROUND", "Adaptive CUDA extraction")
    table.add_row("02", "ENHANCE IMAGE", "Color, detail, and upscale")
    table.add_row("03", "STUDIO WORKFLOW", "Remove + enhance")
    table.add_row("04", "QUICK AUTO", "input.png -> output.png")
    table.add_row("05", "SYSTEM CHECK", "GPU, memory, and runtime")
    table.add_row("06", "COMMANDS", "Automation reference")
    table.add_row("Q", "EXIT", "Close Jemx from any menu")
    return table
