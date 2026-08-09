# Changelog

## 2.1.0

- Split the application into a testable Python package.
- Added automatic Fast, Balanced, and Accurate selection from detected VRAM.
- Added bounded CUDA arenas and reduced cuDNN workspace allocation.
- Added controlled CUDA OOM fallback to Balanced.
- Added immediate ONNX session release after extraction.
- Added package metadata and the `jemx-bg` console command.
- Added Windows CI, architecture documentation, and repository hygiene rules.
- Added automatic terminal clearing between menu views with a `--no-clear` override.

## 2.0.0

- Added the Rich menu-driven terminal interface.
- Added native Windows image and output dialogs.
- Added enhancement presets and transparency-safe resizing.
- Added GPU diagnostics, global menu exit, and low-flicker animation.
