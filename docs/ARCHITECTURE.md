# Architecture

Jemx separates policy, runtime integration, image operations, orchestration, and presentation so each layer can evolve independently.

## Modules

- `config.py` defines immutable removal profiles, job configuration, path handling, and automatic profile selection.
- `runtime.py` detects NVIDIA memory, builds bounded CUDA provider options, creates optimized ONNX sessions, classifies allocation failures, and releases sessions.
- `image_ops.py` contains Pillow transforms, rembg invocation, alpha preservation, and PNG export.
- `pipeline.py` validates jobs, executes stages, and retries eligible CUDA memory failures with Balanced.
- `ui.py` contains Rich rendering, low-refresh activity indicators, global exit handling, and native Windows file dialogs.
- `cli.py` maps command and menu input into `JobConfig`, prints manifests, and renders results.

`remove_bg.py` is intentionally a compatibility shim. New integrations should use `python -m jemx_bg`, the `jemx-bg` console command, or import package modules directly.

## Processing flow

```text
CLI or menu
    -> JobConfig
    -> validation
    -> GPU detection
    -> profile resolution
    -> bounded ONNX session
    -> subject extraction
    -> immediate session release
    -> optional enhancement/upscale
    -> optimized PNG export
```

If a higher-memory profile raises a recognized CUDA allocation error, the failed session is released before one Balanced retry. Unrelated errors are never converted into memory fallbacks.

## Memory policy

Provider options use `gpu_mem_limit`, `kSameAsRequested`, and disabled maximum cuDNN workspaces. ONNX execution is sequential and memory-pattern allocation is disabled. These controls reduce peak allocation and fragmentation but do not include memory owned by the driver, CUDA context, or desktop compositor.
