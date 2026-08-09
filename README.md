# Jemx BG Remover / Enhancer

Jemx is a Windows-first command-line image tool for GPU-accelerated background removal, transparent PNG export, enhancement, and high-quality resizing. It automatically selects a safe processing pipeline for NVIDIA GPUs with 4 GB of VRAM or more.

## Highlights

- Adaptive CUDA profiles based on detected GPU memory
- Tested low-memory path for 4-8 GB GPUs
- Automatic recovery from CUDA allocation failures
- Alpha matting for hair and detailed edges
- Standalone Natural, Studio, and Vivid enhancement
- Native Windows Open and Save As dialogs
- Menu-driven Rich terminal UI and automation-friendly flags
- CPU fallback when CUDA is unavailable
- Local processing; images are not uploaded
- Models, caches, inputs, and outputs excluded from Git

## Requirements

- Windows 10 or Windows 11
- Python 3.11 or newer
- Current NVIDIA display driver for GPU mode
- Approximately 2 GB free VRAM for the default Balanced pipeline

CPU mode works without an NVIDIA GPU but is slower.

## Quick Start

```powershell
git clone <repository-url>
cd RTX5070_BG_Remover
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
.\run_windows.bat
```

The launcher opens the dashboard. Select **Remove Background**, press Enter to browse for an image, then keep **Auto** selected unless you need a specific profile.

Alternative launch commands:

```powershell
python -m jemx_bg
python remove_bg.py --menu
jemx-bg --menu
```

The `jemx-bg` command is installed by the editable project requirement.

## Adaptive VRAM Pipeline

Auto mode is conservative by design:

| Detected GPU memory | Auto profile | Model | CUDA arena |
| ---: | --- | --- | ---: |
| Under 4 GB | Fast | `isnet-general-use` | 1536 MB |
| Unknown or 4-11 GB | Balanced | `isnet-general-use` | 2048 MB |
| 12 GB or more | Accurate | `birefnet-general-lite` | 6144 MB |

Manual profiles:

| Profile | Model | Arena limit | Recommended GPU | Intended use |
| --- | --- | ---: | ---: | --- |
| Fast | `isnet-general-use` | 1536 MB | 3 GB | Lower latency and simplified edges |
| Balanced | `isnet-general-use` | 2048 MB | 4 GB | Default for 4-8 GB GPUs |
| Accurate | `birefnet-general-lite` | 6144 MB | 12 GB | More mask detail for general images |
| Portrait | `birefnet-portrait` | 7168 MB | 12 GB | People, hair, and clothing |
| Ultra | `birefnet-general` | 10240 MB | 16 GB | Full model; large download and highest VRAM use |

The arena limit applies to ONNX Runtime allocations. The NVIDIA driver, CUDA context, cuDNN, and Windows display compositor can use additional memory outside it.

When Accurate, Portrait, or Ultra hits a recognized CUDA allocation error, Jemx releases that session and retries once with Balanced. Use `--no-memory-fallback` to disable this behavior.

See [GPU Memory Guide](docs/GPU_MEMORY.md) for measured results and tuning details.

## Usage

Adaptive GPU removal:

```powershell
python remove_bg.py --gpu --input photo.jpg --output photo_transparent.png --yes
```

Force the 4 GB-friendly profile:

```powershell
python remove_bg.py --gpu --profile balanced --input photo.jpg --output result.png --yes
```

Use a higher-detail profile:

```powershell
python remove_bg.py --gpu --profile accurate --input photo.jpg --output result.png --yes
```

Apply background removal and Studio enhancement:

```powershell
python remove_bg.py --gpu --enhance studio --input photo.jpg --output result.png --yes
```

Enhance without removing the background:

```powershell
python remove_bg.py --enhance-only --enhance natural --upscale 2 --input photo.jpg --output enhanced.png --yes
```

Force CPU mode:

```powershell
python remove_bg.py --cpu --input photo.jpg --output result.png --yes
```

Set an advanced custom CUDA arena limit:

```powershell
python remove_bg.py --gpu --profile balanced --vram-limit 2560 --yes
```

Validate a job without loading a model or writing output:

```powershell
python remove_bg.py --gpu --dry-run
```

Show all options:

```powershell
python remove_bg.py --help
```

## Dashboard

The interactive dashboard includes:

1. Remove Background
2. Enhance Image
3. Studio Workflow
4. Quick Auto
5. System Check
6. Command Reference

Press `Q` from any interactive prompt to exit. The image selector opens Windows File Explorer by default, and output can be saved automatically beside the source or selected through Save As.

Jemx clears the terminal once when moving between dashboard screens. It never clears during inference, so processing animation and status output remain visible. Disable menu clearing with `--no-clear`.

For flicker-sensitive terminals:

```powershell
.\run_windows.bat --no-animation
```

## Model Downloads

Models download on first use and are cached in `.u2net/`:

| Model | Approximate download |
| --- | ---: |
| ISNet General | 179 MB |
| BiRefNet General Lite | 224 MB |
| BiRefNet General | 973 MB |

The cache is ignored by Git. Enhancement-only jobs do not load an ONNX model.

## Project Structure

```text
.
|-- jemx_bg/
|   |-- cli.py          CLI and guided workflows
|   |-- config.py       Profiles and configuration resolution
|   |-- image_ops.py    Image transforms and alpha handling
|   |-- pipeline.py     Validation, execution, and OOM recovery
|   |-- runtime.py      CUDA detection and ONNX memory controls
|   `-- ui.py           Rich UI and Windows file dialogs
|-- docs/               Architecture and GPU memory documentation
|-- .github/workflows/  Windows CPU CI
|-- pyproject.toml      Package metadata and console entry point
|-- requirements.txt    GPU installation target
|-- remove_bg.py        Backward-compatible launcher
`-- run_windows.bat     Windows dashboard launcher
```

See [Architecture](docs/ARCHITECTURE.md) and [Contributing](CONTRIBUTING.md).

## Development

Install a CPU-only development environment:

```powershell
python -m pip install -e ".[cpu]"
python -m compileall -q jemx_bg remove_bg.py
python -m jemx_bg --help
python remove_bg.py --help
```

GitHub Actions runs these checks on Windows with Python 3.11 and 3.13. The workflow uses the current official major releases of [actions/checkout](https://github.com/actions/checkout) and [actions/setup-python](https://github.com/actions/setup-python).

## Troubleshooting

### CUDA provider is missing

```powershell
python -m pip uninstall onnxruntime onnxruntime-gpu -y
python -m pip install -r requirements.txt
python -m jemx_bg --menu
```

Open **System Check** and confirm that `CUDAExecutionProvider` is listed.

### A CUDA DLL is missing

The GPU extra installs the tested CUDA 13 runtime libraries:

```powershell
python -m pip install --upgrade -r requirements.txt
```

Restart PowerShell after installation.

### VRAM use is too high

```powershell
python remove_bg.py --gpu --profile balanced --vram-limit 2048 --yes
```

Avoid Accurate, Portrait, and Ultra on smaller GPUs. Full details are in [GPU Memory Guide](docs/GPU_MEMORY.md).

### Edge quality is insufficient

Keep alpha matting enabled. On a GPU with enough memory, try Accurate for general images or Portrait for people. Ultra is not required for most images.

### PyMatting performance notices

Jemx filters the known recoverable incomplete-Cholesky notices. Genuine processing failures still reach the error panel.

## Repository Hygiene

`.gitignore` excludes downloaded models, caches, virtual environments, personal source images, generated outputs, credentials, logs, and build artifacts. Review `git status` before every commit.

No license has been selected. Add a license appropriate for your intended distribution before publishing the repository publicly.
