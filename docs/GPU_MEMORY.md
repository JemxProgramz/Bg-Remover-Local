# GPU Memory Guide

Jemx limits the ONNX Runtime CUDA memory arena to reduce unexpected VRAM growth. The default Balanced profile uses a 2048 MB arena limit and the `isnet-general-use` model with alpha matting.

## Profile budgets

| Profile | Model | CUDA arena limit |
| --- | --- | ---: |
| Balanced | `isnet-general-use` | 2048 MB |
| Accurate | `birefnet-general-lite` | 6144 MB |
| Ultra | `birefnet-general` | 10240 MB |
| Portrait | `birefnet-portrait` | 7168 MB |
| Fast | `isnet-general-use` | 1536 MB |

Auto selects Fast below 4 GB, Balanced from 4 GB through 11 GB, and Accurate at 12 GB or above. Unknown GPU memory defaults to Balanced. Manual high-detail profiles warn when the detected card is below their recommended capacity.

The limit controls ONNX Runtime's CUDA arena. The NVIDIA driver, CUDA context, cuDNN, and display compositor can allocate additional memory outside that arena, so Task Manager or `nvidia-smi` may report a somewhat higher total.

Jemx also disables maximum cuDNN convolution workspaces, uses sequential ONNX execution, disables memory-pattern allocation, and destroys the inference session immediately after subject extraction.

## Command-line control

Set a custom limit in megabytes:

```powershell
python remove_bg.py --gpu --vram-limit 2048 --input input.png --output output.png --yes
```

Disable the explicit limit only when you understand the tradeoff:

```powershell
python remove_bg.py --gpu --vram-limit 0 --input input.png --output output.png --yes
```

If a model cannot run inside the selected budget, choose Balanced or Fast, increase the limit, or use `--cpu`. The 973 MB full BiRefNet model is intentionally an opt-in Ultra profile.

## Measured result

On the local 8 GB RTX 5070 Laptop GPU, Balanced completed a 2332x1824 alpha-matted export in 8.32 seconds. Total GPU memory rose from 972 MiB idle to 2427 MiB, an estimated Jemx delta of 1455 MiB, and returned to 989 MiB afterward.

A manual BiRefNet Lite run with a 5120 MB arena reached a 5993 MiB system-level delta and still required the automatic Balanced fallback. That measurement is why Auto does not select Accurate on an 8 GB display GPU. Windows WDDM reports total GPU use rather than reliable per-process memory, so treat these figures as observed system-level estimates.
