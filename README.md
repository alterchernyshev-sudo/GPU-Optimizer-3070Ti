# GPU Optimizer R2

**CUDA matrix multiplication autotuning and fixed-shape inference acceleration for NVIDIA GPUs on Windows.**

[Русская документация](README.ru.md) · [Benchmark report (English)](docs/benchmarks.en.md) · [Результаты испытаний](docs/benchmarks.ru.md) · [Releases](https://github.com/alterchernyshev-sudo/GPU-Optimizer-3070Ti/releases)

GPU Optimizer R2 includes a small native CUDA library that benchmarks and caches suitable cuBLASLt algorithms, and a Python helper for replaying CUDA graphs in repeated fixed-shape inference. It was built and validated on an ASUS ROG Strix G513RW with an RTX 3070 Ti Laptop GPU (8 GB), driver 566.07, CUDA 12.4, and PyTorch 2.6.0+cu124.

## Measured results

These are local measurements of specific workloads, using a matched GPU configuration. All 20 native correctness checks passed before hardware unlock, after unlock, and after cold shutdown rollback.

| Workload | Stock NVIDIA | NVIDIA + R2 | NVIDIA + external unlock + R2 |
|---|---:|---:|---:|
| FP16 GEMM 2048³ | 38.24 TFLOP/s | 38.24 | 65.28 |
| BF16 GEMM 2048³ | 38.22 TFLOP/s | 38.22 | 65.79 |
| TF32 GEMM 2048³ | 19.00 TFLOP/s | 19.00 | 35.88 |
| INT8 GEMM 32×4096×4096 | 5.12 TOP/s | 13.46 | 13.65 |
| Trained recurrent neural block, batch 1 | 1,032 samples/s | 7,437 | 7,513 |

R2's operator selection produced up to 2.63× on the measured INT8 shape without unlock. CUDA graph replay yielded up to 7.21× on the measured neural forward block without unlock. The optional external hardware unlock yielded up to 88.8% higher throughput on measured large tensor GEMM. These are workload-specific results and are not guarantees for other models, GPUs, or entire applications. The detailed report includes all shapes, controls, power and accuracy data, and limitations.

## Share your results

Have you tried GPU Optimizer R2? Share your GPU model, country and measured performance in our voluntary public feedback form. All fields are optional, and negative results are welcome.

[Submit benchmark feedback (English)](https://github.com/alterchernyshev-sudo/GPU-Optimizer-3070Ti/issues/new?template=benchmark-feedback-en.yml) · [Отправить результаты (Русский)](https://github.com/alterchernyshev-sudo/GPU-Optimizer-3070Ti/issues/new?template=benchmark-feedback-ru.yml)

## Installation and benchmark

Requirements: Windows x64, compatible NVIDIA GPU and stock NVIDIA driver, CUDA Toolkit 12.4 or compatible newer version. Python graph support additionally requires a CUDA-enabled PyTorch installation. The tested GPU is compute capability 8.6; the desktop RTX 3070 Ti is a separate target and has not been measured in this release.

1. Download the Windows ZIP from [Releases](https://github.com/alterchernyshev-sudo/GPU-Optimizer-3070Ti/releases) and extract it.
2. From the extracted folder, run `Install.cmd "D:\GPU_Optimizer_R2"` (choose a new absolute destination). Alternatively, use the `payload` folder directly.
3. Run `Run-Benchmark.cmd` inside the installation folder. To save the output, run `Run-Benchmark.cmd > results.jsonl`.
4. For source builds, use CMake 3.18+, compatible MSVC x64, and CUDA Toolkit 12.4+:

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix portable
```

The installer copies files into the requested new folder. It does not install drivers or services, create startup entries, or modify system settings. After closing applications using R2, delete the installed folder to uninstall it.

## Integrate the library

The native interface is in [`include/gpuopt.h`](include/gpuopt.h). Link the generated import library and keep `gpuopt.dll` with the application. The context uses the current CUDA device. A matmul with `tune=0` uses the ordinary heuristic; `tune=1` benchmarks, validates, and caches an alternative when a measurable improvement is demonstrated. Inputs are contiguous row-major GPU buffers, fully ready before invocation. Output is FP32 for FP16/BF16 inputs and INT32 for INT8. Calls are synchronous. The context uses a bounded workspace and process-local cache. Calibration checks full bitwise equality on the calibration input; future inputs still require validation.

For fixed-shape PyTorch inference, import `GraphOptimizer` from [`python/gpu_optimizer.py`](python/gpu_optimizer.py). Capture with the model in evaluation mode and under `torch.inference_mode()`. Replay uses the same fixed input signatures and unchanged model parameters. Returned outputs reference reusable buffers; clone them when persistence is needed. Serialize invocations. Dynamic shapes or data-dependent control flow need an ordinary eager path. Capture overhead and memory usage should be measured in the full application.

R2 accelerates only call sites integrated through its interfaces; it does not globally replace CUDA operators in arbitrary applications, games, or inference engines.

## Optional external GPU unlock

R2 works with an ordinary NVIDIA driver and does not require hardware unlock. If users have separately established a compatible and verified temporary external unlock state, the same computation API can use that state. `Run-Benchmark.cmd unlocked-external` is a label for an operator-supplied state; it neither activates nor verifies hardware unlock. No EFI loader, NVIDIA firmware, payload, driver patch, or system configuration change is included.

Independent upstream projects: [gpu-unlock (Linux)](https://github.com/Zagitta/gpu-unlock) and [nv-uefi-unlocker (UEFI)](https://github.com/physicsdolphin/nv-uefi-unlocker). R2 is an independent user-mode optimization library. Upstream hardware compatibility and procedures must be assessed separately for each machine, with an explicit rollback plan. Do not copy a device-bound USB image from another computer.

## License

MIT for the original R2 source code and documentation. NVIDIA CUDA and any independent upstream projects retain their own licenses. NVIDIA runtime libraries and firmware are not redistributed here.

