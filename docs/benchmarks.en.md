# GPU Optimizer R2 — local benchmark report

## Scope and hardware

GPU Optimizer R2 is a Windows user-mode CUDA optimization module. It provides cuBLASLt algorithm selection and caching with numerical checks and optional CUDA graph replay for repeated, fixed-shape neural computations. It supports use with a separately verified external GPU unlock state. No system driver installation, overclock, or physical VRAM expansion is performed.

The test computer: ASUS ROG Strix G513RW, NVIDIA GeForce RTX 3070 Ti Laptop GPU (Ampere GA104, 46 SMs, 8 GiB GDDR6), AMD Ryzen 9 6900HX, 32 GB RAM, Windows 11 Pro x64, NVIDIA driver 566.07, CUDA Toolkit 12.4, PyTorch 2.6.0+cu124. All four configurations were tested in the same MUX Ultimate mode, with the same driver, VBIOS, and power limits.

A = stock NVIDIA. B = NVIDIA + temporary external hardware unlock. C = NVIDIA + external unlock + R2. D = NVIDIA + R2. EFI handoff and a workload-specific performance signature under Windows verified the unlock; direct Windows register readback via an additional driver was not performed. After full shutdown and USB removal the throughput returned to stock. All 20 native correctness checks succeeded in each of the stock, unlocked, and post-rollback runs. The tests include checks on new inputs after algorithm calibration.

## Dense GEMM results

The native benchmark uses FP32 accumulation and output for FP16/BF16, explicit FP32 and TF32 modes, and INT32 output for INT8. Floating-point results are TFLOP/s, INT8 results TOP/s. A/D were measured before activation and B/C after activation; A-after is the cold rollback control. Values represent CUDA operator timing, excluding cold algorithm tuning overhead. They do not represent the speed of an entire application.

| Precision / M×N×K | A | B | C | D | A-after | B/A | C/A | D/A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 1024×1024×1024 | 8.81 | 8.81 | 8.81 | 8.81 | 8.89 | 0.0% | 0.0% | 0.0% |
| TF32 1024×1024×1024 | 10.28 | 18.24 | 18.24 | 10.28 | 10.28 | +77.4% | +77.4% | 0.0% |
| FP16 1024×1024×1024 | 19.24 | 32.77 | 32.77 | 19.24 | 19.42 | +70.3% | +70.3% | 0.0% |
| BF16 1024×1024×1024 | 19.07 | 32.77 | 32.77 | 19.07 | 19.25 | +71.9% | +71.9% | 0.0% |
| INT8 1024×1024×1024 | 17.19 | 17.33 | 20.56 | 20.56 | 17.48 | +0.8% | +19.6% | +19.6% |
| FP32 32×4096×4096 | 4.99 | 4.95 | 4.95 | 4.99 | 5.04 | -0.9% | -0.9% | 0.0% |
| TF32 32×4096×4096 | 5.46 | 5.74 | 6.36 | 5.46 | 5.46 | +5.1% | +16.4% | 0.0% |
| FP16 32×4096×4096 | 9.99 | 11.65 | 11.65 | 9.99 | 10.28 | +16.7% | +16.7% | 0.0% |
| BF16 32×4096×4096 | 9.99 | 11.78 | 11.78 | 9.99 | 10.08 | +18.0% | +18.0% | 0.0% |
| INT8 32×4096×4096 | 5.12 | 5.14 | 13.65 | 13.46 | 5.19 | +0.5% | +166.9% | +163.1% |
| FP32 2048×2048×2048 | 11.88 | 11.45 | 11.45 | 14.41 | 11.36 | -3.6% | -3.6% | +21.3% |
| TF32 2048×2048×2048 | 19.00 | 35.88 | 35.88 | 19.00 | 18.94 | +88.8% | +88.8% | 0.0% |
| FP16 2048×2048×2048 | 38.24 | 65.28 | 65.28 | 38.24 | 37.96 | +70.7% | +70.7% | 0.0% |
| BF16 2048×2048×2048 | 38.22 | 65.79 | 65.79 | 38.22 | 38.30 | +72.2% | +72.2% | 0.0% |
| INT8 2048×2048×2048 | 37.71 | 37.37 | 37.37 | 37.71 | 37.71 | -0.9% | -0.9% | 0.0% |
| FP32 1×4096×4096 | 0.20 | 0.21 | 0.21 | 0.20 | 0.20 | +2.0% | +2.0% | 0.0% |
| TF32 1×4096×4096 | 0.21 | 0.20 | 0.20 | 0.21 | 0.20 | -0.2% | -0.2% | 0.0% |
| FP16 1×4096×4096 | 0.32 | 0.39 | 0.39 | 0.39 | 0.32 | +18.8% | +18.8% | +18.8% |
| BF16 1×4096×4096 | 0.32 | 0.39 | 0.39 | 0.39 | 0.32 | +18.8% | +18.8% | +19.2% |
| INT8 1×4096×4096 | 0.66 | 0.66 | 0.66 | 0.66 | 0.66 | 0.0% | 0.0% | 0.0% |

The strongest verified external unlock improvement at 2048³ was FP16 +70.7%, BF16 +72.2%, TF32 +88.8%. For the specific INT8 32×4096×4096 shape, R2 produced +163.1% without unlock and +166.9% with unlock by choosing a more suitable algorithm. FP32 D at 2048³ was variable across runs and is not a robust generalized gain. Large square INT8, memory bandwidth, and strict FP32 did not gain consistently from unlock.

## Short sustained windows (PyTorch 4096³ and 256 MiB copy)

Two-second windows, NVIDIA telemetry sampled approximately every 100 ms. A measured after rollback; B measured with unlock. Power is GPU-reported, not total system power; energy per unit of work is estimated from sampled mean GPU power. D2D copy counts both read and write traffic. These short windows are not a long-duration stability test.

| Test | A-after | B | Throughput change | A W | B W | Estimated energy/work change |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 8.64 TFLOP/s | 7.24 | −16.2% | 112.09 | 123.57 | +31.5% |
| TF32 | 15.91 TFLOP/s | 20.21 | +27.0% | 120.15 | 102.79 | −32.7% |
| FP16 | 30.55 TFLOP/s | 36.46 | +19.4% | 112.14 | 94.38 | −29.5% |
| BF16 | 29.76 TFLOP/s | 38.02 | +27.7% | 105.78 | 92.26 | −31.7% |
| COPY | 391.14 GB/s | 389.13 | −0.5% | 114.44 | 97.64 | −14.2% |

Maximum temperature in these windows was 80°C. GPU clocks and thermal conditions varied. The short sustained gains were smaller than the short GEMM peak gains, and strict FP32 regressed in this run. Sampled relative L2 error against FP64 was equal between the two states for each precision. D2D copy was exact.

## Trained local neural network forward block

A complete forward pass of a trained recurrent language-model block (embedding, GRU, classification heads), using existing learned weights and real input texts. This is a block benchmark, not a universal model or text-generation benchmark. CUDA graph replay included copying changed GPU inputs into fixed buffers. Two repeated three-second windows for each mode, with different inputs, matched outputs bitwise across all checked cases.

| Batch | A samples/s | B | C | D | A-after | D-after |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,032 | 1,239 | 7,513 | 7,437 | 1,242 | 7,491 |
| 32 | 31,946 | 34,858 | 137,558 | 142,077 | 36,480 | 141,249 |

A stable incremental unlock gain was not demonstrated for this block: B was comparable to A-after, and C/D differed around +1% (batch 1) and −3.2% (batch 32). R2 without unlock reached 7.21× and 4.45× relative to original A, and 6.03× and 3.87× relative to A-after. Peak temperature was 80°C. Batch-32 mean GPU power: A 61.50 W, B 66.98 W, C 95.05 W, D 95.37 W. Average power increased when replaying more work; energy per processed sample decreased. End-to-end application acceleration depends on the fraction of time spent in the measured block.

## Training observations in a separate local model

An application-specific adaptation of packed CUDA operations and graph capture was tested on a complete trainable semantic GRU module, using identical starting weights, loss, optimizer, data and precision. This is a separate local neural-model experiment; the model-specific adapter, data, and trained weights are not part of this general-purpose installer.

| Workload | Measured throughput improvement |
|---|---:|
| FP32, 96 fixed-shape training steps, steady state | +201% |
| BF16, 96 fixed-shape training steps, steady state | +174% |
| BF16, variable batch of 40, 48 steps | +12% |

Loss and resulting trained weights matched bitwise in these paired runs. Fixed-shape graph capture has one-off overhead and additional memory usage; variable shapes used a packed eager path. These figures are application-specific, not an assurance of a similar gain for arbitrary networks.

## Rollback and installer verification

A full shutdown followed by USB removal restored FP16 from 65.28 to 37.96 TFLOP/s (original 38.24), BF16 from 65.79 to 38.30 (original 38.22), and TF32 from 35.88 to 18.94 (original 19.00). The stock driver and VBIOS were unchanged. MUX Ultimate was retained for matching the post-rollback comparison. R2 itself is process-local; close the application or use the ordinary backend to return to stock software behavior.

The portable installer was tested by installing into a separate new local directory and running the included benchmark; 20 of 20 checks passed. No borrowed firmware, EFI loader, device-specific payload, NVIDIA driver, private neural model, or training data is included in the distributable package. Results on other computers require testing.

