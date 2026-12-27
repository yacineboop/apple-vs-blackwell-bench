# apple-vs-blackwell-bench

Reproducible LLM inference, GEMM roofline, memory-bandwidth utilization, and matched-boundary power and energy-per-token benchmarks comparing Apple Silicon unified memory (`M4 Max`, `M5 Pro` MLX Metal) and NVIDIA Blackwell discrete GDDR7 (`RTX 5080`, `RTX 5090` CUDA `sm_120`) across `98.3M GPT`, `Qwen3-1.7B`, `Qwen3-8B`, and `Qwen3-32B`.

## Methodology and Matched-Boundary Power Accounting

1. Identical Workloads and Architectures (`apple_benchmark.py` and `cuda_benchmark.py`):
   - Prefill (`B = 1 x 512`): Evaluates last-token logits (`lm_head` at `M = 1`, accounted explicitly in `qwen3_flops`) and populates the KV cache. CUDA `sm_120` runs 5th-generation Tensor Core block-scaled GEMMs (`cuBLASLt F.scaled_mm` `BlockWise1x32` for `MXFP8`, Triton `tl.dot_scaled` for `MXFP4`, and `cuBLASLt` `[BlockWise1x16, TensorWise]` for two-stage `NVFP4`). Apple Silicon runs MLX Metal / `Apple10` `qmm_nax` with [mlx-nvfp4](https://github.com/yacineboop/mlx-nvfp4) and [mlx-fast-kernels](https://github.com/yacineboop/mlx-fast-kernels).
   - Autoregressive Decode (`B = 1`, `128` prompt + `64` generated tokens): CUDA replays a `torch.cuda.CUDAGraph` with fused Split-K Triton QMV and GQA Flash-Decode; Apple Silicon runs async-pipelined `mlx-lm` and `mlx-nvfp4` decode.
   - Fine-Tuning: Full-parameter STE AdamW (`B = 4 x 128`) on `98.3M` and `Qwen3-1.7B`; `r = 16` QLoRA AdamW (`B = 2 x 128`, `43,955,200` trainable parameters) on `Qwen3-8B`; and `r = 32` QLoRA (`B = 1 x 128`, `269,112,320` trainable parameters) on `Qwen3-32B`.
2. Matched-Boundary Energy Comparisons (`IOReport` + `AppleSMC` vs `NVML`):
   - NVIDIA `NVML` (`nvmlDeviceGetTotalEnergyConsumption` + `20 ms` `PowerUsage`) measures the discrete PCIe GPU board (GPU die + GDDR7 DRAM + memory controller + board VRMs and cooling).
   - macOS `IOReport` `AGX GPU Energy` (`nJ`) measures the GPU core block only (`352-376 mJ/tok` in 4-bit decode), excluding LPDDR5X DRAM, memory fabric, SoC uncore, and board VRMs.
   - Cross-platform energy ratios compare matched subsystem, package, and board boundaries rather than dividing `AGX` GPU-only energy into `NVML` whole-board energy:
     - Apple `GPU + DRAM` (`AGX GPU Energy` + `PMGR DRAM` / `AppleSMC PMVC` LPDDR5X rail)
     - Apple `SoC Package` (`IOReport` combined SoC rails / `AppleSMC PHPS` or `PHPC`)
     - Apple `Full System Board` (`AppleSMC PSTR` whole Mac mini or MacBook Pro board)
     - NVIDIA `Discrete GPU Board` (`NVML` whole PCIe card, excluding host CPU, motherboard, and system RAM)

## Results

### 1. Matched-Boundary `Qwen3-8B` 4-Bit (`MXFP4` and `Two-Stage NVFP4`) `B = 1` Decode Energy

| Device and Memory | Format | Decode (`tok/s`) | `% Peak DRAM BW` (`tok/s` per `100 GB/s`) | `GPU + DRAM` (`mJ/tok`) | `SoC Package` (`mJ/tok`) | `Full System` / `NVML GPU Board` (`mJ/tok`) |
|---|---|---:|---:|---:|---:|---:|
| Apple M5 Pro (`16c Apple10`, `307.2 GB/s`) | `MXFP4` | `58.3` | `82.6%` (`18.99`) | `515.6` (`30.1 W`) | `997.1` (`58.1 W`) | `1,381.8` (`80.6 W` Mac mini board) |
| Apple M5 Pro (`16c Apple10`, `307.2 GB/s`) | `2-Stage NVFP4` | `57.3` | `85.9%` (`18.65`) | `524.3` (`30.0 W`) | `944.3` (`54.1 W`) | `1,393.2` (`79.8 W` Mac mini board) |
| Apple M4 Max (`40c Apple9`, `546.0 GB/s`) | `MXFP4` | `96.2` | `76.6%` (`17.61`) | `729.7` (`70.2 W`) | `888.4` (`85.5 W`) | `1,363.4` (`131.2 W` MBP board) |
| Apple M4 Max (`40c Apple9`, `546.0 GB/s`) | `2-Stage NVFP4` | `90.5` | `76.4%` (`16.58`) | `719.4` (`65.1 W`) | `927.0` (`83.9 W`) | `1,452.3` (`131.4 W` MBP board) |
| NVIDIA RTX 5080 (`84 SMs`, `960.0 GB/s`) | `MXFP4` | `135.1` | `61.2%` (`14.07`) | - | - | `1,856.3` (`250.7 W` NVML GPU board) |
| NVIDIA RTX 5080 (`84 SMs`, `960.0 GB/s`) | `2-Stage NVFP4` | `124.5` | `59.8%` (`12.97`) | - | - | `1,984.2` (`247.1 W` NVML GPU board) |
| NVIDIA RTX 5090 (`170 SMs`, `1,792.0 GB/s`) | `MXFP4` | `194.1` | `47.1%` (`10.83`) | - | - | `2,394.2` (`464.7 W` NVML GPU board) |
| NVIDIA RTX 5090 (`170 SMs`, `1,792.0 GB/s`) | `2-Stage NVFP4` | `181.5` | `46.7%` (`10.13`) | - | - | `2,531.2` (`459.3 W` NVML GPU board) |

Across `SoC Package` (`888-997 mJ/tok`) and `Full System Board` (`1,363-1,452 mJ/tok`, including the Mac CPU, SSD, and motherboard), Apple Silicon uses `1.34x-2.73x` lower energy per decoded token than the discrete `RTX 5080` and `RTX 5090` PCIe GPU boards (`1,856-2,531 mJ/tok`), and `2.54x-3.78x` lower vs `RTX 5080` (`3.28x-4.83x` vs `RTX 5090`) at the `GPU + DRAM` subsystem scope (`516-730 mJ/tok`).

### 2. 4-Device `Qwen3-8B` Roofline, Prefill, and QLoRA Summary

| Device (`STREAM Copy / Peak BW`) | Format | Prefill `B1x512` (`tok/s` / `TFLOPS`) | `% Dense FP32-Acc Peak` | `Kernel->Model Eff.` | Prefill Energy (`mJ/tok` Matched Scope) | 8B `r=16` QLoRA (`tok/s` and `mJ/tok`) |
|---|---|---:|---:|---:|---:|---:|
| M5 Pro (`260.2 / 307.2 GB/s`) | `FP16` | `1,369.4` (`19.03`) | `71.7%` | `82.3%` | `18.6` GPU+DRAM / `34.3` SoC / `51.8` Brd | - |
| M5 Pro (`260.2 / 307.2 GB/s`) | `MXFP8` | `1,255.5` (`17.44`) | `65.7%` | `76.4%` | `21.2` GPU+DRAM / `39.0` SoC / `54.1` Brd | `258.1` (`221.4` SoC) |
| M5 Pro (`260.2 / 307.2 GB/s`) | `MXFP4` | `1,434.1` (`19.93`) | `75.1%` | `85.4%` | `23.6` GPU+DRAM / `38.5` SoC / `50.5` Brd | `264.2` (`171.4` SoC) |
| M5 Pro (`260.2 / 307.2 GB/s`) | `2-Stage NVFP4` | `1,180.2` (`16.40`) | `61.8%` | `87.6%` | `21.6` GPU+DRAM / `39.8` SoC / `56.1` Brd | `257.6` (`210.8` SoC) |
| M4 Max (`411.0 / 546.0 GB/s`) | `FP16` | `913.2` (`12.69`) | `78.5%` | `87.0%` | `71.9` GPU+DRAM / `76.5` SoC / `150.7` Brd | - |
| M4 Max (`411.0 / 546.0 GB/s`) | `MXFP8` | `699.9` (`9.72`) | `60.2%` | `79.3%` | `79.2` GPU+DRAM / `82.8` SoC / `155.0` Brd | `363.2` (`238.7` SoC) |
| M4 Max (`411.0 / 546.0 GB/s`) | `MXFP4` | `862.2` (`11.98`) | `74.1%` | `91.6%` | `86.8` GPU+DRAM / `90.7` SoC / `162.9` Brd | `384.0` (`222.1` SoC) |
| M4 Max (`411.0 / 546.0 GB/s`) | `2-Stage NVFP4` | `882.1` (`12.26`) | `75.8%` | `95.6%` | `85.2` GPU+DRAM / `96.0` SoC / `174.7` Brd | `374.6` (`223.6` SoC) |
| RTX 5080 (`810.8 / 960.0 GB/s`) | `FP16` | `OOM` (`>15.89 GiB`) | - | - | - | - |
| RTX 5080 (`810.8 / 960.0 GB/s`) | `MXFP8` | `8,679.1` (`120.59`) | `26.8%` | `37.2%` | `29.1` NVML GPU Brd | `1,345.7` (`125.5` NVML Brd) |
| RTX 5080 (`810.8 / 960.0 GB/s`) | `MXFP4` | `9,866.5` (`137.08`) | `15.2%` | `30.9%` | `25.0` NVML GPU Brd | `1,513.7` (`112.5` NVML Brd) |
| RTX 5080 (`810.8 / 960.0 GB/s`) | `2-Stage NVFP4` | `9,674.5` (`134.42`) | `14.9%` | `30.1%` | `25.2` NVML GPU Brd | `1,314.9` (`119.8` NVML Brd) |
| RTX 5090 (`1501.5 / 1792.0 GB/s`) | `FP16` | `8,640.7` (`120.05`) | `57.3%` | `56.3%` | `63.0` NVML GPU Brd | - |
| RTX 5090 (`1501.5 / 1792.0 GB/s`) | `MXFP8` | `13,689.3` (`190.20`) | `22.7%` | `33.3%` | `36.0` NVML GPU Brd | `1,524.6` (`158.6` NVML Brd) |
| RTX 5090 (`1501.5 / 1792.0 GB/s`) | `MXFP4` | `14,914.1` (`207.22`) | `12.4%` | `28.5%` | `29.3` NVML GPU Brd | `1,626.7` (`146.5` NVML Brd) |
| RTX 5090 (`1501.5 / 1792.0 GB/s`) | `2-Stage NVFP4` | `10,230.6` (`142.14`) | `8.5%` | `18.5%` | `30.6` NVML GPU Brd | `1,373.3` (`167.3` NVML Brd) |

NVIDIA Blackwell 5th-generation Tensor Cores (`RTX 5080` and `RTX 5090`) deliver `3.4x-16.5x` higher compute-bound prefill and QLoRA throughput than Apple Silicon, while `16`-core `Apple10` `M5 Pro` (`qmm_nax` Neural Accelerators) achieves `1.37x-1.64x` higher prefill throughput than `40`-core `M4 Max` at `21.3-31.7 W` GPU (`47.0-55.2 W` SoC).

### 3. `> 32 GiB` Unified-Memory Capacity Tests (`Qwen3-32B`, `32.76B` Params)

| Capacity Tier | Apple M5 Pro (`48 GiB` Unified) | Apple M4 Max (`64 GiB` Unified) | RTX 5080 (`15.89 GiB` GDDR7) | RTX 5090 (`31.82 GiB` GDDR7) |
|---|---|---|---|---|
| Tier 1: `Qwen3-32B` 4-Bit (`16.21 GiB` weights) | `PASS` - `346.9` prefill / `15.5 tok/s` decode | `PASS` - `163.8` prefill / `24.0 tok/s` decode | `OOM` (`>15.89 GiB`) | `PASS` - `4,830.8` prefill / `60.7 tok/s` decode |
| Tier 2a: `34.000 GiB` Active GPU Working Set | `PASS` (`0` swapouts) | `PASS` (`0` swapouts) | `OOM` at `15.0 GiB` | `OOM` at `30.0 GiB` |
| Tier 2b: `Qwen3-32B` 8-Bit (`31.47 GiB` weights, `33.12 GiB` peak) | Fits `37.44 GiB` Metal WS | `PASS` - `155.2` prefill / `12.4 tok/s` decode (`0` swapouts) | `OOM` | `OOM` (`>31.82 GiB`) |
| Tier 3: `Qwen3-32B` 8-Bit `r=32` QLoRA (`34.47 GiB` static, `38.67 GiB` peak) | `64 GiB` tier | `PASS` - `62.1 tok/s` fwd+bwd+AdamW (`loss 12.96 -> 0.02`) | `OOM` | `OOM` (`34.47 GiB > 31.82 GiB`) |

## Installation and Reproduction

```bash
pip install git+https://github.com/yacineboop/apple-vs-blackwell-bench.git
```

Measured JSON artifacts in [`results/`](results/):

- [`results/fair-roofline-power-comparison.json`](results/fair-roofline-power-comparison.json) - 4-device roofline, FLOP accounting, matched-boundary energy summary, and `Qwen3-32B` capacity results.
- [`results/cuda-blackwell-measured.json`](results/cuda-blackwell-measured.json) - `RTX 5080` and `RTX 5090` raw sweeps.
- [`results/m5pro-measured.json`](results/m5pro-measured.json) - Apple `M5 Pro` (`Apple10`) raw sweeps.

Run accounting and telemetry unit tests:

```bash
python -m unittest -v tests/test_bench_accounting.py
```

Run live benchmarks on Apple Silicon (`mlx`, `mlx-lm`, `mlx-nvfp4`, `mlx-fast-kernels`):

```bash
/usr/sbin/taskpolicy -a python apple_benchmark.py --mode run-apple --overwrite --output results/local-apple.json
python apple_benchmark.py --mode print-flops
```

Run live benchmarks on NVIDIA Blackwell CUDA (`torch>=2.6`, `triton>=3.2`, CUDA `sm_120`):

```bash
python cuda_benchmark.py --gpus 0 1 --model all --output results/local-cuda.json
```

## Related Repositories

- [mlx-nvfp4](https://github.com/yacineboop/mlx-nvfp4) - Blackwell two-stage `NVFP4` quantization, custom Metal kernels, `NVFP4Linear` / `NVFP4Embedding` / `LoRA` / `STE` layers, and `ModelOpt` / `vLLM` `.safetensors` checkpoint loading for Apple Silicon MLX.
- [mlx-fast-kernels](https://github.com/yacineboop/mlx-fast-kernels) - Fast Metal quantization (`mxfp8`, `mxfp4`, `nvfp4`), 4-byte alignment and norm-dtype utilities, `fused_qk_norm_rope`, and single-pass `STELinear` for Apple Silicon MLX.

## License

MIT - see [LICENSE](LICENSE).
