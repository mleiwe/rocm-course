# ROCm Course

A course on AMD ROCm (Radeon Open Compute) — open-source GPU computing for AMD hardware.

Notes generated from the official slide deck ([Slides---ROCm-Certified-Associate.pdf](./Slides---ROCm-Certified-Associate.pdf)) — *ROCm Certification Level 1: An Introduction to AMD GPUs and ROCm for AI and HPC*.

## Modules

| # | Module | Notes | Slides |
|---|--------|-------|--------|
| 1 | GPUs, ROCm, and HIP | [module-1-gpus-rocm-and-hip.md](./module-1-gpus-rocm-and-hip.md) | 7–23 |
| 2 | AMD Instinct Architecture | [module-2-amd-instinct-architecture.md](./module-2-amd-instinct-architecture.md) | 24–40 |
| 3 | ROCm Libraries and AI Frameworks | [module-3-rocm-libraries-and-ai-frameworks.md](./module-3-rocm-libraries-and-ai-frameworks.md) | 41–62 |
| 4 | HIP Programming and Porting from CUDA to HIP | [module-4-hip-programming-and-porting-from-cuda-to-hip.md](./module-4-hip-programming-and-porting-from-cuda-to-hip.md) | 63–100 |
| 5 | Profiling and Performance Optimizations | [module-5-profiling-and-performance-optimizations.md](./module-5-profiling-and-performance-optimizations.md) | 101–125 |

## Course agenda

- **Module 1 — GPUs, ROCm, and HIP**: what a GPU is and why GPUs dominate AI/HPC; the AMD ROCm stack (ecosystem architecture, releases, compatibility); HIP (not emulation, maps to CUDA); ROCm tools (`amd-smi`, `rocminfo`, `hipcc`, `rocprofv3`).
- **Module 2 — AMD Instinct Architecture**: the Instinct lineage, the MI300 package down to one Compute Unit, the on-chip memory hierarchy; how code maps to the chip (grid → block → wavefront → SIMD); CDNA vs RDNA.
- **Module 3 — ROCm Libraries and AI Frameworks**: pre-tuned building blocks (GEMM, convolutions, FFTs, solvers, RNG, sparse, parallel primitives) plus Triton for custom kernels; the standard PyTorch workflow and `torch.compile()`; multi-GPU/multi-node training with RCCL and inference with PyTorch and vLLM.
- **Module 4 — HIP Programming and Porting from CUDA to HIP**: HIP concepts, thread hierarchy, host-device programming; vector addition example, error checking, timing; HIPIFY translation tools.
- **Module 5 — Profiling and Performance Optimizations**: roofline analysis and rocprofv3; memory access optimization (coalescing, LDS tiling); block-size tuning; reduced-precision evaluation (FP16/BF16).
