# Module 1: GPUs, ROCm, and HIP

> *An Introduction to AMD GPUs and ROCm for AI and HPC — ROCm Certification Level 1*
> Slides 7–23

## Objectives

| Topic | What you will learn |
|---|---|
| **GPU Introduction** | What a GPU is and why GPUs dominate AI/HPC. Where AMD sits in the compute landscape and which workloads benefit the most. |
| **AMD ROCm Stack** | Ecosystem architecture, releases, and compatibility. Map an AMD ROCm version to GPU, LLVM target, and supported OS. |
| **HIP** | What HIP is (not emulation) and how it maps to CUDA. One source compiles for AMD or NVIDIA; hipify ports CUDA to HIP. |
| **ROCm Tools** | `amd-smi`, `rocminfo`, `hipcc`, `rocprofv3` — the daily workflow. Commands cover monitor, query, compile, profile. |

## 1. GPU Introduction

### What Is a GPU?

**GPU = Graphics Processing Unit** — originally built to shade millions of pixels in parallel. This course focuses on **data-center GPUs (AMD Instinct)** — purpose-built for AI and HPC.

The slide presents a definition callout and a three-row vertical timeline, then two callout cards:

```mermaid
flowchart TD
    G["~2004 — Born from graphics<br/>each pixel's color computed independently → a naturally parallel workload"]
    G --> GPGPU["~2012 — GPGPU<br/>researchers adapt the parallel engine for general compute<br/>deep learning exploits GPUs for 10–100× faster training"]
    GPGPU --> T["Today<br/>essentially all AI training and most HPC runs on GPUs"]
```

*(Timeline reads top-to-bottom chronologically; the bottom banner states the course focus: data-center GPUs, AMD Instinct.)*

- **Born from graphics** (~2004): each pixel's color computed independently → a naturally parallel workload.
- **GPGPU** (~2012): researchers adapt the parallel engine for general compute; deep learning exploits GPUs for 10–100× faster training.
- **Today**: essentially all AI training and most HPC runs on GPUs.

> **Key insight:** GPUs aren't fast just because of parallelism. They **hide memory latency** by keeping thousands of threads in flight simultaneously.
>
> **The result:** 10–100× more compute per dollar and per watt than CPUs for data-parallel workloads — the economic driver behind every cloud GPU instance.

### CPU vs GPU — The Fundamental Tradeoff

*Same silicon area, two different design philosophies. One optimizes latency, the other throughput.*

| | CPU — latency optimized | GPU — throughput optimized |
|---|---|---|
| Cores | Few powerful cores: 8–128 cores, large caches (MBs per core) | Thousands of simple ALUs, small caches, massive memory bandwidth |
| Execution | Branch prediction, out-of-order execution — built to chase one thread as fast as possible | No branch prediction, in-order — designed for parallel throughput, not latency |
| Good at | Serial, branchy, irregular code | Data-parallel SIMT workloads — one instruction, many threads |
| Example | EPYC 9754 ~18–25 TFLOPS BF16 | MI300X ~1300 TFLOPS FP16/BF16 |

*(CPU BF16 estimate: 128 cores × frequency × ~64 BF16 FLOP/cycle/core; base 2.25 GHz, boost 3.1 GHz.)*

### Why GPUs for AI and HPC?

Both workloads expose massive parallel numerical work:

- **AI training & inference** — neural networks use matrix, convolution, attention, reduction, and element-wise operations. Many calculations run independently, or with limited coordination, across large datasets. Training repeats this work at scale; inference applies the trained model to many inputs or requests.
- **High-performance computing** — weather simulation, molecular dynamics, CFD, genomics. Huge grids or particle systems where many updates can be computed independently; simulations apply similar numerical operations across many points, particles, and time steps.

**Common thread:** GPUs convert massive parallelism into practical performance.

## 2. The AMD ROCm Software Stack

### What Is AMD ROCm?

AMD's **open software stack for GPU computing**. The slide frames it as an equation: **AMD ROCm Software Stack** (runtime, compilers, libraries, tools) **+ AMD GPU** (Instinct / Radeon) **= Accelerated Compute** (AI, HPC, GPU applications).

```mermaid
flowchart LR
    R["AMD ROCm Software Stack<br/>runtime · compilers · libraries · tools"] --> A["Accelerated Compute<br/>AI · HPC · GPU applications"]
    G["AMD GPU<br/>Instinct / Radeon"] --> A
```

Three differentiators, one per column:

- **Open software stack** — core ROCm components are published openly; inspect, build, debug, and contribute.
- **CUDA source portability** — HIP provides a CUDA-like C++ programming model; hipify helps migrate existing CUDA source code to HIP.
- **Deployed at scale** — used across hyperscale AI, public cloud, and exascale HPC. Examples: Azure MI300X, OCI MI355X, El Capitan (MI300A) and Frontier (MI250X) supercomputers.

### AMD ROCm Ecosystem

A layered stack from applications to AMD GPUs — six horizontal bands, top = applications, bottom = hardware (the ROCm band is outlined as the focal point):

| Layer | Contents |
|---|---|
| **AI & HPC applications** | (full-width bar) |
| **AI ecosystem** | Hugging Face, PyTorch, JAX, TensorFlow, ONNX, Triton, DeepSpeed, vLLM / SGLang |
| **AMD ROCm** *(focal layer)* | Libraries (Math, ML, CV) · Libraries (Comms, Primitives) · Tools · Compilers · Runtimes |
| **System** | AMD GPU Driver |
| **Supported OS** | Ubuntu, Debian, RHEL, Oracle Linux, Rocky Linux, SLES, Windows (limited support) |
| **Hardware** | AMD Instinct \| AMD Radeon |

*(Source: AMD ROCm 7.2.4 documentation.)*

```mermaid
flowchart TD
    A["AI & HPC applications"] --> B["AI ecosystem<br/>Hugging Face · PyTorch · JAX · TensorFlow · ONNX · Triton · DeepSpeed · vLLM / SGLang"]
    B --> C["AMD ROCm (focal layer)<br/>Libraries (Math, ML, CV) · Libraries (Comms, Primitives) · Tools · Compilers · Runtimes"]
    C --> D["System<br/>AMD GPU Driver"]
    D --> E["Supported OS<br/>Ubuntu · Debian · RHEL · Oracle Linux · Rocky Linux · SLES · Windows (limited support)"]
    E --> F["Hardware<br/>AMD Instinct · AMD Radeon"]
```

### Releases & Compatibility

Which AMD GPUs map to which architecture and LLVM target:

| Product | Architecture | LLVM Target |
|---|---|---|
| Instinct MI355X · MI350X · MI350P | CDNA 4 | gfx950 |
| Instinct MI325X · MI300X · MI300A | CDNA 3 | gfx942 |
| Instinct MI250X · MI250 · MI210 | CDNA 2 | gfx90a |
| Instinct MI100 | CDNA 1 | gfx908 |
| Radeon RX 9070/9060 · AI PRO R9700 | RDNA 4 | gfx1200/1201 |
| Radeon RX 7900/7800/7700 · PRO W7900/W7800 | RDNA 3 | gfx1100/1101 |

*(Source: ROCm 7.2.4 compatibility matrix.)*

> For a given GPU family, the hardware target is fixed; ROCm support is release-specific. For MI300X, target `gfx942` at compile time or use `--offload-arch=gfx942` for lower-level build flows.

## 3. HIP — Your Programming Model

**HIP = Heterogeneous-compute Interface for Portability.** Maintain a single source code base that can be compiled for AMD or NVIDIA GPUs.

The compile-flow diagram: `my_kernel.hip` (your HIP source code) → **hipcc** → branches to two targets — **AMD GPU** (compiles via amdclang++ → AMD ISA) and **NVIDIA GPU** (compiles via nvcc → NVIDIA PTX). One hipcc invocation dispatches to a vendor-specific backend compile.

```mermaid
flowchart LR
    S["my_kernel.hip<br/>(your HIP source code)"] --> H["hipcc"]
    H -->|"AMD GPU"| A["amdclang++ → AMD ISA"]
    H -->|"NVIDIA GPU"| N["nvcc → NVIDIA PTX"]
```

- **Same source** — the same `.hip` file compiles on either platform: no `#ifdefs`, no per-vendor branches.
- **CUDA-like syntax** — `__global__`, `<<<grid,block>>>`, `threadIdx`, `blockIdx` — all the familiar CUDA primitives.
- **CUDA porting path** — run HIPIFY tools to translate standard CUDA API to HIP.

### HIP vs CUDA — Side by Side

Code fragment of the vector-add kernel in HIP and CUDA — only the API prefix differs:

```cpp
// HIP (AMD)
#include <hip/hip_runtime.h>
__global__ void add(float* a, float* b, float* c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) c[i] = a[i] + b[i];
}
int main() {
  float *a, *b, *c;
  hipMalloc(&a, N * sizeof(float));
  hipMalloc(&b, N * sizeof(float));
  hipMalloc(&c, N * sizeof(float));
  hipMemcpy(a, h_a, N * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(b, h_b, N * sizeof(float), hipMemcpyHostToDevice);
  add<<<blocks, threads>>>(a, b, c);
  hipMemcpy(h_c, c, N * sizeof(float), hipMemcpyDeviceToHost);
}
```

```cpp
// CUDA (NVIDIA) — identical except for the API prefix
#include <cuda_runtime.h>
__global__ void add(float* a, float* b, float* c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) c[i] = a[i] + b[i];
}
int main() {
  float *a, *b, *c;
  cudaMalloc(&a, N * sizeof(float));
  cudaMalloc(&b, N * sizeof(float));
  cudaMalloc(&c, N * sizeof(float));
  cudaMemcpy(a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);
  add<<<blocks, threads>>>(a, b, c);
  cudaMemcpy(h_c, c, N * sizeof(float), cudaMemcpyDeviceToHost);
}
```

The kernel body is **identical** — only the API prefix differs. `hipify-perl` (ships with AMD ROCm) renames CUDA APIs automatically.

## 4. ROCm Tools

Four command-line tools cover the full AMD ROCm development loop — from "is the GPU alive?" to "why is this kernel slow?":

| Tool | What it does | When you use it |
|---|---|---|
| `amd-smi` | GPU dashboard: temp, clocks, memory, power, utilization | Quick health check — is it busy? overheating? |
| `rocminfo` | Lists GPUs and CPUs: name, CU count, ISA, wavefront, clocks | First thing after install — does ROCm see the GPU? |
| `hipcc` | HIP compiler — auto-detects GPU, emits native code | Every compile: `hipcc -O3 -o out in.hip` |
| `rocprofv3` | Kernel times, HW counters, occupancy metrics | Profiling: `rocprofv3 --stats --kernel-trace -- ./app` |

## Summary

| Topic | Key takeaway |
|---|---|
| **GPU Introduction** | GPUs are massively parallel, throughput-optimized hardware. On data-parallel workloads they can deliver order-of-magnitude speedups over CPUs — and far more compute per dollar and per watt. |
| **AMD ROCm Stack** | AMD's open-source software stack: a collection of drivers, development tools, and APIs used for programming and running on AMD GPUs. |
| **HIP** | AMD's C++ runtime API and kernel language that allows developers to create portable source code that can be compiled for AMD or NVIDIA GPUs. |
| **ROCm Tools** | Tools included in the ROCm stack for monitoring and querying GPU, compiling HIP code, and understanding performance. |

**→ Next: Module 2 — AMD Instinct Architecture**
