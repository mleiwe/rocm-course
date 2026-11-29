# Module 2: AMD Instinct Architecture

> *An Introduction to AMD GPUs and ROCm for AI and HPC — ROCm Certification Level 1*
> Slides 24–40

## Objectives

| Topic | What you will learn |
|---|---|
| **AMD Instinct** | The Instinct lineage, the MI300 package down to one Compute Unit, and the on-chip memory hierarchy from registers to HBM. |
| **GPU Programming and Execution Model** | How your code maps to the chip: grid → block → wavefront → SIMD. The SIMT model, and how wavefronts hide memory latency. |
| **CDNA vs RDNA** | Two AMD GPU architectures — one for data-center compute, one for professional and consumer compute and graphics. Same HIP source compiles for both. |

## 1. The GPU — Family, Package, CU

Topics: AMD Instinct lineage · MI300 anatomy (package to Compute Unit) · the SIMD unit (the CU's vector engine) · the MFMA matrix engine · memory hierarchy (registers to HBM).

### AMD Instinct Lineage

Each new CDNA generation roughly doubles peak AI throughput, expands memory and bandwidth, and evolves precision support for modern workloads:

| Generation | Year | Milestone | Key specs (flagship) |
|---|---|---|---|
| MI25/MI50 | 2017–18 | GCN — vector compute begins | — |
| MI100 | 2020 | CDNA 1 — first matrix cores | — |
| MI200 | 2021 | CDNA 2 — multi-die, strong FP64 | — |
| MI300/325 | 2023–24 | CDNA 3 — 3D chiplets, FP8 | MI300X: 192 GB HBM3, 5.3 TB/s, ~5.2 PFLOPS FP8; MI325X: 256 GB HBM3E, 6.0 TB/s |
| MI350/355 | 2025 | CDNA 4 — FP6/FP4 | 288 GB HBM3E, 8.0 TB/s, ~10 PFLOPS FP8, ~20 PFLOPS FP4 |
| MI400 family | H2 2026 | CDNA Next — HBM4, UALink, 2nm | 432 GB HBM4, 19.6 TB/s, ~20 PFLOPS FP8, ~40 PFLOPS FP4 |
| MI500 | 2027 | — | — |

*(PFLOPS listed as peak values with sparsity.)*

### MI300X — Package, XCD, Compute Unit

From the full board down to one CU's internals — three panels side by side, each zooming into the one before it (package → XCD → CU):

```mermaid
flowchart TD
    P["Full package<br/>8 XCDs + 8 HBM3 stacks + PCIe 5 + Infinity Fabric + Infinity Cache<br/>192 GB HBM3 · 256 MB Infinity Cache on the I/O dies"] -->|"zoom in"| X["One XCD (Accelerator Complex Die)<br/>38 active CUs + 4 MB L2 cache shared by the die's CUs<br/>(304 active CUs total across 8 XCDs)"]
    X -->|"zoom in"| C["One CU<br/>4 SIMDs (SIMD 0–3) × 16 ALUs + MFMA (matrix engine) + scalar unit<br/>+ LDS (64 KB) + register file + L1 (32 KB)"]
```

1. **Full package** = 8 XCDs + 8 HBM3 stacks + PCIe 5 + Infinity Fabric + Infinity Cache. The HBM stacks sandwich the XCD grid; 192 GB HBM3 · 8 stacks; 256 MB Infinity Cache on the I/O dies.
2. **One XCD** (Accelerator Complex Die) = 38 active CUs + 4 MB L2 cache shared by the die's CUs (304 active CUs total across 8 XCDs).
3. **One CU** = 4 SIMDs (SIMD 0–3) × 16 ALUs + MFMA (matrix engine) + scalar unit + LDS (64 KB) + register file + L1 (32 KB) — 64 ALUs + MFMA, the building block.

Summary formulas from the slide: Package = 8 XCDs + 8 HBM3 stacks + PCIe + Infinity Fabric + Infinity Cache; XCD = 38 CUs + L2; CU = 4 SIMDs × 16 ALUs + MFMA + LDS + L1.

### SIMD Unit — The CU's Vector Engine

- Each SIMD unit is **16 lanes wide** — one lane is one ALU, the arithmetic logic unit that does the math. The 16 lanes run the same instruction on 16 different data elements.
- One instruction per SIMD per cycle.
- **One CU = 4 SIMDs × 16 lanes = 64 ALUs.**

### MFMA — One Instruction, One Full Matrix Tile

The matrix engine computes a full multiply-accumulate tile (D = A × B + C) in a single instruction — the building block of every GEMM.

- **What it is:** fused matrix op — one instruction does a full tile MMA (e.g. `V_MFMA_F32_16x16x16_F16`: FP16 inputs, FP32 accumulate).
- **How it works:** runs on the Matrix Cores — 4 per CU, one per SIMD, sharing the vector registers.
- **Why it matters:** 70–90% of AI compute is GEMM — rocBLAS / MIOpen use MFMA automatically.
- One instruction replaces thousands of scalar FMAs — about 4,000 for a 16×16 tile. MFMA comes in several tile shapes (e.g. 16×16, 32×32).

## 2. Memory Hierarchy

Bandwidth climbs and latency drops the closer data sits to the CU. The slide shows a six-layer pyramid (narrowest/fastest at top, widest/slowest at bottom), capacities for MI300X:

```mermaid
flowchart TD
    R["Registers (VGPRs)<br/>up to 256 VGPRs/thread · ~100s of TB/s · ~0 cycles"] --> L["LDS (shared memory)<br/>64 KB per CU · ~10s of TB/s · ~tens of cycles"]
    L --> L1["L1 cache<br/>32 KB per CU · ~10s of TB/s · ~tens of cycles"]
    L1 --> L2["L2 cache<br/>4 MB per XCD (32 MB total) · ~34 TB/s · ~hundreds of cycles"]
    L2 --> IC["Infinity Cache<br/>256 MB · ~17 TB/s · ~hundreds of cycles (> L2)"]
    IC --> HBM["HBM (global memory)<br/>192 GB · ~5.3 TB/s · ~hundreds of cycles (slowest)"]
```

| Level | Capacity | Bandwidth | Latency |
|---|---|---|---|
| Registers (VGPRs) | Up to 256 VGPRs/thread | ~100s of TB/s | ~0 cycles |
| LDS (shared memory) | 64 KB per CU | ~10s of TB/s | ~tens of cycles |
| L1 cache | 32 KB per CU | ~10s of TB/s | ~tens of cycles |
| L2 cache | 4 MB per XCD (32 MB total) | ~34 TB/s | ~hundreds of cycles |
| Infinity Cache | 256 MB | ~17 TB/s | ~hundreds of cycles (> L2) |
| HBM (global memory) | 192 GB | ~5.3 TB/s | ~hundreds of cycles (slowest) |

*(L2 / Infinity Cache / HBM bandwidths are AMD specs; register / LDS / L1 bandwidths and latencies are rough estimates, not measured. FAST at the top, SLOW at the bottom.)*

**Why it matters — the bandwidth and latency gap:** on-chip memory delivers far more bandwidth and far lower latency than HBM — roughly 10× or more, registers to HBM. If a thread's data isn't on-chip it must reach out to global HBM, which is far slower.

**Rules of thumb:**

- **VGPRs > LDS > L1 > L2 > Infinity Cache > HBM** — keep hot data as close to the CU as possible.
- **Reuse > re-fetch:** if a kernel reuses data, hold values in registers through tiling, stage shared data in LDS, or let the caches catch the rest, rather than re-fetching from HBM.

## 3. GPU Programming and Execution Model

### GPU Kernels and SPMD

- **Kernel:** a function written to execute on the GPU. When the host program launches the kernel, it creates thousands of threads that process different data in parallel.
- **SPMD** (Single Program, Multiple Data): the same kernel runs across many threads at once, each on its own data — the model you write in.
- Example: vector addition — the element-wise sum of two arrays. Each thread executes the addition on a different element: thread *i* → `c[i] = a[i] + b[i]`. The thread's index picks the data: `i = blockIdx.x * blockDim.x + threadIdx.x`.

### Thread Hierarchy — Mapping Threads to the Chip

The slide shows four panels in a zoom-in chain — grid → block → wavefront → SIMD:

```mermaid
flowchart TD
    G["GRID<br/>array of blocks"] --> B["BLOCK<br/>up to 1024 threads"]
    B --> W["WAVEFRONT<br/>64 threads executed in lockstep on the hardware"]
    W --> S["SIMD<br/>16 lanes · 16 lanes per cycle → 64 threads over 4 cycles"]
```

- **GRID** — array of blocks.
- **BLOCK** — up to 1024 threads.
- **WAVEFRONT** — 64 threads executed in lockstep on the hardware.
- **SIMD** — 16 lanes; 16 lanes per cycle → 64 threads over 4 cycles.

Software nesting (grid ⊃ block ⊃ wavefront) maps onto hardware: a 64-thread wavefront executes in lockstep on one SIMD that has only 16 lanes, so one wavefront instruction takes 4 cycles.

### SIMT — The GPU Execution Model

Single Instruction, Multiple Threads — one instruction carried out in lockstep by 64-thread wavefronts. Example: MI300X = 304 CUs × 64 ALUs — ≈20,000 threads executing simultaneously.

- **Same instruction, own data:** one instruction is issued to the wavefront; all 64 threads execute it at once — each on its own data, in its own registers.
- **Shared program counter:** the 64 threads share one program counter, so the wavefront advances in lockstep — one instruction at a time.
- **Branches? Hardware masks:** when threads diverge on if/else, the hardware masks inactive lanes automatically.

### Wavefronts & Latency Hiding

Keeping many wavefronts in flight hides memory latency. (Recall: a wavefront is a group of 64 threads that executes the same instruction in lockstep on ONE SIMD.)

The slide maps wavefront groups onto the four SIMDs of a CU (WF A,B,C… » SIMD 0; WF G,H,I… » SIMD 1; etc.) and shows a Gantt-style timeline of three wavefronts on a single SIMD over time: WF A runs, stalls on HBM, then resumes; WF B is ready, runs while A is stalled, and finishes; WF C stays ready.

```mermaid
flowchart LR
    subgraph CU["One CU — wavefront groups on 4 SIMDs"]
        S0["SIMD 0<br/>WF A, B, C…"]
        S1["SIMD 1<br/>WF G, H, I…"]
        S2["SIMD 2<br/>WF M, N, O…"]
        S3["SIMD 3<br/>WF U, V, W…"]
    end
    subgraph TL["One SIMD over time"]
        direction LR
        T1["WF A runs"] --> T2["WF A stalls on HBM<br/>WF B runs"] --> T3["WF B finishes<br/>WF A resumes · WF C ready"]
    end
```

- **On memory stall:** when wavefront A stalls on HBM, the scheduler switches to wavefront B in the next cycle — zero context-switch cost.
- **More waves = more hiding:** each CDNA 3 CU can keep up to 32 wavefronts in flight — that's the depth of the latency-hiding pipeline.
- **Why thousands of threads:** not for parallelism alone — GPUs need many wavefronts ready so the CU is never idle while memory is in flight.

Only one wavefront issues on a SIMD at a time; when it stalls on memory, the SIMD switches to a ready wavefront, so it's never idle. *(Timeline legend: green = running on a SIMD, blue = ready to run, grey = stalled on HBM, red = done.)*

## 4. CDNA vs RDNA

AMD builds two GPU architectures — CDNA for the data center and RDNA for professional and consumer compute and graphics. Same HIP source, different machine code: `hipcc` reads the target gfx code to pick opcodes.

| | CDNA — AMD Instinct | RDNA — AMD Radeon |
|---|---|---|
| Focus | Data-center AI and HPC | Workstation AI and graphics |
| Wavefront | 64 threads | 32 threads |
| Matrix acceleration | MFMA (dedicated matrix cores) | WMMA (AI accelerators) |
| Memory | HBM | GDDR |
| Graphics hardware | None | Rasterizers, ray tracing units, display outputs |
| gfx code examples | gfx90a, gfx942, gfx950 | gfx1100, gfx1201 |
| GPU examples | MI250X, MI300X, MI355X | Radeon RX 7900 XTX, Radeon AI Pro R9700 |

### From Workstation to Data Center AI

Per GPU: ≈9× the memory · ≈12× the bandwidth · ≈13× the FP16 throughput — and Infinity Fabric lets a whole node act as one accelerator.

| | Radeon AI Pro R9700 (RDNA 4 · workstation AI) | Instinct MI355X (CDNA 4 · data-center AI & HPC) |
|---|---|---|
| Memory | 32 GB GDDR6 | 288 GB HBM3E |
| Bandwidth | 640 GB/s | 8 TB/s |
| FP16 (matrix) | 191 TFLOPS | 2.5 PFLOPS |
| Scales to | Multiple cards over PCIe | 8-GPU nodes · Infinity Fabric |

## Summary

| Topic | Key takeaway |
|---|---|
| **AMD Instinct** | MI100 → MI400: each generation adds compute, memory, and new precisions — now on an annual cadence. A CU is 4 SIMD units (64 ALUs) + an MFMA engine; memory runs registers → caches → HBM. |
| **GPU Programming and Execution Model** | Your code maps grid → block → wavefront → SIMD; 64 threads run in lockstep (SIMT). Many resident wavefronts hide memory latency — why GPUs want thousands of threads. |
| **CDNA vs RDNA** | CDNA is built for Instinct data-center compute; RDNA powers Radeon for local AI and graphics. Same HIP source, same ROCm stack — from a workstation card to a rack of data-center GPUs. |

**→ Next: Module 3 — ROCm Libraries and AI Frameworks**
