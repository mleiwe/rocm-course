# Module 4: HIP Programming and Porting from CUDA to HIP

> *An Introduction to AMD GPUs and ROCm for AI and HPC — ROCm Certification Level 1*
> Slides 63–100

## Objectives

| Topic | What you will learn |
|---|---|
| **HIP Programming Concepts** | HIP concepts to get started. Reminder of HIP structure and thread hierarchy; host-device programming. |
| **HIP Programming** | Introduction to HIP programming. Vector addition example; error checking; timing HIP operations. |
| **Porting from CUDA to HIP** | Translating CUDA source to HIP. Automatic translation tools; vector addition porting example. |

## The Host-Device Model at a Glance

The CPU and GPU are two independent processors, each with its own memory. The CPU **orchestrates** — it allocates memory, issues copies, and launches kernels — while the GPU **computes**. Data moves directly between host DRAM and GPU HBM over the bus (PCIe, or Infinity Fabric on Instinct systems); the CPU issues the copy but does not process the data in between.

```mermaid
flowchart LR
    subgraph HOST["HOST · CPU — orchestrator"]
        direction TB
        C["CPU cores"]
        HM["Host Memory · DRAM"]
    end
    subgraph DEV["DEVICE · GPU (Instinct) — compute"]
        direction TB
        CU["Compute Units"]
        DM["Device Memory · HBM"]
    end
    HM -- "1. hipMemcpy — data in (DMA over PCIe / xGMI)" --> DM
    DM -- "2. results back" --> HM
    C -.->|"3. launch kernel — returns immediately (async)"| CU
    C -.->|"4. hipDeviceSynchronize() / hipEventSynchronize() — wait for GPU"| CU
```

Three things to internalize from this diagram:

- **Data path** — host DRAM → GPU HBM directly (memory-to-memory DMA). The CPU's role is orchestration: allocate, copy in, launch kernel, copy out. The math happens entirely on the GPU.
- **Async by default** — the kernel launch returns immediately, so the CPU and GPU run concurrently: the CPU can queue more work while the GPU executes what's already queued.
- **Sync only where you ask** — blocking `hipMemcpy`, `hipDeviceSynchronize()`, `hipGetLastError()`, and HIP events are the four mechanisms for coordinating the two processors (covered in detail in the sections below).

## 1. HIP Programming Concepts
### What is HIP?
HIP stands for Heterogeneous-compute Interface for Portability.

It is AMD's CUDA-like C++ runtime API and GPU kernel language — the complete programming model for GPU computing, not just one feature. HIP provides:

| HIP provides | Examples |
|---|---|
| **Kernel language** | `__global__`, `<<<grid, block>>>`, `threadIdx`, `blockIdx` |
| **Memory management** | `hipMalloc`, `hipFree` |
| **Data transfer** | `hipMemcpy` (host ↔ device) |
| **Execution control** | `hipDeviceSynchronize`, streams |
| **Timing** | HIP events (`hipEventRecord`, `hipEventElapsedTime`) |
| **Error handling** | `hipGetLastError`, `hipGetErrorString` |

HIP lets one source file run on:

AMD GPUs through hipcc → amdclang++ → AMD native ISA
NVIDIA GPUs through hipcc → nvcc → NVIDIA PTX

**Where HIP sits in the stack:** below the ROCm libraries, above the driver. PyTorch does not talk to HIP directly for standard ops — it goes through rocBLAS/MIOpen, which call HIP underneath. Raw HIP code (like the lab's vector add) sits at the HIP layer directly. HIP does not span "ROCm/CUDA" — it abstracts over the vendor backend: the same HIP source compiles against the ROCm stack on AMD or the CUDA stack on NVIDIA.

**HIP vs PyTorch — opposite ends of the stack.** They share one trait — both abstract over the vendor backend — but they operate at completely different levels:

| | **HIP** | **PyTorch** |
|---|---|---|
| **What it is** | Low-level C++ runtime API + kernel language | High-level Python ML framework |
| **Level** | Runtime layer — below the ROCm libraries, above the driver | Application layer — above the ROCm libraries |
| **You write** | Kernels, memory allocation, explicit transfers, sync | Models, training loops, tensors |
| **Granularity** | One thread, one memory copy at a time | Whole neural networks in a few lines |
| **Abstraction** | "How" — you manage the GPU directly | "What" — the framework orchestrates the GPU for you |

The lab's vector-add program shows the difference concretely: in HIP it takes ~40 lines to add two vectors (allocate, copy, launch, sync, verify). In PyTorch the same operation is one line — `c = a + b` — because PyTorch handles the memory management, kernel launch, and synchronization internally, calling down through the libraries into HIP. Use HIP *instead of* PyTorch when you need direct GPU control; PyTorch uses HIP *for you* when you don't.

```mermaid
flowchart TD
    P["PyTorch / JAX / your code"] --> L["ROCm libraries<br/>rocBLAS · MIOpen · hipBLASLt · RCCL"]
    L --> H["HIP runtime<br/>C++ runtime API + kernel language"]
    H --> D["HSA runtime + amdgpu driver"]
    D --> W["AMD GPU hardware"]
```

### Reminder: HIP — Heterogeneous-compute Interface for Portability

Maintain a single source code base that can be compiled for AMD or NVIDIA GPUs. Portable source can target either platform; isolate platform-specific code when needed.

- **Same source** — `my_kernel.hip` compiled by `hipcc`: on AMD GPUs via amdclang++ → AMD ISA; on NVIDIA GPUs via nvcc → NVIDIA PTX.
- **CUDA-like syntax** — `__global__`, `<<<grid,block>>>`, `threadIdx`, `blockIdx` — all the familiar CUDA primitives.
- **CUDA porting path** — run HIPIFY tools to translate standard CUDA API to HIP.

### Reminder: Thread Hierarchy and Mapping Threads to the Chip

- **GRID** — array of blocks.
- **BLOCK** — up to 1024 threads.
- **WAVEFRONT** — 64 threads executed in lockstep on the hardware.
- **SIMD** — 16 lanes; 16 lanes per cycle → 64 threads over 4 cycles.

### Host-Device Programming

Two separate processors, each with their own physical memories. Data must be passed between the processors using `hipMemcpy` to solve problems cooperatively.

The slide shows the two sides and the transfer arrows between them: **HOST · CPU** (CPU cores + Host Memory · DRAM) and **DEVICE · GPU (Instinct)** (Compute Units + Device Memory · HBM), with a cyan arrow pointing right (host → device) and an orange arrow pointing left (device → host) carrying the "Data" payload.

```mermaid
flowchart LR
    subgraph HOST["HOST · CPU"]
        direction TB
        C["CPU cores"]
        HM["Host Memory · DRAM"]
    end
    subgraph DEV["DEVICE · GPU (Instinct)"]
        direction TB
        CU["Compute Units"]
        DM["Device Memory · HBM"]
    end
    HM -- "Data (host → device)" --> DM
    DM -- "Data (device → host)" --> HM
```

- **Separate address spaces** — host and device memory are separate. Keep host (`h_X`) and device (`d_X`) copies, and transfer data between them.
- **Explicit data transfer** — data does not move automatically. `hipMemcpy` explicitly transfers data between host and device memory when needed.
- **Perfectly parallel** — each `C[i] = A[i] + B[i]` is independent. With N=2²⁰, about one million elements can run across about one million GPU threads.

## 2. HIP Programming — Vector Addition

### The Schema: C[i] = A[i] + B[i]

Three vectors, one addition per element — and one GPU thread per element. The slide shows rows A (inputs 1, 2, 3, …), B (10, 20, 30, …), and C (11, 22, 33, …) with column indices 0–7 … N−1; a dashed box highlights one column — one GPU thread handles column *i*.

```mermaid
flowchart LR
    A["A[i]<br/>inputs 1, 2, 3, …"] --> T["GPU thread i<br/>C[i] = A[i] + B[i]"]
    B["B[i]<br/>inputs 10, 20, 30, …"] --> T
    T --> C["C[i]<br/>results 11, 22, 33, …"]
```

- **One thread, one element** — thread *i* reads `A[i]` and `B[i]` and writes `C[i]`. Its index is `i = blockDim.x·blockIdx.x + threadIdx.x`.
- **No loop** — the CPU loop over N elements becomes a kernel launch with one GPU thread per element; the GPU schedules and executes the threads in parallel.
- **Fully independent** — all N additions are independent, so the GPU can schedule them across many threads.

### Loop Paths (CPU vs HIP GPU)

```mermaid
flowchart TD
    A[Start] --> B[Host loop 1:<br/>initialize h_A and h_B]
    B --> C{Execution path}

    C -- CPU path --> D["CPU loop:<br/>i = 0, 1, ..., N - 1"]
    D --> E["C[i] = A[i] + B[i]"]
    E --> F{More elements?}
    F -- yes --> D
    F -- no --> K[Host loop 2:<br/>verify h_C]

    C -- HIP GPU path --> G[hipMemcpy H2D:<br/>h_A/h_B -> d_A/d_B]
    G --> H[Launch vec_add kernel]
    H --> I["Each GPU thread:<br/>i = blockIdx.x * blockDim.x + threadIdx.x"]
    I --> J{Is i less than N?}
    J -- yes --> L["C[i] = A[i] + B[i]"]
    J -- no --> M[Thread finishes]
    L --> M
    M --> N[Kernel completes]
    N --> O[hipMemcpy D2H:<br/>d_C -> h_C]
    O --> K

    K --> P[Cleanup and exit]
```

The CPU path is the sequential equivalent of the vector-add kernel. The full example below uses the HIP GPU path; it does not create a separate CPU addition loop.

### Code Outline — the Host-Device Workflow

| Step | HIP API / code pattern | Purpose |
|---|---|---|
| Host (CPU) memory allocation | `float *host_buf = new float[N];` | Allocate h_A, h_B, h_C in host memory |
| Host buffer initialization | `for (int i = 0; i < N; i++) { /* set host array values */ }` | Initialize h_A and h_B with input values |
| Device (GPU) memory allocation | `hipMalloc(&device_buf, bytes);` | Allocate d_A, d_B, d_C in device memory |
| Host-to-device data transfer | `hipMemcpy(dst_buf, src_buf, bytes, hipMemcpyHostToDevice);` | Copy h_A → d_A and h_B → d_B |
| Kernel launch | `vec_add<<<(N+tpb-1)/tpb, tpb>>>(…);` (tpb: threads/block) | Launch 1 GPU thread per output element |
| Device-to-host data transfer | `hipMemcpy(dst_buf, src_buf, bytes, hipMemcpyDeviceToHost);` | Copy values of d_C (GPU results) → h_C |
| Verify results | `for (int i = 0; i < N; i++) { /* check results */ }` | Check values of h_C for correctness |
| Free device and host memory | `hipFree(device_buf); delete[] host_buf;` | Deallocate d_{A,B,C} and h_{A,B,C} |

*(Error checking omitted for clarity. Explicit synchronization is not needed after kernel launch since `hipMemcpy` is a blocking call.)*

### Full Example — Vector Addition

```cpp
#include <hip/hip_runtime.h>
#include <stdio.h>

__global__ void vec_add(const float* A, const float* B,
                        float* C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

int main() {
    const int N  = 1 << 20;            // 1,048,576 elements
    size_t bytes = N * sizeof(float);  // 4 MiB per vector

    float *h_A = new float[N];
    float *h_B = new float[N];
    float *h_C = new float[N];
    for (int i = 0; i < N; i++) {
        h_A[i] = i * 1.0f;
        h_B[i] = i * 2.0f;
    }

    float *d_A, *d_B, *d_C;
    hipMalloc(&d_A, bytes);
    hipMalloc(&d_B, bytes);
    hipMalloc(&d_C, bytes);

    hipMemcpy(d_A, h_A, bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_B, h_B, bytes, hipMemcpyHostToDevice);

    int thr_per_blk = 256;
    int blk_in_grid = (N + thr_per_blk - 1) / thr_per_blk;
    vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);

    hipMemcpy(h_C, d_C, bytes, hipMemcpyDeviceToHost);

    int errs = 0;
    for (int i = 0; i < N; i++)
        if (h_C[i] != i * 3.0f) errs++;
    printf("Vector Add: N=%d, Errors=%d - %s\n",
            N, errs, errs ? "FAIL" : "PASS");
    for (int i = 0; i < 5; i++) {
        printf("  C[%d] = %.1f\n", i, h_C[i]);
    }

    hipFree(d_A); hipFree(d_B); hipFree(d_C);
    delete[] h_A; delete[] h_B; delete[] h_C;
    return errs ? 1 : 0;
}
```

**Code walkthrough (host ↔ device):**

| Code | Domain | Purpose |
|---|---|---|
| `#include <hip/hip_runtime.h>` | Host and device | HIP runtime header — makes HIP available to the program, including memory management, data transfers, kernel launches, and GPU kernel constructs |
| `__global__ void vec_add(...)` | Device | GPU kernel — a function executed in parallel by many GPU threads; performs element-wise addition of A and B into C |
| `int main()` | Host | Host-side entry point coordinating memory allocation, data transfers, kernel launch, verification, and cleanup |
| `const int N = 1 << 20; size_t bytes = ...` | Host | Configure arrays — number of elements and size in bytes |
| `new float[N]` | Host | Host array memory allocation for h_A, h_B, h_C |
| `h_A[i] = i * 1.0f; ...` | Host | Initialize host array values |
| `hipMalloc(&d_A, bytes); ...` | Host | Device array memory allocation for d_A, d_B, d_C |
| `hipMemcpy(d_A, h_A, ..., hipMemcpyHostToDevice)` | Host | Copy initialized data from host to device |
| `thr_per_blk = 256; blk_in_grid = ...; vec_add<<<...>>>` | Host | Configure and launch kernel — set threads per block and blocks in grid; launch asynchronously onto the GPU |
| `hipMemcpy(h_C, d_C, ..., hipMemcpyDeviceToHost)` | Host | Copy resulting data from device to host |
| `for (...) if (h_C[i] != ...) errs++;` | Host | Verify results — check GPU results for correctness |
| `hipFree(...); delete[] ...;` | Host | Free device and host memory buffers |
| `return errs ? 1 : 0;` | Host | Return 0 or 1 (if errors) and exit |

### The GPU Kernel

```cpp
__global__ void vec_add(const float* A, const float* B,
                        float* C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;  // global thread index
    if (i < N) C[i] = A[i] + B[i];                  // bounds check + addition
}
```

- **GPU kernel declaration** — defines the kernel's name, execution type (`__global__`), and input parameters.
- **Global thread index** — `blockDim.x * blockIdx.x + threadIdx.x` allows each GPU thread to calculate which data element it should process, from built-in variables (`threadIdx`, `blockIdx`, `blockDim`).
- **Bounds check and addition** — `if (i < N)` checks that the thread's index is within the array before performing the element-wise addition.

### Kernel Launch

```cpp
int thr_per_blk = 256;
int blk_in_grid = (N + thr_per_blk - 1) / thr_per_blk;
vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
```

- **Kernel launch config** — launch the kernel asynchronously from host onto the GPU. `kernel<<<...>>>` takes the grid size (blocks) and block size (threads per block).
- **Generalized form:** `kernel<<<number_of_blocks, threads_per_block>>>(arguments...)`.

### HIP Error Checking

Check for errors from HIP API calls and kernels. HIP runtime API calls return a `hipError_t` status that can be checked when the call returns. Kernel launches do not return an error directly:

- **Kernel launch errors** can be checked immediately — `hipGetLastError()` returns and clears the last recorded HIP Runtime error.
- **Kernel execution errors** can occur at any point while the kernel is running, so synchronization is needed to detect them — `hipDeviceSynchronize()` blocks the host until all previously submitted GPU work completes.

```cpp
#define HIP_CHECK(cmd) do {                                 \
    hipError_t e = (cmd);                                   \
    if (e != hipSuccess) {                                  \
        fprintf(stderr, "[HIP_CHECK] %s:%d  %s\n",          \
               __FILE__, __LINE__, hipGetErrorString(e));  \
        exit(EXIT_FAILURE); } } while (0)

int main() {
    // ...
    HIP_CHECK( hipMalloc(&d_A, bytes) );
    // ...
    vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
    HIP_CHECK( hipGetLastError() );        // immediate launch errors
    HIP_CHECK( hipDeviceSynchronize() );   // asynchronous execution errors
    // ...
}
```

### HIP Events — Timing a Kernel

HIP events measure elapsed time between points in a GPU stream.

```cpp
hipEvent_t start, stop;
hipEventCreate(&start);
hipEventCreate(&stop);

// Record start in the kernel's stream
hipEventRecord(start, 0);

vec_add<<<grid, block>>>(d_A, d_B, d_C, N);

// Record stop in the same stream
hipEventRecord(stop, 0);
hipEventSynchronize(stop);

float ms;
hipEventElapsedTime(&ms, start, stop);
printf("vec_add: %.3f ms\n", ms);

hipEventDestroy(start); hipEventDestroy(stop);
```

**The 7-step pattern:**

1. Create two events
2. Record start in the kernel's stream
3. Launch kernel (or HIP API call) in that stream
4. Record stop in the same stream
5. Wait for the stop event
6. Read elapsed ms
7. Destroy both events

**What is a HIP stream?** An ordered queue of GPU work, such as kernel launches and memory copies. Operations in one stream are processed in submission order, while different streams may overlap. Here, `0` means the default stream; the events mark points in that queue. *(In the code, the stream argument `0` in both `hipEventRecord` calls is the highlighted detail.)*

## 3. Porting from CUDA to HIP

### HIPIFY: hipify-perl vs hipify-clang

HIPIFY automates most of the translation from CUDA source to HIP. Both tools share the same purpose — rename CUDA APIs (`cudaMalloc` → `hipMalloc`), rewrite includes (`<cuda_runtime.h>` → `<hip/hip_runtime.h>`), and convert kernel-launch syntax — while the kernel *body* itself usually stays unchanged. The difference is *how* each tool understands your code, and that determines which one to pick.

**Why port at all?** The direction is CUDA → HIP, not the reverse. Most existing GPU code in the world was written for NVIDIA GPUs in CUDA; the goal is to run it on AMD Instinct hardware via ROCm. HIP is the bridge: a CUDA-like API that is not tied to one vendor, so once code is in HIP it compiles for either platform. Rewriting by hand would be slow and error-prone — HIPIFY automates the translation.

```mermaid
flowchart LR
    CU["Existing CUDA app<br/>(written for NVIDIA)"] -->|"hipify"| H["HIP source"]
    H -->|"hipcc + ROCm"| AMD["Runs on AMD Instinct"]
    H -->|"hipcc + CUDA"| NV["Runs on NVIDIA"]
```

| | **hipify-perl** | **hipify-clang** |
|---|---|---|
| Approach | Regex-based translation. Easy to run; no CUDA installation required | Clang-based translation. Better for complex C++; requires CUDA installation |
| How it works | Uses regular-expression rules to replace recognized CUDA APIs and syntax with HIP equivalents | Uses Clang to parse CUDA as C++ before translating it to HIP |
| Handles | Most CUDA APIs, types, keywords, include directives, and kernel-launch syntax | Supported CUDA APIs and syntax in code that uses templates, namespaces, and other complex constructs |
| Use when | The code uses common CUDA features that translate cleanly to HIP and minimal setup is preferred | The code uses complex C++ and a CUDA installation is available |

**Intended functions:**

- **hipify-perl** — the quick, text-level translator. It pattern-matches known CUDA identifiers and swaps them for HIP equivalents. Fast, zero-setup, and covers the vast majority of real-world CUDA code. Its blind spot: it does not understand C++ semantics, so heavily templated or macro-heavy code may need manual fixes after translation.
- **hipify-clang** — the compiler-grade translator. Because it runs the Clang front end, it genuinely parses the code (types, templates, namespaces), so it can translate constructs that regex rules cannot reliably match. The tradeoff: it needs a CUDA installation to parse CUDA headers, and it is slower to set up.

**Rule of thumb:** start with `hipify-perl -examine` to see how much translates cleanly; reach for `hipify-clang` when the code is complex C++ (templates, namespaces) or when perl's output needs too many manual fixes.

After translation: review, build, test, and tune the HIP code.

### Porting CUDA Vector Addition to HIP

HIPIFY converts the CUDA header and runtime API to HIP; kernel source and launch syntax remain unchanged.

```mermaid
flowchart LR
    CU["vec_add.cu<br/>(CUDA source)"] --> HP["hipify-perl<br/>(regex) or hipify-clang<br/>(Clang parse)"]
    HP --> H["vec_add.hip<br/>(HIP source)"]
    H --> CC["hipcc"]
    CC --> BIN["vec_add<br/>(native binary)"]
```

```cpp
// CUDA — vec_add.cu
#include <cuda_runtime.h>
__global__ void vec_add(const float* A, const float* B, float* C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}
// Abbreviated host code
int main() {
    // ...
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);
    // ...
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);
    // ...
    vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
    // ...
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
}
```

```cpp
// HIP — hipify-perl output
#include <hip/hip_runtime.h>
__global__ void vec_add(const float* A, const float* B, float* C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}
// Abbreviated host code
int main() {
    // ...
    hipMalloc(&d_A, bytes);
    hipMalloc(&d_B, bytes);
    hipMalloc(&d_C, bytes);
    // ...
    hipMemcpy(d_A, h_A, bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_B, h_B, bytes, hipMemcpyHostToDevice);
    // ...
    vec_add<<<blk_in_grid, thr_per_blk>>>(d_A, d_B, d_C, N);
    hipMemcpy(h_C, d_C, bytes, hipMemcpyDeviceToHost);
    // ...
    hipFree(d_A); hipFree(d_B); hipFree(d_C);
}
```

**Practice workflow:**

```bash
$ hipify-perl -examine vec_add.cu           # Report translation statistics without writing output
$ hipify-perl vec_add.cu -o vec_add.hip     # Translate the CUDA source to HIP
$ hipcc -o vec_add vec_add.hip && ./vec_add # Build and run the HIP program
```

*(The workflow uses hipify-perl; for complex C++, substitute hipify-clang — it accepts the same CUDA input and produces the same HIP output.)*

## Summary

| Topic | Key takeaway |
|---|---|
| **HIP Programming Concepts** | HIP separates host and device work. The host manages memory and launches kernels; the GPU executes threads organized into grids, blocks, and wavefronts. |
| **HIP Programming** | Vector addition shows the HIP runtime workflow. Allocate memory, copy data, launch kernels, check errors, time with events, verify results, and clean up. |
| **Porting from CUDA to HIP** | HIPIFY accelerates CUDA-to-HIP porting. Use hipify-perl or hipify-clang to translate common CUDA APIs, then review, build, test, and tune the HIP code. |

**→ Next: Module 5 — Profiling and Performance Optimizations**
