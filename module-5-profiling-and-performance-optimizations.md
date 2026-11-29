# Module 5: Profiling and Performance Optimizations

> *An Introduction to AMD GPUs and ROCm for AI and HPC — ROCm Certification Level 1*
> Slides 101–125

## Objectives

| Topic | What you will learn |
|---|---|
| **Diagnose Bottlenecks** (Roofline + rocprofv3) | Use roofline analysis to distinguish memory- from compute-limited kernels, then use rocprofv3 to measure kernel runtime and collect performance counters. |
| **Optimize Memory Access** (Coalesce and tile) | Use LDS tiling so the transpose performs coalesced global reads and writes — same work, more efficient memory access. |
| **Tune Block Size** (Block/workgroup size) | Sweep SAXPY block sizes and observe how available parallelism and resource use affect performance. |
| **Evaluate Reduced Precision** (FP16/BF16) | Benchmark FP32, FP16, BF16 GEMMs; compare throughput and numerical difference relative to FP32, and explain the role of FP32 accumulation. |

## 1. Diagnose Bottlenecks

Before optimizing, identify what limits performance: roofline analysis and profiling help distinguish memory, compute, and overhead bottlenecks.

### The Roofline Model

Does HBM bandwidth or compute throughput set the kernel's performance ceiling? Arithmetic intensity places the kernel on the roofline.

- **Arithmetic intensity** is the floating-point work performed by a kernel divided by bytes transferred between HBM and the GPU (FLOP/byte).
- **Left of ridge point — memory-bound:** peak or attainable memory (e.g. HBM) bandwidth sets the performance ceiling.
- **Right of ridge point — compute-bound:** peak or attainable compute throughput sets the performance ceiling.
- The **ridge point** is where the bandwidth-limited region meets the compute-throughput ceiling.

The roofline chart: a cyan diagonal rises from the origin (the "memory bandwidth ceiling") to the gray **ridge point**, then a horizontal orange line extends right (the "compute-throughput ceiling"). A dashed divider drops from the ridge point, splitting the chart into the bandwidth-limited region (memory-bound, left) and the compute-limited region (compute-bound, right). Example kernels: **SAXPY at I = 0.17** sits on the diagonal far left of the ridge; **high-intensity GEMM** sits just below the compute ceiling far right.

![Roofline model for an MI300X FP32 example](./assets/roofline-mi300x.svg)

*(The ridge point sits where the diagonal meets the horizontal ceiling; SAXPY at I ≈ 0.17 lies far left on the diagonal, high-intensity GEMM far right under the compute ceiling.)*

**Example: FP32 SAXPY (y = a·x + y)**

- Floating-point operations: 1 multiply (a·x) + 1 add (+y) = 2 FLOPs
- Theoretical HBM traffic: read x + read y + write y = 12 bytes
- Theoretical arithmetic intensity: 2 FLOP / 12 bytes ≈ **0.17 FLOP/byte**
- Left of the ridge point → FP32 SAXPY is **memory-bound** (SAXPY at I ≈ 0.17; high-intensity GEMM sits far to the right).

*(Simplified HBM-level model; measured performance may fall below either roof. Compute roof = maximum throughput for the datatype and instruction path; memory roof = B×I, where B is the selected HBM-bandwidth ceiling.)*

### Three Common GPU Bottlenecks

Most tuning starts by identifying what dominates elapsed time: HBM bandwidth, compute throughput, or launch and synchronization overhead.

| Bottleneck | Roofline view | Typical optimizations |
|---|---|---|
| **Memory-bound** | Left of the ridge; memory bandwidth sets the ceiling | Move fewer bytes, coalesce accesses, reuse data |
| **Compute-bound** | Right of the ridge; compute throughput sets the ceiling | Use optimized libraries or instructions, reduce unnecessary work, or use lower precision where accuracy permits |
| **Overhead-dominated** | May sit far below the roofline; roofline position alone does not identify the cause | Batch or fuse small operations, reduce launches and synchronization, increase useful work per launch |

### Profiling — Ask a Question, Then Choose Metrics

Start with kernel timing to find where time is spent. Collect selected counters to test a compute- or memory-bottleneck hypothesis.

| Evidence | Metrics |
|---|---|
| **Kernel timing** (start here: which kernels consume meaningful total time?) | `AverageNs` (average time per launch), `Calls` (number of launches), `TotalDurationNs` / percentage (contribution to total kernel time) |
| **Compute evidence** (high arithmetic activity with modest memory pressure) | Wavefront activity (how much parallel work was dispatched), vector/matrix instruction activity (how much arithmetic work was executed), active-lane utilization (how fully the wavefront lanes participated) |
| **Memory evidence** (high traffic or stalls relative to compute activity) | Bytes read/written (how much memory traffic was generated), memory-unit activity (how heavily the memory path was used), memory stalls / wait cycles (how often data access delayed progress) |

```bash
# First pass: identify important kernels
$ rocprofv3 --kernel-trace --stats --output-format csv -- ./app

# Second pass: collect a focused counter set
$ rocprofv3 --pmc <selected counters> --output-format csv -- ./app
```

- `rocprofv3` generates kernel traces, summary statistics, and selected counter data.
- Use `rocprofv3-avail list --pmc` to see counters supported by the GPU.
- No single counter proves the bottleneck; interpret timing and several related metrics together.

### How to Improve Performance

Use profiling and roofline analysis to identify the dominant limit, then choose an optimization that targets it. The slide is a top-down decision flow:

```mermaid
flowchart TD
    P["Profile<br/>rocprofv3 --kernel-trace --stats -- ./app"] --> Q1{"Is GPU work fragmented?<br/>(many short kernels or gaps between launches?)"}
    Q1 -->|"Yes"| O["Overhead-dominated<br/>Tell: many short kernels or large gaps; little useful work per launch<br/>Optimize: batch or fuse work, reduce launches and synchronization,<br/>increase useful work per launch"]
    Q1 -->|"No"| Q2{"What sets the performance ceiling?<br/>(HBM bandwidth or compute throughput?)"}
    Q2 -->|"HBM bandwidth"| M["Memory-bound<br/>Tell: left of the ridge; HBM bandwidth sets the ceiling<br/>Optimize: move fewer bytes, coalesce accesses, reuse data"]
    Q2 -->|"Compute throughput"| C["Compute-bound<br/>Tell: right of the ridge; compute throughput sets the ceiling<br/>Optimize: optimized libraries or instructions, reduce unnecessary work,<br/>lower precision where accuracy permits"]
```

1. **Profile:** `rocprofv3 --kernel-trace --stats -- ./app`
2. **Is GPU work fragmented?** (many short kernels or gaps between launches?)
   - **Yes → overhead-dominated.** Tell: many short kernels or large gaps; little useful work per launch. Optimize: batch or fuse work, reduce launches and synchronization, increase useful work per launch.
   - **No → continue to step 3.**
3. **What sets the performance ceiling?** (HBM bandwidth or compute throughput?)
   - **HBM bandwidth → memory-bound.** Tell: left of the ridge; HBM bandwidth sets the ceiling. Optimize: move fewer bytes, coalesce accesses, reuse data.
   - **Compute throughput → compute-bound.** Tell: right of the ridge; compute throughput sets the ceiling. Optimize: use optimized libraries or instructions, reduce unnecessary work, use lower precision where accuracy permits.

## 2. Optimize Memory Access — Matrix Transpose

Three optimization strategies, each targeting a different performance limit:

1. **Memory access efficiency** — matrix transpose: strided vs. coalesced global access and LDS tiling.
2. **Workgroup size and parallelism** — SAXPY: sweep block size and observe how available wavefronts affect performance.
3. **Compute throughput and precision** — PyTorch GEMM: FP32 vs. FP16/BF16, matrix acceleration, and the throughput–accuracy tradeoff.

### Matrix Transpose

Transpose swaps row and column indices: an M × N matrix becomes N × M, and `A[row][col]` moves to `B[col][row]`: `B[col][row] = A[row][col]`.

**The challenge — strided global-memory writes:** adjacent threads read contiguous elements from an input row but write strided elements to an output column. This access mismatch is the main optimization challenge.

### Mapping a 2D Matrix to 1D Memory

A 7 × 7 logical matrix (`A[row][col]`) is stored in row-major order as one linear array (`A[index]`): `index = row * width + col` (width = 7 in this example).

| row | col | calculation | index |
|---|---|---|---|
| 0 | 0 | 7 * 0 + 0 | 0 |
| 0 | 3 | 7 * 0 + 3 | 3 |
| 2 | 6 | 7 * 2 + 6 | 20 |
| 5 | 0 | 7 * 5 + 0 | 35 |
| 6 | 6 | 7 * 6 + 6 | 48 |

**Why this matters:** elements in the same row are contiguous in memory, while elements in the same column are one row stride apart.

### Mapping a 2D HIP Grid onto the Matrix

A 2 × 2 grid of 4 × 4-thread blocks launches an 8 × 8 thread space to cover the 7 × 7 matrix.

```cpp
// Kernel launch configuration
dim3 thr_per_blk(4, 4);
dim3 blk_in_grid(
     (width  + thr_per_blk.x - 1) / thr_per_blk.x),
     (height + thr_per_blk.y - 1) / thr_per_blk.y));

// Global thread coordinates
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;

// Bounds check & linear (1D) index
if (row < height && col < width) {
    int index = row * width + col;
    // Process A[index]
}
```

**A specific thread mapping example** — `blockIdx = (1, 1); threadIdx = (2, 1)`:

```cpp
col   = 1 * 4 + 2 = 6;
row   = 1 * 4 + 1 = 5;
index = 5 * 7 + 6 = 41;
```

This thread maps to logical element `A[5][6]`, stored at linear location `A[41]`.

The slide visualizes the mapping: an 8×8 thread grid covers the 7×7 matrix (teal in-bounds cells, gray out-of-bounds padding), with red boundaries partitioning it into four 4×4 blocks labeled `blockIdx = (0,0)` … `(1,1)`; the worked-example element `A[5][6]` is highlighted.

```mermaid
flowchart TD
    G["8×8 thread grid covering the 7×7 matrix<br/>teal = in-bounds · gray = out-of-bounds padding"] --> B["Four 4×4-thread blocks<br/>blockIdx = (0,0) … (1,1)"]
    B --> E["Worked example<br/>blockIdx = (1,1), threadIdx = (2,1)<br/>col = 6, row = 5 → A[5][6] = A[41]"]
```

Totals for the example: grid 2 × 2 blocks · block 4 × 4 threads · thread space 8 × 8 · 64 threads total · matrix 49 elements (7 × 7) · 15 out-of-bounds (OOB) threads. Each thread computes one global (row, col) coordinate; gray edge threads fail the bounds check and skip the memory access.

### Matrix Transpose: Baseline Kernel

Each thread reads one input element and writes it directly to the transposed output — one element per thread, with no shared memory (LDS).

```cpp
__global__ void transpose_baseline(const float* in,
                                   float* out,
                                   int width,
                                   int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < width && row < height) {
        out[col * height + row] = in[row * width + col];
        // 1. Consecutive col values access consecutive input elements
        // 2. Consecutive col values access output elements height apart
    }
}
```

- **Contiguous input reads:** for threads with the same row and consecutive col values, `in[row*width+col]` advances by one element — `in[row*width+0], in[row*width+1], in[row*width+2], …`
- **Strided output writes:** for those same threads, `out[col*height+row]` advances by `height` elements — `out[0*height+row], out[1*height+row], out[2*height+row], …`

**Optimization goal:** keep one global load and one global store per element, but reorganize the global accesses so neighboring threads use neighboring addresses.

### Memory Coalescing

Neighboring memory accesses combine into fewer transactions; strided accesses require more.

- **Coalesced — fewer memory transactions:** thread 0 → `addr[k]`, thread 1 → `addr[k+1]`, thread 2 → `addr[k+2]` … Neighboring lanes access neighboring addresses; requests combine into wide, aligned transactions; high transaction efficiency.
- **Strided — more memory transactions:** thread 0 → `addr[k]`, thread 1 → `addr[k+stride]`, thread 2 → `addr[k+2×stride]` … Neighboring lanes access widely separated addresses; requests span many memory regions; lower transaction efficiency and effective bandwidth.

*(4 lanes shown from a 64-thread wavefront; example stride = 4 elements.)*

### Shared Memory (LDS) Staging

Load each tile into LDS by rows, synchronize, then read with swapped indices and write the transpose by rows.

```cpp
__shared__ float tile[TILE][TILE];

int in_col = blockIdx.x * TILE + threadIdx.x;
int in_row = blockIdx.y * TILE + threadIdx.y;
if (in_col < width && in_row < height)
    tile[threadIdx.y][threadIdx.x] =
         in[in_row * width + in_col];   // coalesced read
__syncthreads();                        // entire workgroup finishes loading

int out_col = blockIdx.y * TILE + threadIdx.x;
int out_row = blockIdx.x * TILE + threadIdx.y;
if (out_col < height && out_row < width)
    out[out_row * height + out_col] =
        tile[threadIdx.x][threadIdx.y]; // coalesced write
```

Threads cooperatively load the input tile row-wise into LDS, then synchronize before reading it back. Then threads read the same LDS tile with swapped indices and write the transposed tile row-wise to global memory.

The slide traces the data flow left to right: **Global A** (4×4 tile highlighted) → row-wise loads → **LDS tile, written by rows** (`tile[threadIdx.y][threadIdx.x]`) → `__syncthreads()` barrier → **same LDS tile, read by columns** (`tile[threadIdx.x][threadIdx.y]`, swapped indices) → row-wise writes → **Global Aᵀ** (transposed tile).

```mermaid
flowchart LR
    GA["Global A<br/>(4×4 tile highlighted)"] -->|"row-wise loads"| LDS1["LDS tile, written by rows<br/>tile[threadIdx.y][threadIdx.x]"]
    LDS1 -->|"__syncthreads() barrier"| LDS2["Same LDS tile, read by columns<br/>tile[threadIdx.x][threadIdx.y]<br/>(swapped indices)"]
    LDS2 -->|"row-wise writes"| GT["Global Aᵀ<br/>(transposed tile)"]
```

### Matrix Transpose: Optimized Kernel

Stage each tile in LDS, synchronize, then read with swapped indices — coalesced global loads and stores.

```cpp
#define TILE 16
__global__ void transpose_optimized(const float* in, float* out, int width, int height) {
    __shared__ float tile[TILE][TILE + 1]; // +1 padding reduces LDS bank conflicts

    // Input coordinates in the original height × width matrix
    int in_col = blockIdx.x * TILE + threadIdx.x;
    int in_row = blockIdx.y * TILE + threadIdx.y;

    // Load the input tile row-wise into LDS
    if (in_col < width && in_row < height) {
        tile[threadIdx.y][threadIdx.x] = in[in_row * width + in_col];
    }
    __syncthreads();  // The entire workgroup must finish loading the tile

    // Swap the block coordinates for the transposed output
    int out_col = blockIdx.y * TILE + threadIdx.x;
    int out_row = blockIdx.x * TILE + threadIdx.y;

    // Output has width rows × height columns
    if (out_col < height && out_row < width) {
        out[out_row * height + out_col] = tile[threadIdx.x][threadIdx.y];
    }
}
```

**What changed from baseline:**

- **Coalesced load:** neighboring threads read neighboring global-memory addresses into an LDS row.
- **Synchronize:** wait until the tile is fully loaded before any thread reads values written by another thread.
- **Swapped LDS read + row-wise store:** the baseline's strided write becomes a coalesced global store.
- **+1 padding:** reduces LDS bank conflicts during transposed reads.

`__shared__` allocates one tile per workgroup in on-chip LDS. Ordinary assignments move each value between global memory and LDS — no separate copy API is required. Launch configuration: `dim3 thr_per_blk(TILE, TILE);` // 16 × 16 = 256 threads.

## 3. Tune Block Size — SAXPY

### SAXPY: Baseline Kernel

SAXPY = single-precision A·X Plus Y: `y[i] = a·x[i] + y[i]`.

**Performance limit: memory bandwidth.** At only I ≈ 0.17 FLOP/byte, FP32 SAXPY is bandwidth-bound. The optimization task is not to make the arithmetic faster, but to determine whether the kernel approaches the available memory-bandwidth ceiling.

```cpp
// SAXPY: y = a*x + y   (memory-bound)
__global__ void saxpy(float a, const float* x, float* y, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x; // 1 elem/thread
    if (i < N) y[i] = a*x[i] + y[i];               // 2 reads, 1 write
}

// Kernel launch configuration
int thr_per_blk = 256;
int blk_in_grid = (N + thr_per_blk - 1) / thr_per_blk;
saxpy<<<blk_in_grid, thr_per_blk>>>(a, d_x, d_y, N);
```

**What to notice:**

- **Independent work** — one element per thread; no communication or synchronization between threads.
- **Efficient access pattern** — neighboring threads access neighboring elements; the loads and stores are naturally coalesced.
- **Low arithmetic intensity** — two loads + one store, only two FLOPs; data movement dominates the work.

### Does SAXPY Reach the Bandwidth Ceiling?

Use profiling data to test the roofline prediction. Assume MI300X with peak FP32 vector performance of 163.4 TFLOP/s and peak memory bandwidth of 5.3 TB/s.

```bash
$ rocprofv3 --kernel-trace --stats \
  --output-format csv -- ./saxpy
```

1. **Measure average time (ns)** to run SAXPY size N. Run the SAXPY kernel in a warm-up loop, then in a timed loop for multiple iterations to measure avg time for one kernel execution.
2. **Calculate effective bandwidth (GB/s):** `Beffective = 12N / tavg,ns`
3. **Calculate measured performance:** `Pmeasured = Beffective × ISAXPY = Beffective × 0.17`
4. **Plot (ISAXPY, Pmeasured)** → the fastest implementation is the point closest to ceiling.

Memory-bound performance ceiling for SAXPY: `Pmemory roof = (5.3 TB/s) × 0.17 FLOP/B ≈ 0.88 TFLOP/s`.

*(Numbers shown are peak theoretical; measured points should be compared against measured sustainable bandwidth for a more realistic attainable ceiling.)*

### SAXPY: Sweep the Block Size

Change one launch parameter while keeping the workload fixed.

```cpp
int thr_per_blk = ...;       // 64, 128, 256, 512
int blk_in_grid = (N + thr_per_blk - 1) / thr_per_blk;
saxpy<<<blk_in_grid, thr_per_blk>>>(a, d_x, d_y, N);
```

**Experiment procedure:**

1. **Keep comparison controlled** — use the same N, inputs, warm-up count, and number of timed launches.
2. **Test several block sizes** — run 64, 128, 256, and 512 threads per block as separate profiling runs: `rocprofv3 --kernel-trace --stats --output-format csv -- ./saxpy <threads_per_block>`
3. **Record avg kernel time.**
4. **Calculate and compare:** `Beffective = 12N / tavg,ns`; `BWutilization = Beffective / Bceiling`.

All block sizes remain at I ≈ 0.17 FLOP/byte. Sweep the block size to find the point where bandwidth plateaus; beyond that, larger blocks provide little benefit.

**Record the benchmark results:**

| Threads/block | Avg. kernel time (ns) | Effective bandwidth | Bandwidth utilization (%) |
|---|---|---|---|
| 64 | – | – | – |
| 128 | – | – | – |
| 256 | – | – | – |
| 512 | – | – | – |

## 4. Evaluate Reduced Precision — Mixed-Precision GEMM

FP16/BF16 operands can increase GEMM throughput; FP32 accumulation reduces summation error.

**Expected limit: compute throughput.**

### Throughput vs. Accuracy

- **Why faster:** 16-bit operands use half the storage of FP32, reducing operand traffic. Eligible GEMMs can also use higher-throughput matrix instructions.
- **The tradeoff:** FP16/BF16 round the input values. FP32 accumulation reduces error as the products are summed, but cannot recover precision already lost in the inputs.

| Format | Bits | Exponent | Fractional bits | Decimal digits |
|---|---|---|---|---|
| FP32 | 32 | 8 | 23 | ~7 |
| FP16 | 16 | 5 | 10 | ~3–4 |
| BF16 | 16 | 8 | 7 | ~2–3 |

*(Each format also includes one sign bit. FP16 provides more precision; BF16 preserves FP32's exponent range.)*

**Common mixed-precision GEMM path:** inputs A and B in FP16/BF16 → multiply-accumulate with FP32 accumulator → store output in FP16/BF16 or FP32. Input, accumulation, and output precision are separate choices; exact behavior depends on API, library, hardware, and settings.

```mermaid
flowchart LR
    A["Inputs A, B<br/>FP16 / BF16"] --> MAC["Multiply-accumulate<br/>FP32 accumulator"]
    MAC --> O["Output<br/>FP16 / BF16 or FP32"]
```

**The experiment:** run the same M=N=K=2048 GEMM in FP32, FP16, and BF16. Compare runtime, TFLOP/s, and error relative to the FP32 result.

### GEMM Precision Benchmark (PyTorch)

Same source matrices, three operand dtypes. Measure throughput and numerical error.

```python
device = torch.device("cuda")   # ROCm uses PyTorch's CUDA API
M = N = K = 2048

# One source problem for all three tests
A32 = torch.rand(M, K, device=device)
B32 = torch.rand(K, N, device=device)
C_ref = torch.mm(A32, B32)

for dtype in [torch.float32, torch.float16, torch.bfloat16]:
    A = A32.to(dtype)
    B = B32.to(dtype)
    warm_up(torch.mm, A, B)
    ms = time_gpu(torch.mm, A, B, repeats=50)   # Average ms/GEMM
    C = torch.mm(A, B)   # Untimed result for comparison
    tflops = 2 * M * N * K / (ms * 1e9)
    difference = relative_difference(C.float(), C_ref)
    report(dtype, ms, tflops, difference)
```

*(PyTorch benchmark pseudocode; helper implementations omitted. `time_gpu()` returns the average elapsed milliseconds per GEMM using GPU events and synchronization. `relative_difference()` compares the result with the FP32 reference.)*

**Record the benchmark results:**

| Operand dtype | Avg. time (ms) | TFLOP/s | Rel. difference vs. FP32 |
|---|---|---|---|
| FP32 | – | – | reference |
| FP16 | – | – | – |
| BF16 | – | – | – |

Choose the fastest precision that stays within the workload's numerical tolerance.

## Summary

**Diagnose first. Optimize the dominant limit. Measure the result.**

| Topic | Key takeaway |
|---|---|
| **Diagnose Bottlenecks** | Measure before changing code. Use kernel timing to find important work, then use roofline analysis and profiling evidence to identify the dominant performance limit. |
| **Optimize Memory Access** | Same work, better memory access. Use LDS tiling so the transpose performs coalesced global reads and writes — same work, more efficient memory access. |
| **Tune Block Size** | Block size is a tuning parameter. The SAXPY sweep showed that block size affects available parallelism and resource use — benchmark several sizes rather than assuming one is best. |
| **Evaluate Reduced Precision** | Throughput must still meet accuracy. FP16/BF16 can accelerate GEMM, while FP32 accumulation can reduce summation error. Measure both throughput and numerical difference before choosing a datatype. |
