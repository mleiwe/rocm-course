# Module 3: ROCm Libraries and AI Frameworks

> *An Introduction to AMD GPUs and ROCm for AI and HPC — ROCm Certification Level 1*
> Slides 41–62

## Objectives

| Topic | What you will learn |
|---|---|
| **ROCm Compute Libraries** | Pre-tuned building blocks for GEMM, convolutions, FFTs, solvers, RNG, sparse, and parallel primitives — plus Triton for custom kernels. |
| **PyTorch on ROCm** | The standard PyTorch workflow, native on AMD — the training loop and `torch.compile()`. |
| **Scaling & Serving** | Beyond a single GPU — multi-GPU and multi-node training with RCCL and inference with PyTorch and vLLM. |

## 1. AMD ROCm Compute Libraries

### Where Libraries Sit in the Stack

Recall the ROCm stack from Module 1 — the focus of this module is the library layer (highlighted in the slide):

```
Your Application             PyTorch / JAX / TensorFlow / Your Code
ROCm Libraries  ◀ focus      rocBLAS, MIOpen, rocFFT …
HIP Runtime                  C++ runtime API
HSA Runtime + amdgpu Driver  GPU resource manager
AMD Instinct GPU Hardware    CUs · MFMA engines · HBM · Infinity Fabric
```

ROCm libraries form one discrete layer sandwiched between frameworks above and the HIP runtime below — the entire module zooms into that single highlighted layer.

```mermaid
flowchart TD
    A["Your Application<br/>PyTorch / JAX / TensorFlow / Your Code"] --> L["ROCm Libraries ◀ focus<br/>rocBLAS · MIOpen · rocFFT …"]
    L --> H["HIP Runtime<br/>C++ runtime API"]
    H --> S["HSA Runtime + amdgpu Driver<br/>GPU resource manager"]
    S --> W["AMD Instinct GPU Hardware<br/>CUs · MFMA engines · HBM · Infinity Fabric"]
```

### ROCm Compute Libraries — What They Do and Where They're Used

Map your workload to the right library:

| Library | What it does | Where it's used |
|---|---|---|
| **rocBLAS / hipBLASLt** | Provides dense linear algebra operations, such as GEMM | Accounts for much of the computation in modern AI — every linear layer and attention head, many convolutions |
| **MIOpen** | Provides deep learning primitives, such as convolution | Convolution layer in CNNs |
| **rocFFT** | Provides Fast Fourier Transforms in 1D, 2D, and 3D | Signal processing, spectral methods, physics |
| **rocSOLVER** | Provides matrix factorizations and solvers | Scientific computing, PCA, regression |
| **rocRAND** | Generates pseudo-random and quasi-random numbers | Simulation, sampling, Monte Carlo |
| **rocSPARSE** | Provides sparse matrix and vector operations | Scientific solvers, graph workloads, sparse data needs |
| **rocPRIM / hipCUB** | Provides parallel primitives, such as scan, sort | Custom kernel building blocks |

### rocBLAS / hipBLASLt — Dense Linear Algebra

The BLAS standard, accelerated. One of the most-called libraries in deep learning.

**BLAS levels:**

| Level | Operation | Examples |
|---|---|---|
| Level 1 | Vector–vector | AXPY, DOT, SCAL, NRM2 |
| Level 2 | Matrix–vector | GEMV, TRSV |
| Level 3 | Matrix–matrix | GEMM, TRSM |

**GEMM:** `D = α * A * B + β * C` (= A * B when α=1, β=0).

- **What it does:** dense linear algebra — GEMM is in every linear layer and attention head, and many convolutions.
- **Why it's fast:**
  - Calls the MFMA matrix engine.
  - Tile sizes are selected per CDNA generation to maximize data reuse in LDS and saturate the MFMA engines.
  - Software pipeline depth is tuned to hide memory latency behind compute and keep the MFMA units busy.
- **hipBLASLt** — GEMM-focused, with programmable layouts/types/heuristics, fused bias + activation, and FP8 on CDNA 3+: `Y = Activation(α·A·B + β·C + bias)`.

### MIOpen — Deep Learning Primitives

AMD's analog to cuDNN. Used by PyTorch under the hood for conv & batch-norm.

| Feature | Detail |
|---|---|
| **Operations** | Convolution (forward + backward, 2D/3D, multi-algo), batch norm (training and inference modes), pooling (max/average, with optional indices), activations (ReLU, GELU via graph API), RNN/LSTM/GRU (fused recurrent cells), softmax (fast, accurate, log-softmax) |
| **Multi-algorithm dispatch** | Example: Winograd · GEMM · direct · implicit-GEMM — picked per shape |
| **Two-tier autotune** | FindDb chooses algorithm · PerfDb tunes its parameters |
| **Multi-precision** | fp32 · fp16 · bf16 · int8 |
| **Operator fusion** | conv + bias + activation in a single kernel |

**Why fusion matters:** without fusion, `conv → HBM → bn → HBM → relu`; with fusion, `conv + bn + relu` in one kernel — reduces off-chip memory access and avoids kernel launch overhead.

### MIOpen Autotune — Learn Once, Reuse Later

First time: test, tune and compile. Later: look up and launch. When PyTorch calls `conv2d()` on ROCm, the convolution is handed to MIOpen. Two cases: **known problem** (reuse saved results) and **new problem** (test, tune, compile, save).

- **FindDb** — which solution should be used? Remembers the best MIOpen implementation for a convolution problem.
- **PerfDb** — how should it be tuned? Remembers low-level kernel tuning choices, such as tile size or block size.
- **Kernel cache** — is the GPU code already compiled? Reuses compiled GPU kernels to avoid recompilation.

Flow (PyTorch sits outside the MIOpen boundary): PyTorch `conv2d(x, w)` → build convolution problem (shape, dtype, layout, conv params) → **FindDb hit?**

```mermaid
flowchart TD
    A["PyTorch conv2d(x, w)<br/>build convolution problem<br/>(shape, dtype, layout, conv params)"] --> Q{"FindDb hit?"}
    Q -->|"YES — known problem (fast reuse path)"| F1["Load selected solution from FindDb"]
    F1 --> F2["Load optimized kernel parameters from PerfDb"]
    F2 --> K{"Kernel cache hit?"}
    K -->|"YES"| L["Launch convolution on GPU"]
    K -->|"NO"| K2["Compile missing kernel<br/>update kernel cache"] --> L
    Q -->|"NO — new problem (first-time tuning path)"| N1["Try candidate MIOpen solutions<br/>record in FindDb"]
    N1 --> N2["Tune kernels if needed<br/>record optimized parameters in PerfDb"]
    N2 --> N3["Compile and benchmark<br/>update kernel cache"]
    N3 --> N4["Save best solution to FindDb"]
    N4 --> L
```

- **YES — known problem (fast reuse path):** load selected solution from FindDb → load optimized kernel parameters from PerfDb → **Kernel cache hit?** YES → launch convolution on GPU; NO → compile missing kernel, update kernel cache → launch.
- **NO — new problem (first-time tuning path):** try candidate MIOpen solutions, record in FindDb → tune kernels if needed, record optimized parameters in PerfDb → compile and benchmark, update kernel cache → save best solution to FindDb → launch convolution on GPU.

The first encounter with a convolution shape pays the full test/tune/compile/save cost, populating FindDb, PerfDb, and the kernel cache; every later identical problem takes the short lookup-and-launch path — "learn once, reuse later."

### rocFFT — Fast Fourier Transforms

Time domain → frequency domain. Backbone of signal processing, physics, spectral solvers.

```mermaid
flowchart LR
    T["Time domain"] -->|"FFT"| F["Frequency domain"]
    F -->|"IFFT"| T2["Time domain"]
```

- **Where you use it:** signal processing (audio, radar, telecom), physics simulations (fluid dynamics, electromagnetics), medical imaging (MRI reconstruction).
- **What rocFFT supports:** 1D/2D/3D FFTs of arbitrary lengths; real & complex FFTs (R2C / C2R / C2C); batched FFTs (process N signals at once); precisions FP16 / FP32 / FP64.

### rocSOLVER — Linear Algebra Decompositions

Each decomposition simplifies further calculations:

| Decomposition | Factorization | Reveals | Solves |
|---|---|---|---|
| **LU** | A = L · U | Lower- and upper-triangular factors | General linear systems A·x = b |
| **Cholesky** | A = L · Lᵀ (A SPD) | Only one triangle needs storing — half the work of LU | Symmetric pos-def systems · normal equations · GPs |
| **QR** | A = Q · R | Q has orthonormal columns (QᵀQ = I) — stable solving without inverses | Least squares · regression · over-determined systems |
| **SVD** | A = U · Σ · Vᵀ | Singular values in Σ rank importance; drop the small ones ~ compression | PCA · low-rank approximation · recommenders · denoising |
| **Eigenvalue** | A · v = λ · v | Special directions v that A only stretches; λ = stretch factor | Spectral analysis · PageRank · stability · dynamics |

Visual legend: filled cell = non-zero entry; lower triangular = L in LU, L in Cholesky; upper triangular = U in LU, Lᵀ in Cholesky, R in QR; orthonormal columns = Q in QR, U in SVD; orthonormal rows = Vᵀ in SVD; diagonal = Σ in SVD.

### rocRAND — Pseudo vs Quasi-Random Generators

Two software RNG families with different goals. PRNG and QRNG are both deterministic software generators. (QRNG = Quasi-Random Number Generators — not Quantum, as in hardware/crypto.)

- **PRNG — pseudo-random:** goal is to look random and statistically independent enough for simulation. Deterministic algorithm + seed → reproducible sequence that passes statistical randomness tests. Generators: XORWOW (xorshift; fast, simple bit ops), MT19937 (Mersenne Twister), MTGP32 (MT variant tuned for GPUs), Philox (counter-based, parallel-friendly), MRG32K3A / MRG31K3P (combined multiple recursive), LFSR113 (linear-feedback shift register), ThreeFry (counter-based, Threefish cipher). Best for: simulation · sampling · randomized algorithms · stochastic ML kernels.
- **QRNG — quasi-random:** goal is to fill the space uniformly (low-discrepancy). Points are constructed to reduce gaps and clumping — no seed like PRNG; indexed by dimension and offset. Generators: Sobol32, Sobol64, Scrambled Sobol32, Scrambled Sobol64 — all based on the Sobol sequence (base-2 partitioning of the unit interval). Best for: quasi-Monte Carlo · numerical integration · ray tracing · finance · option pricing.

### rocSPARSE — Sparse Matrix Operations

When matrices are mostly zeros — often >99% in graphs, recommenders, and large scientific systems.

**Dense vs sparse — why it matters:** a 10,000 × 10,000 matrix at 0.1% density (typical GNN adjacency): dense (fp32) = 400 MB; CSR sparse ≈ 840 KB → ~475× smaller, and only the non-zeros are touched in compute.

**Storage formats:**

| Format | Description |
|---|---|
| **CSR** | Compressed Sparse Row — most common · fast SpMV |
| **CSC** | Compressed Sparse Column — column-oriented operations |
| **COO** | Coordinate list — easy to assemble, sort, and convert |
| **ELL** | Fixed-width — best when row sizes are uniform |
| **BSR** | Block Sparse Row — for dense sub-blocks (e.g. FEM) |
| **HYB** | Hybrid ELL + COO — regular rows in ELL, irregular overflow in COO |

**Where it's used:** graph neural networks (adjacency matrices are sparse), recommender systems (user × item matrices, mostly empty), scientific solvers (PDEs, FEM, iterative methods), LLM attention (sparse/block-sparse research patterns).

**Core ops:** SpMV · SpMM · SpGEMM · SDDMM · sparse solves · format conversion.

### rocPRIM / hipCUB — Parallel Primitives

Building blocks for whole-array operations and custom kernels. Replaces serial loops with parallel implementations on the GPU.

- **REDUCE** — element-wise sum (Σ) and similar aggregations.
- **SCAN** (prefix sum) — running totals; parallel tree, O(log N) depth. Example: 8 elements in 3 levels → log₂N = O(log N).
- **SORT** — radix / merge — billions of keys/sec on Instinct.
- **SELECT** (filter) — keep elements where predicate is true → compacted output.
- Also: transform · histogram · merge · run-length encoding · partition.

### Triton — Custom Kernels with Less Code

Python-based kernel DSL for custom and fused GPU kernels.

- **TRITON — custom kernels with less code:** Python kernel DSL. Write block-level logic; Triton compiles it for the GPU.
- **Portable across vendors:** same source can target AMD and NVIDIA backends; tuning may differ.
- **Auto-tuning built in:** `@triton.autotune` benchmarks supplied configs and selects the best one for a shape.
- **Used by torch.compile:** `torch.compile` uses TorchInductor; on AMD GPUs Triton is a key GPU codegen path.

**Beyond ROCm libraries — three paths, increasing control and effort:**

1. **ROCm libraries** (rocBLAS · MIOpen · hipBLASLt · …): `torch.matmul(a, b)` — easiest path for standard ops; limited flexibility for custom fusion.
2. **Triton** (Python DSL · `@triton.jit`): fused, custom, portable kernels — flexible path for custom kernels; still requires GPU-kernel thinking.
3. **Raw HIP** (HIP C++ kernels → amdclang/LLVM → AMD GPU binary): maximum low-level control; most code and tuning effort.

## 2. PyTorch on ROCm

### PyTorch on ROCm — Familiar Workflows and Ecosystem

Same core PyTorch APIs and AI tools you already work with. The full stack: PyTorch (torch · autograd · compile) → ROCm libraries (rocBLAS · hipBLASLt · MIOpen · RCCL) → HIP runtime / HSA runtime / driver (HIP · HSA · amdgpu driver) → hardware (MI300X · MFMA · HBM · Infinity Fabric). Ecosystem: HF · vLLM · SGLang · TGI · Lightning.

```mermaid
flowchart TD
    P["PyTorch<br/>torch · autograd · compile"] --> L["ROCm libraries<br/>rocBLAS · hipBLASLt · MIOpen · RCCL"]
    L --> H["HIP runtime / HSA runtime / driver<br/>HIP · HSA · amdgpu driver"]
    H --> W["Hardware<br/>MI300X · MFMA · HBM · Infinity Fabric"]
```

**Common AI workflows:**

- **Train & fine-tune** — rapid prototyping with standard PyTorch workflows (Lightning, Hydra, W&B, Diffusers, HF); single- & multi-GPU training on Instinct (HF Transformers + PEFT, LoRA / QLoRA for LLM fine-tuning, FSDP / DeepSpeed ZeRO / Lightning).
- **Serve** — vLLM, SGLang, TGI — OpenAI-compatible APIs; KV-cache management, continuous batching; FP8 GEMM paths on CDNA 3 and newer; large throughput gains vs naive serving.
- **Research** — standard PyTorch workflows.

### PyTorch Training Loop

Same common PyTorch training loop and `torch.cuda` API on ROCm — ROCm uses the `torch.cuda` API and the `'cuda'` device string:

```python
import torch
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ROCm uses the torch.cuda API and the 'cuda' device string

model     = resnet18().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn   = nn.CrossEntropyLoss()

for epoch in range(num_epochs):
    for inputs, labels in dataloader:
        inputs  = inputs.to(device)
        labels  = labels.to(device)

        outputs = model(inputs)
        loss    = loss_fn(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

**How PyTorch maps down:**

| PyTorch op | Maps to |
|---|---|
| `inputs.to(device)` | `hipMemcpy` / `hipMemcpyAsync`: host DRAM → GPU HBM |
| `model(inputs)` | GPU kernel → grid of thread blocks (workgroups) → wavefronts → execute on CUs; forward → MIOpen + rocBLAS/hipBLASLt GEMMs + HIP kernels |
| `loss.backward()` | Autograd → MIOpen + rocBLAS/hipBLASLt GEMMs + HIP kernels |
| `optimizer.step()` | HIP parameter-update kernels (SGD, AdamW, etc.) |

### How `torch.compile()` Optimizes PyTorch

One-line change: `model = torch.compile(model)` — default backend = TorchInductor; on AMD it emits Triton kernels and calls ROCm libraries. Captures PyTorch graph regions, fuses compatible operations, and generates optimized code.

Without `torch.compile()` (eager mode), separate ops (`conv`, `bias`, `relu`, …, `matmul`) often mean separate GPU launches and temporary memory writes. With `torch.compile()` (graph capture + fused eligible ops), the op sequence shrinks (`conv`, `fused bias + relu`, `conv`, `fused bias + relu`, `matmul`) — fewer GPU launches and temporary memory writes.

```mermaid
flowchart LR
    subgraph EAGER["Eager mode — separate ops"]
        direction LR
        E1["conv"] --> E2["bias"] --> E3["relu"] --> E4["matmul"]
    end
    subgraph COMPILED["torch.compile() — fused ops"]
        direction LR
        F1["conv"] --> F2["fused bias + relu"] --> F3["conv"] --> F4["fused bias + relu"] --> F5["matmul"]
    end
```

1. **Operator fusion** — compatible ops can be fused into one generated kernel, reducing intermediate HBM reads/writes (e.g. `bias` —HBM→ `relu` —HBM→ `add` becomes one fused pointwise kernel; conv + bias + relu → fused bias + relu conv; matmul + bias + add → fused).
2. **Fewer launches** — each kernel launch has overhead. Fewer launches reduce CPU overhead and GPU idle time.
3. **Memory planning** — compiler can reuse temporary storage and avoid some temporary tensor writes (eager: separate temp HBM regions; compiled: can reuse temp buffers).
4. **Optional auto-tune** — with `mode="max-autotune"`, Inductor benchmarks candidate Triton configurations (e.g. a 3×3 grid of tile shapes 32×32 … 128×128) and selects the fastest for each shape.

## 3. Scaling & Serving

### RCCL — Multi-GPU and Multi-Node Communication

AMD's NCCL counterpart for ROCm GPU collectives in `torch.distributed`, DeepSpeed, and Megatron-LM.

| Collective | What happens | Used for |
|---|---|---|
| **All-Reduce** | Reduce across GPUs (e.g. element-wise sum Σ); every GPU has Σ | Data-parallel training (gradient sync) |
| **All-Gather** | Each GPU contributes 1 chunk; all receive the concatenated array | FSDP / ZeRO-3 (gather sharded parameters) |
| **Reduce-Scatter** | Reduce across GPUs; each receives 1 reduced chunk | FSDP / ZeRO-3 (reduce and shard gradients) |
| **Broadcast** | One GPU provides an array; all receive the same array (one-to-many) | Initial parameter / state sync |
| **All-to-All** | Each GPU contributes 1 chunk per destination and receives 1 from each destination | MoE token routing (tokens → expert GPU) |

*(Subscript digits encode source GPUs for reduce-scatter and destination GPUs for all-to-all; placing letters together denotes concatenation.)*

```mermaid
flowchart LR
    subgraph RCCL["RCCL collectives across GPUs"]
        direction TB
        AR["All-Reduce<br/>every GPU has Σ"]
        AG["All-Gather<br/>all receive the concatenated array"]
        RS["Reduce-Scatter<br/>each receives 1 reduced chunk"]
        BC["Broadcast<br/>one-to-many"]
        AA["All-to-All<br/>each receives 1 chunk per destination"]
    end
    G0["GPU 0"] --> RCCL
    G1["GPU 1"] --> RCCL
    G2["GPU 2"] --> RCCL
    G3["GPU 3"] --> RCCL
```

**Hardware mapping — topology-aware path and algorithm selection:** within a node, xGMI / Infinity Fabric or PCIe; across nodes, RoCE, InfiniBand, or TCP/IP.

### PyTorch and vLLM for Inference on ROCm

PyTorch provides the model framework; vLLM uses it within a specialized LLM inference and serving engine.

- **Direct PyTorch inference** — well suited to general-purpose and custom inference workflows: custom workflows, simple deployment, LLMs and other model types; direct control over model and pipeline (preprocessing, logic, and outputs); scripts, applications, or services.
- **vLLM inference & serving** — well suited to supported LLMs and high-throughput, concurrent serving: PagedAttention (manages KV cache in page-like blocks), continuous batching (dynamically batches active requests), quantization (lower precision reduces memory use), OpenAI-compatible API (integrates with compatible clients).

**Run vLLM on ROCm** — official image, familiar CLI and API:

```bash
# Pull the official ROCm vLLM image
docker pull vllm/vllm-openai-rocm:latest

# Start an OpenAI-compatible server
docker run --rm \
  --group-add=video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --device=/dev/kfd \
  --device=/dev/dri \
  --ipc=host \
  -p 8000:8000 \
  -v /path/to/model:/model \
  vllm/vllm-openai-rocm:latest \
  --model /model
```

## Summary

| Topic | Key takeaway |
|---|---|
| **ROCm Compute Libraries** | Use optimized ROCm Compute Libraries before writing a kernel; use Triton for custom kernels the libraries don't cover. |
| **PyTorch on ROCm** | Familiar calls map down to ROCm libraries and HIP; `torch.compile()` adds Triton fusion. |
| **Scaling & Serving** | RCCL runs multi-GPU/multi-node collectives; for inference, PyTorch directly for flexibility, or vLLM for LLM serving at scale. |

**→ Next: Module 4 — HIP Programming and Porting from CUDA to HIP**
