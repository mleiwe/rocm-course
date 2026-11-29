# ROCm Course

A course on AMD ROCm (Radeon Open Compute) — open-source GPU computing for AMD hardware — plus an **interactive learning workbench**: a scrollable slide deck with checkpoints, live diagrams, and an LLM tutor chatbox that can quiz you and edit the deck itself.

Notes generated from the official slide deck ([Slides---ROCm-Certified-Associate.pdf](./Slides---ROCm-Certified-Associate.pdf)) — *ROCm Certification Level 1: An Introduction to AMD GPUs and ROCm for AI and HPC*.

## Interactive Learning Workbench

**[ROCm-Learning-Session.html](./ROCm-Learning-Session.html)** is a self-contained single-file app:

- **44 scrollable slides** (Basic → Core → Deep) with keyboard navigation, from "what is a kernel?" to LDS bank conflicts and roofline math
- **21 interactive checkpoints** — multiple-choice with instant grading and explanations; progress saved in your browser
- **22 live diagrams** — mermaid drawings with color-coded semantics (stall/idle vs running, speed-graded memory pyramid, coalesced vs strided access)
- **LLM tutor chatbox** — streaming answers, quiz mode, key-numbers drills, and **self-editing slides**: ask it to "go deeper" and it writes new material into the deck (with undo)
- **API-key support** — works against any OpenAI-compatible endpoint, with or without a key

### Quick start

```bash
cp .env.example .env          # fill in endpoint, model, and (optional) API key
python3 serve.py              # serves on http://0.0.0.0:8899
```

Open `http://<host>:8899/ROCm-Learning-Session.html` from any device on your LAN/tailnet.

`serve.py` reads `.env`, injects the connection config into the page (`window.ROCM_TUTOR`), and sends no-cache headers so deck edits always show after a refresh. Opening the HTML file directly also works — connection settings then live in the page's ⚙ Settings panel.

### Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `ROCM_API_BASE_URL` | OpenAI-compatible endpoint, e.g. a local vLLM: `http://localhost:8000/v1` |
| `ROCM_TUTOR_MODEL` | Model id as served by the endpoint (`GET /v1/models`) |
| `ROCM_API_KEY` | Sent as `Authorization: Bearer <key>`; leave empty for keyless local endpoints |
| `ROCM_SERVE_PORT` | Port for `serve.py` (default 8899) |

`.env` is gitignored — copy `.env.example` and fill in your own values. Never commit real credentials.

### Using the tutor via API (no browser)

The tutor is just an OpenAI-compatible chat endpoint, so any API client works. The workbench's system prompt is embedded in `ROCm-Learning-Session.html` (the `KB` constant). Minimal example:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ROCM_API_KEY" \
  -d '{
    "model": "'"$ROCM_TUTOR_MODEL"'",
    "messages": [
      {"role": "system", "content": "You are a ROCm tutor. Teach ROCm Certification Level 1: AMD GPUs, ROCm, HIP, Instinct architecture, libraries, profiling."},
      {"role": "user", "content": "Quiz me on GPU wavefronts, one question at a time."}
    ]
  }'
```

Python equivalent:

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ["ROCM_API_BASE_URL"],
    api_key=os.environ.get("ROCM_API_KEY") or "none",
)
stream = client.chat.completions.create(
    model=os.environ["ROCM_TUTOR_MODEL"],
    messages=[
        {"role": "system", "content": "You are a ROCm tutor for Certification Level 1."},
        {"role": "user", "content": "Explain what a SIMD unit is, then quiz me."},
    ],
)
```

## Modules

| # | Module | Notes | PDF slides |
|---|--------|-------|--------|
| 1 | GPUs, ROCm, and HIP | [module-1-gpus-rocm-and-hip.md](./module-1-gpus-rocm-and-hip.md) | 7–23 |
| 2 | AMD Instinct Architecture | [module-2-amd-instinct-architecture.md](./module-2-amd-instinct-architecture.md) | 24–40 |
| 3 | ROCm Libraries and AI Frameworks | [module-3-rocm-libraries-and-ai-frameworks.md](./module-3-rocm-libraries-and-ai-frameworks.md) | 41–62 |
| 4 | HIP Programming and Porting from CUDA to HIP | [module-4-hip-programming-and-porting-from-cuda-to-hip.md](./module-4-hip-programming-and-porting-from-cuda-to-hip.md) | 63–100 |
| 5 | Profiling and Performance Optimizations | [module-5-profiling-and-performance-optimizations.md](./module-5-profiling-and-performance-optimizations.md) | 101–125 |

Labs: [Lab_3_Libraries_PyTorch.ipynb](./Lab_3_Libraries_PyTorch.ipynb) · [Lab_4_HIP_Programming_Porting.ipynb](./Lab_4_HIP_Programming_Porting.ipynb)

## Course agenda

- **Module 1 — GPUs, ROCm, and HIP**: what a GPU is and why GPUs dominate AI/HPC; the AMD ROCm stack (ecosystem architecture, releases, compatibility); HIP (not emulation, maps to CUDA); ROCm tools (`amd-smi`, `rocminfo`, `hipcc`, `rocprofv3`).
- **Module 2 — AMD Instinct Architecture**: the Instinct lineage, the MI300 package down to one Compute Unit, the on-chip memory hierarchy; how code maps to the chip (grid → block → wavefront → SIMD); CDNA vs RDNA.
- **Module 3 — ROCm Libraries and AI Frameworks**: pre-tuned building blocks (GEMM, convolutions, FFTs, solvers, RNG, sparse, parallel primitives) plus Triton for custom kernels; the standard PyTorch workflow and `torch.compile()`; multi-GPU/multi-node training with RCCL and inference with PyTorch and vLLM.
- **Module 4 — HIP Programming and Porting from CUDA to HIP**: HIP concepts, thread hierarchy, host-device programming; vector addition example, error checking, timing; HIPIFY translation tools.
- **Module 5 — Profiling and Performance Optimizations**: roofline analysis and rocprofv3; memory access optimization (coalescing, LDS tiling); block-size tuning; reduced-precision evaluation (FP16/BF16).
