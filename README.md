# jax-riscv: Differentiable RISC-V Vector Simulator + Gradient Microarchitecture Search

**The world's first fully differentiable, cycle-accurate RISC-V V-extension simulator in JAX.**

Enables gradient-based microarchitecture search for ML workloads.

## Novelty

| Existing Tools | This Project |
|----------------|--------------|
| gem5, Spike, RV8 — **not differentiable** | **`jax.grad` through every pipeline stage** |
| Microarchitecture search = Bayesian/RL | **Gradient descent on: pipeline depth, issue width, vector lanes, cache hierarchy, VLEN** |
| Fixed ISA | **ISA parameters as differentiable tensors** |

## Quick Start

```bash
# 1. Create environment
conda create -n jax-riscv python=3.11 -y
conda activate jax-riscv
pip install -r requirements.txt

# 2. Verify differentiability
python -m jax_riscv.test_differentiability

# 3. Run gradient search
python -m jax_riscv.search --workload bert --steps 200
```

## Project Structure

```
jax_riscv/
├── rvv_core.py          # Differentiable RVV instructions (vadd, vmul, vmacc, vload, vstore)
├── microarch.py         # Microarchitecture parameters + differentiable cost model
├── workloads.py         # ML workloads (BERT, MobileNet, Mamba) as instruction traces
├── search.py            # Gradient-based microarchitecture search
├── compiler/            # MLIR dialect + lowering (optional)
│   ├── dialect.py
│   └── lowering.py
└── test_differentiability.py
```

## Key Features

- **Pure Python/JAX** — runs on CPU, no GPU required
- **Fully differentiable** — `jax.grad` works through instruction sequences AND microarchitecture params
- **Cycle-accurate cost model** — analytic cycles + energy + area models
- **Gradient search** — finds Pareto-optimal configs for different workloads
- **Extensible** — add new instructions, workloads, cost models

## Target Workloads

- **BERT-tiny** — Transformer attention + FFN
- **MobileNetV3** — Depthwise/pointwise convolutions
- **Mamba-130M** — Selective state space (SSM)

## Publications Target

- MLSys, ICCAD, ASPLOS, MICRO, DAC

## Author

Built for undergraduate applications to KAIST, DGIST, NTU, NTHU, NYCU, NYSYU