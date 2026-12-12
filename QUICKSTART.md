# JAX-RISCV Quickstart Guide

## 🚀 One-Command Setup (Windows)

**Option 1: Batch file (double-click)**
```cmd
setup_and_run.bat
```

**Option 2: PowerShell (right-click → Run with PowerShell)**
```powershell
.\setup_and_run.ps1
```

**Option 3: Manual (if you have Python already)**
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🧪 Run Tests (Verify Everything Works)

```bash
.venv\Scripts\activate
python -m jax_riscv.test_differentiability
```

**Expected output:** All 6 test suites pass with "DIFFERENTIABLE ✓" and "WORKING ✓"

---

## 🎯 Run Gradient Search (The Main Event)

### Single workload optimization (BERT, ~2 min)
```bash
python -m jax_riscv.search --workload bert --steps 200
```

### Pareto frontier sweep (energy vs latency tradeoffs, ~5 min)
```bash
python -m jax_riscv.search --workload pareto --pareto-points 20
```

### Compare all workloads (BERT vs MobileNet vs Mamba, ~8 min)
```bash
python -m jax_riscv.search --workload compare --steps 150
```

---

## 📊 Results Location

All outputs go to `results/`:
```
results/
├── bert_result.json          # Optimal config + metrics
├── bert_history.csv          # Optimization convergence
├── bert_pareto.csv           # Pareto sweep data
├── bert_pareto_frontier.csv  # Non-dominated configs
├── bert_report.md            # Human-readable report
├── bert_history.png          # Convergence plots
├── bert_pareto.png           # Pareto frontier plots
├── workload_comparison.png   # Cross-workload comparison
└── ... (same for mobilenet, mamba)
```

---

## 🔬 What You'll See

### Live Terminal Output (Gradient Search)
```
Gradient Search: BERT
Steps: 200, LR: 1.0
Lambda: latency=1.0, energy=0.1, area=0.01

Optimizing: 100%|██████████| 200/200 [01:23<00:00,  2.43it/s, cost=0.0234, lat=12.34ms, energy=5.67mJ, area=8.90mm²]

OPTIMIZATION COMPLETE
Final Cost: 0.023412
Latency: 12.34 ms
Energy: 5.67 mJ
Area: 8.90 mm²

Optimal Configuration:
  pipeline_stages: 8
  issue_width: 2
  vector_lanes: 4
  vlen: 256
  l1_size_kb: 64
  l2_size_kb: 512
```

### Pareto Frontier Plot
Shows the optimal tradeoffs between latency, energy, and area for your workload.

### Workload Comparison
Shows how BERT, MobileNet, and Mamba each want **different** microarchitectures:
- BERT → wider vectors, more lanes (attention is compute-bound)
- MobileNet → larger caches (convolutions are memory-bound)
- Mamba → higher frequency, deeper pipeline (recurrent is latency-sensitive)

---

## 📝 For Your University Applications

### Portfolio Artifacts to Include
1. **GitHub repo** with this code + your results
2. **Paper** (use `results/bert_report.md` as starting point)
3. **3-min demo video** recording the live gradient search
4. **One-pager** summarizing: "I built a differentiable RISC-V simulator that finds optimal microarchitectures via gradient descent"

### Professor Email Template
> Subject: Differentiable RISC-V Microarchitecture Search — [Your Name]
>
> Prof. [Name],
>
> I built a fully differentiable, cycle-accurate RISC-V Vector simulator in JAX that uses gradient descent (not Bayesian/RL) to find Pareto-optimal microarchitectures for ML workloads. The system discovers that BERT, MobileNet, and Mamba each require fundamentally different hardware configurations.
>
> Repo: [your GitHub]
> Demo: [3-min video link]
>
> Your work on [specific paper] relates because [specific connection]. Would value 10 minutes of your feedback.
>
> — [Your Name]

---

## 🛠️ Customization Ideas

### Add Your Own Workload
```python
# In jax_riscv/workloads.py
def create_my_workload():
    trace = [
        ('vload', 128), ('vmul', 128), ('vmacc', 128),
        # ... your instructions
    ]
    return WorkloadTrace(instructions=trace, working_set_kb=128.0)
```

### Modify Cost Function
```python
# In jax_riscv/microarch.py
@jit
def my_cost(params_dict, workload):
    # Your custom objective
    return latency + lambda_e * energy + lambda_a * area + lambda_p * power
```

### Extend RVV Instructions
```python
# In jax_riscv/rvv_core.py
@jit
def my_custom_instruction(vd, vs1, vs2, vl, vsew, config):
    # Your differentiable instruction
    return result
```

---

## 🎓 Why This Impresses Admissions Committees

| Aspect | What It Shows |
|--------|---------------|
| **Pure JAX implementation** | Deep ML systems knowledge |
| **Differentiable architecture** | Novel research direction (MLSys/ICCAD) |
| **Gradient search > Bayesian** | Mathematical maturity |
| **Workload-specific optima** | Systems thinking |
| **Pareto analysis** | Multi-objective optimization |
| **Clean code + tests** | Software engineering |
| **Reproducible results** | Scientific rigor |
| **$0 cost, laptop-only** | Resourcefulness |

---

## ❓ Troubleshooting

### "ModuleNotFoundError: No module named 'jax'"
```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

### "JAX not using GPU"
This is expected! JAX runs on CPU by default. The simulator is designed for CPU.

### "Slow optimization"
Reduce `--steps` or use smaller workloads for testing.

### "Permission denied" on PowerShell
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

## 📚 Key Files to Understand

| File | Purpose |
|------|---------|
| `jax_riscv/rvv_core.py` | Differentiable RVV instructions |
| `jax_riscv/microarch.py` | Microarchitecture cost model |
| `jax_riscv/workloads.py` | ML workload traces |
| `jax_riscv/search.py` | Gradient search + Pareto + plotting |
| `jax_riscv/test_differentiability.py` | Verification tests |

---

## 🏆 Next Steps for Maximum Impact

1. **Week 1**: Run tests, understand the code, run first search
2. **Week 2**: Add a custom workload (your research interest)
3. **Week 3**: Extend cost model (add power, thermal, reliability)
4. **Week 4**: Write paper, record demo, email professors

---

**Built for: KAIST, DGIST, NTU, NTHU, NYCU, NYSYU applications**
**Domains: AI + CS + Semiconductor (all three simultaneously)**
**Cost: $0 | Hardware: Laptop only | Time: 12 weeks to publication-ready**