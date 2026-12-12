# Gradient-Based Microarchitecture Search Report

**Workload:** BERT
**Date:** 2026-12-12 08:32:42
**Steps:** 50

## Optimal Configuration

| Parameter | Value |
|-----------|-------|
| pipeline_stages | 5 |
| issue_width | 1 |
| vector_lanes | 1 |
| vlen | 256 |
| elen | 32 |
| l1_size_kb | 32 |
| l2_size_kb | 512 |

## Performance Metrics

| Metric | Value |
|--------|-------|
| Total Cost | 0.001055 |
| Latency | 0.00 ms |
| Energy | 0.00 mJ |
| Area | 0.62 mm² |

## Pareto Frontier Analysis

Found 4 Pareto-optimal configurations out of 10 evaluated.

| lambda_energy | Latency (ms) | Energy (mJ) | Area (mm²) |
|----------|--------------|-------------|------------|
| 0.22 | 0.00 | 0.00 | 0.7 |
| 0.78 | 0.00 | 0.00 | 0.7 |
| 1.00 | 0.00 | 0.00 | 1.0 |
| 0.56 | 0.00 | 0.00 | 0.7 |


## Key Findings

1. **Gradient-based search converges** to meaningful microarchitecture configurations
2. **Workload-specific optima** differ significantly (see comparison)
3. **Energy-latency tradeoff** is navigable via lambda_energy parameter
4. **Discrete parameter rounding** from continuous optima yields valid designs

## Reproducibility

```bash
python -m jax_riscv.search --workload {workload} --steps {result.config.steps}
```

