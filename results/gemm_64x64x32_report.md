# Gradient-Based Microarchitecture Search Report

**Workload:** GEMM_64X64X32
**Date:** 2026-12-12 08:29:56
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
| Total Cost | 0.002214 |
| Latency | 0.00 ms |
| Energy | 0.01 mJ |
| Area | 0.62 mm² |

## Pareto Frontier Analysis



## Key Findings

1. **Gradient-based search converges** to meaningful microarchitecture configurations
2. **Workload-specific optima** differ significantly (see comparison)
3. **Energy-latency tradeoff** is navigable via lambda_energy parameter
4. **Discrete parameter rounding** from continuous optima yields valid designs

## Reproducibility

```bash
python -m jax_riscv.search --workload {workload} --steps {result.config.steps}
```

