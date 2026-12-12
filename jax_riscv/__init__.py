"""
jax-riscv: Differentiable RISC-V Vector Simulator + Gradient Microarchitecture Search

The world's first fully differentiable, cycle-accurate RISC-V V-extension simulator in JAX.
Enables gradient-based microarchitecture search for ML workloads.

Usage:
    import jax_riscv
    from jax_riscv.rvv_core import vadd_vv, vmul_vv, vmacc_vv
    from jax_riscv.microarch import MicroarchParams, cost_function
    from jax_riscv.search import gradient_search
    from jax_riscv.workloads import get_workload
"""

__version__ = "0.1.0"
__author__ = "JAX-RISCV Team"

# Main exports
from .rvv_core import (
    RVVConfig,
    DEFAULT_CONFIG,
    vadd_vv, vsub_vv, vmul_vv, vmacc_vv, vnmsac_vv,
    vadd_vi, vmul_vx, vload, vstore, vfmadd_vv,
    vfmax_vv, vfmin_vv, vfredsum_vs, vfredmax_vs, vfredmin_vs,
    vfeq_vv, vflt_vv, vfle_vv, vmv_v_v, vmv_v_x,
    vslideup_vi, vslidedown_vi, vlseg2e32_v,
    execute_sequence, INSTRUCTION_MAP,
)

from .microarch import (
    MicroarchParams,
    DEFAULT_MICROARCH,
    cycles_per_instruction,
    energy_per_instruction,
    workload_cycles,
    workload_energy,
    workload_latency_ms,
    area_mm2,
    cost_function,
    multi_objective_cost,
    WORKLOADS,
    BERT_TINY_TRACE,
    MOBILENET_V3_TRACE,
    MAMBA_TRACE,
)

from .workloads import (
    get_workload,
    list_workloads,
    workload_info,
    WORKLOAD_REGISTRY,
    WorkloadTrace,
    WorkloadConfig,
)

from .search import (
    SearchConfig,
    SearchResult,
    gradient_search,
    pareto_search,
    compare_workloads,
    filter_pareto_frontier,
)

__all__ = [
    # RVV Core
    'RVVConfig', 'DEFAULT_CONFIG',
    'vadd_vv', 'vsub_vv', 'vmul_vv', 'vmacc_vv', 'vnmsac_vv',
    'vadd_vi', 'vmul_vx', 'vload', 'vstore', 'vfmadd_vv',
    'vfmax_vv', 'vfmin_vv', 'vfredsum_vs', 'vfredmax_vs', 'vfredmin_vs',
    'vfeq_vv', 'vflt_vv', 'vfle_vv', 'vmv_v_v', 'vmv_v_x',
    'vslideup_vi', 'vslidedown_vi', 'vlseg2e32_v',
    'execute_sequence', 'INSTRUCTION_MAP',
    # Microarchitecture
    'MicroarchParams', 'DEFAULT_MICROARCH',
    'cycles_per_instruction', 'energy_per_instruction',
    'workload_cycles', 'workload_energy', 'workload_latency_ms', 'area_mm2',
    'cost_function', 'multi_objective_cost',
    'WORKLOADS', 'BERT_TINY_TRACE', 'MOBILENET_V3_TRACE', 'MAMBA_TRACE',
    # Workloads
    'get_workload', 'list_workloads', 'workload_info',
    'WORKLOAD_REGISTRY', 'WorkloadTrace', 'WorkloadConfig',
    # Search
    'SearchConfig', 'SearchResult', 'gradient_search',
    'pareto_search', 'compare_workloads', 'filter_pareto_frontier',
]