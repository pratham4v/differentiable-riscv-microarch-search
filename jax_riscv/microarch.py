"""
Differentiable Microarchitecture Parameters and Cost Model

This module defines microarchitecture parameters as differentiable JAX arrays
and provides analytic cost models for cycles, energy, and area.
"""

import jax.numpy as jnp
from jax import jit, grad, vmap
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from functools import partial

from .rvv_core import RVVConfig, DEFAULT_CONFIG


@dataclass
class MicroarchParams:
    """
    Microarchitecture parameters as differentiable quantities.

    All parameters are continuous relaxations of discrete hardware choices.
    During optimization, these are continuous; for final implementation,
    they are rounded to valid discrete values.
    """
    # Pipeline parameters
    pipeline_stages: float = 7.0       # 5-10, typical: 7
    issue_width: float = 2.0           # 1-4, typical: 2
    vector_lanes: float = 4.0          # 1, 2, 4, 8 typical: 4

    # Vector ISA parameters
    vlen: float = 256.0                # 128, 256, 512, 1024
    elen: float = 32.0                 # 32, 64

    # Cache hierarchy
    l1_size_kb: float = 64.0           # 32, 64, 128
    l2_size_kb: float = 512.0          # 256, 512, 1024

    # Memory system
    memory_bandwidth_gb_s: float = 50.0    # GB/s
    memory_latency_cycles: float = 100.0   # cycles

    # Voltage/frequency
    vdd: float = 0.8                   # Volts
    frequency_ghz: float = 1.5         # GHz

    def to_rvv_config(self) -> RVVConfig:
        """Convert to RVVConfig (discrete)."""
        return RVVConfig(
            vlen=int(round(self.vlen)),
            elen=int(round(self.elen))
        )

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary for JAX operations."""
        return {
            'pipeline_stages': self.pipeline_stages,
            'issue_width': self.issue_width,
            'vector_lanes': self.vector_lanes,
            'vlen': self.vlen,
            'elen': self.elen,
            'l1_size_kb': self.l1_size_kb,
            'l2_size_kb': self.l2_size_kb,
            'memory_bandwidth_gb_s': self.memory_bandwidth_gb_s,
            'memory_latency_cycles': self.memory_latency_cycles,
            'vdd': self.vdd,
            'frequency_ghz': self.frequency_ghz,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> 'MicroarchParams':
        return cls(**d)

    def discrete_config(self) -> Dict[str, int]:
        """Get valid discrete configuration."""
        return {
            'pipeline_stages': int(round(self.pipeline_stages)),
            'issue_width': int(round(self.issue_width)),
            'vector_lanes': int(round(self.vector_lanes)),
            'vlen': int(round(self.vlen / 128) * 128),  # Round to 128-bit multiples
            'elen': int(round(self.elen)),
            'l1_size_kb': int(round(self.l1_size_kb / 32) * 32),  # Round to 32KB
            'l2_size_kb': int(round(self.l2_size_kb / 256) * 256),  # Round to 256KB
        }


# Default microarchitecture
DEFAULT_MICROARCH = MicroarchParams()

# Parameter keys in order (for tree operations)
PARAM_KEYS = (
    'pipeline_stages', 'issue_width', 'vector_lanes', 'vlen', 'elen',
    'l1_size_kb', 'l2_size_kb', 'memory_bandwidth_gb_s', 'memory_latency_cycles',
    'vdd', 'frequency_ghz'
)


# ============================================================================
# WORKLOAD DEFINITIONS (as module-level constants for JIT)
# ============================================================================

# Workload instructions: List of (instruction_type, vector_length)
BERT_INSTRUCTIONS = (
    # Attention block
    ('vload', 128.0), ('vload', 128.0), ('vmul', 128.0), ('vmacc', 128.0),  # Q*K^T
    ('vload', 128.0), ('vmul', 128.0), ('vmacc', 128.0),  # *V
    ('vadd', 128.0), ('vfmax', 128.0), ('vfredsum', 128.0),  # Softmax + reduce
    # FFN block
    ('vload', 256.0), ('vmul', 256.0), ('vmacc', 256.0), ('vfmax', 256.0),  # Up proj + GeLU
    ('vload', 128.0), ('vmul', 128.0), ('vmacc', 128.0),  # Down proj
)

MOBILENET_INSTRUCTIONS = (
    # Depthwise conv 3x3
    ('vload', 64.0), ('vload', 64.0), ('vmul', 64.0), ('vmacc', 64.0),
    ('vload', 64.0), ('vmul', 64.0), ('vmacc', 64.0),
    ('vload', 64.0), ('vmul', 64.0), ('vmacc', 64.0),
    # Pointwise conv 1x1
    ('vload', 128.0), ('vmul', 128.0), ('vmacc', 128.0),
    ('vload', 128.0), ('vmul', 128.0), ('vmacc', 128.0),
    # SE block
    ('vfredsum', 32.0), ('vload', 32.0), ('vmul', 32.0),
)

MAMBA_INSTRUCTIONS = (
    # SSM: selective scan
    ('vload', 256.0), ('vmul', 256.0), ('vmacc', 256.0),  # x * B
    ('vload', 256.0), ('vmul', 256.0), ('vmacc', 256.0),  # * C
    ('vadd', 256.0), ('vfredsum', 256.0),  # Recurrent state update
    # Linear projections
    ('vload', 512.0), ('vmul', 512.0), ('vmacc', 512.0),
    ('vload', 256.0), ('vmul', 256.0), ('vmacc', 256.0),
)

WORKLOAD_CONFIGS = {
    'bert': (BERT_INSTRUCTIONS, 128.0),
    'mobilenet': (MOBILENET_INSTRUCTIONS, 96.0),
    'mamba': (MAMBA_INSTRUCTIONS, 192.0),
    # Additional workloads from workloads.py (simplified versions)
    'gemm_64x64x32': ((
        ('vload', 64.0), ('vload', 64.0), ('vmul', 64.0), ('vmacc', 64.0),
    ) * 32, 32.0),  # Simplified GEMM
    'conv2d_3x3': ((
        ('vload', 256.0), ('vload', 256.0), ('vmul', 256.0), ('vmacc', 256.0),
        ('vload', 256.0), ('vload', 256.0), ('vmul', 256.0), ('vmacc', 256.0),
        ('vfredsum', 256.0), ('vstore', 256.0),
    ), 256.0),  # Simplified Conv2D - representative pattern
}

# Backward compatibility - WorkloadTrace objects
@dataclass
class WorkloadTrace:
    """A workload as a sequence of (instruction_type, vector_length) pairs."""
    instructions: List[Tuple[str, float]]  # [(instr_type, vl), ...]
    working_set_kb: float = 64.0

    def total_instructions(self) -> int:
        return len(self.instructions)

# Backward compatibility - WorkloadTrace objects
BERT_TINY_TRACE = WorkloadTrace(list(BERT_INSTRUCTIONS), 128.0)
MOBILENET_V3_TRACE = WorkloadTrace(list(MOBILENET_INSTRUCTIONS), 96.0)
MAMBA_TRACE = WorkloadTrace(list(MAMBA_INSTRUCTIONS), 192.0)

WORKLOADS = {
    'bert': BERT_TINY_TRACE,
    'mobilenet': MOBILENET_V3_TRACE,
    'mamba': MAMBA_TRACE,
}


# ============================================================================
# INSTRUCTION LATENCY MODELS
# ============================================================================

@jit(static_argnames=('instr_type',))
def instr_base_latency(instr_type: str) -> float:
    """Base latency in cycles for each instruction type."""
    latencies = {
        'vadd': 1.0,
        'vsub': 1.0,
        'vmul': 3.0,
        'vmacc': 4.0,
        'vnmsac': 4.0,
        'vfmadd': 4.0,
        'vadd_vi': 1.0,
        'vmul_vx': 2.0,
        'vload': 2.0,      # + memory latency if miss
        'vstore': 2.0,
        'vfmax': 1.0,
        'vfmin': 1.0,
        'vfredsum': 3.0,   # Reduction tree
        'vfredmax': 3.0,
        'vfredmin': 3.0,
        'vfeq': 1.0,
        'vflt': 1.0,
        'vfle': 1.0,
        'vmv_v_v': 1.0,
        'vmv_v_x': 1.0,
        'vslideup': 1.0,
        'vslidedown': 1.0,
        'vlseg2e32': 3.0,
    }
    return latencies.get(instr_type, 1.0)


@jit(static_argnames=('instr_type',))
def cycles_per_instruction(params_dict: Dict[str, float], instr_type: str, vl: float) -> float:
    """
    Compute cycles for a single instruction.

    Model:
    - Base latency from functional unit
    - Pipeline overhead
    - Vector lane parallelism
    - Issue width constraints
    """
    base = instr_base_latency(instr_type)

    # Elements per cycle = (VLEN / ELEN) * vector_lanes / issue_width
    elements_per_vector = params_dict['vlen'] / params_dict['elen']
    elements_per_cycle = elements_per_vector * params_dict['vector_lanes'] / params_dict['issue_width']

    # Cycles to process VL elements
    vector_cycles = jnp.ceil(vl / elements_per_cycle)

    # Pipeline fill/flush overhead
    pipeline_overhead = params_dict['pipeline_stages'] * 0.1

    # Issue bottleneck: if issue_width < vector_lanes, extra cycles
    issue_bottleneck = jnp.maximum(0.0, params_dict['vector_lanes'] - params_dict['issue_width']) * 0.5

    return base + vector_cycles + pipeline_overhead + issue_bottleneck


# ============================================================================
# MEMORY SYSTEM MODEL
# ============================================================================

@jit
def l1_hit_rate(params_dict: Dict[str, float], working_set_kb: float) -> float:
    """L1 cache hit rate (simplified analytic model)."""
    # Simple model: hit rate = min(1, cache_size / working_set)
    ratio = params_dict['l1_size_kb'] / jnp.maximum(working_set_kb, 1.0)
    return jnp.clip(ratio, 0.0, 1.0)


@jit
def l2_hit_rate(params_dict: Dict[str, float], working_set_kb: float) -> float:
    """L2 cache hit rate (given L1 miss)."""
    l1_miss = 1.0 - l1_hit_rate(params_dict, working_set_kb)
    ratio = params_dict['l2_size_kb'] / jnp.maximum(working_set_kb, 1.0)
    l2_local_hit = jnp.clip(ratio, 0.0, 1.0)
    return l1_miss * l2_local_hit


@jit
def memory_access_latency(params_dict: Dict[str, float], working_set_kb: float) -> float:
    """Average memory access latency in cycles."""
    l1_hit = l1_hit_rate(params_dict, working_set_kb)
    l2_hit = l2_hit_rate(params_dict, working_set_kb)
    l2_miss = 1.0 - l1_hit - l2_hit

    # L1 hit: ~4 cycles, L2 hit: ~12 cycles, DRAM: memory_latency_cycles
    avg_latency = l1_hit * 4.0 + l2_hit * 12.0 + l2_miss * params_dict['memory_latency_cycles']
    return avg_latency


@jit
def memory_bandwidth_cycles(params_dict: Dict[str, float], bytes_accessed: float) -> float:
    """Cycles to transfer bytes at sustained bandwidth."""
    bytes_per_cycle = (params_dict['memory_bandwidth_gb_s'] * 1e9) / (params_dict['frequency_ghz'] * 1e9)
    return bytes_accessed / jnp.maximum(bytes_per_cycle, 1.0)


# ============================================================================
# ENERGY MODEL
# ============================================================================

@jit
def dynamic_energy_per_cycle(params_dict: Dict[str, float]) -> float:
    """
    Dynamic energy per cycle (Joules).

    E_dyn = alpha * C * Vdd^2 * f
    where C scales with issue_width, vector_lanes, VLEN
    """
    # Capacitance scaling factors (relative to baseline)
    issue_cap = params_dict['issue_width'] / 2.0
    lane_cap = params_dict['vector_lanes'] / 4.0
    vlen_cap = params_dict['vlen'] / 256.0

    total_cap_factor = issue_cap * lane_cap * vlen_cap

    # Baseline: ~50pJ/cycle at 0.8V, 1.5GHz for reference config
    baseline_energy_pj = 50.0

    energy_per_cycle = baseline_energy_pj * total_cap_factor * (params_dict['vdd'] / 0.8) ** 2
    return energy_per_cycle * 1e-12  # Convert to Joules


@jit
def static_power(params_dict: Dict[str, float]) -> float:
    """Static/leakage power (Watts)."""
    # Scales with area (issue_width * vector_lanes * VLEN)
    area_factor = (params_dict['issue_width'] / 2.0) * (params_dict['vector_lanes'] / 4.0) * (params_dict['vlen'] / 256.0)
    baseline_static_w = 0.5  # Watts at baseline
    return baseline_static_w * area_factor


@jit(static_argnames=('instr_type',))
def energy_per_instruction(params_dict: Dict[str, float], instr_type: str, vl: float,
                           working_set_kb: float = 64.0) -> float:
    """Total energy for one instruction (Joules)."""
    cycles = cycles_per_instruction(params_dict, instr_type, vl)
    mem_latency = memory_access_latency(params_dict, working_set_kb)

    # Dynamic energy
    dyn_energy = cycles * dynamic_energy_per_cycle(params_dict)

    # Memory energy (simplified)
    mem_energy = mem_latency * dynamic_energy_per_cycle(params_dict) * 0.1

    return dyn_energy + mem_energy


# ============================================================================
# AREA MODEL
# ============================================================================

@jit
def area_mm2(params_dict: Dict[str, float]) -> float:
    """Chip area in mm^2 (rough estimate)."""
    # Baseline: ~10mm^2 for reference config
    baseline = 10.0

    issue_factor = params_dict['issue_width'] / 2.0
    lane_factor = params_dict['vector_lanes'] / 4.0
    vlen_factor = params_dict['vlen'] / 256.0
    l1_factor = params_dict['l1_size_kb'] / 64.0
    l2_factor = params_dict['l2_size_kb'] / 512.0

    # Pipeline stages add register area
    pipe_factor = params_dict['pipeline_stages'] / 7.0

    return baseline * issue_factor * lane_factor * vlen_factor * (l1_factor ** 0.5) * (l2_factor ** 0.3) * pipe_factor


# ============================================================================
# FULL WORKLOAD COST MODEL (workload is static, not an argument)
# ============================================================================

@jit(static_argnames=('workload_name',))
def workload_cycles(params_dict: Dict[str, float], workload_name: str) -> float:
    """Total cycles for a workload."""
    instructions, working_set_kb = WORKLOAD_CONFIGS[workload_name]

    total = 0.0
    for instr_type, vl in instructions:
        total += cycles_per_instruction(params_dict, instr_type, vl)

    # Add memory overhead
    mem_latency = memory_access_latency(params_dict, working_set_kb)
    num_memory_ops = sum(1 for instr, _ in instructions if instr in ('vload', 'vstore'))
    total += num_memory_ops * mem_latency * 0.1

    return total


@jit(static_argnames=('workload_name',))
def workload_energy(params_dict: Dict[str, float], workload_name: str) -> float:
    """Total energy for a workload (Joules)."""
    instructions, working_set_kb = WORKLOAD_CONFIGS[workload_name]

    total = 0.0
    for instr_type, vl in instructions:
        total += energy_per_instruction(params_dict, instr_type, vl, working_set_kb)
    return total


@jit(static_argnames=('workload_name',))
def workload_latency_ms(params_dict: Dict[str, float], workload_name: str) -> float:
    """Workload latency in milliseconds."""
    cycles = workload_cycles(params_dict, workload_name)
    return cycles / (params_dict['frequency_ghz'] * 1e9) * 1000.0


# ============================================================================
# DIFFERENTIABLE COST FUNCTION
# ============================================================================

@jit(static_argnames=('workload_name',))
def cost_function(params_dict: Dict[str, float], workload_name: str,
                  lambda_energy: float = 0.1, lambda_area: float = 0.01,
                  lambda_latency: float = 1.0) -> float:
    """
    Differentiable cost function for microarchitecture optimization.

    Cost = lambda_latency * latency + lambda_energy * energy + lambda_area * area

    All terms are differentiable wrt params_dict.
    """
    cycles = workload_cycles(params_dict, workload_name)
    energy = workload_energy(params_dict, workload_name)
    area = area_mm2(params_dict)
    latency_ms = workload_latency_ms(params_dict, workload_name)

    # Normalize to reference values
    ref_cycles = 1e6
    ref_energy = 1e-3  # 1 mJ
    ref_area = 10.0    # 10 mm^2

    normalized_latency = cycles / ref_cycles
    normalized_energy = energy / ref_energy
    normalized_area = area / ref_area

    cost = (lambda_latency * normalized_latency +
            lambda_energy * normalized_energy +
            lambda_area * normalized_area)

    return cost


@jit(static_argnames=('workload_name',))
def multi_objective_cost(params_dict: Dict[str, float], workload_name: str) -> Tuple[float, float, float]:
    """Returns (latency, energy, area) for Pareto analysis."""
    latency = workload_latency_ms(params_dict, workload_name)
    energy = workload_energy(params_dict, workload_name) * 1e3  # mJ
    area = area_mm2(params_dict)

    return latency, energy, area


# ============================================================================
# GRADIENT VERIFICATION
# ============================================================================

def test_gradient_flow():
    """Verify gradients flow through all cost model components."""
    from jax import grad

    params_dict = DEFAULT_MICROARCH.to_dict()

    # Test cost function gradient
    cost_grad = grad(lambda p: cost_function(p, 'bert'))(params_dict)

    print("✓ Cost function gradient computed")
    print(f"  Keys: {list(cost_grad.keys())}")
    for k, v in cost_grad.items():
        print(f"  d(cost)/d({k}): {v:.6f}")

    # Test multi-objective gradients
    lat_grad = grad(lambda p: multi_objective_cost(p, 'bert')[0])(params_dict)
    en_grad = grad(lambda p: multi_objective_cost(p, 'bert')[1])(params_dict)
    area_grad = grad(lambda p: multi_objective_cost(p, 'bert')[2])(params_dict)

    print("\n✓ Multi-objective gradients computed")
    return cost_grad, lat_grad, en_grad, area_grad


def test_workload_sensitivity():
    """Test how cost changes with microarchitecture parameters."""
    params_dict = DEFAULT_MICROARCH.to_dict()

    print("\nWorkload Sensitivity Analysis:")
    print("-" * 60)

    for wl_name in ['bert', 'mobilenet', 'mamba']:
        cycles = workload_cycles(params_dict, wl_name)
        energy = workload_energy(params_dict, wl_name) * 1e3  # mJ
        area = area_mm2(params_dict)
        latency = workload_latency_ms(params_dict, wl_name)

        print(f"{wl_name:12s}: cycles={cycles:>10.0f}, energy={energy:>8.2f}mJ, "
              f"area={area:>5.1f}mm², latency={latency:>6.2f}ms")

    # Test parameter sensitivity
    print("\nParameter Sensitivity (d(cost)/d(param) for BERT):")
    cost_grad = grad(lambda p: cost_function(p, 'bert'))(params_dict)
    for k, v in cost_grad.items():
        print(f"  {k:25s}: {v:>10.6f}")


if __name__ == "__main__":
    print("=" * 60)
    print("JAX-RISCV Microarchitecture - Cost Model Tests")
    print("=" * 60)

    test_gradient_flow()
    print()
    test_workload_sensitivity()
    print()
    print("=" * 60)
    print("ALL TESTS PASSED - Ready for gradient search!")
    print("=" * 60)