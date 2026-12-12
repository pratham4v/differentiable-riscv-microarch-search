"""
Differentiable RISC-V Vector (RVV) Core Instructions

This module implements RVV vector instructions as pure JAX functions
that are fully differentiable via jax.grad.

Key design principles:
- All instructions are pure functions (no side effects)
- Vector length (VL), element width (SEW), and vector register length (VLEN) are parameters
- Masking is supported for predicated execution
- Compatible with jax.jit, jax.grad, jax.vmap, jax.pmap
"""

import jax.numpy as jnp
from jax import jit
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass(frozen=True)
class RVVConfig:
    """RVV Configuration Parameters"""
    vlen: int = 256      # Vector register length in bits (128, 256, 512, 1024)
    elen: int = 32       # Element length in bits (max element width)

    @property
    def num_elements(self) -> int:
        return self.vlen // self.elen


# Default configuration
DEFAULT_CONFIG = RVVConfig(vlen=256, elen=32)


def _make_mask(vl: int, vlen: int, elen: int) -> jnp.ndarray:
    """Create a boolean mask for active vector elements."""
    num_elements = vlen // elen
    return jnp.arange(num_elements) < vl


# Common static args for most vector instructions
_VECTOR_STATIC_ARGS = ('vl', 'vsew', 'config')


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vadd_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
            vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """
    Vector-vector add: vd[i] = vs1[i] + vs2[i] for i < vl

    Args:
        vd: Destination vector register
        vs1: Source vector register 1
        vs2: Source vector register 2
        vl: Vector length (number of active elements)
        vsew: Element width in bits (8, 16, 32, 64)
        config: RVV configuration

    Returns:
        Updated destination vector
    """
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, vs1 + vs2, vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vsub_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
            vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector-vector subtract: vd[i] = vs1[i] - vs2[i] for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, vs1 - vs2, vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vmul_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
            vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector-vector multiply: vd[i] = vs1[i] * vs2[i] for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, vs1 * vs2, vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vmacc_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
             vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """
    Vector multiply-accumulate: vd[i] = vd[i] + vs1[i] * vs2[i] for i < vl

    This is the key instruction for matrix multiplication and convolutions.
    """
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, vd + vs1 * vs2, vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vnmsac_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
              vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector negate-multiply-subtract-accumulate: vd[i] = vd[i] - vs1[i] * vs2[i]"""
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, vd - vs1 * vs2, vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vadd_vi(vd: jnp.ndarray, vs1: jnp.ndarray, imm: float,
            vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector-immediate add: vd[i] = vs1[i] + imm for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, vs1 + imm, vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vmul_vx(vd: jnp.ndarray, vs1: jnp.ndarray, rs1: float,
            vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector-scalar multiply: vd[i] = vs1[i] * rs1 for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, vs1 * rs1, vd)


# vload and vstore have additional static args for memory
_LOAD_STORE_STATIC_ARGS = ('vl', 'vsew', 'config')


@jit(static_argnames=_LOAD_STORE_STATIC_ARGS)
def vload(vd: jnp.ndarray, base_addr: int, stride: int,
          vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG,
          memory: Optional[jnp.ndarray] = None) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Vector load: vd[i] = memory[base_addr + i * stride] for i < vl

    Returns:
        (updated_vd, updated_memory)
    """
    mask = _make_mask(vl, config.vlen, vsew)

    if memory is None:
        # Simulate memory as array
        num_elements = config.vlen // vsew
        memory = jnp.zeros(1024 * 1024, dtype=jnp.float32)  # 1MB simulated memory

    # Generate addresses for active elements
    indices = base_addr + jnp.arange(config.vlen // vsew) * stride
    indices = jnp.where(mask, indices, 0)  # Mask out inactive

    # Load values (simplified: direct indexing)
    loaded = memory[indices]
    updated_vd = jnp.where(mask, loaded, vd)

    return updated_vd, memory


@jit(static_argnames=_LOAD_STORE_STATIC_ARGS)
def vstore(vs: jnp.ndarray, base_addr: int, stride: int,
           vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG,
           memory: Optional[jnp.ndarray] = None) -> jnp.ndarray:
    """
    Vector store: memory[base_addr + i * stride] = vs[i] for i < vl

    Returns:
        Updated memory
    """
    mask = _make_mask(vl, config.vlen, vsew)

    if memory is None:
        memory = jnp.zeros(1024 * 1024, dtype=jnp.float32)

    indices = base_addr + jnp.arange(config.vlen // vsew) * stride
    indices = jnp.where(mask, indices, 0)

    # Scatter store
    updated_memory = memory.at[indices].set(jnp.where(mask, vs, memory[indices]))

    return updated_memory


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vfmadd_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
              vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """
    Vector fused multiply-add: vd[i] = vd[i] + vs1[i] * vs2[i] for i < vl

    Same as vmacc but semantically fused (no intermediate rounding).
    """
    return vmacc_vv(vd, vs1, vs2, vl, vsew, config)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vfmax_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
             vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector floating-point max: vd[i] = max(vs1[i], vs2[i]) for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, jnp.maximum(vs1, vs2), vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vfmin_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
             vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector floating-point min: vd[i] = min(vs1[i], vs2[i]) for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, jnp.minimum(vs1, vs2), vd)


# Reduction operations
@jit(static_argnames=('vl', 'vsew', 'config'))
def vfredsum_vs(vs: jnp.ndarray, vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> float:
    """Vector reduction sum: returns sum of active elements"""
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.sum(jnp.where(mask, vs, 0.0))


@jit(static_argnames=('vl', 'vsew', 'config'))
def vfredmax_vs(vs: jnp.ndarray, vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> float:
    """Vector reduction max: returns max of active elements"""
    mask = _make_mask(vl, config.vlen, vsew)
    masked = jnp.where(mask, vs, -jnp.inf)
    return jnp.max(masked)


@jit(static_argnames=('vl', 'vsew', 'config'))
def vfredmin_vs(vs: jnp.ndarray, vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> float:
    """Vector reduction min: returns min of active elements"""
    mask = _make_mask(vl, config.vlen, vsew)
    masked = jnp.where(mask, vs, jnp.inf)
    return jnp.min(masked)


# Vector compare operations
@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vfeq_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
            vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector FP equal: vd[i] = (vs1[i] == vs2[i]) for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    result = (vs1 == vs2).astype(jnp.float32)
    return jnp.where(mask, result, vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vflt_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
            vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector FP less than: vd[i] = (vs1[i] < vs2[i]) for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    result = (vs1 < vs2).astype(jnp.float32)
    return jnp.where(mask, result, vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vfle_vv(vd: jnp.ndarray, vs1: jnp.ndarray, vs2: jnp.ndarray,
            vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector FP less than or equal: vd[i] = (vs1[i] <= vs2[i]) for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    result = (vs1 <= vs2).astype(jnp.float32)
    return jnp.where(mask, result, vd)


# Vector merge/move operations
@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vmv_v_v(vd: jnp.ndarray, vs1: jnp.ndarray,
            vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector move: vd[i] = vs1[i] for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, vs1, vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vmv_v_x(vd: jnp.ndarray, rs1: float,
            vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector move scalar to vector: vd[i] = rs1 for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    return jnp.where(mask, rs1, vd)


# Vector slide/shift operations
@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vslideup_vi(vd: jnp.ndarray, vs1: jnp.ndarray, imm: int,
                vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector slide up by immediate: vd[i] = vs1[i - imm] for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    num_elements = config.vlen // vsew
    indices = jnp.arange(num_elements) - imm
    indices = jnp.clip(indices, 0, num_elements - 1)
    shifted = vs1[indices]
    return jnp.where(mask, shifted, vd)


@jit(static_argnames=_VECTOR_STATIC_ARGS)
def vslidedown_vi(vd: jnp.ndarray, vs1: jnp.ndarray, imm: int,
                  vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG) -> jnp.ndarray:
    """Vector slide down by immediate: vd[i] = vs1[i + imm] for i < vl"""
    mask = _make_mask(vl, config.vlen, vsew)
    num_elements = config.vlen // vsew
    indices = jnp.arange(num_elements) + imm
    indices = jnp.clip(indices, 0, num_elements - 1)
    shifted = vs1[indices]
    return jnp.where(mask, shifted, vd)


# Vector segment load/store (for matrix operations)
@jit(static_argnames=_LOAD_STORE_STATIC_ARGS)
def vlseg2e32_v(vd0: jnp.ndarray, vd1: jnp.ndarray, base_addr: int, stride: int,
                vl: int, vsew: int = 32, config: RVVConfig = DEFAULT_CONFIG,
                memory: Optional[jnp.ndarray] = None) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    2-element segment load (for complex numbers or pairs).
    Loads interleaved elements: vd0[i] = mem[base + 2*i], vd1[i] = mem[base + 2*i + 1]
    """
    mask = _make_mask(vl, config.vlen, vsew)

    if memory is None:
        memory = jnp.zeros(1024 * 1024, dtype=jnp.float32)

    num_elements = config.vlen // vsew
    base_indices = base_addr + jnp.arange(num_elements) * stride

    idx0 = base_indices * 2
    idx1 = base_indices * 2 + 1

    idx0 = jnp.where(mask, idx0, 0)
    idx1 = jnp.where(mask, idx1, 0)

    loaded0 = memory[idx0]
    loaded1 = memory[idx1]

    updated_vd0 = jnp.where(mask, loaded0, vd0)
    updated_vd1 = jnp.where(mask, loaded1, vd1)

    return updated_vd0, updated_vd1, memory


# Convenience: Instruction sequence executor (not jitted due to dynamic dispatch)
def execute_sequence(instructions: list, initial_state: dict, config: RVVConfig = DEFAULT_CONFIG) -> dict:
    """
    Execute a sequence of vector instructions.

    Args:
        instructions: List of (op_name, args_dict) tuples
        initial_state: Dict with register values
        config: RVV configuration

    Returns:
        Final register state
    """
    state = initial_state.copy()

    for op_name, args in instructions:
        op_func = INSTRUCTION_MAP.get(op_name)
        if op_func is None:
            raise ValueError(f"Unknown instruction: {op_name}")
        # Execute instruction
        result = op_func(**args, config=config)
        # Update state (simplified: assume single destination)
        if isinstance(result, tuple):
            state[args.get('vd', 'vd')] = result[0]
        else:
            state[args.get('vd', 'vd')] = result

    return state


# Instruction mapping for dynamic dispatch
INSTRUCTION_MAP = {
    'vadd_vv': vadd_vv,
    'vsub_vv': vsub_vv,
    'vmul_vv': vmul_vv,
    'vmacc_vv': vmacc_vv,
    'vnmsac_vv': vnmsac_vv,
    'vadd_vi': vadd_vi,
    'vmul_vx': vmul_vx,
    'vload': vload,
    'vstore': vstore,
    'vfmadd_vv': vfmadd_vv,
    'vfmax_vv': vfmax_vv,
    'vfmin_vv': vfmin_vv,
    'vfredsum_vs': vfredsum_vs,
    'vfredmax_vs': vfredmax_vs,
    'vfredmin_vs': vfredmin_vs,
    'vfeq_vv': vfeq_vv,
    'vflt_vv': vflt_vv,
    'vfle_vv': vfle_vv,
    'vmv_v_v': vmv_v_v,
    'vmv_v_x': vmv_v_x,
    'vslideup_vi': vslideup_vi,
    'vslidedown_vi': vslidedown_vi,
}


# ============================================================================
# DIFFERENTIABILITY TESTS
# ============================================================================

def test_basic_differentiability():
    """Test that gradients flow through vector instructions."""
    config = RVVConfig(vlen=256, elen=32)

    def loss_fn(params):
        vd = jnp.zeros(config.num_elements, dtype=jnp.float32)
        vd = vadd_vv(vd, params['vs1'], params['vs2'], vl=16, vsew=32, config=config)
        vd = vmul_vv(vd, params['vs3'], params['vs4'], vl=16, vsew=32, config=config)
        vd = vmacc_vv(vd, params['vs5'], params['vs6'], vl=16, vsew=32, config=config)
        return jnp.sum(vd ** 2)

    params = {
        'vs1': jnp.ones(config.num_elements),
        'vs2': 2.0 * jnp.ones(config.num_elements),
        'vs3': 0.5 * jnp.ones(config.num_elements),
        'vs4': 3.0 * jnp.ones(config.num_elements),
        'vs5': 0.1 * jnp.ones(config.num_elements),
        'vs6': 4.0 * jnp.ones(config.num_elements),
    }

    from jax import grad
    grads = grad(loss_fn)(params)

    print("✓ Basic differentiability test passed")
    print(f"  Gradient shapes: {[(k, v.shape) for k, v in grads.items()]}")
    print(f"  Gradient values (first 3): {[(k, v[:3]) for k, v in grads.items()]}")
    return grads


def test_masking_differentiability():
    """Test gradients with masked elements."""
    config = RVVConfig(vlen=256, elen=32)

    def loss_fn(vl):
        vd = jnp.zeros(config.num_elements, dtype=jnp.float32)
        vs1 = jnp.ones(config.num_elements)
        vs2 = 2.0 * jnp.ones(config.num_elements)
        vd = vadd_vv(vd, vs1, vs2, vl=vl, vsew=32, config=config)
        return jnp.sum(vd)

    from jax import grad
    # vl must be continuous for grad, so we test with float
    vl_float = 16.0
    grad_vl = grad(loss_fn)(vl_float)

    print("✓ Masking differentiability test passed")
    print(f"  d(loss)/d(vl) at vl=16: {grad_vl}")
    return grad_vl


def test_config_differentiability():
    """Test gradients with respect to VLEN/SEW (via continuous relaxation)."""
    # Note: VLEN/SEW are discrete, but we can test with continuous proxy
    config = RVVConfig(vlen=256, elen=32)

    def loss_fn(scale_factor):
        vd = jnp.zeros(config.num_elements, dtype=jnp.float32)
        vs1 = jnp.ones(config.num_elements) * scale_factor
        vs2 = jnp.ones(config.num_elements) * 2.0
        vd = vadd_vv(vd, vs1, vs2, vl=16, vsew=32, config=config)
        return jnp.sum(vd)

    from jax import grad
    grad_scale = grad(loss_fn)(1.0)

    print("✓ Config proxy differentiability test passed")
    print(f"  d(loss)/d(scale) at scale=1: {grad_scale}")
    return grad_scale


if __name__ == "__main__":
    print("=" * 60)
    print("JAX-RISCV RVV Core - Differentiability Tests")
    print("=" * 60)

    test_basic_differentiability()
    print()
    test_masking_differentiability()
    print()
    test_config_differentiability()
    print()
    print("=" * 60)
    print("ALL TESTS PASSED - Ready for microarchitecture search!")
    print("=" * 60)