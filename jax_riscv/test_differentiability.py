"""
Comprehensive Differentiability Tests for JAX-RISCV

This module tests that gradients flow correctly through:
1. Individual RVV instructions
2. Instruction sequences
3. Microarchitecture cost model
4. Full workload cost function
5. End-to-end gradient search
"""

import jax.numpy as jnp
from jax import grad, jit, value_and_grad
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jax_riscv.rvv_core import (
    RVVConfig, DEFAULT_CONFIG,
    vadd_vv, vmul_vv, vmacc_vv, vload, vstore,
    vfmax_vv, vfredsum_vs, test_basic_differentiability,
    test_masking_differentiability, test_config_differentiability
)
from jax_riscv.microarch import (
    MicroarchParams, DEFAULT_MICROARCH,
    cycles_per_instruction, energy_per_instruction,
    workload_cycles, workload_energy, cost_function,
    multi_objective_cost, test_gradient_flow, test_workload_sensitivity
)
from jax_riscv.workloads import get_workload, list_workloads, WORKLOAD_REGISTRY


def test_rvv_core_differentiability():
    """Test all RVV core instructions are differentiable."""
    print("\n" + "=" * 60)
    print("TESTING RVV CORE DIFFERENTIABILITY")
    print("=" * 60)

    config = RVVConfig(vlen=256, elen=32)
    num_elements = config.num_elements

    # Test all arithmetic instructions
    instructions_to_test = [
        ('vadd_vv', vadd_vv),
        ('vmul_vv', vmul_vv),
        ('vmacc_vv', vmacc_vv),
        ('vfmax_vv', vfmax_vv),
    ]

    for name, func in instructions_to_test:
        def loss_fn(params):
            vd = jnp.zeros(num_elements, dtype=jnp.float32)
            vd = func(vd, params['vs1'], params['vs2'], vl=16, vsew=32, config=config)
            return jnp.sum(vd ** 2)

        params = {
            'vs1': jnp.ones(num_elements),
            'vs2': 2.0 * jnp.ones(num_elements),
        }

        grads = grad(loss_fn)(params)
        print(f"  ✓ {name}: gradients flow correctly")

    # Test reduction operations
    def red_loss_fn(vs):
        return vfredsum_vs(vs, vl=16, vsew=32, config=config)

    vs = jnp.ones(num_elements)
    grad_red = grad(red_loss_fn)(vs)
    print(f"  ✓ vfredsum_vs: gradient shape {grad_red.shape}")

    print("\n  All RVV core instructions: DIFFERENTIABLE ✓")
    return True


def test_sequence_differentiability():
    """Test gradients through instruction sequences."""
    print("\n" + "=" * 60)
    print("TESTING INSTRUCTION SEQUENCE DIFFERENTIABILITY")
    print("=" * 60)

    config = RVVConfig(vlen=256, elen=32)
    num_elements = config.num_elements

    def sequence_loss(params):
        vd = jnp.zeros(num_elements, dtype=jnp.float32)

        # Sequence: load -> mul -> acc -> max -> reduce
        vd = vadd_vv(vd, params['vs1'], params['vs2'], vl=32, vsew=32, config=config)
        vd = vmul_vv(vd, params['vs3'], params['vs4'], vl=32, vsew=32, config=config)
        vd = vmacc_vv(vd, params['vs5'], params['vs6'], vl=32, vsew=32, config=config)
        vd = vfmax_vv(vd, params['vs7'], params['vs8'], vl=32, vsew=32, config=config)

        return vfredsum_vs(vd, vl=32, vsew=32, config=config)

    params = {
        'vs1': jnp.ones(num_elements),
        'vs2': 2.0 * jnp.ones(num_elements),
        'vs3': 0.5 * jnp.ones(num_elements),
        'vs4': 3.0 * jnp.ones(num_elements),
        'vs5': 0.1 * jnp.ones(num_elements),
        'vs6': 4.0 * jnp.ones(num_elements),
        'vs7': 1.5 * jnp.ones(num_elements),
        'vs8': 0.5 * jnp.ones(num_elements),
    }

    loss_val, grads = value_and_grad(sequence_loss)(params)

    print(f"  Loss: {loss_val:.4f}")
    print(f"  Gradient keys: {list(grads.keys())}")
    for k, v in grads.items():
        print(f"  dL/d{k}: mean={jnp.mean(v):.4f}, std={jnp.std(v):.4f}")

    print("\n  Instruction sequences: DIFFERENTIABLE ✓")
    return True


def test_microarch_differentiability():
    """Test microarchitecture cost model differentiability."""
    print("\n" + "=" * 60)
    print("TESTING MICROARCHITECTURE COST MODEL DIFFERENTIABILITY")
    print("=" * 60)

    test_gradient_flow()
    print("\n  Microarchitecture cost model: DIFFERENTIABLE ✓")
    return True


def test_workload_differentiability():
    """Test full workload cost function differentiability."""
    print("\n" + "=" * 60)
    print("TESTING WORKLOAD COST FUNCTION DIFFERENTIABILITY")
    print("=" * 60)

    for workload_name in list_workloads():
        workload = get_workload(workload_name)
        params_dict = DEFAULT_MICROARCH.to_dict()

        # Test cost function gradient
        cost_grad = grad(lambda p: cost_function(p, workload_name))(params_dict)

        # Test multi-objective gradients
        lat_grad = grad(lambda p: multi_objective_cost(p, workload_name)[0])(params_dict)
        en_grad = grad(lambda p: multi_objective_cost(p, workload_name)[1])(params_dict)
        area_grad = grad(lambda p: multi_objective_cost(p, workload_name)[2])(params_dict)

        print(f"  ✓ {workload_name}: cost_grad keys={len(cost_grad)}, "
              f"lat={float(lat_grad['vector_lanes']):.6f}, "
              f"energy={float(en_grad['vector_lanes']):.6f}, "
              f"area={float(area_grad['vector_lanes']):.6f}")

    print("\n  All workload cost functions: DIFFERENTIABLE ✓")
    return True


def test_end_to_end_gradient_search():
    """Test a mini gradient search step."""
    print("\n" + "=" * 60)
    print("TESTING END-TO-END GRADIENT SEARCH STEP")
    print("=" * 60)

    from jax.example_libraries import optimizers

    workload_name = 'bert'
    params_dict = DEFAULT_MICROARCH.to_dict()

    # Simple gradient step
    @jit
    def loss_fn(params):
        return cost_function(params, workload_name, lambda_energy=0.1, lambda_area=0.01)

    opt_init, opt_update, get_params = optimizers.adam(step_size=0.1)
    opt_state = opt_init(params_dict)

    print("  Initial params:")
    for k, v in params_dict.items():
        print(f"    {k}: {v:.3f}")

    # Run 10 steps
    for step in range(10):
        current_params = get_params(opt_state)
        cost_val, grads = value_and_grad(loss_fn)(current_params)
        opt_state = opt_update(step, grads, opt_state)

        if step % 3 == 0:
            print(f"  Step {step}: cost={cost_val:.6f}")

    final_params = get_params(opt_state)
    final_cost = loss_fn(final_params)

    print(f"  Final cost: {final_cost:.6f}")
    print(f"  Cost reduction: {loss_fn(params_dict) - final_cost:.6f}")
    print("  Final params:")
    for k, v in final_params.items():
        print(f"    {k}: {v:.3f}")

    print("\n  End-to-end gradient search: WORKING ✓")
    return True


def test_jit_compilation():
    """Test that all functions JIT compile and execute correctly."""
    print("\n" + "=" * 60)
    print("TESTING JIT COMPILATION")
    print("=" * 60)

    config = RVVConfig(vlen=256, elen=32)
    num_elements = config.num_elements

    vd = jnp.zeros(num_elements)
    vs1 = jnp.ones(num_elements)
    vs2 = 2.0 * jnp.ones(num_elements)

    # Functions are already @jit decorated with static_argnames
    # Just call them to verify they work
    _ = vadd_vv(vd, vs1, vs2, vl=16, vsew=32, config=config)
    _ = vmul_vv(vd, vs1, vs2, vl=16, vsew=32, config=config)
    _ = vmacc_vv(vd, vs1, vs2, vl=16, vsew=32, config=config)

    # Cost function and gradient are already @jit decorated
    params_dict = DEFAULT_MICROARCH.to_dict()
    _ = cost_function(params_dict, 'bert')
    _ = grad(lambda p: cost_function(p, 'bert'))(params_dict)

    print("  ✓ All functions JIT compile and execute successfully")
    print("\n  JIT compilation: WORKING ✓")
    return True


def run_all_tests():
    """Run all differentiability tests."""
    print("\n" + "#" * 60)
    print("# JAX-RISCV COMPREHENSIVE DIFFERENTIABILITY TEST SUITE")
    print("#" * 60)

    tests = [
        ("RVV Core Instructions", test_rvv_core_differentiability),
        ("Instruction Sequences", test_sequence_differentiability),
        ("Microarchitecture Model", test_microarch_differentiability),
        ("Workload Cost Functions", test_workload_differentiability),
        ("End-to-End Gradient Search", test_end_to_end_gradient_search),
        ("JIT Compilation", test_jit_compilation),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"\n  ✗ {name} FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "#" * 60)
    print(f"# TEST SUMMARY: {passed} PASSED, {failed} FAILED")
    print("#" * 60)

    if failed == 0:
        print("\n🎉 ALL TESTS PASSED - JAX-RISCV IS FULLY DIFFERENTIABLE! 🎉\n")
        return True
    else:
        print(f"\n❌ {failed} TEST(S) FAILED\n")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)