"""
ML Workload Traces for RISC-V Vector Microarchitecture Search

This module defines instruction traces for representative ML workloads
that can be executed on the differentiable RISC-V Vector simulator.

Each workload is represented as a sequence of (instruction_type, vector_length) pairs
with associated working set size for memory modeling.
"""

import jax.numpy as jnp
from jax import jit
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from .microarch import WorkloadTrace


@dataclass
class WorkloadConfig:
    """Configuration for a workload trace."""
    name: str
    trace: WorkloadTrace
    description: str
    reference_cycles: float  # For normalization


# ============================================================================
# BERT-TINY WORKLOAD (Transformer Attention + FFN)
# ============================================================================

def create_bert_tiny_trace() -> WorkloadTrace:
    """
    BERT-Tiny (2 layers, 128 hidden, 2 attention heads) trace.

    Operations per layer:
    1. QKV projection: 3 * (hidden * hidden) matmul
    2. Attention scores: (seq_len * head_dim) batched matmul
    3. Attention weighted sum: (seq_len * head_dim) batched matmul
    4. Output projection: (hidden * hidden) matmul
    5. FFN: 2 * (hidden * 4*hidden) matmul (GeLU activation)
    """
    trace = [
        # Layer 1: Attention
        # QKV projections (3 matmuls: hidden=128 -> 3*128)
        ('vload', 128), ('vload', 128), ('vmul', 128), ('vmacc', 128),  # Q proj
        ('vload', 128), ('vload', 128), ('vmul', 128), ('vmacc', 128),  # K proj
        ('vload', 128), ('vload', 128), ('vmul', 128), ('vmacc', 128),  # V proj
        # Attention scores: Q*K^T (seq_len=128, head_dim=64)
        ('vload', 64), ('vload', 64), ('vmul', 64), ('vmacc', 64),
        # Softmax (simplified)
        ('vfmax', 64), ('vadd_vi', 64), ('vfredsum', 64),
        # Weighted sum: attn * V
        ('vload', 64), ('vmul', 64), ('vmacc', 64),
        # Output projection
        ('vload', 128), ('vload', 128), ('vmul', 128), ('vmacc', 128),
        # Residual + LayerNorm
        ('vadd', 128), ('vfmax', 128), ('vfredsum', 128),

        # Layer 1: FFN (hidden=128 -> 512 -> 128)
        ('vload', 512), ('vload', 128), ('vmul', 128), ('vmacc', 512),  # Up proj
        ('vfmax', 512),  # GeLU approximation
        ('vload', 128), ('vload', 512), ('vmul', 512), ('vmacc', 128),  # Down proj
        ('vadd', 128), ('vfmax', 128), ('vfredsum', 128),  # Residual + LN

        # Layer 2: Attention (same pattern)
        ('vload', 128), ('vload', 128), ('vmul', 128), ('vmacc', 128),
        ('vload', 128), ('vload', 128), ('vmul', 128), ('vmacc', 128),
        ('vload', 128), ('vload', 128), ('vmul', 128), ('vmacc', 128),
        ('vload', 64), ('vload', 64), ('vmul', 64), ('vmacc', 64),
        ('vfmax', 64), ('vadd_vi', 64), ('vfredsum', 64),
        ('vload', 64), ('vmul', 64), ('vmacc', 64),
        ('vload', 128), ('vload', 128), ('vmul', 128), ('vmacc', 128),
        ('vadd', 128), ('vfmax', 128), ('vfredsum', 128),

        # Layer 2: FFN
        ('vload', 512), ('vload', 128), ('vmul', 128), ('vmacc', 512),
        ('vfmax', 512),
        ('vload', 128), ('vload', 512), ('vmul', 512), ('vmacc', 128),
        ('vadd', 128), ('vfmax', 128), ('vfredsum', 128),

        # Pooler + Classifier
        ('vload', 128), ('vmul', 128), ('vmacc', 128),  # Pooling
        ('vload', 2), ('vload', 128), ('vmul', 128), ('vmacc', 2),  # Classifier
    ]

    return WorkloadTrace(instructions=trace, working_set_kb=256.0)


# ============================================================================
# MOBILENET V3 WORKLOAD (Mobile CNN)
# ============================================================================

def create_mobilenet_v3_trace() -> WorkloadTrace:
    """
    MobileNetV3-Small trace.

    Key blocks:
    - Depthwise separable convolutions (3x3 DW + 1x1 PW)
    - Squeeze-and-Excitation blocks
    - Hard-swish activation (approximated)
    """
    trace = [
        # Initial conv (3x3, stride=2, 16 filters)
        ('vload', 16), ('vload', 16), ('vmul', 16), ('vmacc', 16),
        ('vload', 16), ('vload', 16), ('vmul', 16), ('vmacc', 16),
        ('vload', 16), ('vload', 16), ('vmul', 16), ('vmacc', 16),
        ('vfmax', 16),  # Hard-swish approx

        # Block 1: 3x3 DW (16->16) + SE + 1x1 PW (16->16)
        ('vload', 16), ('vload', 16), ('vmul', 16), ('vmacc', 16),  # DW
        ('vload', 16), ('vload', 16), ('vmul', 16), ('vmacc', 16),
        ('vload', 16), ('vload', 16), ('vmul', 16), ('vmacc', 16),
        # SE block
        ('vfredsum', 16), ('vload', 4), ('vmul', 16), ('vfmax', 16), ('vmul', 16),
        # PW
        ('vload', 16), ('vload', 16), ('vmul', 16), ('vmacc', 16),
        ('vfmax', 16),

        # Block 2: 3x3 DW (16->24) + SE + 1x1 PW (24->24)
        ('vload', 24), ('vload', 24), ('vmul', 24), ('vmacc', 24),
        ('vload', 24), ('vload', 24), ('vmul', 24), ('vmacc', 24),
        ('vload', 24), ('vload', 24), ('vmul', 24), ('vmacc', 24),
        ('vfredsum', 24), ('vload', 6), ('vmul', 24), ('vfmax', 24), ('vmul', 24),
        ('vload', 24), ('vload', 24), ('vmul', 24), ('vmacc', 24),
        ('vfmax', 24),

        # Block 3: 3x3 DW (24->24) + SE + 1x1 PW (24->40)
        ('vload', 24), ('vload', 24), ('vmul', 24), ('vmacc', 24),
        ('vload', 24), ('vload', 24), ('vmul', 24), ('vmacc', 24),
        ('vload', 24), ('vload', 24), ('vmul', 24), ('vmacc', 24),
        ('vfredsum', 24), ('vload', 6), ('vmul', 24), ('vfmax', 24), ('vmul', 24),
        ('vload', 40), ('vload', 24), ('vmul', 24), ('vmacc', 40),
        ('vfmax', 40),

        # Block 4: 5x5 DW (40->40) + SE + 1x1 PW (40->40)
        ('vload', 40), ('vload', 40), ('vmul', 40), ('vmacc', 40),
        ('vload', 40), ('vload', 40), ('vmul', 40), ('vmacc', 40),
        ('vload', 40), ('vload', 40), ('vmul', 40), ('vmacc', 40),
        ('vload', 40), ('vload', 40), ('vmul', 40), ('vmacc', 40),
        ('vload', 40), ('vload', 40), ('vmul', 40), ('vmacc', 40),
        ('vfredsum', 40), ('vload', 10), ('vmul', 40), ('vfmax', 40), ('vmul', 40),
        ('vload', 40), ('vload', 40), ('vmul', 40), ('vmacc', 40),
        ('vfmax', 40),

        # Block 5: 5x5 DW (40->48) + SE + 1x1 PW (48->48)
        ('vload', 48), ('vload', 48), ('vmul', 48), ('vmacc', 48),
        ('vload', 48), ('vload', 48), ('vmul', 48), ('vmacc', 48),
        ('vload', 48), ('vload', 48), ('vmul', 48), ('vmacc', 48),
        ('vload', 48), ('vload', 48), ('vmul', 48), ('vmacc', 48),
        ('vload', 48), ('vload', 48), ('vmul', 48), ('vmacc', 48),
        ('vfredsum', 48), ('vload', 12), ('vmul', 48), ('vfmax', 48), ('vmul', 48),
        ('vload', 48), ('vload', 48), ('vmul', 48), ('vmacc', 48),
        ('vfmax', 48),

        # Block 6: 5x5 DW (48->96) + SE + 1x1 PW (96->96)
        ('vload', 96), ('vload', 96), ('vmul', 96), ('vmacc', 96),
        ('vload', 96), ('vload', 96), ('vmul', 96), ('vmacc', 96),
        ('vload', 96), ('vload', 96), ('vmul', 96), ('vmacc', 96),
        ('vload', 96), ('vload', 96), ('vmul', 96), ('vmacc', 96),
        ('vload', 96), ('vload', 96), ('vmul', 96), ('vmacc', 96),
        ('vfredsum', 96), ('vload', 24), ('vmul', 96), ('vfmax', 96), ('vmul', 96),
        ('vload', 96), ('vload', 96), ('vmul', 96), ('vmacc', 96),
        ('vfmax', 96),

        # Final layers
        ('vfredsum', 96),  # Global avg pool
        ('vload', 1000), ('vload', 96), ('vmul', 96), ('vmacc', 1000),  # Classifier
    ]

    return WorkloadTrace(instructions=trace, working_set_kb=192.0)


# ============================================================================
# MAMBA-130M WORKLOAD (Selective State Space)
# ============================================================================

def create_mamba_trace() -> WorkloadTrace:
    """
    Mamba-130M (SSM) trace.

    Key operations:
    - Selective scan (recurrent)
    - Input-dependent A, B, C parameters
    - Linear projections
    """
    trace = [
        # Input projection (d_model=768 -> d_inner=1536)
        ('vload', 1536), ('vload', 768), ('vmul', 768), ('vmacc', 1536),
        ('vload', 1536), ('vload', 768), ('vmul', 768), ('vmacc', 1536),

        # Split into x, z, B, C, dt (selective scan params)
        # x path: SiLU activation
        ('vfmax', 768), ('vmul_vx', 768),  # SiLU approx

        # z path: sigmoid
        ('vfmax', 768), ('vadd_vi', 768),  # Sigmoid approx

        # B, C, dt projections (small)
        ('vload', 16), ('vload', 768), ('vmul', 16), ('vmacc', 16),  # B
        ('vload', 16), ('vload', 768), ('vmul', 16), ('vmacc', 16),  # C
        ('vload', 16), ('vload', 768), ('vmul', 16), ('vmacc', 16),  # dt

        # Selective scan (recurrent over sequence length)
        # Simplified as batched operations
        # h_t = A * h_{t-1} + B * x_t
        # y_t = C * h_t
        ('vload', 768), ('vmul', 768), ('vmacc', 768),  # A * h
        ('vload', 768), ('vmul', 768), ('vmacc', 768),  # + B * x
        ('vload', 768), ('vmul', 768), ('vmacc', 768),  # C * h

        # Output projection
        ('vload', 768), ('vload', 768), ('vmul', 768), ('vmacc', 768),
        ('vload', 768), ('vload', 768), ('vmul', 768), ('vmacc', 768),

        # Residual connections
        ('vadd', 768), ('vfmax', 768), ('vfredsum', 768),

        # Repeat for 24 layers (abbreviated - in practice this would be much longer)
        # Layer 2-4 (representative)
        *([('vload', 1536), ('vload', 768), ('vmul', 768), ('vmacc', 1536)] * 12),
        *([('vload', 768), ('vmul', 768), ('vmacc', 768)] * 24),
        *([('vload', 16), ('vload', 768), ('vmul', 16), ('vmacc', 16)] * 12),
        *([('vload', 768), ('vload', 768), ('vmul', 768), ('vmacc', 768)] * 12),
        *([('vadd', 768), ('vfmax', 768), ('vfredsum', 768)] * 4),

        # Final norm + LM head
        ('vfredsum', 768), ('vload', 50000), ('vload', 768), ('vmul', 768), ('vmacc', 50000),
    ]

    return WorkloadTrace(instructions=trace, working_set_kb=384.0)


# ============================================================================
# MATRIX MULTIPLICATION KERNELS (Microbenchmarks)
# ============================================================================

def create_gemm_trace(m: int, n: int, k: int, tile_m: int = 64, tile_n: int = 64, tile_k: int = 32) -> WorkloadTrace:
    """
    GEMM trace: C = A * B where A is MxK, B is KxN, C is MxN.

    Uses tiled matrix multiplication with vector registers.
    """
    trace = []
    num_tiles_m = (m + tile_m - 1) // tile_m
    num_tiles_n = (n + tile_n - 1) // tile_n
    num_tiles_k = (k + tile_k - 1) // tile_k

    for tm in range(num_tiles_m):
        for tn in range(num_tiles_n):
            # Initialize accumulator
            trace.append(('vmv_v_x', tile_m * tile_n))  # Zero accumulator

            for tk in range(num_tiles_k):
                # Load A tile
                trace.append(('vload', tile_m * tile_k))
                # Load B tile
                trace.append(('vload', tile_k * tile_n))
                # Outer product accumulate
                trace.append(('vmacc', tile_m * tile_n))

            # Store C tile
            trace.append(('vstore', tile_m * tile_n))

    return WorkloadTrace(
        instructions=trace,
        working_set_kb=(m * k + k * n + m * n) * 4 / 1024
    )


def create_conv2d_trace(c_in: int, c_out: int, h: int, w: int,
                        k_h: int = 3, k_w: int = 3) -> WorkloadTrace:
    """
    2D Convolution trace using im2col + GEMM.
    Simplified version that represents the workload pattern without
    generating millions of instructions.
    """
    # Simplified: represent conv as a sequence of representative operations
    # Each output channel processes input patches
    trace = []

    # Number of output pixels
    oh = h - k_h + 1
    ow = w - k_w + 1
    num_output_pixels = oh * ow

    # Kernel elements per output pixel
    kernel_elements = k_h * k_w * c_in

    # Simplified trace: represent the conv pattern with fewer iterations
    # Use vectorized operations to reduce trace size
    num_vectors = min(32, max(1, num_output_pixels // 16))  # Cap at reasonable size

    for _ in range(num_vectors):
        # Load input patch (vectorized)
        trace.append(('vload', min(kernel_elements, 256)))
        # Load weights (vectorized)
        trace.append(('vload', min(kernel_elements, 256)))
        # Multiply-accumulate
        trace.append(('vmul', min(kernel_elements, 256)))
        trace.append(('vmacc', min(kernel_elements, 256)))
        # Store output
        trace.append(('vstore', min(num_output_pixels, 256)))

    # Add reduction for each output pixel
    for _ in range(min(num_output_pixels, 16)):
        trace.append(('vfredsum', min(kernel_elements, 256)))
        trace.append(('vstore', 1))

    return WorkloadTrace(
        instructions=trace,
        working_set_kb=(c_in * h * w + c_out * k_h * k_w * c_in) * 4 / 1024
    )


# ============================================================================
# WORKLOAD REGISTRY
# ============================================================================

WORKLOAD_REGISTRY: Dict[str, WorkloadConfig] = {
    'bert': WorkloadConfig(
        name='BERT-Tiny',
        trace=create_bert_tiny_trace(),
        description='2-layer BERT with 128 hidden dim, 2 attention heads',
        reference_cycles=1_000_000.0
    ),
    'mobilenet': WorkloadConfig(
        name='MobileNetV3-Small',
        trace=create_mobilenet_v3_trace(),
        description='MobileNetV3-Small for ImageNet classification',
        reference_cycles=2_000_000.0
    ),
    'mamba': WorkloadConfig(
        name='Mamba-130M',
        trace=create_mamba_trace(),
        description='Selective State Space Model (SSM) with 768 hidden dim',
        reference_cycles=3_000_000.0
    ),
    'gemm_64x64x32': WorkloadConfig(
        name='GEMM 64x64x32',
        trace=create_gemm_trace(64, 64, 32),
        description='Matrix multiply 64x64x32 tiled',
        reference_cycles=500_000.0
    ),
    'conv2d_3x3': WorkloadConfig(
        name='Conv2D 3x3',
        trace=create_conv2d_trace(64, 64, 32, 32, 3, 3),
        description='3x3 convolution 64->64 channels, 32x32 input',
        reference_cycles=1_500_000.0
    ),
}


def get_workload(name: str) -> WorkloadTrace:
    """Get workload trace by name."""
    if name not in WORKLOAD_REGISTRY:
        raise ValueError(f"Unknown workload: {name}. Available: {list(WORKLOAD_REGISTRY.keys())}")
    return WORKLOAD_REGISTRY[name].trace


def list_workloads() -> List[str]:
    """List available workload names."""
    return list(WORKLOAD_REGISTRY.keys())


def workload_info(name: str) -> Dict:
    """Get workload metadata."""
    if name not in WORKLOAD_REGISTRY:
        raise ValueError(f"Unknown workload: {name}")
    config = WORKLOAD_REGISTRY[name]
    return {
        'name': config.name,
        'description': config.description,
        'num_instructions': len(config.trace.instructions),
        'working_set_kb': config.trace.working_set_kb,
        'reference_cycles': config.reference_cycles,
    }


# ============================================================================
# SYNTHETIC WORKLOAD GENERATION
# ============================================================================

@jit
def random_workload_trace(num_instructions: int = 100,
                          seed: int = 42) -> List[Tuple[str, float]]:
    """Generate a random workload trace for testing."""
    import random
    random.seed(seed)

    instr_types = ['vadd', 'vmul', 'vmacc', 'vload', 'vstore', 'vfmax', 'vfmin']
    trace = []

    for _ in range(num_instructions):
        instr = random.choice(instr_types)
        vl = random.choice([16, 32, 64, 128, 256])
        trace.append((instr, float(vl)))

    return trace


def create_custom_workload(instructions: List[Tuple[str, float]],
                           working_set_kb: float = 64.0) -> WorkloadTrace:
    """Create a custom workload from instruction list."""
    return WorkloadTrace(instructions=instructions, working_set_kb=working_set_kb)


if __name__ == "__main__":
    print("=" * 60)
    print("JAX-RISCV Workloads - Registry")
    print("=" * 60)

    for name in list_workloads():
        info = workload_info(name)
        print(f"\n{name}:")
        print(f"  Name: {info['name']}")
        print(f"  Description: {info['description']}")
        print(f"  Instructions: {info['num_instructions']}")
        print(f"  Working Set: {info['working_set_kb']:.1f} KB")
        print(f"  Reference Cycles: {info['reference_cycles']:,.0f}")

    print("\n" + "=" * 60)