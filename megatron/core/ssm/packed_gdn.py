# Copyright (c) 2026, FlagOS contributors. All rights reserved.
"""Packed FLA training with a fixed triangular solve (tested with fla-core 0.4.2).

FLA autotunes the inverse kernel by timing different warp counts. Their FP32
reductions need not round identically. Launch just this kernel with fixed
parameters without mutating FLA's autotuner, caches or module globals.
"""
import torch
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_fwd_o
from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.gated_delta_rule.chunk import chunk_gated_delta_rule_bwd
from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.index import prepare_chunk_indices
from fla.ops.utils.solve_tril import IS_TMA_SUPPORTED, merge_16x16_to_64x64_inverse_kernel
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


def _solve_tril(matrix, cu_seqlens, indices, dtype):
    batch, tokens, heads, width = matrix.shape
    if batch != 1 or width != 64:
        raise ValueError("Fixed packed solve expects [1, tokens, heads, 64]")
    # Unwrap @heuristics and @autotune on the FLA 0.4.2 kernel.
    kernel = merge_16x16_to_64x64_inverse_kernel.fn.fn
    inverse = torch.zeros_like(matrix, dtype=dtype)
    kernel[len(indices), heads](
        A=matrix,
        Ai=inverse,
        cu_seqlens=cu_seqlens,
        chunk_indices=indices,
        T=tokens,
        H=heads,
        BT=width,
        USE_TMA=IS_TMA_SUPPORTED,
        IS_VARLEN=True,
        DOT_PRECISION="ieee",
        num_warps=2,
        num_stages=2,
    )
    return inverse


class _PackedDeltaRule(torch.autograd.Function):
    """GDN with externally normalized Q/K, no initial or final recurrent state."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, g, beta, cu_seqlens):
        """Save the fixed inverse for FLA backward."""
        indices = prepare_chunk_indices(cu_seqlens, 64)
        packed = dict(cu_seqlens=cu_seqlens, chunk_indices=indices)
        ctx.scale = k.shape[-1] ** -0.5
        g = chunk_local_cumsum(g, chunk_size=64, **packed)
        matrix = chunk_scaled_dot_kkt_fwd(k=k, g=g, beta=beta, output_dtype=torch.float32, **packed)
        inverse = _solve_tril(matrix, cu_seqlens, indices, k.dtype)
        w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=inverse, g=g, **packed)
        h, updated, _ = chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, g=g, initial_state=None, output_final_state=False, **packed
        )
        output = chunk_fwd_o(q=q, k=k, v=updated, h=h, g=g, scale=ctx.scale, **packed)
        ctx.save_for_backward(q, k, v, g, beta, inverse, cu_seqlens, indices)
        return output.to(q.dtype)

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, grad):
        """Delegate all gradient calculations to FLA."""
        q, k, v, g, beta, inverse, cu_seqlens, indices = ctx.saved_tensors
        dq, dk, dv, db, dg, _ = chunk_gated_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=inverse,
            scale=ctx.scale,
            initial_state=None,
            do=grad,
            dht=None,
            cu_seqlens=cu_seqlens,
            chunk_indices=indices,
        )
        return dq.to(q), dk.to(k), dv.to(v), dg.to(g), db.to(beta), None


@torch.compiler.disable
def packed_delta_rule(q, k, v, g, beta, cu_seqlens):
    """Run the packed training path with fixed solve geometry."""
    return _PackedDeltaRule.apply(q, k, v, g, beta, cu_seqlens)
