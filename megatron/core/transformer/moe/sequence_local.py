# Copyright (c) 2026, BAAI. All rights reserved.

######## FlagScale Begin ########
from dataclasses import replace

import torch
import torch.nn.functional as F

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.utils import is_torch_min_version


class _SequenceLocalLinear(torch.autograd.Function):
    """Compute on local tokens while retaining TP parameter and optimizer shards."""

    @staticmethod
    def forward(ctx, x, weight, group, column_parallel, gated):
        """Gather TP weight shards and apply the full projection to local tokens."""
        # FC2 is partitioned along its input dimension. Transpose it so that
        # both collectives concatenate along the leading dimension.
        shard = weight if column_parallel else weight.t()
        full = shard.new_empty((group.size() * shard.size(0), shard.size(1)))
        torch.distributed.all_gather_into_tensor(full, shard.contiguous(), group=group)
        if not column_parallel:
            full = full.t()
        elif gated:
            # [rank, gate/up, rows, hidden] -> [gate/up, rank, rows, hidden]
            full = full.view(group.size(), 2, -1, weight.size(1)).transpose(0, 1).reshape_as(full)

        ctx.save_for_backward(x, full)
        ctx.group = group
        ctx.column_parallel = column_parallel
        ctx.gated = gated
        # Saved-tensor hooks may return a new Tensor without the DDP attributes.
        # The post-accumulate hook must see the flag on the original parameter.
        ctx.ddp_weight = weight if hasattr(weight, 'grad_added_to_main_grad') else None
        return F.linear(x, full)

    @staticmethod
    def backward(ctx, grad_output):
        """Compute local input gradients and reduce-scatter weight gradients across TP."""
        x, full = ctx.saved_tensors
        grad_input = grad_output.matmul(full) if ctx.needs_input_grad[0] else None
        if not ctx.needs_input_grad[1]:
            return grad_input, None, None, None, None

        # Accumulate dW in FP32 before summing contributions from the TP ranks.
        dy = grad_output.reshape(-1, grad_output.size(-1))
        x = x.reshape(-1, x.size(-1))
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and is_torch_min_version("2.9"):
            grad = torch.mm(dy.t(), x, out_dtype=torch.float32)
        else:
            grad = torch.mm(dy.float().t(), x.float())

        size = ctx.group.size()
        if not ctx.column_parallel:
            grad = grad.t().contiguous()
        elif ctx.gated:
            grad = grad.view(2, size, -1, grad.size(1)).transpose(0, 1).reshape_as(grad)
        shard = grad.new_empty((grad.size(0) // size, grad.size(1)))
        torch.distributed.reduce_scatter_tensor(shard, grad, group=ctx.group)
        if not ctx.column_parallel:
            shard = shard.t()

        weight = ctx.ddp_weight
        if weight is None:
            grad_weight = shard.to(full.dtype)
        else:
            weight.main_grad.add_(shard)
            weight.grad_added_to_main_grad = True
            # Keep DDP's overlap_grad_reduce hook on the autograd thread. It
            # adds the returned gradient only for parameters with zero_out_wgrad.
            if getattr(weight, 'zero_out_wgrad', False):
                grad_weight = torch.zeros_like(weight)
            else:
                grad_weight = torch.empty_like(weight)
        return grad_input, grad_weight, None, None, None


class _SequenceLocalProjection:
    """Use the original TP layer's parameters, hooks and checkpoint layout."""

    column_parallel: bool

    def forward(self, x):
        """Apply the gathered weight to the local token shard without a bias."""
        # TE retains the original TP group separately from its communication mode.
        group = self._tp_group if hasattr(self, "_tp_group") else self.tp_group
        output = _SequenceLocalLinear.apply(
            x, self.weight, group, self.column_parallel, self.config.gated_linear_unit
        )
        return output, None


class _LocalColumnParallelLinear(_SequenceLocalProjection, ColumnParallelLinear):
    """Sequence-local MCore FC1."""

    column_parallel = True


class _LocalRowParallelLinear(_SequenceLocalProjection, RowParallelLinear):
    """Sequence-local MCore FC2."""

    column_parallel = False


if HAVE_TE:
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TERowParallelLinear,
    )

    class _LocalTEColumnParallelLinear(_SequenceLocalProjection, TEColumnParallelLinear):
        """Sequence-local TE FC1."""

        column_parallel = True

    class _LocalTERowParallelLinear(_SequenceLocalProjection, TERowParallelLinear):
        """Sequence-local TE FC2."""

        column_parallel = False


def sequence_local_submodules(submodules: MLPSubmodules) -> MLPSubmodules:
    """Select projections for this shared expert without mutating a reusable spec."""
    if submodules.linear_fc1 is ColumnParallelLinear and submodules.linear_fc2 is RowParallelLinear:
        return replace(
            submodules, linear_fc1=_LocalColumnParallelLinear, linear_fc2=_LocalRowParallelLinear
        )
    if (
        HAVE_TE
        and submodules.linear_fc1 is TEColumnParallelLinear
        and submodules.linear_fc2 is TERowParallelLinear
    ):
        return replace(
            submodules,
            linear_fc1=_LocalTEColumnParallelLinear,
            linear_fc2=_LocalTERowParallelLinear,
        )
    raise ValueError(
        "moe_shared_expert_sequence_local requires standard MCore or TE column and row linears."
    )


######## FlagScale End ########
