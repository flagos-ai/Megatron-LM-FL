# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

from typing import Tuple

import torch

from megatron.core.jit import jit_fuser
from megatron.core.tensor_parallel.cross_entropy import VocabParallelCrossEntropy
from megatron.core.tensor_parallel.utils import VocabUtility


@jit_fuser
def calculate_logits_max(vocab_parallel_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculates the maximum logits of the predicted tokens.
    """

    vocab_parallel_logits, logits_max = VocabParallelCrossEntropy.calculate_logits_max(
        vocab_parallel_logits
    )

    return vocab_parallel_logits, logits_max


@jit_fuser
def calculate_predicted_logits(
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    logits_max: torch.Tensor,
    vocab_start_index: int,
    vocab_end_index: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Calculates the predicted logits for the tokens.
    """
    (target_mask, masked_target_1d, predicted_logits, sum_exp_logits, exp_logits) = (
        VocabParallelCrossEntropy.calculate_predicted_logits(
            vocab_parallel_logits, target, logits_max, vocab_start_index, vocab_end_index
        )
    )

    predicted_logits_sum_exp_logits = torch.cat((predicted_logits, sum_exp_logits))

    return target_mask, masked_target_1d, predicted_logits_sum_exp_logits, exp_logits


@jit_fuser
def calculate_cross_entropy_loss(
    exp_logits: torch.Tensor, predicted_logits_sum_exp_logits: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculates the final cross entropy loss for the tokens.
    """
    split_val = predicted_logits_sum_exp_logits.size()[0] // 2
    predicted_logits, sum_exp_logits = torch.split(predicted_logits_sum_exp_logits, split_val)

    exp_logits, loss = VocabParallelCrossEntropy.calculate_cross_entropy_loss(
        exp_logits, predicted_logits, sum_exp_logits
    )

    return exp_logits, loss


@jit_fuser
def calculate_gradients(
    softmax: torch.Tensor,
    grad_output: torch.Tensor,
    target_mask: torch.Tensor,
    masked_target_1d: torch.Tensor,
) -> torch.Tensor:
    """
    Calculate the logits gradients scaled based on the CE loss
    """
    (grad_2d, arange_1d, softmax_update, grad_input) = (
        VocabParallelCrossEntropy.prepare_gradient_calculation_operands(softmax, target_mask)
    )

    grad_input = VocabParallelCrossEntropy.calculate_gradients(
        grad_2d, arange_1d, masked_target_1d, softmax_update, grad_input, grad_output
    )

    grad_input = grad_input.to(torch.bfloat16)

    return grad_input


class _VocabParallelCrossEntropy(torch.autograd.Function):
    @staticmethod
    def _reduce_logits(vocab_parallel_logits, target, tp_group):
        """Compute the global row maxima and packed target logits and exponential sums."""
        vocab_parallel_logits, logits_max = calculate_logits_max(vocab_parallel_logits)
        torch.distributed.all_reduce(logits_max, op=torch.distributed.ReduceOp.MAX, group=tp_group)

        # Get the partition's vocab indices
        get_vocab_range = VocabUtility.vocab_range_from_per_partition_vocab_size
        partition_vocab_size = vocab_parallel_logits.size()[-1]
        vocab_start_index, vocab_end_index = get_vocab_range(
            partition_vocab_size, tp_group.rank(), tp_group.size()
        )

        (target_mask, masked_target_1d, predicted_logits_sum_exp_logits, exp_logits) = (
            calculate_predicted_logits(
                vocab_parallel_logits, target, logits_max, vocab_start_index, vocab_end_index
            )
        )

        # All reduce is needed to get the chunks from other GPUs.
        # In the fused case, tensors are batches to invoke a single
        # AllReduce call
        torch.distributed.all_reduce(
            predicted_logits_sum_exp_logits, op=torch.distributed.ReduceOp.SUM, group=tp_group
        )

        return (
            logits_max,
            predicted_logits_sum_exp_logits,
            exp_logits,
            target_mask,
            masked_target_1d,
        )

    @staticmethod
    def forward(ctx, vocab_parallel_logits, target, tp_group):
        """Forward implementation for the cross entropy loss."""
        _, predicted_logits_sum_exp_logits, exp_logits, target_mask, masked_target_1d = (
            _VocabParallelCrossEntropy._reduce_logits(vocab_parallel_logits, target, tp_group)
        )
        exp_logits, loss = calculate_cross_entropy_loss(exp_logits, predicted_logits_sum_exp_logits)

        # Store softmax, target-mask and masked-target for backward pass.
        ctx.save_for_backward(exp_logits, target_mask, masked_target_1d)

        return loss

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward implementation for the cross entropy loss.
        """
        # Retreive tensors from the forward path.
        softmax, target_mask, masked_target_1d = ctx.saved_tensors

        grad_input = calculate_gradients(softmax, grad_output, target_mask, masked_target_1d)

        return grad_input, None, None


@jit_fuser
def _recompute_softmax(
    logits: torch.Tensor, maxima: torch.Tensor, sums: torch.Tensor
) -> torch.Tensor:
    """Reconstruct one local shard using global row statistics."""
    softmax = logits.float()
    return softmax.sub_(maxima.unsqueeze(-1)).exp_().div_(sums.unsqueeze(-1))


class _ChunkedVocabParallelCrossEntropy(torch.autograd.Function):
    """Run native fused CE in sequence chunks and retain only per-token statistics and logits."""

    @staticmethod
    def forward(ctx, logits, target, tp_group, chunk_size):
        """Save global softmax statistics so backward needs no further TP communication."""
        maxima = torch.empty_like(target, dtype=torch.float32)
        sums = torch.empty_like(maxima)
        predicted = torch.empty_like(maxima)
        target_mask = torch.empty_like(target, dtype=torch.bool)
        masked_target = torch.empty_like(target)

        for start in range(0, logits.size(0), chunk_size):
            rows = slice(start, start + chunk_size)
            row_max, packed, exp_logits, mask, ids = _VocabParallelCrossEntropy._reduce_logits(
                VocabParallelCrossEntropy.prepare_chunk(logits[rows]), target[rows], tp_group
            )
            # The forward loss only needs the row reductions, not normalized probabilities.
            del exp_logits
            maxima[rows] = row_max
            predicted[rows], sums[rows] = packed.chunk(2, dim=0)
            target_mask[rows] = mask
            masked_target[rows] = ids.view_as(mask)

        ctx.chunk_size = chunk_size
        ctx.save_for_backward(logits, maxima, sums, target_mask, masked_target)
        return torch.log(sums) - predicted

    @staticmethod
    def backward(ctx, grad_output):
        """Reconstruct each local softmax shard using the global normalization statistics."""
        logits, maxima, sums, target_mask, masked_target = ctx.saved_tensors
        grad_input = torch.empty_like(logits)
        for start in range(0, logits.size(0), ctx.chunk_size):
            rows = slice(start, start + ctx.chunk_size)
            softmax = _recompute_softmax(
                VocabParallelCrossEntropy.prepare_chunk(logits[rows]), maxima[rows], sums[rows]
            )
            grad_input[rows] = calculate_gradients(
                softmax, grad_output[rows], target_mask[rows], masked_target[rows].reshape(-1)
            )
            del softmax

        return grad_input, None, None, None


def fused_vocab_parallel_cross_entropy(
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    tp_group: torch.distributed.ProcessGroup,
    *,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Compute native fused cross entropy over vocabulary-sharded logits.

    Args:
        vocab_parallel_logits: Logits of shape [sequence_length, batch_size, vocab_size / TP].
        target: Target vocabulary IDs of shape [sequence_length, batch_size].
        tp_group: The tensor parallel group over which to all reduce.
        chunk_size: Sequence positions per chunk. When set, recompute the local softmax
            in backward to bound the FP32 workspace. The default saves the full softmax.

    Returns:
        Per-token FP32 losses of shape [sequence_length, batch_size].
    """
    if chunk_size is not None:
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        return _ChunkedVocabParallelCrossEntropy.apply(
            vocab_parallel_logits, target.contiguous(), tp_group, chunk_size
        )
    return _VocabParallelCrossEntropy.apply(vocab_parallel_logits, target, tp_group)
