# Copyright (c) 2026, BAAI. All rights reserved.
"""Verify sequence-chunked CE at the language model boundary."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.models.common.language_module.language_module import LanguageModule
from tests.unit_tests.test_utilities import Utils, get_current_device


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, True])
def test_chunked_loss_rejects_invalid_chunk_size(chunk_size):
    with pytest.raises(ValueError, match="cross_entropy_chunk_size"):
        ModelParallelConfig(chunked_cross_entropy=True, cross_entropy_chunk_size=chunk_size)


def test_chunked_loss_rejects_te_fusion():
    with pytest.raises(ValueError, match="chunked_cross_entropy"):
        ModelParallelConfig(
            chunked_cross_entropy=True,
            cross_entropy_loss_fusion=True,
            cross_entropy_fusion_impl="te",
        )


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("chunk_size", [7, 32])
def test_chunked_language_model_loss(fused, dtype, chunk_size):
    """Check loss, weighted gradients, saved tensors and TP reductions, including a tail."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)
    try:
        group = parallel_state.get_tensor_model_parallel_group()
        model = SimpleNamespace(
            config=ModelParallelConfig(
                tensor_model_parallel_size=group.size(),
                cross_entropy_loss_fusion=fused,
                cross_entropy_chunk_size=chunk_size,
            ),
            pg_collection=SimpleNamespace(tp=group),
        )
        device = get_current_device()
        seq, batch, vocab = 23, 2, 256
        values = torch.arange(seq * batch * vocab, device=device, dtype=torch.float32)
        logits = (values * 0.012 + group.rank()).sin().reshape(seq, batch, vocab).to(dtype)
        labels = torch.arange(seq * batch, device=device).reshape(batch, seq) * 37
        labels %= vocab * group.size()
        labels[0, 0] = -100
        weights = labels.float().masked_fill(labels < 0, 0) / (vocab * group.size())

        ref_input = logits.clone().requires_grad_()
        reference = LanguageModule.compute_language_model_loss(model, labels, ref_input)
        (ref_grad,) = torch.autograd.grad(reference, ref_input, weights)

        model.config = replace(model.config, chunked_cross_entropy=True)
        chunked_input = logits.clone().requires_grad_()
        saved = []

        def record_saved(tensor):
            if tensor.ndim == 3:
                saved.append(tensor.data_ptr())
            return tensor.detach()

        with patch.object(
            torch.distributed, "all_reduce", wraps=torch.distributed.all_reduce
        ) as reduce:
            with torch.autograd.graph.saved_tensors_hooks(record_saved, lambda t: t):
                loss = LanguageModule.compute_language_model_loss(model, labels, chunked_input)
            chunks = (seq + chunk_size - 1) // chunk_size
            assert reduce.call_count == chunks * (2 if fused else 3)
            (grad,) = torch.autograd.grad(loss, chunked_input, weights)
            if fused:
                assert reduce.call_count == 2 * chunks

        assert saved == [chunked_input.data_ptr()]
        assert loss.shape == labels.shape
        assert loss.is_contiguous()
        torch.testing.assert_close(chunked_input, logits, atol=0, rtol=0)
        torch.testing.assert_close(loss, reference, atol=3e-6, rtol=1e-6)
        torch.testing.assert_close(grad, ref_grad, atol=1e-7, rtol=8e-3)
    finally:
        Utils.destroy_model_parallel()
