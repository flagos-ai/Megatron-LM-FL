"""Compare projected-token loss and gradients to the dense sequence-parallel head."""

from types import MethodType, SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state, tensor_parallel
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("chunked_fused_ce", [False, True])
def test_supervised_tokens_match_dense_head(empty, chunked_fused_ce):
    Utils.initialize_model_parallel(2, 1)
    try:
        model_parallel_cuda_manual_seed(1234)
        group = parallel_state.get_tensor_model_parallel_group()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            gradient_accumulation_fusion=False,
            cross_entropy_loss_fusion=False,
        )
        head = tensor_parallel.ColumnParallelLinear(
            128,
            256,
            config=config,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            tp_group=group,
        ).cuda()
        model = SimpleNamespace(
            config=config,
            output_layer=head,
            pg_collection=SimpleNamespace(tp=group),
            _scale_logits=lambda logits: logits,
        )
        model.compute_language_model_loss = MethodType(
            LanguageModule.compute_language_model_loss, model
        )
        x = torch.randn(16, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        labels = torch.arange(64, device="cuda").reshape(2, 32)
        mask = labels < 0 if empty else labels % 5 < 2
        loss = model.compute_language_model_loss(labels, head(x)[0])
        expected = torch.autograd.grad((loss * mask).sum(), (x, head.weight))
        if chunked_fused_ce:
            config.cross_entropy_loss_fusion = True
            config.chunked_cross_entropy = True
            config.cross_entropy_chunk_size = 7
        actual = GPTModel._supervised_token_loss(model, x, labels, mask, None)
        grads = torch.autograd.grad((actual * mask).sum(), (x, head.weight))
        torch.testing.assert_close(actual, loss * mask, atol=1e-5, rtol=1e-5)
        for grad, ref in zip(grads, expected):
            torch.testing.assert_close(grad, ref, rtol=0.025, atol=0.01)
    finally:
        Utils.destroy_model_parallel()
