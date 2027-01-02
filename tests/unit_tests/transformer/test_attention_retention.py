# Copyright (c) 2026, BAAI. All rights reserved.
"""Full attention retention under per-layer activation checkpointing."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"retained_attention_layers_per_stage": [-1]}, "nonnegative integers"),
        ({"retained_attention_layers_per_stage": [0.5]}, "nonnegative integers"),
        ({"recompute_num_layers": 2}, "single-layer uniform"),
        ({"recompute_granularity": None}, "requires full recomputation"),
    ],
)
def test_invalid_retention_plan(overrides, message):
    options = dict(
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        retained_attention_layers_per_stage=[1],
    )
    options.update(overrides)
    with pytest.raises(ValueError, match=message):
        TransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4, **options)


def test_retention_plan_selects_standard_attention_per_chunk():
    def layer(standard=True, moe=True):
        return SimpleNamespace(
            self_attention=Mock(spec=SelfAttention) if standard else torch.nn.Identity(),
            is_moe_layer=moe,
            mlp=SimpleNamespace(moe_layer_recompute=False),
            recompute_mlp=False,
        )

    layers = [layer(False), layer(), layer(False), layer(moe=False), layer()]
    config = SimpleNamespace(
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=2,
        retained_attention_layers_per_stage=[0, 0, 1, 2],
    )
    block = SimpleNamespace(layers=layers, vp_stage=1, config=config)
    configure = TransformerBlock._configure_attention_retention
    assert configure(block, 1) == {1, 3}
    assert layers[1].mlp.moe_layer_recompute
    assert layers[3].recompute_mlp
    assert not any(layers[i].mlp.moe_layer_recompute for i in (0, 2, 4))
    config.retained_attention_layers_per_stage = [1]
    with pytest.raises(ValueError, match="Expected 4"):
        configure(block, 1)
    config.retained_attention_layers_per_stage = [0, 0, 0, 4]
    with pytest.raises(ValueError, match="cannot retain"):
        configure(block, 1)


@pytest.mark.parametrize("method", ["uniform", "block"])
@pytest.mark.parametrize("experts", [None, 2])
def test_retention_recomputes_mlp_only(method, experts):
    """Compare outputs and gradients, counting recomputations at the module boundary."""
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=experts,
            moe_router_topk=1,
            moe_router_score_function="sigmoid",
            hidden_dropout=0.0,
            attention_dropout=0.0,
            add_bias_linear=False,
            recompute_granularity="full",
            recompute_method=method,
            recompute_num_layers=1 if method == "uniform" else 2,
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=experts)
        reference = TransformerBlock(config, spec).cuda()
        block = TransformerBlock(
            replace(config, retained_attention_layers_per_stage=[1]), spec
        ).cuda()
        block.load_state_dict(reference.state_dict())
        calls = []
        for idx, layer in enumerate(block.layers):
            for name in ("self_attention", "mlp"):
                submodule = getattr(layer, name)
                if name == "mlp" and experts is not None:
                    submodule = submodule.router
                submodule.register_forward_pre_hook(
                    lambda module, inputs, key=(idx, name): calls.append(key)
                )
        x = torch.randn(16, 1, 64, device="cuda", requires_grad=True)
        ref_x = x.detach().clone().requires_grad_()
        y = block(x, attention_mask=None)
        ref_y = reference(ref_x, attention_mask=None)
        torch.testing.assert_close(y, ref_y)
        dy = torch.randn_like(y)
        y.backward(dy)
        ref_y.backward(dy)
        torch.testing.assert_close(x.grad, ref_x.grad)
        for a, b in zip(block.parameters(), reference.parameters()):
            torch.testing.assert_close(a.grad, b.grad)
        assert calls.count((0, "self_attention")) == 1
        assert calls.count((1, "self_attention")) == 2
        assert calls.count((0, "mlp")) == 2
        assert calls.count((1, "mlp")) == 2
    finally:
        Utils.destroy_model_parallel()
