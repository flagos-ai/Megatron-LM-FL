# Copyright (c) 2026, BAAI. All rights reserved.
"""TP>KV projection, subgroup communication and checkpoint compatibility."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from megatron.core import dist_checkpointing, parallel_state
from megatron.core.dist_checkpointing.optimizer import make_sharded_optimizer_tensor
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_submodules,
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.tensor_parallel.mappings import all_gather_last_dim_from_tensor_parallel_region
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _attention(tp, packed, gated=True, te=False, sp=False):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=16,
        num_query_groups=2,
        tensor_model_parallel_size=tp,
        sequence_parallel=sp,
        attention_output_gate=gated,
        add_bias_linear=not te,
        qk_layernorm=te,
        bf16=te,
        params_dtype=torch.bfloat16 if te else torch.float32,
        gqa_kv_only=packed,
    )
    spec = (
        get_gpt_layer_with_transformer_engine_submodules(qk_layernorm=True)
        if te
        else get_gpt_layer_local_submodules()
    )
    return SelfAttention(config, spec.self_attention.submodules, layer_number=1).cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestGQAKV:
    """Compare the projection and its adjoint with the canonical TP all-gather."""

    def teardown_method(self):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        'tp,gated,te,sp', [(4, False, False, False), (4, True, False, True), (8, True, True, True)]
    )
    def test_projection(self, tp, gated, te, sp):
        if te and not HAVE_TE:
            pytest.skip("Transformer Engine not available")
        Utils.initialize_model_parallel(tp, 1)
        model_parallel_cuda_manual_seed(123)
        ref = _attention(tp, False, gated, te, sp)
        actual = _attention(tp, True, gated, te, sp)
        actual.load_state_dict(ref.state_dict(), strict=True)
        layout = actual._gqa_kv_layout
        assert layout.group is parallel_state.get_gqa_kv_group(actual.tp_group, 2)
        assert layout.group.size() == tp // 2
        assert layout.group.rank() == actual.tp_group.rank() % (tp // 2)

        # Saving and restoring the same local layout must not require other ranks.
        with patch.object(torch.distributed, 'all_gather_into_tensor', side_effect=AssertionError):
            saved = actual.state_dict()
            assert 'linear_qkv.kv_only_weight' in saved
            actual.load_state_dict(saved, strict=True)

        restored = _attention(tp, False, gated, te, sp)
        restored.load_state_dict(saved, strict=True)
        for left, right in zip(restored.parameters(), ref.parameters()):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

        rank = actual.tp_group.rank()
        rng = torch.Generator(device='cuda').manual_seed(100 + (rank if sp else 0))
        x = torch.randn(
            32, 1, 256, device='cuda', dtype=actual.config.params_dtype, generator=rng
        ).requires_grad_()
        x_ref = x.detach().clone().requires_grad_()
        expected = ref.get_query_key_value_tensors(x_ref, output_gate=gated)
        with patch(
            'megatron.core.transformer.gqa_kv.all_gather_last_dim_from_tensor_parallel_region',
            wraps=all_gather_last_dim_from_tensor_parallel_region,
        ) as gather:
            result = actual.get_query_key_value_tensors(x, output_gate=gated)
            gather.assert_called_once()
            assert gather.call_args.kwargs['group'] is layout.group
            assert gather.call_args.args[0].size(-1) == 2 * actual.config.kv_channels // (tp // 2)

        assert len(expected) == len(result) == 3 + int(gated)
        gradients = []
        for i, (a, b) in enumerate(zip(result, expected)):
            torch.testing.assert_close(a, b)
            grad = torch.zeros_like(a)
            grad[..., (rank + i) % a.size(-1)] = (rank % 3 - 1) / 16
            gradients.append(grad)

        torch.autograd.backward(expected, gradients)
        torch.autograd.backward(result, gradients)
        tolerance = dict(rtol=0.02, atol=0.02) if te else dict(rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x.grad, x_ref.grad, **tolerance)
        ref_params = dict(ref.named_parameters())
        for name, param in actual.named_parameters():
            if name.startswith('linear_proj.'):
                continue
            grad = ref_params[name].grad
            if name in ('linear_qkv.weight', 'linear_qkv.bias'):
                grad = layout._pack(grad)
                if te:
                    # K gradients from QK norm are dense. Summing four BF16
                    # contributions in a subgroup changes the reduction order.
                    # Keep the local Q/gate check separate so large Q gradients
                    # cannot hide an error in the much smaller KV stripe.
                    rows = layout.sizes[-1]
                    torch.testing.assert_close(param.grad[:-rows], grad[:-rows], **tolerance)
                    actual_kv, expected_kv = param.grad[-rows:].float(), grad[-rows:].float()
                    error = (actual_kv - expected_kv).norm()
                    assert error <= 0.01 * expected_kv.norm().clamp_min(1e-9)
                    continue
            torch.testing.assert_close(param.grad, grad, **tolerance)

    def test_reshard_model_and_optimizer(self, tmp_path_dist_ckpt):
        """Round-trip normal TP4 -> KV-only TP8 -> normal TP4, including FP32 moments."""
        Utils.initialize_model_parallel(4, 1)
        model_parallel_cuda_manual_seed(123)
        ref = _attention(4, False)
        canonical = ref.linear_qkv.weight.detach().clone()
        canonical_bias = ref.linear_qkv.bias.detach().clone()

        def state(module, moment):
            model = module.sharded_state_dict(sharded_offsets=((0, 0, 1),))
            name = 'linear_qkv.kv_only_weight' if module.config.gqa_kv_only else 'linear_qkv.weight'
            weight = model[name]
            assert weight.key == 'linear_qkv.weight'
            assert weight.data is module.linear_qkv.weight
            return {
                'model': model,
                'exp_avg': make_sharded_optimizer_tensor(weight, moment, 'optimizer.exp_avg'),
            }

        with TempNamedDir(tmp_path_dist_ckpt / 'gqa_canonical') as path:
            dist_checkpointing.save(state(ref, canonical.float() + 1), path)
            Utils.destroy_model_parallel()
            Utils.initialize_model_parallel(8, 1)
            model_parallel_cuda_manual_seed(456)
            packed = _attention(8, True)
            loaded = dist_checkpointing.load(
                state(packed, torch.empty_like(packed.linear_qkv.weight)), path
            )
            packed.load_state_dict(loaded['model'], strict=True)
            torch.testing.assert_close(loaded['exp_avg'], packed.linear_qkv.weight.float() + 1)

        with TempNamedDir(tmp_path_dist_ckpt / 'gqa_packed') as path:
            dist_checkpointing.save(state(packed, loaded['exp_avg']), path)
            Utils.destroy_model_parallel()
            Utils.initialize_model_parallel(4, 1)
            model_parallel_cuda_manual_seed(789)
            restored = _attention(4, False)
            loaded = dist_checkpointing.load(state(restored, torch.empty_like(canonical)), path)
            restored.load_state_dict(loaded['model'], strict=True)
            torch.testing.assert_close(restored.linear_qkv.weight, canonical, rtol=0, atol=0)
            torch.testing.assert_close(restored.linear_qkv.bias, canonical_bias, rtol=0, atol=0)
            torch.testing.assert_close(loaded['exp_avg'], canonical.float() + 1, rtol=0, atol=0)


def test_gqa_kv_only_validation():
    config = TransformerConfig(
        num_layers=1, hidden_size=128, num_attention_heads=8, num_query_groups=2
    )
    assert not config.gqa_kv_only
    with pytest.raises(ValueError, match='gqa_kv_only'):
        replace(config, gqa_kv_only=True)
    with pytest.raises(ValueError, match='gqa_kv_only'):
        replace(config, gqa_kv_only=True, tensor_model_parallel_size=8, kv_channels=15)
    with pytest.raises(ValueError, match='gqa_kv_only'):
        replace(config, gqa_kv_only=True, tensor_model_parallel_size=4, qk_clip=True)
