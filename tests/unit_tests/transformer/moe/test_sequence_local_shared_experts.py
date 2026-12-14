# Copyright (c) 2026, BAAI. All rights reserved.

######## FlagScale Begin ########
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import ShardedTensor, apply_factories
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.extensions.transformer_engine import (
    HAVE_TE,
    TEColumnParallelLinear,
    TERowParallelLinear,
)
from megatron.core.parallel_state import get_data_parallel_group
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
from megatron.core.transformer.moe.sequence_local import (
    _SequenceLocalLinear,
    sequence_local_submodules,
)
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP, SharedExpertState
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def test_sequence_local_shared_expert_rejects_overlap_param_gather():
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        add_bias_linear=False,
        num_moe_experts=4,
        moe_shared_expert_intermediate_size=64,
        moe_shared_expert_sequence_local=True,
    )
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True, overlap_grad_reduce=True, overlap_param_gather=True
    )
    with pytest.raises(ValueError, match="moe_shared_expert_sequence_local.*overlap_param_gather"):
        DistributedDataParallel(config, ddp_config, torch.nn.Linear(4, 4))


def test_sequence_local_rejects_custom_projections():
    """Do not silently replace a custom projection's forward method."""
    spec = MLPSubmodules(linear_fc1=torch.nn.Linear, linear_fc2=RowParallelLinear)
    with pytest.raises(ValueError, match="standard MCore or TE"):
        sequence_local_submodules(spec)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestSequenceLocalSharedExperts:
    """Compare local-token shared experts with the existing SP implementation."""

    def teardown_method(self):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "tp, use_te, overlap, glu, gate",
        [
            (2, False, False, False, False),
            (2, False, False, True, True),
            (2, False, True, True, False),
            (8, True, False, True, True),
            (8, True, True, True, True),
        ],
    )
    def test_shared_expert(self, tp, use_te, overlap, glu, gate):
        if use_te and not HAVE_TE:
            pytest.skip("Transformer Engine not available")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp,
            expert_tensor_parallel_size=1,
            expert_model_parallel_size=tp,
        )
        model_parallel_cuda_manual_seed(123)
        pgs = get_default_pg_collection()
        dtype = torch.bfloat16 if use_te else torch.float32
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=8,
            num_moe_experts=16,
            tensor_model_parallel_size=tp,
            expert_tensor_parallel_size=1,
            expert_model_parallel_size=tp,
            sequence_parallel=True,
            moe_shared_expert_intermediate_size=128,
            moe_shared_expert_gate=gate,
            moe_token_dispatcher_type="alltoall",
            gated_linear_unit=glu,
            activation_func=F.silu if glu else F.gelu,
            bias_activation_fusion=glu,
            add_bias_linear=False,
            params_dtype=dtype,
            bf16=use_te,
        )
        spec = MLPSubmodules(
            linear_fc1=TEColumnParallelLinear if use_te else ColumnParallelLinear,
            linear_fc2=TERowParallelLinear if use_te else RowParallelLinear,
        )
        reference = SharedExpertMLP(config, spec, gate, pgs).cuda()
        local = SharedExpertMLP(
            replace(
                config, moe_shared_expert_sequence_local=True, moe_shared_expert_overlap=overlap
            ),
            spec,
            gate,
            pgs,
        ).cuda()
        assert spec.linear_fc1 is type(reference.linear_fc1)
        assert spec.linear_fc2 is type(reference.linear_fc2)
        assert isinstance(local.linear_fc1, spec.linear_fc1)
        assert isinstance(local.linear_fc2, spec.linear_fc2)
        local.load_state_dict(reference.state_dict(), strict=True)
        assert dict(local.named_parameters()).keys() == dict(reference.named_parameters()).keys()

        def shard_layout(model):
            metadata = {"dp_cp_group": get_data_parallel_group(with_context_parallel=True)}
            shards = model.sharded_state_dict(metadata=metadata)
            apply_factories(shards)  # Expand the SwiGLU gate and up shards.
            return [t.without_data() for t in nested_values(shards) if isinstance(t, ShardedTensor)]

        assert shard_layout(local) == shard_layout(reference)
        generator = torch.Generator(device="cuda").manual_seed(82 + pgs.tp.rank())

        # Both paths should call each projection once, preserving forward pre-hooks.
        calls = []
        local.linear_fc1.register_forward_pre_hook(lambda *_: calls.append("fc1"))
        local.linear_fc2.register_forward_pre_hook(lambda *_: calls.append("fc2"))

        # Different pack lengths exercise reuse of the overlap state machine.
        for rows in (13, 19):
            x = torch.randn(rows, 1, 128, device="cuda", dtype=dtype, generator=generator)
            dy = torch.randn(x.shape, device="cuda", dtype=dtype, generator=generator)
            x.requires_grad_()
            x_ref = x.detach().clone().requires_grad_()
            y_ref = reference(x_ref)
            if overlap:
                local.pre_forward_comm(x)
                assert local.cached_fc1_input.shape == x.shape
                local.linear_fc1_forward_and_act()
                assert local.cached_fc2_input.shape == (rows, 1, 128)
                local.linear_fc2_forward()
                local.post_forward_comm()
                y = local.get_output()
                assert local._overlap_state == SharedExpertState.IDLE
            else:
                y = local(x)

            assert calls == ["fc1", "fc2"]
            calls.clear()
            grads = torch.autograd.grad(y, (x, *local.parameters()), dy)
            grads_ref = torch.autograd.grad(y_ref, (x_ref, *reference.parameters()), dy)
            for actual, expected in zip((y, *grads), (y_ref, *grads_ref)):
                if use_te:
                    # The reference reduces BF16 activations, the local path reduces FP32 dW.
                    error = (actual.float() - expected.float()).norm()
                    assert error < 0.035 * expected.float().norm().clamp_min(1e-9)
                else:
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("fc1", [True, False])
    def test_fp32_main_grad_accumulation(self, fc1):
        """Verify the original DDP parameter receives each packed dW shard exactly once."""
        Utils.initialize_model_parallel(tensor_model_parallel_size=2)
        group = get_default_pg_collection().tp
        rank = group.rank()
        generator = torch.Generator(device="cuda").manual_seed(71 + rank)

        def sample(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=generator)

        weight = torch.nn.Parameter(sample(32, 64) if fc1 else sample(64, 16))
        weight.main_grad = torch.ones_like(weight, dtype=torch.float32)
        weight.grad_added_to_main_grad = False
        weight.zero_out_wgrad = fc1
        expected = weight.main_grad.clone()
        for rows in (9, 11):
            x = sample(rows, 64 if fc1 else 32)
            dy = sample(rows, 64)
            # Saved-tensor hooks may unpack new objects during activation recomputation.
            with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
                y = _SequenceLocalLinear.apply(x, weight, group, fc1, True)
            (dummy,) = torch.autograd.grad(y, weight, dy)
            assert weight.grad_added_to_main_grad
            if weight.zero_out_wgrad:
                assert torch.count_nonzero(dummy) == 0

            dense_grad = dy.float().t() @ x.float()
            torch.distributed.all_reduce(dense_grad, group=group)
            if fc1:
                gate, up = dense_grad.chunk(2, dim=0)
                expected.add_(torch.cat((gate.chunk(2)[rank], up.chunk(2)[rank])))
            else:
                expected.add_(dense_grad.chunk(2, dim=1)[rank])
            torch.testing.assert_close(weight.main_grad, expected, rtol=1e-5, atol=1e-5)


######## FlagScale End ########
