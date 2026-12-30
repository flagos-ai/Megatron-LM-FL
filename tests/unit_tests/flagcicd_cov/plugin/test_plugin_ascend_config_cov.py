# Copyright (c) 2026, BAAI. All rights reserved.
"""NPUTransformerConfig defaults and validation branches (CPU-only)."""

import pytest
import torch
import torch.nn.functional as F

from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.transformer.enums import CudaGraphScope
from megatron.plugin.Ascend.transformer.transformer_config import NPUTransformerConfig


def _config(**overrides):
    kwargs = dict(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        use_cpu_initialization=True,
        params_dtype=torch.float32,
    )
    kwargs.update(overrides)
    return NPUTransformerConfig(**kwargs)


def test_defaults_and_derived_dimensions():
    config = _config()
    assert config.apply_rope_fusion is False
    assert config.gradient_accumulation_fusion is False
    assert config.ffn_hidden_size == 256
    assert config.kv_channels == 16
    assert config.num_query_groups == 4
    assert config.recompute_modules == ['core_attn']


def test_fp16_and_bf16_conflict():
    with pytest.raises(ValueError, match='Only one of self.fp16'):
        _config(fp16=True, bf16=True)


def test_fp32_residual_overrides_pipeline_dtype():
    config = _config(fp32_residual_connection=True, pipeline_dtype=torch.bfloat16)
    assert config.pipeline_dtype is torch.float


def test_attention_head_and_query_group_divisibility():
    with pytest.raises(ValueError, match='num_attention_heads'):
        _config(num_attention_heads=4, tensor_model_parallel_size=3)
    with pytest.raises(ValueError, match='num_query_groups'):
        _config(num_query_groups=3, tensor_model_parallel_size=2)


def test_fp8_and_fp4_validation():
    with pytest.raises(ValueError, match='fp8_param must be used together with fp8'):
        _config(fp8_param=True)
    with pytest.raises(ValueError, match='fp4_param must be used together with fp4'):
        _config(fp4_param=True)
    with pytest.raises(ValueError, match='fp4 and fp8 cannot be used simultaneously'):
        _config(fp4=True, fp8='e4m3')
    with pytest.raises(ValueError, match='fp8_quantizer_factory must be provided'):
        _config(fp8='e4m3', fp8_recipe=Fp8Recipe.custom)
    with pytest.raises(ValueError, match='fp4_quantizer_factory must be provided'):
        _config(fp4=True, fp4_recipe=Fp4Recipe.custom)


def test_fp8_first_last_layers_bf16_rejects_delayed_scaling():
    with pytest.raises(ValueError, match='Delayed scaling does not support'):
        _config(fp8='e4m3', first_last_layers_bf16=True, fp8_recipe=Fp8Recipe.delayed)


def test_apply_query_key_layer_scaling_enables_fp32_softmax():
    config = _config(apply_query_key_layer_scaling=True)
    assert config.attention_softmax_in_fp32 is True


def test_moe_validation_branches():
    with pytest.raises(ValueError, match='num_moe_experts must be non None'):
        _config(expert_model_parallel_size=2)
    with pytest.raises(ValueError, match='num_moe_experts must be non-negative'):
        _config(num_moe_experts=0)
    with pytest.warns(UserWarning, match='moe_ffn_hidden_size is not set'):
        config = _config(num_moe_experts=2)
    assert config.moe_ffn_hidden_size == 256
    with pytest.raises(ValueError, match='moe_ffn_hidden_size is set but num_moe_experts is None'):
        _config(moe_ffn_hidden_size=128)
    with pytest.raises(ValueError, match='DeepEP backend is only supported'):
        _config(moe_enable_deepep=True)
    with pytest.raises(ValueError, match='moe_shared_expert_intermediate_size must be'):
        _config(num_moe_experts=2, moe_shared_expert_intermediate_size=0)
    with pytest.raises(ValueError, match='moe_shared_expert_overlap only works with alltoall'):
        _config(
            num_moe_experts=2,
            moe_shared_expert_intermediate_size=64,
            moe_shared_expert_overlap=True,
        )
    with pytest.raises(ValueError, match='moe_expert_capacity_factor only works with'):
        _config(
            num_moe_experts=2,
            moe_expert_capacity_factor=1.0,
            moe_router_load_balancing_type='sinkhorn',
        )
    with pytest.raises(ValueError, match='moe_expert_capacity_factor must be set'):
        _config(num_moe_experts=2, moe_pad_expert_input_to_capacity=True)
    config = _config(num_moe_experts=2, moe_expert_capacity_factor=-1.0)
    assert config.moe_expert_capacity_factor is None
    with pytest.raises(AssertionError, match='moe_aux_loss_coeff must be a list'):
        _config(moe_router_load_balancing_type=['aux_loss', 'seq_aux_loss'])


def test_moe_inference_optimized_validation():
    with pytest.raises(ValueError, match='does not support expert tensor parallelism'):
        _config(
            transformer_impl='inference_optimized', num_moe_experts=2, expert_tensor_parallel_size=2
        )
    with pytest.raises(ValueError, match='only support dropless MoE'):
        _config(
            transformer_impl='inference_optimized',
            num_moe_experts=2,
            moe_expert_capacity_factor=1.0,
        )
    with pytest.raises(ValueError, match='requires --moe-router-dtype=fp32'):
        _config(transformer_impl='inference_optimized', num_moe_experts=2, moe_router_dtype='fp64')


def test_cpu_offloading_and_recompute_validation():
    with pytest.raises(ValueError, match='CPU offloading can be done only for layers less than'):
        _config(cpu_offloading=True, cpu_offloading_num_layers=2)
    with pytest.raises(ValueError, match='recompute_granuarlity'):
        _config(recompute_granularity='unsupported')
    with pytest.raises(ValueError, match='recompute_method must be'):
        _config(recompute_granularity='full')
    with pytest.raises(ValueError, match='recompute_num_layers must be None'):
        _config(recompute_granularity='selective', recompute_num_layers=1)
    with pytest.raises(AssertionError, match='Invalid choices for recompute_modules'):
        _config(recompute_granularity='selective', recompute_modules=['not_a_module'])
    with pytest.raises(ValueError, match='moe_act in recompute_modules is only supported'):
        _config(recompute_granularity='selective', recompute_modules=['moe_act'])
    with pytest.raises(ValueError, match='mla_up_proj in recompute_modules is only supported'):
        _config(recompute_granularity='selective', recompute_modules=['mla_up_proj'])


def test_hyper_connection_and_offload_validation():
    with pytest.raises(ValueError, match='use_fused_mhc requires enable_hyper_connections'):
        _config(use_fused_mhc=True)
    with pytest.raises(ValueError, match="'mhc' in recompute_modules requires"):
        _config(recompute_granularity='selective', recompute_modules=['mhc'])
    with pytest.raises(ValueError, match="'mhc' and 'mlp' in recompute_modules"):
        _config(
            enable_hyper_connections=True,
            recompute_granularity='selective',
            recompute_modules=['mhc', 'mlp'],
        )
    with pytest.raises(
        AssertionError, match='fine_grained_activation_offloading cannot be enabled'
    ):
        _config(
            fine_grained_activation_offloading=True,
            offload_modules=['core_attn'],
            cpu_offloading=True,
            cpu_offloading_num_layers=0,
        )
    with pytest.raises(AssertionError, match='Invalid choices for offload_modules'):
        _config(fine_grained_activation_offloading=True, offload_modules=['bad'])
    with pytest.raises(ValueError, match='attn_proj cannot be set to offload_modules alone'):
        _config(fine_grained_activation_offloading=True, offload_modules=['attn_proj'])


def test_pipeline_layout_conflicts():
    with pytest.raises(ValueError, match='num_layers_in_first_pipeline_stage and'):
        _config(num_layers_in_first_pipeline_stage=1, account_for_embedding_in_pipeline_split=True)
    with pytest.raises(ValueError, match='pipeline_model_parallel_layout cannot be set'):
        _config(pipeline_model_parallel_layout='E|t', num_layers_in_last_pipeline_stage=1)
    with pytest.raises(
        ValueError, match='num_layers_in_first_pipeline_stage must be larger than 0'
    ):
        _config(num_layers_in_first_pipeline_stage=0)
    with pytest.raises(ValueError, match='num_layers_in_last_pipeline_stage must be larger than 0'):
        _config(num_layers_in_last_pipeline_stage=0)


def test_experimental_attention_variant_validation():
    with pytest.raises(AssertionError, match='DSv4 Hybrid requires multi_latent_attention'):
        _config(experimental_attention_variant='dsv4_hybrid', multi_latent_attention=False)
    with pytest.raises(AssertionError, match='csa_compress_ratios'):
        _config(experimental_attention_variant='dsv4_hybrid', multi_latent_attention=True)
    with pytest.raises(AssertionError, match='csa_compress_ratios must be 0, 4, or 128'):
        _config(
            experimental_attention_variant='dsv4_hybrid',
            multi_latent_attention=True,
            csa_compress_ratios=[1, 1],
        )
    with pytest.raises(AssertionError, match='DSv4 Hybrid Attention only supports TP size 1'):
        _config(
            experimental_attention_variant='dsv4_hybrid',
            multi_latent_attention=True,
            csa_compress_ratios=[4, 4],
            tensor_model_parallel_size=2,
        )
    config = _config(experimental_attention_variant='dsa')
    assert config.experimental_attention_variant == 'dsa'
    with pytest.raises(AssertionError, match='linear_attention_freq must be set'):
        _config(experimental_attention_variant='gated_delta_net')


def test_bias_activation_and_activation_validation():
    with pytest.raises(ValueError, match='activation function should be either'):
        _config(bias_activation_fusion=True, activation_func=F.relu)
    with pytest.raises(ValueError, match='add_bias_linear must also be True'):
        _config(
            bias_activation_fusion=True,
            activation_func=F.gelu,
            add_bias_linear=False,
            gated_linear_unit=False,
        )
    with pytest.raises(ValueError, match='gated_linear_unit must be True'):
        _config(bias_activation_fusion=True, activation_func=quick_gelu, gated_linear_unit=False)
    with pytest.raises(ValueError, match='activation function must be quick_gelu'):
        _config(
            bias_activation_fusion=True,
            activation_func=F.gelu,
            glu_linear_offset=1.0,
            add_bias_linear=True,
        )
    with pytest.raises(ValueError, match='bias_activation_fusion and use_te_activation_func'):
        _config(
            bias_activation_fusion=True,
            activation_func=F.gelu,
            add_bias_linear=True,
            use_te_activation_func=True,
        )
    with pytest.raises(ValueError, match='fused_residual_rmsnorm is only supported'):
        _config(fused_residual_rmsnorm=True, normalization='LayerNorm')
    with pytest.raises(ValueError, match='TransformerEngine only support'):
        _config(use_te_activation_func=True, activation_func=F.tanh)
    with pytest.raises(ValueError, match='Storing activation input in FP8'):
        _config(
            activation_func_fp8_input_store=True, activation_func=F.gelu, gated_linear_unit=False
        )
    with pytest.raises(ValueError, match='SwiGLU is only supported with MoE'):
        _config(
            activation_func_clamp_value=1.0,
            activation_func=F.silu,
            gated_linear_unit=True,
            num_moe_experts=None,
        )
    with pytest.raises(ValueError, match='use_transformer_engine_op_fuser must be False'):
        _config(
            activation_func_clamp_value=1.0,
            activation_func=F.silu,
            gated_linear_unit=True,
            num_moe_experts=2,
            use_transformer_engine_op_fuser=True,
        )


def test_rope_and_mup_validation():
    with pytest.raises(ValueError, match='fused_single_qkv_rope does not support'):
        _config(fused_single_qkv_rope=True, attention_output_gate=True)
    with pytest.raises(
        ValueError, match='rotary_interleaved does not work with multi_latent_attention'
    ):
        _config(multi_latent_attention=True, rotary_interleaved=True)
    config = _config(use_mup=True, mup_base_hidden_size=32)
    assert config.mup_width_mult == pytest.approx(2.0)
    assert config.mup_output_mult == pytest.approx(0.5)
    assert config.softmax_scale is not None
    assert callable(config.init_method)
    assert callable(config.output_layer_init_method)
    with pytest.warns(UserWarning, match='custom init_method is set'):
        _config(use_mup=True, mup_base_hidden_size=32, init_method=lambda x: x)


def test_moe_routing_and_hash_validation():
    with pytest.raises(ValueError, match='Expert bias for aux-loss-free'):
        _config(num_moe_experts=4, moe_router_enable_expert_bias=True)
    with pytest.raises(AssertionError, match='actual_vocab_size must be set'):
        _config(num_moe_experts=4, moe_n_hash_layers=1)
    with pytest.warns(UserWarning, match='--moe-router-padding-for-fp8 is going to be deprecated'):
        config = _config(
            num_moe_experts=4,
            fp8='e4m3',
            moe_router_padding_for_fp8=True,
            moe_token_dispatcher_type='alltoall',
        )
    assert config.moe_router_padding_for_quantization is True
    with pytest.raises(ValueError, match='fp8/fp4 must be specified'):
        _config(num_moe_experts=4, moe_router_padding_for_fp8=True)
    with pytest.raises(ValueError, match='Please use --moe-router-pre-softmax'):
        _config(num_moe_experts=4, moe_router_topk=1, moe_router_score_function='softmax')
    with pytest.raises(ValueError, match='moe_router_num_groups must be specified'):
        _config(num_moe_experts=4, moe_router_group_topk=2)
    with pytest.raises(AssertionError, match='should be divisible by moe_router_num_groups'):
        _config(num_moe_experts=4, moe_router_group_topk=1, moe_router_num_groups=3)
    with pytest.raises(
        ValueError, match='moe_router_topk_limited_devices is deprecated and replaced'
    ):
        _config(num_moe_experts=4, moe_router_topk_limited_devices=2)


def test_cuda_graph_validation():
    with pytest.raises(AssertionError, match='Do not use enable_cuda_graph'):
        _config(enable_cuda_graph=True)
    with pytest.raises(AssertionError, match='Do not use enable_cuda_graph'):
        _config(external_cuda_graph=True)
    with pytest.raises(AssertionError, match='enable_cuda_graph and external_cuda_graph'):
        _config(enable_cuda_graph=True, external_cuda_graph=True)
    with pytest.raises(ValueError, match='CUDA graphs not supported with CPU offloading'):
        _config(cuda_graph_impl='local', cpu_offloading=True, cpu_offloading_num_layers=0)
    with pytest.warns(UserWarning, match='full scope is deprecated'):
        config = _config(cuda_graph_impl='local', cuda_graph_scope='full')
    assert config.cuda_graph_scope == []
    with pytest.raises(AssertionError, match='Invalid cuda graph implementation'):
        _config(cuda_graph_impl='invalid')


def test_dispatcher_and_inference_flags_validation():
    with pytest.raises(ValueError, match='does not support variable sequence length'):
        _config(moe_token_dispatcher_type='allgather', variable_seq_lengths=True)
    with pytest.raises(AssertionError, match='overlap_moe_expert_parallel_comm must be enabled'):
        _config(delay_wgrad_compute=True)
    with pytest.raises(AssertionError, match='overlap_moe_expert_parallel_comm must be enabled'):
        _config(ep_overlap_early_attn_memory_release=True)
    with pytest.raises(AssertionError, match='only supported'):
        _config(inference_fuse_tp_communication=True)
    with pytest.raises(AssertionError, match='only supported'):
        _config(inference_disable_triton_nvls_kernels=True)
    with pytest.raises(AssertionError, match='Batch invariant mode only supports FlashAttention'):
        _config(batch_invariant_mode=True)
    with pytest.raises(AssertionError, match='overlap_moe_expert_parallel_comm must be enabled'):
        _config(ep_overlap_early_attn_memory_release=True)


def test_no_rope_freq_validation():
    config = _config(no_rope_freq=2)
    assert config.no_rope_freq == [0, 1]
    with pytest.raises(AssertionError, match='flash_decode cannot be used with no_rope'):
        _config(no_rope_freq=1, flash_decode=True)
    with pytest.raises(AssertionError, match='Length of no_rope list'):
        _config(no_rope_freq=[1])
