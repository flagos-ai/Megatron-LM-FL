# Copyright (c) 2026, BAAI. All rights reserved.
"""NPUTransformerConfig defaults and post-init validation branches (CPU only)."""

import pytest
import torch
import torch.nn.functional as F

from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.transformer.enums import AttnBackend, CudaGraphScope
from megatron.core.transformer.pipeline_parallel_layer_layout import (
    PipelineParallelLayerLayout,
)
from megatron.plugin.Ascend.transformer.transformer_config import NPUTransformerConfig


def _cfg(**overrides):
    defaults = dict(num_layers=2, hidden_size=32, num_attention_heads=4)
    defaults.update(overrides)
    return NPUTransformerConfig(**defaults)


def test_defaults_and_derived_attention_dimensions():
    config = _cfg()

    assert isinstance(config, NPUTransformerConfig)
    assert config.ffn_hidden_size == 128
    assert config.kv_channels == 8
    assert config.num_query_groups == 4
    assert config.apply_rope_fusion is False
    assert config.gradient_accumulation_fusion is False
    assert config.recompute_modules == ['core_attn']
    assert config.cuda_graph_scope == []
    assert callable(config.init_method)
    assert callable(config.output_layer_init_method)
    assert callable(config.embedding_init_method)


def test_ffn_and_query_group_overrides_are_preserved():
    config = _cfg(ffn_hidden_size=96, kv_channels=16, num_query_groups=2)

    assert config.ffn_hidden_size == 96
    assert config.kv_channels == 16
    assert config.num_query_groups == 2


def test_fp32_residual_connection_forces_fp32_pipeline_dtype():
    config = _cfg(fp32_residual_connection=True, pipeline_dtype=torch.bfloat16)

    assert config.pipeline_dtype == torch.float32


def test_mixed_fp16_and_bf16_is_rejected():
    with pytest.raises(ValueError, match="Only one of self.fp16"):
        _cfg(fp16=True, bf16=True)


def test_bf16_reduced_precision_matmul_is_disabled():
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        _cfg(bf16=True, disable_bf16_reduced_precision_matmul=True)
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def test_attention_heads_must_divide_tensor_parallel_size():
    with pytest.raises(ValueError, match="num_attention_heads"):
        _cfg(tensor_model_parallel_size=3)


def test_query_groups_must_be_compatible_with_tensor_parallel_size():
    with pytest.raises(ValueError, match="num_query_groups"):
        _cfg(hidden_size=48, num_attention_heads=6, tensor_model_parallel_size=3, num_query_groups=2)


def test_gated_delta_net_validates_required_fields():
    with pytest.raises(AssertionError, match="linear_attention_freq"):
        _cfg(experimental_attention_variant='gated_delta_net')

    base = dict(
        experimental_attention_variant='gated_delta_net',
        linear_attention_freq=[1, 1],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
    )
    config = _cfg(**base)
    assert config.linear_num_value_heads == 8

    bad = dict(base, linear_num_value_heads=6)
    with pytest.raises(AssertionError, match="multiple of"):
        _cfg(**bad)

    bad_heads = dict(base, linear_key_head_dim=None)
    with pytest.raises(AssertionError, match="linear_key_head_dim"):
        _cfg(**bad_heads)

    bad_tp = dict(base, tensor_model_parallel_size=3, num_attention_heads=6)
    with pytest.raises(AssertionError):
        _cfg(**bad_tp)


def test_gated_delta_net_rejects_context_parallel():
    with pytest.raises(AssertionError, match="Gated delta net does not support context parallel"):
        _cfg(
            experimental_attention_variant='gated_delta_net',
            linear_attention_freq=[1, 1],
            linear_conv_kernel_dim=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
            num_attention_heads=8,
            tensor_model_parallel_size=1,
            context_parallel_size=2,
        )


def test_dsa_variant_passes_post_init():
    config = _cfg(experimental_attention_variant='dsa')
    assert config.experimental_attention_variant == 'dsa'


def test_dsv4_hybrid_variant_validation():
    with pytest.raises(AssertionError, match="DSv4 Hybrid requires multi_latent_attention"):
        _cfg(experimental_attention_variant='dsv4_hybrid')

    valid = dict(
        experimental_attention_variant='dsv4_hybrid',
        multi_latent_attention=True,
        csa_compress_ratios=[4, 0],
        dsa_kernel_backend='none',
    )
    config = _cfg(**valid)
    assert config.csa_compress_ratios == [4, 0]

    with pytest.raises(AssertionError, match="csa_compress_ratios must be"):
        _cfg(experimental_attention_variant='dsv4_hybrid', multi_latent_attention=True, dsa_kernel_backend='none')
    with pytest.raises(AssertionError, match="csa_compress_ratios length"):
        _cfg(**dict(valid, csa_compress_ratios=[4]))
    with pytest.raises(AssertionError, match="must be 0, 4, or 128"):
        _cfg(**dict(valid, csa_compress_ratios=[5, 0]))
    with pytest.raises(AssertionError, match="TP size 1"):
        _cfg(**dict(valid, tensor_model_parallel_size=2, num_attention_heads=8))


def test_fp8_recipe_and_bf16_layer_validation():
    with pytest.raises(ValueError, match="Delayed scaling"):
        _cfg(fp8='hybrid', fp8_recipe=Fp8Recipe.delayed, first_last_layers_bf16=True)
    with pytest.raises(ValueError, match="num_layers_at_start_in_bf16"):
        _cfg(
            fp8='hybrid',
            fp8_recipe=Fp8Recipe.tensorwise,
            first_last_layers_bf16=True,
            num_layers_at_start_in_bf16=-1,
        )
    with pytest.raises(ValueError, match="num_layers_at_end_in_bf16"):
        _cfg(
            fp8='hybrid',
            fp8_recipe=Fp8Recipe.tensorwise,
            first_last_layers_bf16=True,
            num_layers_at_end_in_bf16=99,
        )
    with pytest.raises(ValueError, match="fp8_quantizer_factory"):
        _cfg(fp8='hybrid', fp8_recipe=Fp8Recipe.custom)
    with pytest.raises(ValueError, match="fp8_param must be used together with fp8"):
        _cfg(fp8_param=True)
    with pytest.raises(ValueError, match="fp4_param must be used together with fp4"):
        _cfg(fp4_param=True)
    with pytest.raises(ValueError, match="fp4 and fp8 cannot be used simultaneously"):
        _cfg(fp4='nvfp4', fp8='hybrid')
    with pytest.raises(ValueError, match="fp4_quantizer_factory"):
        _cfg(fp4='nvfp4', fp4_recipe=Fp4Recipe.custom)


def test_apply_query_key_layer_scaling_enables_fp32_softmax():
    config = _cfg(apply_query_key_layer_scaling=True)
    assert config.attention_softmax_in_fp32 is True


def test_expert_parallel_requires_num_moe_experts():
    with pytest.raises(ValueError, match="num_moe_experts must be non None"):
        _cfg(expert_model_parallel_size=2)


def test_inference_optimized_moe_constraints():
    base = dict(
        transformer_impl='inference_optimized',
        num_moe_experts=4,
        moe_router_dtype='fp32',
        normalization='RMSNorm',
        add_bias_linear=False,
        add_qkv_bias=False,
    )
    with pytest.raises(ValueError, match="expert tensor parallelism"):
        _cfg(expert_tensor_parallel_size=2, **base)
    with pytest.raises(ValueError, match="dropless MoE"):
        _cfg(moe_expert_capacity_factor=1.0, **base)
    with pytest.raises(ValueError, match="padded routing map"):
        _cfg(moe_router_padding_for_quantization=True, fp8='hybrid', **base)
    with pytest.raises(ValueError, match="moe-router-dtype=fp32"):
        _cfg(transformer_impl='inference_optimized', num_moe_experts=2)
    with pytest.raises(ValueError, match="gated linear units"):
        _cfg(gated_linear_unit=True, cuda_graph_impl='local', **base)
    with pytest.raises(ValueError, match="fp8_param must be enabled"):
        _cfg(fp8='mxfp8', **base)
    with pytest.raises(ValueError, match="inference_grouped_gemm_backend must be"):
        _cfg(inference_grouped_gemm_backend='bogus', **base)



def test_num_moe_experts_and_ffn_hidden_size_validation():
    with pytest.raises(ValueError, match="num_moe_experts must be non-negative"):
        _cfg(num_moe_experts=0)

    config = _cfg(num_moe_experts=2)
    assert config.moe_ffn_hidden_size == config.ffn_hidden_size

    with pytest.raises(ValueError, match="moe_ffn_hidden_size is set but num_moe_experts is None"):
        _cfg(moe_ffn_hidden_size=64)


def test_deepep_and_flex_dispatcher_validation():
    with pytest.raises(ValueError, match="DeepEP backend is only supported"):
        _cfg(moe_enable_deepep=True, moe_token_dispatcher_type='alltoall')
    with pytest.raises(ValueError, match="Only one backend is supported"):
        _cfg(
            moe_enable_deepep=True,
            moe_token_dispatcher_type='flex',
            moe_flex_dispatcher_backend='hybridep',
        )
    config = _cfg(moe_enable_deepep=True, moe_token_dispatcher_type='flex')
    assert config.moe_flex_dispatcher_backend == 'deepep'

    with pytest.raises(ValueError, match="moe_pad_expert_input_to_capacity"):
        _cfg(
            moe_token_dispatcher_type='flex',
            moe_pad_expert_input_to_capacity=True,
            moe_flex_dispatcher_backend='deepep',
            moe_expert_capacity_factor=1.0,
        )


def test_moe_shared_expert_validation():
    with pytest.raises(ValueError, match="moe_shared_expert_intermediate_size must be"):
        _cfg(moe_shared_expert_intermediate_size=0)
    with pytest.raises(ValueError, match="only works with alltoall"):
        _cfg(
            moe_shared_expert_intermediate_size=64,
            moe_shared_expert_overlap=True,
            moe_token_dispatcher_type='allgather',
        )
    config = _cfg(
        moe_shared_expert_intermediate_size=64,
        moe_shared_expert_overlap=True,
        moe_token_dispatcher_type='alltoall',
    )
    assert config.moe_shared_expert_intermediate_size == 64


def test_moe_router_load_balancing_and_capacity_validation():
    with pytest.raises(AssertionError, match="moe_aux_loss_coeff must be a list"):
        _cfg(moe_router_load_balancing_type=['aux_loss', 'aux_loss'])
    config = _cfg(
        moe_router_load_balancing_type=['aux_loss', 'aux_loss'],
        moe_aux_loss_coeff=[0.1, 0.2],
    )
    assert config.moe_aux_loss_coeff == [0.1, 0.2]
    config = _cfg(moe_expert_capacity_factor=-1.0)
    assert config.moe_expert_capacity_factor is None
    with pytest.raises(ValueError, match="moe_expert_capacity_factor only works"):
        _cfg(moe_expert_capacity_factor=1.0, moe_router_load_balancing_type='sinkhorn')
    with pytest.raises(ValueError, match="must be set to use moe_pad_expert_input_to_capacity"):
        _cfg(moe_pad_expert_input_to_capacity=True)


def test_cpu_offloading_validation():
    with pytest.raises(ValueError, match="CPU offloading can be done only"):
        _cfg(cpu_offloading=True, cpu_offloading_num_layers=2)
    with pytest.raises(ValueError, match="no support for Pipeline parallelism"):
        _cfg(
            cpu_offloading=True,
            cpu_offloading_num_layers=1,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="does not work when activation recomputation"):
        _cfg(
            cpu_offloading=True,
            cpu_offloading_num_layers=1,
            recompute_granularity='full',
            recompute_method='block',
            recompute_num_layers=1,
        )


def test_recompute_granularity_and_method_validation():
    with pytest.raises(ValueError, match="recompute_granuarlity"):
        _cfg(recompute_granularity='bogus')
    with pytest.raises(ValueError, match="recompute_method: bogus must be"):
        _cfg(recompute_granularity='full', recompute_method='bogus', recompute_num_layers=1)
    with pytest.raises(ValueError, match="recompute_method must be"):
        _cfg(recompute_granularity='full')
    with pytest.raises(ValueError, match="recompute_num_layers must be between"):
        _cfg(recompute_granularity='full', recompute_method='block')
    with pytest.raises(ValueError, match="recompute_num_layers must be None"):
        _cfg(recompute_granularity='selective', recompute_num_layers=1)
    config = _cfg(recompute_granularity='selective')
    assert config.recompute_modules == ['core_attn']


def test_recompute_modules_validation():
    with pytest.raises(AssertionError, match="Invalid choices for recompute_modules"):
        _cfg(recompute_granularity='selective', recompute_modules=['bogus'])
    with pytest.raises(ValueError, match="moe_act in recompute_modules"):
        _cfg(recompute_granularity='selective', recompute_modules=['moe_act'])
    with pytest.raises(ValueError, match="mla_up_proj in recompute_modules"):
        _cfg(recompute_granularity='selective', recompute_modules=['mla_up_proj'])
    with pytest.raises(ValueError, match="shared_experts recompute cannot work"):
        _cfg(
            recompute_granularity='selective',
            recompute_modules=['shared_experts'],
            moe_shared_expert_intermediate_size=64,
            moe_shared_expert_overlap=True,
            moe_token_dispatcher_type='alltoall',
        )
    with pytest.raises(ValueError, match="Delayed scaling does not support moe_act"):
        _cfg(
            recompute_granularity='selective',
            recompute_modules=['layernorm'],
            fp8='hybrid',
            fp8_recipe='delayed',
        )


def test_moe_layer_recompute_and_mhc_validation():
    with pytest.raises(ValueError, match="Do not set --moe-layer-recompute"):
        _cfg(
            moe_layer_recompute=True,
            recompute_granularity='full',
            recompute_method='block',
            recompute_num_layers=1,
        )
    config = _cfg(moe_layer_recompute=True)
    assert config.recompute_granularity == 'selective'
    assert 'moe' in config.recompute_modules

    with pytest.raises(ValueError, match="'mhc' in recompute_modules requires"):
        _cfg(recompute_granularity='selective', recompute_modules=['core_attn', 'mhc'])
    with pytest.raises(ValueError, match="'mhc' and 'mlp' in recompute_modules"):
        _cfg(
            recompute_granularity='selective',
            recompute_modules=['mhc', 'mlp'],
            enable_hyper_connections=True,
        )
    with pytest.raises(ValueError, match="mhc_recompute_layer_num must be a positive integer"):
        _cfg(
            recompute_granularity='selective',
            recompute_modules=['mhc'],
            enable_hyper_connections=True,
            mhc_recompute_layer_num=0,
        )
    with pytest.raises(ValueError, match="incompatible with offload_modules"):
        _cfg(
            recompute_granularity='selective',
            recompute_modules=['mhc'],
            enable_hyper_connections=True,
            fine_grained_activation_offloading=True,
            offload_modules=['attn_norm'],
        )


def test_hyper_connection_and_offload_validation():
    config = _cfg(enable_hyper_connections=True)
    assert config.enable_hyper_connections is True
    with pytest.raises(ValueError, match="use_fused_mhc requires"):
        _cfg(use_fused_mhc=True)
    with pytest.raises(AssertionError, match="cannot be enabled with cpu_offloading"):
        _cfg(
            fine_grained_activation_offloading=True,
            offload_modules=['core_attn'],
            cpu_offloading=True,
            cpu_offloading_num_layers=1,
        )
    with pytest.raises(AssertionError):
        _cfg(fine_grained_activation_offloading=True, offload_modules=[])
    with pytest.raises(AssertionError, match="Invalid choices for offload_modules"):
        _cfg(fine_grained_activation_offloading=True, offload_modules=['bogus'])
    with pytest.raises(ValueError, match="attn_proj cannot be set"):
        _cfg(fine_grained_activation_offloading=True, offload_modules=['attn_proj'])
    config = _cfg(
        fine_grained_activation_offloading=True,
        offload_modules=['core_attn', 'attn_proj'],
    )
    assert config.offload_modules == ['core_attn', 'attn_proj']


def test_pipeline_split_and_layout_validation():
    with pytest.raises(ValueError, match="cannot beset at the same time"):
        _cfg(
            num_layers_in_first_pipeline_stage=1,
            account_for_embedding_in_pipeline_split=True,
        )
    with pytest.raises(ValueError, match="pipeline_model_parallel_layout cannot be set"):
        _cfg(pipeline_model_parallel_layout='E|t', num_layers_in_first_pipeline_stage=1)
    config = _cfg(
        pipeline_model_parallel_layout='Et|tL',
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
    )
    assert isinstance(config.pipeline_model_parallel_layout, PipelineParallelLayerLayout)
    config = _cfg(
        pipeline_model_parallel_layout=[['embedding', 'decoder'], ['decoder', 'loss']],
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
    )
    assert isinstance(config.pipeline_model_parallel_layout, PipelineParallelLayerLayout)


def test_uneven_pipeline_validation_errors():
    with pytest.raises(ValueError, match="num_layers_in_first_pipeline_stage must be larger than 0"):
        _cfg(
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
            num_layers_in_first_pipeline_stage=0,
        )
    with pytest.raises(ValueError, match="num_layers_in_last_pipeline_stage must be larger than 0"):
        _cfg(
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
            num_layers_in_last_pipeline_stage=-1,
        )
    with pytest.raises(ValueError, match="Mismatch"):
        _cfg(
            num_layers=2,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
            num_layers_in_first_pipeline_stage=2,
        )
    with pytest.raises(ValueError, match="must be divisible by"):
        _cfg(
            num_layers=6,
            pipeline_model_parallel_size=3,
            pipeline_dtype=torch.float32,
            num_layers_in_first_pipeline_stage=1,
        )
    config = _cfg(
        num_layers=4,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
        num_layers_in_first_pipeline_stage=2,
    )
    assert config.num_layers_in_first_pipeline_stage == 2


def test_account_for_embedding_and_loss_split_validation():
    with pytest.raises(ValueError, match="must be divisible by"):
        _cfg(
            num_layers=2,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
            account_for_embedding_in_pipeline_split=True,
        )
    config = _cfg(
        num_layers=2,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
        account_for_embedding_in_pipeline_split=True,
        account_for_loss_in_pipeline_split=True,
    )
    assert config.account_for_embedding_in_pipeline_split is True


def test_bias_activation_fusion_validation():
    with pytest.raises(ValueError, match="activation function should be"):
        _cfg(bias_activation_fusion=True, activation_func=F.relu)
    with pytest.raises(ValueError, match="add_bias_linear must also be True"):
        _cfg(bias_activation_fusion=True, activation_func=F.gelu, add_bias_linear=False)
    with pytest.raises(ValueError, match="quick_gelu"):
        _cfg(
            bias_activation_fusion=True,
            activation_func=quick_gelu,
            gated_linear_unit=False,
        )
    with pytest.raises(ValueError, match="glu_linear_offset"):
        _cfg(
            bias_activation_fusion=True,
            activation_func=F.silu,
            gated_linear_unit=True,
            glu_linear_offset=0.5,
        )
    with pytest.raises(ValueError, match="use_te_activation_func"):
        _cfg(
            bias_activation_fusion=True,
            activation_func=F.silu,
            gated_linear_unit=True,
            use_te_activation_func=True,
        )
    config = _cfg(
        bias_activation_fusion=True,
        activation_func=F.gelu,
        add_bias_linear=True,
    )
    assert config.bias_activation_fusion is True


def test_activation_and_norm_validation():
    with pytest.raises(ValueError, match="fused_residual_rmsnorm is only supported"):
        _cfg(fused_residual_rmsnorm=True)
    with pytest.raises(ValueError, match="TransformerEngine only support"):
        _cfg(use_te_activation_func=True, activation_func=quick_gelu)
    with pytest.raises(ValueError, match="Storing activation input in FP8"):
        _cfg(activation_func_fp8_input_store=True, activation_func=F.silu, gated_linear_unit=False)
    with pytest.raises(ValueError, match="only supported with MoE"):
        _cfg(activation_func_clamp_value=10.0, activation_func=F.silu, gated_linear_unit=True)
    with pytest.raises(ValueError, match="use_te_activation_func must be False"):
        _cfg(
            activation_func_clamp_value=10.0,
            activation_func=F.silu,
            gated_linear_unit=True,
            num_moe_experts=2,
            use_te_activation_func=True,
        )
    with pytest.raises(ValueError, match="use_transformer_engine_op_fuser must be False"):
        _cfg(
            activation_func_clamp_value=10.0,
            activation_func=F.silu,
            gated_linear_unit=True,
            num_moe_experts=2,
            use_transformer_engine_op_fuser=True,
        )
    config = _cfg(
        activation_func_clamp_value=10.0,
        activation_func=F.silu,
        gated_linear_unit=True,
        num_moe_experts=2,
    )
    assert config.activation_func_clamp_value == 10.0


def test_rope_and_mla_constraints():
    with pytest.raises(ValueError, match="fused_single_qkv_rope does not support gated"):
        _cfg(fused_single_qkv_rope=True, attention_output_gate=True)
    with pytest.raises(ValueError, match="rotary_interleaved does not work with multi_latent"):
        _cfg(multi_latent_attention=True, rotary_interleaved=True)


def test_mup_scaling_and_custom_init_warnings():
    config = _cfg(use_mup=True, hidden_size=64, mup_base_hidden_size=32)
    assert config.mup_width_mult == 2.0
    assert config.mup_output_mult == 0.5
    assert config.softmax_scale is not None
    config = _cfg(use_mup=True, init_method_std=0.01, embedding_init_method_std=0.02)
    assert config.embedding_init_method_std == 0.02
    config = _cfg(init_method_std=0.01, embedding_init_method_std=0.01)
    assert config.embedding_init_method.func is config.init_method.func
    assert config.embedding_init_method.keywords == config.init_method.keywords


def test_moe_bias_and_router_validation():
    with pytest.raises(AssertionError, match="Bias in Moe is only supported when ETP==1"):
        _cfg(num_moe_experts=2, add_bias_linear=True, expert_tensor_parallel_size=2)
    with pytest.raises(ValueError, match="Expert bias for aux-loss-free routing"):
        _cfg(moe_router_enable_expert_bias=True, moe_router_score_function='softmax')
    config = _cfg(
        moe_router_enable_expert_bias=True,
        moe_router_score_function='sigmoid',
    )
    assert config.moe_router_enable_expert_bias is True


def test_hash_moe_layers_validation():
    with pytest.raises(AssertionError, match="actual_vocab_size"):
        _cfg(moe_n_hash_layers=1)
    with pytest.raises(AssertionError, match="pipeline_model_parallel_layout"):
        _cfg(
            moe_n_hash_layers=1,
            actual_vocab_size=128,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
        )
    config = _cfg(moe_n_hash_layers=1, actual_vocab_size=128)
    assert config.moe_n_hash_layers == 1


def test_moe_fp8_and_padding_validation():
    with pytest.raises(ValueError, match="fp8/fp4 must be specified"):
        _cfg(moe_router_padding_for_quantization=True)
    with pytest.raises(ValueError, match="allgather and alltoall_seq dispatcher"):
        _cfg(
            moe_router_padding_for_quantization=True,
            fp8='hybrid',
            moe_token_dispatcher_type='allgather',
        )
    config = _cfg(
        moe_router_padding_for_fp8=True,
        fp8='hybrid',
        moe_token_dispatcher_type='alltoall',
    )
    assert config.moe_router_padding_for_quantization is True


def test_moe_router_topk_and_group_validation():
    with pytest.raises(ValueError, match="--moe-router-pre-softmax when topk is 1"):
        _cfg(moe_router_topk=1, moe_router_score_function='softmax')
    with pytest.raises(ValueError, match="moe_router_topk_limited_devices is deprecated"):
        _cfg(moe_router_group_topk=2, moe_router_topk_limited_devices=1)
    with pytest.raises(ValueError, match="moe_router_num_groups must be specified"):
        _cfg(moe_router_group_topk=2, num_moe_experts=4)
    with pytest.raises(AssertionError, match="num_moe_experts"):
        _cfg(moe_router_group_topk=2, moe_router_num_groups=3, num_moe_experts=4)
    with pytest.raises(AssertionError, match="should be smaller than"):
        _cfg(moe_router_group_topk=3, moe_router_num_groups=2, num_moe_experts=4)
    with pytest.raises(ValueError, match="moe_router_topk_limited_devices is deprecated"):
        _cfg(moe_router_topk_limited_devices=2, expert_model_parallel_size=2, num_moe_experts=4)
    config = _cfg(
        moe_router_group_topk=2,
        moe_router_num_groups=2,
        num_moe_experts=4,
        expert_model_parallel_size=2,
    )
    assert config.moe_router_group_topk == 2
    assert config.moe_router_num_groups == 2


def test_cuda_graph_legacy_and_scope_validation():
    config = _cfg(cuda_graph_impl='local')
    assert config.cuda_graph_impl == 'local'
    config = _cfg(cuda_graph_impl='transformer_engine')
    assert config.cuda_graph_impl == 'transformer_engine'
    with pytest.raises(AssertionError):
        _cfg(enable_cuda_graph=True)
    config = _cfg(cuda_graph_scope='attn,mlp')
    assert config.cuda_graph_scope == []
    assert [m.name for m in config.cuda_graph_modules] == ['attn', 'mlp']
    config = _cfg(cuda_graph_scope=CudaGraphScope.attn)
    assert [m.name for m in config.cuda_graph_modules] == ['attn']
    config = _cfg(cuda_graph_scope='full')
    assert config.cuda_graph_scope == []
    assert config.cuda_graph_modules == []


def test_cuda_graph_impl_and_scope_rules():
    with pytest.raises(AssertionError, match="Invalid cuda graph implementation"):
        _cfg(cuda_graph_impl='bogus')
    with pytest.raises(ValueError, match="CUDA graphs not supported with CPU offloading"):
        _cfg(cuda_graph_impl='local', cpu_offloading=True, cpu_offloading_num_layers=1)
    config = _cfg(
        cuda_graph_impl='local',
        cuda_graph_scope=[CudaGraphScope.moe_router],
        num_moe_experts=2,
    )
    assert config.cuda_graph_scope == []
    assert [m.name for m in config.cuda_graph_modules] == ['moe_router', 'moe_preprocess']
    with pytest.raises(AssertionError, match="full_iteration"):
        _cfg(cuda_graph_impl='transformer_engine', cuda_graph_scope=[CudaGraphScope.full_iteration])
    with pytest.raises(AssertionError, match="must not contain both moe and moe_router"):
        _cfg(cuda_graph_impl='local', cuda_graph_scope=[CudaGraphScope.moe, CudaGraphScope.moe_router])
    config = _cfg(
        cuda_graph_impl='local',
        cuda_graph_scope=[CudaGraphScope.moe_preprocess],
        num_moe_experts=2,
    )
    assert config.cuda_graph_impl == 'local'


def test_cuda_graph_recompute_compatibility_and_moe_rules():
    with pytest.raises(AssertionError, match="full recompute is only supported with full iteration"):
        _cfg(
            cuda_graph_impl='local',
            cuda_graph_scope=[CudaGraphScope.attn],
            recompute_granularity='full',
            recompute_method='block',
            recompute_num_layers=1,
        )
    with pytest.raises(AssertionError, match="moe recompute is not supported"):
        _cfg(
            cuda_graph_impl='transformer_engine',
            cuda_graph_scope=[CudaGraphScope.moe_router],
            recompute_granularity='selective',
            recompute_modules=['moe'],
            num_moe_experts=2,
        )
    with pytest.raises(AssertionError, match="attention dropout is not supported"):
        _cfg(
            cuda_graph_impl='local',
            cuda_graph_scope=[],
            recompute_granularity='selective',
            recompute_modules=['core_attn'],
            attention_dropout=0.1,
        )
    with pytest.raises(AssertionError, match="hidden dropout is not supported"):
        _cfg(
            cuda_graph_impl='local',
            cuda_graph_scope=[],
            recompute_granularity='selective',
            recompute_modules=['mlp'],
            hidden_dropout=0.1,
        )
    with pytest.raises(AssertionError, match="moe_input_jitter_eps is not supported"):
        _cfg(
            cuda_graph_impl='local',
            cuda_graph_scope=[],
            recompute_granularity='selective',
            recompute_modules=['moe'],
            num_moe_experts=2,
            moe_input_jitter_eps=0.1,
            hidden_dropout=0.0,
        )


def test_moe_dispatcher_variable_seq_and_permute_validation():
    with pytest.raises(ValueError, match="does not support variable sequence length"):
        _cfg(moe_token_dispatcher_type='allgather', variable_seq_lengths=True)
    config = _cfg(moe_permute_fusion=True)
    assert config.moe_permute_fusion is True


def test_overlap_moe_expert_parallel_comm_validation():
    base = dict(
        overlap_moe_expert_parallel_comm=True,
        num_moe_experts=4,
        expert_model_parallel_size=2,
        moe_token_dispatcher_type='alltoall',
        bf16=True,
    )
    with pytest.raises(AssertionError, match="virtual_pipeline_model_parallel_size"):
        _cfg(pipeline_model_parallel_size=2, pipeline_dtype=torch.float32, **base)
    with pytest.raises(AssertionError, match="only supported with expert model parallelism"):
        _cfg(num_moe_experts=2, overlap_moe_expert_parallel_comm=True, bf16=True)
    with pytest.raises(AssertionError, match="supported with alltoall/flex"):
        _cfg(**{**base, 'moe_token_dispatcher_type': 'allgather'})
    with pytest.raises(AssertionError, match="disable full recomputation"):
        _cfg(
            recompute_granularity='full',
            recompute_method='block',
            recompute_num_layers=1,
            **base,
        )
    with pytest.raises(AssertionError, match="only supported with bf16 or fp16"):
        _cfg(
            overlap_moe_expert_parallel_comm=True,
            num_moe_experts=2,
            expert_model_parallel_size=2,
            moe_token_dispatcher_type='alltoall',
        )
    with pytest.raises(AssertionError, match="disable moe_shared_expert_overlap"):
        _cfg(
            moe_shared_expert_intermediate_size=64,
            moe_shared_expert_overlap=True,
            **base,
        )
    config = _cfg(**base)
    assert config.overlap_moe_expert_parallel_comm is True


def test_delay_wgrad_and_early_attn_release_validation():
    with pytest.raises(AssertionError, match="overlap_moe_expert_parallel_comm must be enabled"):
        _cfg(delay_wgrad_compute=True)
    with pytest.raises(AssertionError, match="overlap_moe_expert_parallel_comm must be enabled"):
        _cfg(ep_overlap_early_attn_memory_release=True)
    config = _cfg(
        delay_wgrad_compute=True,
        overlap_moe_expert_parallel_comm=True,
        num_moe_experts=2,
        expert_model_parallel_size=2,
        moe_token_dispatcher_type='alltoall',
        bf16=True,
    )
    assert config.delay_wgrad_compute is True


def test_cp_comm_type_and_pipeline_size_validation():
    with pytest.raises(AssertionError, match="Length of cp_comm_type"):
        _cfg(num_layers=3, context_parallel_size=2, cp_comm_type=['p2p', 'all_gather'])
    with pytest.raises(AssertionError, match="Unsupported communication type"):
        _cfg(num_layers=3, context_parallel_size=2, cp_comm_type=123)
    config = _cfg(num_layers=2, context_parallel_size=2, cp_comm_type=['p2p', 'p2p'])
    assert config.cp_comm_type == ['p2p', 'p2p']


def test_large_expert_count_warning():
    config = _cfg(num_moe_experts=32)
    assert config.num_moe_experts == 32


def test_symmetric_ar_validation():
    config = _cfg(symmetric_ar_type='two_shot')
    assert config.symmetric_ar_type == 'two_shot'


def test_no_rope_freq_validation_and_expansion():
    with pytest.raises(AssertionError, match="no_rope_freq"):
        _cfg(no_rope_freq=4)
    with pytest.raises(AssertionError, match="flash_decode cannot be used with no_rope"):
        _cfg(no_rope_freq=[0, 1], flash_decode=True)
    with pytest.raises(AssertionError, match="Length of no_rope list"):
        _cfg(no_rope_freq=[0, 1, 0])
    config = _cfg(num_layers=4, no_rope_freq=2)
    assert config.no_rope_freq == [0, 1, 0, 1]
    config = _cfg(num_layers=2, no_rope_freq=[0, 1])
    assert config.no_rope_freq == [0, 1]


def test_inference_optimized_and_variant_post_checks():
    with pytest.raises(AssertionError):
        _cfg(
            transformer_impl='inference_optimized',
            normalization='LayerNorm',
            add_bias_linear=False,
        )
    config = _cfg(
        transformer_impl='inference_optimized',
        normalization='RMSNorm',
        add_bias_linear=False,
        add_qkv_bias=False,
    )
    assert config.transformer_impl == 'inference_optimized'
    with pytest.raises(AssertionError, match="Currently context parallelism is not supported by DSAttention"):
        _cfg(
            experimental_attention_variant='dsa',
            context_parallel_size=2,
            cp_comm_type='allgather',
            dsa_kernel_backend='none',
        )
    with pytest.raises(AssertionError, match="inference_fuse_tp_communication is only supported"):
        _cfg(inference_fuse_tp_communication=True)
    with pytest.raises(AssertionError, match="inference_disable_triton_nvls_kernels is only supported"):
        _cfg(inference_disable_triton_nvls_kernels=True)
    with pytest.raises(AssertionError, match="Batch invariant mode only supports FlashAttention"):
        _cfg(batch_invariant_mode=True, attention_backend=AttnBackend.local)
    config = _cfg(batch_invariant_mode=True, attention_backend=AttnBackend.flash)
    assert config.batch_invariant_mode is True
