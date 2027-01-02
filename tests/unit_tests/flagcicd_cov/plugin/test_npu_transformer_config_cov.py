# Copyright (c) 2026, BAAI. All rights reserved.
"""NPU transformer config defaults and post-init validation."""

import warnings

import pytest
import torch

from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.transformer.enums import AttnBackend, CudaGraphScope
from megatron.plugin.Ascend.transformer.transformer_config import NPUTransformerConfig


def make(**kwargs):
    base = dict(num_layers=4, hidden_size=64, num_attention_heads=4)
    base.update(kwargs)
    return NPUTransformerConfig(**base)


def test_import_and_basic_defaults():
    config = make()
    assert config.apply_rope_fusion is False
    assert config.gradient_accumulation_fusion is False
    assert config.ffn_hidden_size == 256
    assert config.kv_channels == 16
    assert config.num_query_groups == 4
    assert callable(config.init_method)
    assert callable(config.output_layer_init_method)
    assert callable(config.embedding_init_method)
    assert config.embedding_init_method_std == config.init_method_std


def test_fp32_residual_overrides_pipeline_dtype():
    config = make(fp32_residual_connection=True, pipeline_dtype=torch.float16)
    assert config.pipeline_dtype == torch.float


def test_fp32_residual_keeps_float_pipeline_dtype():
    config = make(fp32_residual_connection=True, pipeline_dtype=torch.float)
    assert config.pipeline_dtype == torch.float


def test_bf16_reduced_precision_toggle():
    old = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        make(bf16=True, disable_bf16_reduced_precision_matmul=True)
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old


def test_query_key_layer_scaling_sets_softmax_fp32():
    config = make(apply_query_key_layer_scaling=True)
    assert config.attention_softmax_in_fp32 is True


def test_moe_defaults_and_ffn_inheritance():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        config = make(num_moe_experts=4)
    assert config.moe_ffn_hidden_size == config.ffn_hidden_size
    assert any('moe_ffn_hidden_size' in str(w.message) for w in caught)


def test_deepep_deprecation_and_backend_assignment():
    with pytest.warns(UserWarning, match='moe_enable_deepep is deprecated'):
        config = make(moe_enable_deepep=True, moe_token_dispatcher_type='flex')
    assert config.moe_flex_dispatcher_backend == 'deepep'


def test_flex_dispatcher_pad_capacity_rejected():
    with pytest.raises(ValueError, match='does not support'):
        make(
            moe_token_dispatcher_type='flex',
            moe_pad_expert_input_to_capacity=True,
            moe_enable_deepep=True,
            moe_expert_capacity_factor=1.0,
        )


def test_moe_capacity_negative_disables_and_list_loading():
    config = make(
        num_moe_experts=4,
        moe_expert_capacity_factor=-1.0,
        moe_router_load_balancing_type=['aux_loss'],
        moe_aux_loss_coeff=[0.1],
    )
    assert config.moe_expert_capacity_factor is None


def test_moe_capacity_with_invalid_load_balance_rejected():
    with pytest.raises(ValueError, match='moe_expert_capacity_factor only works'):
        make(
            num_moe_experts=4,
            moe_expert_capacity_factor=1.0,
            moe_router_load_balancing_type='sinkhorn',
        )


def test_moe_shared_expert_and_overlap_validation():
    with pytest.raises(ValueError, match='moe_shared_expert_intermediate_size'):
        make(num_moe_experts=4, moe_shared_expert_intermediate_size=0)
    with pytest.raises(ValueError, match='moe_shared_expert_overlap only works'):
        make(
            num_moe_experts=4,
            moe_shared_expert_intermediate_size=64,
            moe_shared_expert_overlap=True,
            moe_token_dispatcher_type='allgather',
        )


def test_moe_pad_capacity_requires_capacity_factor():
    with pytest.raises(ValueError, match='moe_expert_capacity_factor must be set'):
        make(num_moe_experts=4, moe_pad_expert_input_to_capacity=True)


def test_recompute_selective_valid_modules():
    config = make(
        recompute_granularity='selective',
        recompute_modules=['core_attn', 'mlp'],
        num_moe_experts=4,
        moe_grouped_gemm=True,
    )
    assert config.recompute_modules == ['core_attn', 'mlp']


def test_recompute_default_modules_and_invalid_module():
    config = make(recompute_granularity='selective')
    assert config.recompute_modules == ['core_attn']
    with pytest.raises(AssertionError, match='Invalid choices for recompute_modules'):
        make(recompute_granularity='selective', recompute_modules=['bogus'])


def test_recompute_moe_act_and_mla_requirements():
    with pytest.raises(ValueError, match='moe_act in recompute_modules'):
        make(recompute_granularity='selective', recompute_modules=['moe_act'], num_moe_experts=4)
    with pytest.raises(ValueError, match='mla_up_proj in recompute_modules'):
        make(recompute_granularity='selective', recompute_modules=['mla_up_proj'])


def test_moe_layer_recompute_deprecated_sets_selective():
    with pytest.warns(UserWarning, match='moe-layer-recompute is deprecated'):
        config = make(moe_layer_recompute=True)
    assert config.recompute_granularity == 'selective'
    assert 'moe' in config.recompute_modules


def test_mhc_recompute_validation():
    with pytest.raises(ValueError, match="'mhc' in recompute_modules requires"):
        make(recompute_granularity='selective', recompute_modules=['mhc'])
    with pytest.raises(ValueError, match="'mhc' and 'mlp'"):
        make(
            recompute_granularity='selective',
            recompute_modules=['mhc', 'mlp'],
            enable_hyper_connections=True,
        )
    with pytest.raises(ValueError, match='mhc_recompute_layer_num'):
        make(
            recompute_granularity='selective',
            recompute_modules=['mhc'],
            enable_hyper_connections=True,
            mhc_recompute_layer_num=0,
        )
    with pytest.raises(ValueError, match="'mhc' in recompute_modules is incompatible"):
        make(
            recompute_granularity='selective',
            recompute_modules=['mhc'],
            enable_hyper_connections=True,
            fine_grained_activation_offloading=True,
            offload_modules=['attn_norm'],
        )


def test_hyper_connections_without_mhc_warns():
    with pytest.warns(UserWarning, match="'mhc' is not in"):
        make(enable_hyper_connections=True)


def test_fused_mhc_requires_hyper_connections():
    with pytest.raises(ValueError, match='use_fused_mhc requires'):
        make(use_fused_mhc=True)
    config = make(use_fused_mhc=True, enable_hyper_connections=True)
    assert config.enable_hyper_connections is True


def test_fine_grained_offload_validation():
    config = make(
        fine_grained_activation_offloading=True, offload_modules=['core_attn', 'attn_proj']
    )
    assert config.offload_modules == ['core_attn', 'attn_proj']
    with pytest.raises(AssertionError, match='Invalid choices for offload_modules'):
        make(fine_grained_activation_offloading=True, offload_modules=['bad'])
    with pytest.raises(ValueError, match='attn_proj cannot be set'):
        make(fine_grained_activation_offloading=True, offload_modules=['attn_proj'])


def test_pipeline_layout_string_and_list_and_conflicts():
    layout = make(
        num_layers=2,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float16,
        pipeline_model_parallel_layout='E|t,t,L',
    )
    assert layout.pipeline_model_parallel_layout is not None
    config2 = make(
        num_layers=3,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float16,
        pipeline_model_parallel_layout=[['embedding', 'decoder'], ['decoder', 'decoder', 'loss']],
    )
    assert config2.pipeline_model_parallel_layout is not None
    with pytest.raises(ValueError, match='pipeline_model_parallel_layout cannot be set'):
        make(
            pipeline_model_parallel_layout='E|t,t,L',
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float16,
            num_layers_in_first_pipeline_stage=1,
            num_layers=4,
        )
    with pytest.raises(ValueError, match='num_layers_in_first_pipeline_stage'):
        make(
            num_layers=4,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float16,
            num_layers_in_first_pipeline_stage=0,
        )


def test_uneven_pipeline_layout_validation():
    with pytest.raises(ValueError, match='number of layers at first stage'):
        make(
            num_layers=8,
            pipeline_model_parallel_size=3,
            pipeline_dtype=torch.float16,
            virtual_pipeline_model_parallel_size=2,
            num_layers_in_first_pipeline_stage=1,
        )
    with pytest.raises(ValueError, match='Mismatch'):
        make(
            num_layers=8,
            pipeline_model_parallel_size=4,
            pipeline_dtype=torch.float16,
            num_layers_in_first_pipeline_stage=1,
            num_layers_in_last_pipeline_stage=7,
        )
    with pytest.raises(ValueError, match='number of layers at middle stage'):
        make(
            num_layers=8,
            pipeline_model_parallel_size=4,
            pipeline_dtype=torch.float16,
            num_layers_in_first_pipeline_stage=1,
            num_layers_in_last_pipeline_stage=2,
        )
    config = make(
        num_layers=8,
        pipeline_model_parallel_size=4,
        pipeline_dtype=torch.float16,
        num_layers_in_first_pipeline_stage=2,
        num_layers_in_last_pipeline_stage=2,
    )
    assert config.pipeline_model_parallel_size == 4


def test_account_for_embedding_and_loss_layout_validation():
    config = make(
        num_layers=4,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float16,
        account_for_embedding_in_pipeline_split=True,
        account_for_loss_in_pipeline_split=True,
    )
    assert config.account_for_embedding_in_pipeline_split
    with pytest.raises(ValueError, match='number of middle layers'):
        make(
            num_layers=4,
            pipeline_model_parallel_size=3,
            pipeline_dtype=torch.float16,
            account_for_embedding_in_pipeline_split=True,
        )
    with pytest.raises(ValueError, match='num_layers: 5 after enable'):
        make(
            num_layers=4,
            pipeline_model_parallel_size=3,
            pipeline_dtype=torch.float16,
            virtual_pipeline_model_parallel_size=2,
            account_for_embedding_in_pipeline_split=True,
        )


def test_bias_activation_fusion_validation_and_valid_paths():
    valid = make(
        bias_activation_fusion=True,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        glu_linear_offset=0.0,
    )
    assert valid.gated_linear_unit is True
    with pytest.raises(ValueError, match='bias_activation_fusion is True'):
        make(bias_activation_fusion=True, activation_func=torch.nn.functional.tanh)
    with pytest.raises(ValueError, match='glu_linear_offset'):
        make(
            bias_activation_fusion=True,
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            glu_linear_offset=1.0,
        )
    with pytest.raises(ValueError, match='use_te_activation_func cannot be both true'):
        make(bias_activation_fusion=True, use_te_activation_func=True)


def test_activation_and_norm_validation():
    with pytest.raises(ValueError, match='fused_residual_rmsnorm is only supported'):
        make(fused_residual_rmsnorm=True, normalization='LayerNorm')
    with pytest.raises(ValueError, match='TransformerEngine only support'):
        make(use_te_activation_func=True, activation_func=torch.nn.functional.tanh)
    with pytest.raises(ValueError, match='Storing activation input in FP8'):
        make(activation_func_fp8_input_store=True, activation_func=torch.nn.functional.silu)
    with pytest.raises(ValueError, match='activation_func_clamp_value for SwiGLU'):
        make(
            activation_func_clamp_value=7.0,
            activation_func=torch.nn.functional.silu,
            gated_linear_unit=True,
        )
    with pytest.raises(ValueError, match='use_te_activation_func must be False'):
        make(
            activation_func_clamp_value=7.0,
            activation_func=torch.nn.functional.silu,
            gated_linear_unit=True,
            num_moe_experts=4,
            use_te_activation_func=True,
        )


def test_rope_and_attention_flags_validation():
    with pytest.raises(ValueError, match='multi_latent_attention'):
        make(multi_latent_attention=True, rotary_interleaved=True)
    with pytest.raises(ValueError, match='fused_single_qkv_rope does not support'):
        make(fused_single_qkv_rope=True, attention_output_gate=True)


def test_mup_defaults_and_custom_init_warning():
    with pytest.warns(UserWarning, match='use_mup is enabled'):
        config = make(use_mup=True, num_layers=4)
    assert config.mup_width_mult == 1.0
    assert config.softmax_scale == pytest.approx(1.0 / (16**1.0))
    config2 = make(
        use_mup=True, mup_base_hidden_size=32, mup_base_head_dim=4, mup_attn_scale_power=1.0
    )
    assert config2.mup_width_mult == pytest.approx(2.0)
    assert config2.softmax_scale == pytest.approx(2.0 / 16.0)
    assert config2.mup_output_mult == pytest.approx(0.5)


def test_custom_init_and_embedding_init_methods_preserved():
    init = lambda w: w
    embedding = lambda w: w
    config = make(init_method=init, embedding_init_method=embedding)
    assert config.init_method is init
    assert config.embedding_init_method is embedding
    config2 = make(init_method=init)
    assert config2.init_method is init
    assert config2.embedding_init_method is init


def test_moe_router_validation_and_deprecations():
    with pytest.raises(ValueError, match='Please use --moe-router-pre-softmax'):
        make(num_moe_experts=4, moe_router_topk=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        config = make(
            num_moe_experts=4,
            moe_router_padding_for_fp8=True,
            fp8='e4m3',
            moe_token_dispatcher_type='alltoall',
        )
    assert any('padding-for-fp8' in str(w.message) for w in caught)
    assert config.moe_router_padding_for_quantization is True
    with pytest.raises(ValueError, match='fp8/fp4 must be specified'):
        make(moe_router_padding_for_quantization=True)
    with pytest.raises(ValueError, match='allgather and alltoall_seq'):
        make(
            moe_router_padding_for_quantization=True,
            fp8='e4m3',
            moe_token_dispatcher_type='allgather',
        )
    with pytest.raises(ValueError, match='moe_router_topk_limited_devices is deprecated'):
        make(num_moe_experts=4, moe_router_group_topk=1, moe_router_topk_limited_devices=2)
    with pytest.raises(ValueError, match='moe_router_num_groups must be specified'):
        make(num_moe_experts=4, moe_router_group_topk=1)
    with pytest.raises(AssertionError, match='should be divisible by'):
        make(num_moe_experts=4, moe_router_group_topk=1, moe_router_num_groups=3)
    with pytest.raises(AssertionError, match='should be smaller than'):
        make(num_moe_experts=4, moe_router_group_topk=4, moe_router_num_groups=2)
    cfg = make(
        num_moe_experts=4,
        moe_router_topk_limited_devices=None,
        moe_router_group_topk=1,
        moe_router_num_groups=2,
    )
    assert cfg.moe_router_group_topk == 1
    assert cfg.moe_router_num_groups == 2


def test_cuda_graph_scope_normalization_and_deprecation():
    assert make().cuda_graph_scope == []
    cfg_scope = make(cuda_graph_scope=CudaGraphScope.attn)
    assert cfg_scope.cuda_graph_scope == []
    cfg_scope2 = make(cuda_graph_scope='attn,mlp')
    assert cfg_scope2.cuda_graph_scope == []
    assert make(cuda_graph_scope='full').cuda_graph_scope == []
    with pytest.raises(AssertionError, match='full scope cannot be used'):
        make(cuda_graph_scope='full,attn')
    with pytest.raises(AssertionError, match='cuda_graph_modules values must be strings'):
        make(cuda_graph_scope=12)
    with pytest.warns(UserWarning, match='enable_cuda_graph is deprecated'):
        with pytest.raises(AssertionError, match='Do not use enable_cuda_graph'):
            make(enable_cuda_graph=True)
    with pytest.warns(UserWarning, match='external_cuda_graph is deprecated'):
        with pytest.raises(AssertionError, match='Do not use enable_cuda_graph'):
            make(external_cuda_graph=True)
    with pytest.raises(ValueError, match='CUDA graphs not supported'):
        make(cuda_graph_impl='local', cpu_offloading=True)
    local = make(
        cuda_graph_impl='local',
        num_moe_experts=4,
        moe_layer_freq=2,
        moe_pad_expert_input_to_capacity=True,
        moe_expert_capacity_factor=1.0,
    )
    assert local.cuda_graph_impl == 'local'
    assert local.cuda_graph_scope == []
    te_cfg = make(cuda_graph_impl='transformer_engine')
    assert te_cfg.cuda_graph_impl == 'transformer_engine'
    with pytest.raises(AssertionError, match='full recompute is only supported'):
        make(
            cuda_graph_impl='local',
            recompute_granularity='full',
            recompute_method='uniform',
            recompute_num_layers=1,
        )


def test_overlap_moe_and_delay_wgrad_validation():
    with pytest.raises(AssertionError, match='expert model parallelism'):
        make(overlap_moe_expert_parallel_comm=True, bf16=True, num_moe_experts=4)
    with pytest.raises(AssertionError, match='only supported with bf16 or fp16'):
        make(
            overlap_moe_expert_parallel_comm=True,
            expert_model_parallel_size=2,
            moe_token_dispatcher_type='alltoall',
            num_moe_experts=4,
        )
    valid = make(
        overlap_moe_expert_parallel_comm=True,
        expert_model_parallel_size=2,
        moe_token_dispatcher_type='alltoall',
        bf16=True,
        num_moe_experts=4,
        delay_wgrad_compute=True,
    )
    assert valid.overlap_moe_expert_parallel_comm is True
    with pytest.raises(AssertionError, match='overlap_moe_expert_parallel_comm must be enabled'):
        make(delay_wgrad_compute=True)


def test_context_parallel_and_no_rope_freq():
    with pytest.raises(AssertionError, match='Length of cp_comm_type'):
        make(context_parallel_size=2, cp_comm_type=['p2p'])
    assert make(context_parallel_size=2, cp_comm_type='p2p').context_parallel_size == 2
    config = make(num_layers=4, no_rope_freq=2)
    assert config.no_rope_freq == [0, 1, 0, 1]
    config2 = make(num_layers=4, no_rope_freq=[1, 0, 1, 0])
    assert config2.no_rope_freq == [1, 0, 1, 0]
    with pytest.raises(AssertionError, match='no_rope_freq=3 should be'):
        make(num_layers=4, no_rope_freq=3)
    with pytest.raises(AssertionError, match='Length of no_rope list'):
        make(num_layers=4, no_rope_freq=[1, 0])
    with pytest.raises(AssertionError, match='flash_decode cannot be used'):
        make(no_rope_freq=2, flash_decode=True)


def test_inference_optimized_and_dsa_validation():
    with pytest.raises(AssertionError, match='Batch invariant mode only supports'):
        make(batch_invariant_mode=True, attention_backend=AttnBackend.auto)
    with pytest.raises(AssertionError, match='inference_fuse_tp_communication'):
        make(inference_fuse_tp_communication=True)
    with pytest.raises(AssertionError, match='inference_disable_triton_nvls_kernels'):
        make(inference_disable_triton_nvls_kernels=True)
    with pytest.raises(AssertionError, match='DSAttention context parallelism'):
        make(experimental_attention_variant='dsa', context_parallel_size=2)
    dsa = make(experimental_attention_variant='dsa', apply_rope_fusion=True)
    assert dsa.apply_rope_fusion is False


def test_dsa_and_gated_delta_net_validation():
    config = make(experimental_attention_variant='dsa')
    assert config.experimental_attention_variant == 'dsa'
    with pytest.raises(AssertionError, match='linear_attention_freq must be set'):
        make(experimental_attention_variant='gated_delta_net')
    with pytest.raises(AssertionError, match='context parallel'):
        make(
            experimental_attention_variant='gated_delta_net',
            context_parallel_size=2,
            linear_attention_freq=1,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=2,
            linear_value_head_dim=2,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
        )


def test_dsv4_hybrid_validation():
    with pytest.raises(AssertionError, match='DSv4 Hybrid requires multi_latent_attention'):
        make(experimental_attention_variant='dsv4_hybrid', csa_compress_ratios=[0] * 4)
    with pytest.raises(AssertionError, match='csa_compress_ratios must be set'):
        make(experimental_attention_variant='dsv4_hybrid', multi_latent_attention=True)
    with pytest.raises(AssertionError, match='csa_compress_ratios length'):
        make(
            experimental_attention_variant='dsv4_hybrid',
            multi_latent_attention=True,
            csa_compress_ratios=[0],
        )
    with pytest.raises(AssertionError, match='must be 0, 4, or 128'):
        make(
            experimental_attention_variant='dsv4_hybrid',
            multi_latent_attention=True,
            csa_compress_ratios=[1, 0, 0, 0],
        )
    with pytest.raises(AssertionError, match='only supports TP size 1'):
        make(
            experimental_attention_variant='dsv4_hybrid',
            multi_latent_attention=True,
            csa_compress_ratios=[0, 0, 0, 0],
            tensor_model_parallel_size=2,
            num_attention_heads=8,
        )
    with pytest.raises(AssertionError, match='QK clipping is not supported'):
        make(
            experimental_attention_variant='dsv4_hybrid',
            multi_latent_attention=True,
            csa_compress_ratios=[0, 0, 0, 0],
            qk_clip=True,
        )


def test_fp8_fp4_validation_paths():
    with pytest.raises(ValueError, match='fp8_param must be used together'):
        make(fp8_param=True)
    with pytest.raises(ValueError, match='fp4_param must be used together'):
        make(fp4_param=True)
    with pytest.raises(ValueError, match='fp4 and fp8 cannot be used simultaneously'):
        make(fp4=True, fp8='e4m3')
    with pytest.raises(ValueError, match='fp8_quantizer_factory must be provided'):
        make(fp8='e4m3', fp8_recipe=Fp8Recipe.custom)
    with pytest.raises(ValueError, match='fp4_quantizer_factory must be provided'):
        make(fp4=True, fp4_recipe=Fp4Recipe.custom)
    config = make(fp8='e4m3', fp8_recipe=Fp8Recipe.delayed, fp8_param=True, num_moe_experts=4)
    assert config.fp8_param is True


def test_moe_and_hash_and_expert_bias_branches():
    with pytest.raises(AssertionError, match='Bias in Moe is only supported when ETP==1'):
        make(num_moe_experts=4, add_bias_linear=True, expert_tensor_parallel_size=2)
    with pytest.raises(ValueError, match='Expert bias for aux-loss-free routing'):
        make(
            num_moe_experts=4,
            moe_router_enable_expert_bias=True,
            moe_router_score_function='softmax',
        )
    config = make(
        num_moe_experts=4,
        moe_router_enable_expert_bias=True,
        moe_router_score_function='sigmoid',
        moe_n_hash_layers=1,
        actual_vocab_size=128,
    )
    assert config.moe_n_hash_layers == 1
    assert config.moe_router_score_function == 'sigmoid'
    with pytest.raises(AssertionError, match='actual_vocab_size must be set'):
        make(num_moe_experts=4, moe_n_hash_layers=1)


def test_delay_wgrad_and_ep_overlap_early_release_asserts():
    valid = make(
        overlap_moe_expert_parallel_comm=True,
        expert_model_parallel_size=2,
        moe_token_dispatcher_type='alltoall',
        bf16=True,
        num_moe_experts=4,
        ep_overlap_early_attn_memory_release=True,
    )
    assert valid.ep_overlap_early_attn_memory_release is True
    with pytest.raises(AssertionError, match='overlap_moe_expert_parallel_comm must be enabled'):
        make(ep_overlap_early_attn_memory_release=True)


def test_transformer_impl_inference_optimized_asserts():
    valid = make(
        transformer_impl='inference_optimized',
        normalization='RMSNorm',
        layernorm_zero_centered_gamma=False,
        add_bias_linear=False,
        add_qkv_bias=False,
        use_kitchen=False,
    )
    assert valid.transformer_impl == 'inference_optimized'
    with pytest.raises(AssertionError):
        make(transformer_impl='inference_optimized', add_bias_linear=True)
