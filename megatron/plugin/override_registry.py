"""
Centralized override registry for FlagScale plugin system.

All override mappings are declared here using :func:`register`. The plugin
implementation modules are lazily imported only when the corresponding
``@overridable`` function is first called at runtime.

To add a new override, simply add a ``register(...)`` call below.
The ``@override`` decorator on the implementation function is no longer needed.
"""

from megatron.plugin.decorators import register

# =============================================================================
# Optimizer - clip_grads
# =============================================================================
register(
    target="megatron.core.optimizer.clip_grads.get_grad_norm_fp32",
    impl="megatron.plugin.optimizer.clip_grads.get_grad_norm_fp32",
)

# =============================================================================
# Transformer - multi_token_prediction
# =============================================================================
register(
    target="megatron.core.transformer.multi_token_prediction.reduce_loss_in_tracker",
    impl="megatron.plugin.kunlunxin.transformer.multi_token_prediction.reduce_loss_in_tracker",
    vendor="kunlunxin",
)

# =============================================================================
# Transformer - moe.fused_a2a
# =============================================================================
register(
    target="megatron.core.transformer.moe.fused_a2a.get_buffer",
    impl="megatron.plugin.kunlunxin.transformer.moe.fused_a2a.get_buffer",
    vendor="kunlunxin",
)
register(
    target="megatron.core.transformer.moe.fused_a2a.FusedDispatch",
    impl="megatron.plugin.kunlunxin.transformer.moe.fused_a2a.FusedDispatchKunlunxin",
    vendor="kunlunxin",
)
register(
    target="megatron.core.transformer.moe.fused_a2a.FusedCombine",
    impl="megatron.plugin.kunlunxin.transformer.moe.fused_a2a.FusedCombineKunlunxin",
    vendor="kunlunxin",
)
register(
    target="megatron.core.transformer.moe.fused_a2a.fused_dispatch",
    impl="megatron.plugin.kunlunxin.transformer.moe.fused_a2a.fused_dispatch",
    vendor="kunlunxin",
)
register(
    target="megatron.core.transformer.moe.fused_a2a.fused_combine",
    impl="megatron.plugin.kunlunxin.transformer.moe.fused_a2a.fused_combine",
    vendor="kunlunxin",
)

# =============================================================================
# Transformer - fusions.fused_bias_swiglu
# =============================================================================
register(
    target="megatron.core.fusions.fused_bias_swiglu.swiglu",
    impl="megatron.plugin.Ascend.fusions.fused_bias_swiglu.swiglu",
    vendor="npu",
)
register(
    target="megatron.core.fusions.fused_bias_swiglu.swiglu_back",
    impl="megatron.plugin.Ascend.fusions.fused_bias_swiglu.swiglu_back",
    vendor="npu",
)
register(
    target="megatron.core.fusions.fused_bias_swiglu.weighted_swiglu",
    impl="megatron.plugin.Ascend.fusions.fused_bias_swiglu.weighted_swiglu",
    vendor="npu",
)
register(
    target="megatron.core.fusions.fused_bias_swiglu.weighted_swiglu_back",
    impl="megatron.plugin.Ascend.fusions.fused_bias_swiglu.weighted_swiglu_back",
    vendor="npu",
)
register(
    target="megatron.core.fusions.fused_bias_swiglu.swiglu",
    impl="megatron.plugin.kunlunxin.fusions.fused_bias_swiglu.swiglu",
    vendor="kunlunxin",
)
register(
    target="megatron.core.fusions.fused_bias_swiglu.bias_swiglu_impl",
    impl="megatron.plugin.Ascend.fusions.fused_bias_swiglu.bias_swiglu_impl",
    vendor="npu",
)
register(
    target="megatron.core.fusions.fused_bias_swiglu.weighted_bias_swiglu_impl",
    impl="megatron.plugin.Ascend.fusions.fused_bias_swiglu.weighted_bias_swiglu_impl",
    vendor="npu",
)
register(
    target="megatron.core.fusions.fused_bias_swiglu.bias_swiglu_impl",
    impl="megatron.plugin.kunlunxin.fusions.fused_bias_swiglu.bias_swiglu_impl",
    vendor="kunlunxin",
)
register(
    target="megatron.core.fusions.fused_bias_swiglu.weighted_bias_swiglu_impl",
    impl="megatron.plugin.kunlunxin.fusions.fused_bias_swiglu.weighted_bias_swiglu_impl",
    vendor="kunlunxin",
)

# =============================================================================
# Transformer - embeddings.rope_utils
# =============================================================================
register(
    target="megatron.core.models.common.embeddings.rope_utils._apply_rotary_pos_emb_bshd",
    impl="megatron.plugin.kunlunxin.models.common.embeddings.rope_utils._apply_rotary_pos_emb_bshd",
    vendor="kunlunxin",
)

# =============================================================================
# Tensor parallel - layers
# =============================================================================
register(
    target="megatron.core.tensor_parallel.layers.LinearWithGradAccumulationAndAsyncCommunication",
    impl="megatron.plugin.kunlunxin.tensor_parallel.layers.LinearWithGradAccumulationAndAsyncCommunicationKunlunxin",
    vendor="kunlunxin",
)
register(
    target="megatron.core.tensor_parallel.layers.ColumnParallelLinear.forward",
    impl="megatron.plugin.kunlunxin.tensor_parallel.layers.column_parallel_linear_forward",
    vendor="kunlunxin",
)

# =============================================================================
# Tensor parallel - random
# =============================================================================
register(
    target="megatron.core.tensor_parallel.random.CudaRNGStatesTracker",
    impl="megatron.plugin.kunlunxin.tensor_parallel.random.CudaRNGStatesTrackerKunlunxin",
    vendor="kunlunxin",
)

# =============================================================================
# Transformer Engine - TEGroupedLinear
# =============================================================================
register(
    target="megatron.core.extensions.transformer_engine.TEGroupedLinear._sharded_state_dict_grouped",
    impl="megatron.plugin.kunlunxin.extensions.transformer_engine._sharded_state_dict_grouped",
    vendor="kunlunxin",
)

# =============================================================================
# Dist checkpointing - filesystem_async
# =============================================================================
register(
    target="megatron.core.dist_checkpointing.strategies.filesystem_async.FileSystemWriterAsync.prepare_write_data",
    impl="megatron.plugin.kunlunxin.dist_checkpointing.strategies.filesystem_async.prepare_write_data",
    vendor="kunlunxin",
)
register(
    target="megatron.core.dist_checkpointing.strategies.filesystem_async.preload_tensors",
    impl="megatron.plugin.kunlunxin.dist_checkpointing.strategies.filesystem_async.preload_tensors_kunlunxin",
    vendor="kunlunxin",
)
register(
    target="megatron.core.dist_checkpointing.strategies.filesystem_async.write_preloaded_data",
    impl="megatron.plugin.kunlunxin.dist_checkpointing.strategies.filesystem_async.write_preloaded_data",
    vendor="kunlunxin",
)

register(
    target="megatron.core.tensor_parallel.mappings.all_gather_last_dim_from_tensor_parallel_region",
    impl="megatron.plugin.Ascend.tensor_parallel.mappings.all_gather_last_dim_from_tensor_parallel_region",
    vendor="npu",
)

register(
    target="megatron.core.tensor_parallel.random._set_cuda_rng_state",
    impl="megatron.plugin.Ascend.tensor_parallel.random._set_cuda_rng_state",
    vendor="npu",
)

register(
    target="megatron.core.distributed.param_and_grad_buffer._ParamAndGradBucketGroup._gather_param_buckets",
    impl="megatron.plugin.Ascend.distributed.param_and_grad_buffer._gather_param_buckets",
    vendor="npu",
)

register(
    target="megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer.gradient_reduce_preprocessing",
    impl="megatron.plugin.Ascend.distributed.fsdp.param_and_grad_buffer.gradient_reduce_preprocessing",
    vendor="npu",
)

register(
    target="megatron.core.fusions.fused_softmax.ScaledUpperTriangMaskedSoftmax",
    impl="megatron.plugin.Ascend.fusions.fused_softmax.ScaledUpperTriangMaskedSoftmax",
    vendor="npu",
)

register(
    target="megatron.core.fusions.fused_softmax.ScaledMaskedSoftmax",
    impl="megatron.plugin.Ascend.fusions.fused_softmax.ScaledMaskedSoftmax",
    vendor="npu",
)

register(
    target="megatron.core.fusions.fused_softmax.ScaledSoftmax",
    impl="megatron.plugin.Ascend.fusions.fused_softmax.ScaledSoftmax",
    vendor="npu",
)

register(
    target="megatron.core.fusions.fused_softmax.FusedScaleMaskSoftmax.is_kernel_available",
    impl="megatron.plugin.Ascend.fusions.fused_softmax.is_kernel_available",
    vendor="npu",
)

register(
    target="megatron.core.fp8_utils.get_fp8_recipe",
    impl="megatron.plugin.Ascend.fp8_utils.get_fp8_recipe",
    vendor="npu",
)

register(
    target="megatron.core.transformer.transformer_config.TransformerConfig",
    impl="megatron.plugin.Ascend.transformer.transformer_config.NPUTransformerConfig",
    vendor="npu",
)

register(
    target="megatron.core.transformer.attention.Attention._apply_output_gate",
    impl="megatron.plugin.Ascend.transformer.attention.apply_output_gate",
    vendor="npu",
)

# =============================================================================
# SSM - gated_delta_net (FLA kernels)
# =============================================================================
register(
    target="megatron.core.ssm.gated_delta_net.GatedDeltaNet._apply_gated_norm",
    impl="megatron.plugin.Ascend.ssm.gated_norm.apply_gated_norm",
    vendor="npu",
)

register(
    target="megatron.core.ssm.gated_delta_net.GatedDeltaNet._normalize_qk",
    impl="megatron.plugin.Ascend.ssm.chunk_gated_delta_rule.normalize_qk",
    vendor="npu",
)

register(
    target="megatron.core.ssm.gated_delta_net.GatedDeltaNet._gated_delta_rule",
    impl="megatron.plugin.Ascend.ssm.chunk_gated_delta_rule.gated_delta_rule",
    vendor="npu",
)

register(
    target="megatron.core.ssm.gated_delta_net.GatedDeltaNet._causal_conv1d",
    impl="megatron.plugin.Ascend.ssm.causal_conv1d.gated_delta_net_conv1d",
    vendor="npu",
)


# MUSA compatibility overrides follow the same lazy registration as Ascend.
register(
    target="megatron.core.transformer.moe.moe_utils.permute",
    impl="megatron.plugin.mthreads.transformer.moe.moe_utils.permute",
    vendor="musa",
)

register(
    target="megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor.uneven_dtensor_to_full_tensor",
    impl="megatron.plugin.mthreads.distributed.fsdp.uneven_dtensor.uneven_dtensor_to_full_tensor",
    vendor="musa",
)

register(
    target="megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer.gradient_reduce_preprocessing",
    impl="megatron.plugin.mthreads.distributed.fsdp.param_and_grad_buffer.gradient_reduce_preprocessing",
    vendor="musa",
)

# Shared FSDP optimizer compatibility and MetaX graph stream policy.
register(
    target="megatron.core.distributed.fsdp.src.megatron_fsdp.fully_shard._configure_optimizer_for_dtensor_meshes",
    impl="megatron.plugin.distributed.fsdp.fully_shard._configure_optimizer_for_dtensor_meshes",
)

register(
    target="megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer._get_communication_stream",
    impl="megatron.plugin.metax.distributed.fsdp.param_and_grad_buffer._get_communication_stream",
    vendor="metax",
)


# Ascend output projection and vocabulary-parallel cross entropy.
register(
    target="megatron.core.tensor_parallel.layers.ColumnParallelLinear.forward",
    impl="megatron.plugin.Ascend.fusions.linear_cross_entropy.column_parallel_linear_forward",
    vendor="npu",
)

register(
    target="megatron.core.models.common.language_module.language_module.LanguageModule.compute_output_loss",
    impl="megatron.plugin.Ascend.fusions.linear_cross_entropy.compute_output_loss",
    vendor="npu",
)

# Ascend grouped expert parameters and GEMM execution.
register(
    target="megatron.core.extensions.transformer_engine.TEGroupedLinear._set_parallel_attributes",
    impl="megatron.plugin.Ascend.grouped_linear.set_parallel_attributes",
    vendor="npu",
)
register(
    target="megatron.core.transformer.transformer_config._supports_dense_grouped_weight",
    impl="megatron.plugin.Ascend.grouped_linear.supports_dense",
    vendor="npu",
)
register(
    target="megatron.core.extensions.transformer_engine.TEGroupedLinear.make_grouped_weights",
    impl="megatron.plugin.Ascend.grouped_linear.make_grouped_weights",
    vendor="npu",
)
register(
    target="megatron.core.extensions.transformer_engine.TEGroupedLinear._get_weight_tensors",
    impl="megatron.plugin.Ascend.grouped_linear.get_weight_tensors",
    vendor="npu",
)
register(
    target="megatron.core.extensions.transformer_engine.TEGroupedLinear._forward_grouped_linear",
    impl="megatron.plugin.Ascend.grouped_linear.forward_grouped_linear",
    vendor="npu",
)
register(
    target="megatron.core.extensions.transformer_engine.TEGroupedLinear._sharded_state_dict_grouped",
    impl="megatron.plugin.Ascend.grouped_linear.sharded_state_dict_grouped",
    vendor="npu",
)

register(
    target="megatron.core.transformer.experimental_attention_variant.dsa.rotate_activation",
    impl="megatron.plugin.Ascend.transformer.experimental_attention_variant.dsa.rotate_activation",
    vendor="npu",
)


register(
    target="megatron.core.transformer.experimental_attention_variant.csa_utils.cp_utils.get_packed_csa_backend",
    impl="megatron.plugin.Ascend.transformer.experimental_attention_variant.csa.get_packed_csa_backend",
    vendor="npu",
)


register(
    target="megatron.core.transformer.experimental_attention_variant.csa_utils.cp_utils.apply_dsv4_rope",
    impl="megatron.plugin.Ascend.transformer.experimental_attention_variant.csa.apply_dsv4_rope",
    vendor="npu",
)


# Ascend expert-parallel communication/computation fusion.
register(
    target="megatron.core.transformer.moe.moe_layer.MoELayer.compute_experts",
    impl="megatron.plugin.Ascend.transformer.moe.fused_experts.compute_experts",
    vendor="npu",
)
register(
    target="megatron.core.transformer.moe.token_dispatcher.MoEAlltoAllTokenDispatcher._gather_tokens_per_expert",
    impl="megatron.plugin.Ascend.transformer.moe.fused_experts.gather_tokens_per_expert",
    vendor="npu",
)

register(
    target="megatron.core.transformer.moe.moe_layer.MoELayer.preprocess",
    impl="megatron.plugin.Ascend.transformer.moe.fused_experts.preprocess",
    vendor="npu",
)
register(
    target="megatron.core.transformer.moe.token_dispatcher.MoEAlltoAllTokenDispatcher.dispatch_preprocess",
    impl="megatron.plugin.Ascend.transformer.moe.fused_experts.dispatch_preprocess",
    vendor="npu",
)

# Ascend chunked optimizer state staging.
register(
    target="megatron.core.optimizer.distrib_optimizer.DistributedOptimizer._configure_optimizer_state_offload",
    impl="megatron.plugin.Ascend.optimizer.chunked_optimizer_state_offload.configure_optimizer_state_offload",
    vendor="npu",
)
register(
    target="megatron.core.optimizer.optimizer.MixedPrecisionOptimizer._step_inner_optimizer",
    impl="megatron.plugin.Ascend.optimizer.chunked_optimizer_state_offload.step_inner_optimizer",
    vendor="npu",
)
register(
    target="megatron.training.arguments._validate_optimizer_state_offload_args",
    impl="megatron.plugin.Ascend.optimizer.chunked_optimizer_state_offload.validate_optimizer_state_offload_args",
    vendor="npu",
)
