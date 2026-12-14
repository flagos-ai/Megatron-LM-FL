# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import warnings
from copy import deepcopy
from enum import Enum
from functools import wraps
from typing import Optional

import torch
import torch.nn.functional as F

from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fusions.fused_bias_geglu import bias_geglu_impl
from megatron.core.fusions.fused_bias_gelu import bias_gelu_impl
from megatron.core.fusions.fused_bias_swiglu import bias_swiglu_impl
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.moe.moe_utils import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import (
    is_te_min_version,
    is_torch_min_version,
    make_sharded_tensor_for_checkpoint,
)

######## FlagScale Begin ########
from megatron.plugin.platform import get_platform

cur_platform = get_platform()
######## FlagScale End ########

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import TELinear, set_save_original_input
else:
    TELinear, set_save_original_input = None, None


class SharedExpertState(Enum):
    """State machine states for SharedExpertMLP overlapped forward pass."""

    IDLE = 0
    PRE_FORWARD_COMM_DONE = 1
    FC1_FORWARD_DONE = 2
    FC2_FORWARD_DONE = 3
    POST_FORWARD_COMM_DONE = 4


def overlap_state_check(required_state: "SharedExpertState", next_state: "SharedExpertState"):
    """
    Decorator to validate overlap state and cached variables before method execution,
    and update state after method execution.

    Args:
        required_state: The expected SharedExpertState before this method runs.
        next_state: The SharedExpertState to transition to after method execution.
    """

    def decorator(method):
        @wraps(method)
        def wrapper(self, *args, **kwargs):
            # Check overlap is enabled
            assert (
                self.config.moe_shared_expert_overlap
            ), f"{method.__name__} requires --moe-shared-expert-overlap to be set"
            # Check state machine
            assert self._overlap_state == required_state, (
                f"{method.__name__} must be called from {required_state.name} state, "
                f"but current state is {self._overlap_state.name}"
            )
            # Execute method
            result = method(self, *args, **kwargs)
            # Update state after method execution
            self._overlap_state = next_state
            return result

        return wrapper

    return decorator


class _BackwardStreamWait(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, stream):
        """forward"""
        ctx.stream = stream
        return input

    @staticmethod
    def backward(ctx, grad_output):
        """backward with stream wait"""
        ctx.stream.wait_stream(torch.cuda.current_stream())
        return grad_output, None


class _SequenceLocalLinear(torch.autograd.Function):
    """Compute on local tokens while retaining TP parameter and optimizer shards."""

    @staticmethod
    def forward(ctx, x, weight, group, column_parallel, gated):
        """Gather TP weight shards and apply the full projection to local tokens."""
        # FC2 is partitioned along its input dimension. Transpose it so that
        # both collectives concatenate along the leading dimension.
        shard = weight if column_parallel else weight.t()
        full = shard.new_empty((group.size() * shard.size(0), shard.size(1)))
        torch.distributed.all_gather_into_tensor(full, shard.contiguous(), group=group)
        if not column_parallel:
            full = full.t()
        elif gated:
            # [rank, gate/up, rows, hidden] -> [gate/up, rank, rows, hidden]
            full = full.view(group.size(), 2, -1, weight.size(1)).transpose(0, 1).reshape_as(full)

        ctx.save_for_backward(x, full)
        ctx.group = group
        ctx.column_parallel = column_parallel
        ctx.gated = gated
        # Saved-tensor hooks may return a new Tensor without the DDP attributes.
        # The post-accumulate hook must see the flag on the original parameter.
        ctx.ddp_weight = weight if hasattr(weight, 'grad_added_to_main_grad') else None
        return F.linear(x, full)

    @staticmethod
    def backward(ctx, grad_output):
        """Compute local input gradients and reduce-scatter weight gradients across TP."""
        x, full = ctx.saved_tensors
        grad_input = grad_output.matmul(full) if ctx.needs_input_grad[0] else None
        if not ctx.needs_input_grad[1]:
            return grad_input, None, None, None, None

        # Accumulate dW in FP32 before summing contributions from the TP ranks.
        dy = grad_output.reshape(-1, grad_output.size(-1))
        x = x.reshape(-1, x.size(-1))
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and is_torch_min_version("2.9"):
            grad = torch.mm(dy.t(), x, out_dtype=torch.float32)
        else:
            grad = torch.mm(dy.float().t(), x.float())

        size = ctx.group.size()
        if not ctx.column_parallel:
            grad = grad.t().contiguous()
        elif ctx.gated:
            grad = grad.view(2, size, -1, grad.size(1)).transpose(0, 1).reshape_as(grad)
        shard = grad.new_empty((grad.size(0) // size, grad.size(1)))
        torch.distributed.reduce_scatter_tensor(shard, grad, group=ctx.group)
        if not ctx.column_parallel:
            shard = shard.t()

        weight = ctx.ddp_weight
        if weight is None:
            grad_weight = shard.to(full.dtype)
        else:
            weight.main_grad.add_(shard)
            weight.grad_added_to_main_grad = True
            # Keep DDP's overlap_grad_reduce hook on the autograd thread. It
            # adds the returned gradient only for parameters with zero_out_wgrad.
            if getattr(weight, 'zero_out_wgrad', False):
                grad_weight = torch.zeros_like(weight)
            else:
                grad_weight = torch.empty_like(weight)
        return grad_input, grad_weight, None, None, None


class SharedExpertMLP(MLP):
    """
    MLP layer for Shared Experts.
    """

    # This stream is used when '--moe-shared-expert-overlap' is set.
    # The shared experts are scheduled into this stream to be overlapped with the dispatcher.
    stream = None

    def __init__(
        self,
        config: TransformerConfig,
        submodules: MLPSubmodules,
        gate: bool,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: str | None = None,
    ):
        """
        Args:
            name (str | None): module instance name passed top-down from its paranet module
        """
        config = deepcopy(config)
        assert config.add_bias_linear == False, "bias is not supported in the shared experts, "
        "please set '--disable-bias-linear' instead."

        config.ffn_hidden_size = config.moe_shared_expert_intermediate_size
        # TODO(Hepteract): pass pg_collection to MLP after refactoring MLP
        super().__init__(config=config, submodules=submodules, tp_group=pg_collection.tp, name=name)

        self.use_shared_expert_gate = gate
        if self.use_shared_expert_gate:
            # TODO: Add support for GPU initialization, which requires updating the golden values.
            self.gate_weight = torch.nn.Parameter(torch.empty((1, self.config.hidden_size)))
            if config.perform_initialization:
                config.init_method(self.gate_weight)
            self.gate_weight.data = self.gate_weight.data.to(dtype=config.params_dtype)
            setattr(self.gate_weight, 'sequence_parallel', self.config.sequence_parallel)
        else:
            self.gate_weight = None

        if (
            self.config.fp8
            and self.config.fp8_recipe != 'delayed'
            and is_te_min_version("2.6.0dev0")
        ) or (self.config.fp4 and is_te_min_version("2.7.0.dev0")):
            # For fp8/fp4 training, the output of pre_mlp_layernorm is saved by router, and
            # the shared expert linear_fc1 also saves the quantized tensor of this output.
            # Here we set the linear_fc1 to save the original input tensors to avoid the extra
            # memory usage of the quantized tensor.
            shared_experts_recompute = (
                config.recompute_granularity == 'selective'
                and "shared_experts" in config.recompute_modules
            )
            if not shared_experts_recompute and HAVE_TE and isinstance(self.linear_fc1, TELinear):
                set_save_original_input(self.linear_fc1)

        if self.config.moe_shared_expert_overlap:
            # disable TP related AG/RS communications in the linear module
            for linear in [self.linear_fc1, self.linear_fc2]:
                if hasattr(linear, 'parallel_mode'):
                    # TELinear
                    linear.parallel_mode = None
                    linear.ub_overlap_rs_fprop = False
                    linear.ub_overlap_ag_dgrad = False
                    linear.ub_overlap_ag_fprop = False
                    linear.ub_overlap_rs_dgrad = False
                else:
                    # MCore legacy Linear
                    linear.explicit_expert_comm = True

            # The overlapped version is splitted into some separated functions and is put inside
            # the token dispatcher. These functions should be called in this order and no one can
            # be skipped:
            #     pre_forward_comm(input)
            #     linear_fc1_forward_and_act()
            #     linear_fc2_forward()
            #     post_forward_comm()
            #     output = get_output()
            #
            # We use cached intermediate results to avoid messy arg passing in the dispatcher.
            self.cached_fc1_input = None
            self.cached_fc2_input = None
            self.cached_fc2_output = None
            self.cached_output = None
            self.gate_score = None

            # State machine to ensure correct calling order of overlapped forward methods
            self._overlap_state = SharedExpertState.IDLE

            if self.__class__.stream is None:
                self.__class__.stream = cur_platform.Stream()  # FlagScale Modify
            self.stream = self.__class__.stream

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward function"""
        if self.config.moe_shared_expert_sequence_local:
            intermediate, bias = self._linear(self.linear_fc1, hidden_states, column_parallel=True)
            intermediate = self._activate(intermediate, bias)
            output, _ = self._linear(self.linear_fc2, intermediate, column_parallel=False)
        else:
            output, _ = super().forward(hidden_states)
        if self.use_shared_expert_gate:
            logits = torch.nn.functional.linear(hidden_states, self.gate_weight)
            gate_score = torch.nn.functional.sigmoid(logits)
            output = output * gate_score
        return output

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """Gets sharded state dict."""
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if self.use_shared_expert_gate:
            name = 'gate_weight'
            state_dict = self.state_dict(prefix='', keep_vars=True)
            sub_sd = {
                f'{prefix}{name}': make_sharded_tensor_for_checkpoint(
                    state_dict[name],
                    f'{prefix}{name}',
                    prepend_offsets=sharded_offsets,
                    tp_group=self.tp_group,
                    dp_cp_group=metadata['dp_cp_group'],
                )
            }
            sharded_state_dict.update(sub_sd)
        return sharded_state_dict

    def wait_current_stream(self):
        """Wait for the current stream to complete."""
        self.stream.wait_stream(torch.cuda.current_stream())

    @overlap_state_check(SharedExpertState.IDLE, SharedExpertState.PRE_FORWARD_COMM_DONE)
    def pre_forward_comm(self, input, wait_current_stream=True):
        """
        Gather SP inputs before forward unless the shared expert runs on local tokens.
        This function is used to overlap shared experts with the dispatcher.
        It is only useful when --moe-shared-expert-overlap is set and may be changed.
        """
        if wait_current_stream:
            self.wait_current_stream()
        with cur_platform.stream(self.stream):  # FlagScale Modify
            if self.use_shared_expert_gate:
                logits = torch.nn.functional.linear(input, self.gate_weight)
                self.gate_score = torch.nn.functional.sigmoid(logits)
            if self.config.moe_shared_expert_sequence_local:
                # Give the overlap scheduler its own autograd node without
                # changing the sequence number on the routed expert input.
                self.cached_fc1_input = input.view_as(input)
            elif self.config.sequence_parallel:
                self.cached_fc1_input = gather_from_sequence_parallel_region(
                    input, tensor_parallel_output_grad=True, group=self.tp_group
                )
            else:
                self.cached_fc1_input = copy_to_tensor_model_parallel_region(
                    input, group=self.tp_group
                )
            set_tensor_grad_fn_sequence_sr(self.cached_fc1_input, torch.iinfo(torch.int).max)

    def _linear(self, linear, x, column_parallel):
        if not self.config.moe_shared_expert_sequence_local:
            return apply_module(linear)(x)
        output = _SequenceLocalLinear.apply(
            x, linear.weight, self.tp_group, column_parallel, self.config.gated_linear_unit
        )
        return output, None

    def _activate(self, intermediate_parallel, bias_parallel):
        if self.config.use_te_activation_func:
            if bias_parallel is not None:
                intermediate_parallel = intermediate_parallel + bias_parallel
            intermediate_parallel = self.activation_func(intermediate_parallel)
        elif self.config.bias_activation_fusion:
            if self.activation_func == F.gelu:
                if self.config.gated_linear_unit:
                    intermediate_parallel = bias_geglu_impl(intermediate_parallel, bias_parallel)
                else:
                    assert self.config.add_bias_linear is True
                    intermediate_parallel = bias_gelu_impl(intermediate_parallel, bias_parallel)
            elif self.activation_func == F.silu and self.config.gated_linear_unit:
                intermediate_parallel = bias_swiglu_impl(
                    intermediate_parallel,
                    bias_parallel,
                    self.config.activation_func_fp8_input_store,
                    clamp_value=self.config.activation_func_clamp_value,
                )
            else:
                raise ValueError("Only support fusion of gelu and swiglu")
        else:
            if bias_parallel is not None:
                intermediate_parallel = intermediate_parallel + bias_parallel
            if self.config.gated_linear_unit:

                def glu(x):
                    x_glu, x_linear = torch.chunk(x, 2, dim=-1)
                    if (val := self.config.activation_func_clamp_value) is not None:
                        x_glu = x_glu.clamp(min=None, max=val)
                        x_linear = x_linear.clamp(min=-val, max=val)
                    return self.config.activation_func(x_glu) * (
                        x_linear + self.config.glu_linear_offset
                    )

                intermediate_parallel = glu(intermediate_parallel)
            else:
                intermediate_parallel = self.activation_func(intermediate_parallel)
        return intermediate_parallel

    @overlap_state_check(
        SharedExpertState.PRE_FORWARD_COMM_DONE, SharedExpertState.FC1_FORWARD_DONE
    )
    def linear_fc1_forward_and_act(self, overlapped_comm_output=None):
        """
        Do Linear FC1 and activation function forward.
        This function is used to overlap shared experts with the dispatcher.
        It is only useful when --moe-shared-expert-overlap is set and may be changed.
        """
        with cur_platform.stream(self.stream):  # FlagScale Modify
            intermediate_parallel, bias_parallel = self._linear(
                self.linear_fc1, self.cached_fc1_input, column_parallel=True
            )
            self.cached_fc1_input = None
            intermediate_parallel = self._activate(intermediate_parallel, bias_parallel)
            self.cached_fc2_input = intermediate_parallel
        # Tensor sequence number is used to control the backward order.
        # Decrease the sequence number of the expert output to make the comm launched first
        # in the backward order.
        if overlapped_comm_output is not None and overlapped_comm_output.grad_fn is not None:
            target_sequence_nr = overlapped_comm_output.grad_fn._sequence_nr() - 1
            set_tensor_grad_fn_sequence_sr(intermediate_parallel, target_sequence_nr)
            # Make sure the shared expert fc1 backward is launched after the routed fc1 backward
            self.cached_fc2_input = _BackwardStreamWait.apply(intermediate_parallel, self.stream)

    @overlap_state_check(SharedExpertState.FC1_FORWARD_DONE, SharedExpertState.FC2_FORWARD_DONE)
    def linear_fc2_forward(self, overlapped_comm_output=None):
        """
        Do Linear FC2 forward.
        This function is used to overlap shared experts with the dispatcher.
        It is only useful when --moe-shared-expert-overlap is set and may be changed.
        """
        if overlapped_comm_output is not None:
            set_tensor_grad_fn_sequence_sr(overlapped_comm_output, torch.iinfo(torch.int).max)
        with cur_platform.stream(self.stream):  # FlagScale Modify
            # [s, b, h]
            self.cached_fc2_output, _ = self._linear(
                self.linear_fc2, self.cached_fc2_input, column_parallel=False
            )
            self.cached_fc2_input = None

    @overlap_state_check(
        SharedExpertState.FC2_FORWARD_DONE, SharedExpertState.POST_FORWARD_COMM_DONE
    )
    def post_forward_comm(self):
        """
        Reduce-scatter the output unless the shared expert already owns the local tokens.
        This function is used to overlap shared experts with the dispatcher.
        It is only useful when --moe-shared-expert-overlap is set and may be changed.
        """
        with cur_platform.stream(self.stream):  # FlagScale Modify
            if self.config.moe_shared_expert_sequence_local:
                self.cached_output = self.cached_fc2_output
            elif self.config.sequence_parallel:
                self.cached_output = reduce_scatter_to_sequence_parallel_region(
                    self.cached_fc2_output, group=self.tp_group
                )
            else:
                self.cached_output = reduce_from_tensor_model_parallel_region(
                    self.cached_fc2_output, group=self.tp_group
                )
            self.cached_fc2_output = None
            set_tensor_grad_fn_sequence_sr(self.cached_output, torch.iinfo(torch.int).max)

    @overlap_state_check(SharedExpertState.POST_FORWARD_COMM_DONE, SharedExpertState.IDLE)
    def get_output(self):
        """
        Gets the module forward output.
        This function is used to overlap shared experts with the dispatcher.
        It is only useful when --moe-shared-expert-overlap is set and may be changed.
        """
        with cur_platform.stream(self.stream):  # FlagScale Modify
            if self.use_shared_expert_gate:
                assert self.gate_score is not None
                output = self.cached_output * self.gate_score
                self.gate_score = None
            else:
                output = self.cached_output
            self.cached_output = None
        cur_platform.current_stream().wait_stream(self.stream)  # FlagScale Modify
        return output


def set_tensor_grad_fn_sequence_sr(tensor, value):
    """
    Set sequence_sr for the grad_fn of a tensor to control the backward order.
    For older PyTorch version, do nothing (backward order is not changed).
    The bigger the value is, the earlier the grad_fn is scheduled.
    """
    if is_torch_min_version("2.2.0"):
        if tensor is not None and tensor.grad_fn is not None:
            tensor.grad_fn._set_sequence_nr(value)
    else:
        warnings.warn(
            "WARNING : PyTorch is too old to set sequence_sr and the performance may not "
            "be optimal. Please use PyTorch >= 2.2.0 for better performance."
        )
