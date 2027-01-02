# Copyright (c) 2026, BAAI. All rights reserved.
"""TP layout for GQA when multiple ranks consume one KV head."""

from __future__ import annotations

from dataclasses import replace
from math import gcd

import torch

from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.core.parallel_state import get_gqa_kv_group
from megatron.core.tensor_parallel.mappings import all_gather_last_dim_from_tensor_parallel_region
from megatron.core.transformer.utils import cat_with_oom_fallback
from megatron.plugin.platform import get_platform


def _packed_state_dict(module, state_dict, prefix, local_metadata):
    # Ordinary torch checkpoints are rank-local. Never communicate during state_dict(),
    # which a caller may invoke on only one rank. Avoid mislabelling the packed rows.
    for name in ('weight', 'bias'):
        key = f'{prefix}linear_qkv.{name}'
        if key in state_dict:
            state_dict[f'{prefix}linear_qkv.kv_only_{name}'] = state_dict.pop(key)


class GQAKVLayout:
    """Keep local Q (and gate) rows together with a stripe of the shared KV head.

    The projection remains a standard TP linear, including the TE layernorm-linear
    and its fused weight gradient. Only initialization and conversion between torch
    layouts require all ranks in the subgroup to participate. Distributed checkpoints
    map the packed local rows directly to canonical global offsets without collectives.
    """

    def __init__(
        self, group: torch.distributed.ProcessGroup, local_heads: int, head_dim: int, gated: bool
    ) -> None:
        self.group = group
        self.local_heads = local_heads
        self.head_dim = head_dim
        self.gated = gated
        q_rows = local_heads * head_dim
        kv_rows = 2 * head_dim // group.size()
        self.sizes = (q_rows, q_rows, kv_rows) if gated else (q_rows, kv_rows)
        # Canonical rows within one KV group: [all Q, (all gates), K, V].
        self.starts = tuple(
            sum(self.sizes[:i]) * group.size() + group.rank() * size
            for i, size in enumerate(self.sizes)
        )

    @classmethod
    def _from_attention(cls, attention: torch.nn.Module) -> GQAKVLayout:
        return cls(
            get_gqa_kv_group(attention.tp_group, attention.config.num_query_groups),
            attention.config.num_attention_heads // attention.world_size,
            attention.hidden_size_per_attention_head,
            attention.config.attention_output_gate,
        )

    def _gather_rows(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.size(0) != sum(self.sizes):
            raise ValueError(f"Unexpected QKV shard shape {tensor.shape} for {self.sizes}")
        source = tensor.contiguous()
        if source.is_cpu and torch.distributed.get_backend(self.group) != 'gloo':
            source = source.to(get_platform().current_device())
        rows = source.new_empty((source.size(0) * self.group.size(), *source.shape[1:]))
        torch.distributed.all_gather_into_tensor(rows, source, group=self.group)
        return rows

    @torch.no_grad()
    def _pack(self, tensor: torch.Tensor) -> torch.Tensor:
        rows = self._gather_rows(tensor)
        return torch.cat(
            [rows.narrow(0, start, size) for start, size in zip(self.starts, self.sizes)]
        ).to(tensor.device)

    @torch.no_grad()
    def _unpack(self, tensor: torch.Tensor) -> torch.Tensor:
        rows = self._gather_rows(tensor).unflatten(0, (self.group.size(), -1))
        # Restore [all Q, (all gates), K, V] before taking the canonical TP slice.
        canonical = torch.cat([part.flatten(0, 1) for part in rows.split(self.sizes, dim=1)])
        return canonical.chunk(self.group.size())[self.group.rank()].clone().to(tensor.device)

    @classmethod
    @torch.no_grad()
    def configure(cls, attention: torch.nn.Module) -> GQAKVLayout | None:
        """Install load support and pack initialized parameters only when enabled."""
        attention.register_load_state_dict_pre_hook(cls._load_state_dict)
        if not attention.config.gqa_kv_only:
            return None
        layout = cls._from_attention(attention)
        linear = attention.linear_qkv
        if attention.config.perform_initialization:
            for parameter in (linear.weight, getattr(linear, 'bias', None)):
                if parameter is not None and not parameter.is_meta and parameter.numel():
                    parameter.copy_(layout._pack(parameter))
        attention.register_state_dict_post_hook(_packed_state_dict)
        return layout

    @staticmethod
    def _load_state_dict(module, state_dict, prefix, *args):
        layout = module._gqa_kv_layout
        for name in ('weight', 'bias'):
            key = f'{prefix}linear_qkv.{name}'
            packed_key = f'{prefix}linear_qkv.kv_only_{name}'
            if packed_key in state_dict:
                if key in state_dict:
                    raise ValueError(f"Found both canonical and packed weights for {key}")
                tensor = state_dict.pop(packed_key)
                if layout is None:
                    # Only a legacy packed torch checkpoint needs this collective.
                    tensor = GQAKVLayout._from_attention(module)._unpack(tensor)
                state_dict[key] = tensor
            elif layout is not None and key in state_dict:
                # Loading ordinary TP-sharded weights requires all ranks, as at init.
                state_dict[key] = layout._pack(state_dict[key])

    def split(self, mixed: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Gather only the KV stripe. The adjoint reduce-scatters its summed gradient."""
        query, *gate, kv = mixed.split(self.sizes, dim=-1)
        kv = all_gather_last_dim_from_tensor_parallel_region(kv.contiguous(), group=self.group)
        key, value = kv.split(self.head_dim, dim=-1)
        heads = (self.local_heads, self.head_dim)
        result = (query.unflatten(-1, heads), key.unsqueeze(-2), value.unsqueeze(-2))
        return (*result, gate[0].unflatten(-1, heads)) if self.gated else result

    def adapt_sharded_state_dict(self, state_dict: dict, prefix: str) -> None:
        """Use the canonical DCP key, including when the factory is reused for Adam states."""
        for name in ('weight', 'bias'):
            key = f'{prefix}linear_qkv.{name}'
            if key in state_dict:
                # Only the in-memory dictionary key changes, so load_state_dict knows
                # that the factory has already assembled this rank's packed tensor.
                state_dict[f'{prefix}linear_qkv.kv_only_{name}'] = self._factory(
                    state_dict.pop(key)
                )

    def _factory(self, original: ShardedTensor) -> ShardedTensorFactory:
        # The checkpoint planner expects a regular grid for all shards of one key.
        # E.g. 1024 Q + 1024 gate + 128 KV becomes 17 equal 128-row shards.
        meta = original.without_data()
        if meta.local_shape[0] != sum(self.sizes):
            raise ValueError("gqa_kv_only requires an entire TP shard for distributed checkpoints")
        axis = meta.prepend_axis_num
        rows = gcd(*self.sizes)
        group_start = meta.global_offset[axis] - self.group.rank() * sum(self.sizes)
        offsets = [
            group_start + start + offset
            for start, size in zip(self.starts, self.sizes)
            for offset in range(0, size, rows)
        ]
        fragments = list(meta.axis_fragmentations)
        fragments[axis] = meta.global_shape[axis] // rows

        @torch.no_grad()
        def build(key, tensor, replica_id, flattened_range):
            if flattened_range is not None or tuple(tensor.shape) != meta.local_shape:
                raise ValueError(
                    "Flattened GQA optimizer shards require fully_reshardable checkpoints"
                )
            chunks = []
            for start, chunk in zip(offsets, tensor.split(rows, dim=0)):
                offset = list(meta.global_offset)
                offset[axis] = start
                chunks.append(
                    replace(
                        meta,
                        key=key,
                        data=chunk,
                        dtype=chunk.dtype,
                        replica_id=replica_id,
                        local_shape=tuple(chunk.shape),
                        global_offset=tuple(offset),
                        axis_fragmentations=tuple(fragments),
                    )
                )
            return chunks

        return ShardedTensorFactory(
            original.key, original.data, build, cat_with_oom_fallback, original.replica_id
        )
