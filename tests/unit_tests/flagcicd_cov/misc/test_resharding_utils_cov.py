# Copyright (c) 2026, BAAI. All rights reserved.
"""Pure metadata and transform helpers for resharding/refit."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from megatron.core.resharding import transforms, utils


def _meta(
    name='p',
    owner=0,
    tp_ranks=None,
    ep_ranks=None,
    dp_ranks=None,
    is_ep=False,
    num_experts=None,
    resolved=None,
):
    return utils.ParameterMetadata(
        name=name,
        shape=(2, 2),
        dtype=torch.float32,
        element_size=4,
        is_ep=is_ep,
        num_experts=num_experts,
        owner_rank=owner,
        tensor_parallel_group_ranks=tp_ranks,
        expert_parallel_group_ranks=ep_ranks,
        data_parallel_group_ranks=dp_ranks,
        resolved_name=resolved,
    )


class TestReshardingMetadata:

    def test_rank_and_expert_name_helpers(self):
        assert utils._get_rank_in_group(4, [2, 4, 6]) == 1
        with pytest.raises(ValueError, match='not found in process group'):
            utils._get_rank_in_group(5, [2, 4, 6])
        assert utils._detect_expert_index_from_param_name('layer.mlp.weight3') == 3
        assert utils._detect_expert_index_from_param_name('layer.mlp.bias12') == 12
        assert utils._detect_expert_index_from_param_name('layer.mlp.weight') is None
        assert utils._detect_expert_index_from_param_name('weight0.bias') == 0
        assert utils._detect_expert_index_from_param_name('decoder.layers.0.weight') is None

    def test_assign_resolved_name_ep_and_layer(self):
        meta = _meta(name='decoder.mlp.weight1', owner=3, is_ep=False)
        utils.assign_ep_resolved_name_inplace(meta)
        assert meta.resolved_name == 'decoder.mlp.weight1'
        assert meta.global_expert_index is None

        meta = _meta(name='decoder.experts.fused', owner=3, is_ep=True)
        utils.assign_ep_resolved_name_inplace(meta)
        assert meta.resolved_name == 'decoder.experts.fused'
        assert meta.global_expert_index is None

        meta = _meta(
            name='decoder.experts.weight1',
            owner=3,
            is_ep=True,
            num_experts=8,
            ep_ranks=[2, 3, 4, 5],
        )
        utils.assign_ep_resolved_name_inplace(meta)
        assert meta.global_expert_index == 3
        assert meta.resolved_name == 'decoder.experts.weight3'

        meta = _meta(
            name='decoder.layers.0.experts.weight1',
            owner=1,
            is_ep=True,
            num_experts=4,
            ep_ranks=[0, 1],
        )
        utils.assign_resolved_name_inplace(
            meta, layer_module_prefix_map={'decoder.layers.0': 'decoder.layers.16'}
        )
        assert meta.resolved_name == 'decoder.layers.16.experts.weight3'
        assert meta.global_expert_index == 3

        meta = _meta(name='decoder.layers.0.weight', owner=0)
        utils.assign_resolved_name_inplace(
            meta, layer_module_prefix_map={'decoder.layers.0': 'decoder.layers.16'}
        )
        assert meta.resolved_name == 'decoder.layers.16.weight'

    def test_persistent_buffers_refit_tensors_and_cache(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(2))
                self.register_buffer('persistent', torch.ones(1))
                self.register_buffer('ephemeral', torch.ones(1), persistent=False)

        root = nn.Module()
        root.block = Block()
        root.block.add_module('none_buf', nn.Module())
        root.block.none_buf.register_buffer('none', None)
        names = [n for n, _sub, _bn, _b in utils.named_persistent_buffers(root)]
        assert names == ['block.persistent']
        refit = dict(utils.named_refit_tensors(root))
        assert set(refit) == {'block.weight', 'block.persistent'}
        cached = utils.get_refit_tensor_dict(root)
        assert cached is utils.get_refit_tensor_dict(root)
        assert set(cached) == {'block.weight', 'block.persistent'}
        utils.invalidate_refit_tensor_cache(root)
        assert not hasattr(root, utils._REFIT_TENSOR_CACHE_ATTR)
        # Invalidating an uncached module is a no-op.
        utils.invalidate_refit_tensor_cache(nn.Linear(2, 2))

    def test_layer_prefix_map_and_longest_match(self):
        root = nn.Module()
        root.decoder = nn.Module()
        root.decoder.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
        root.decoder.layers[1].layer_number = 17
        root.decoder.layers[0].layer_number = 3
        prefix_map = utils._build_layer_module_prefix_map(root)
        assert prefix_map == {
            'decoder.layers.0': 'decoder.layers.2',
            'decoder.layers.1': 'decoder.layers.16',
        }
        assert (
            utils._resolve_global_layer_number_in_name('decoder.layers.1.mlp.weight', prefix_map)
            == 'decoder.layers.16.mlp.weight'
        )
        assert (
            utils._resolve_global_layer_number_in_name('decoder.layers.1', prefix_map)
            == 'decoder.layers.16'
        )
        assert (
            utils._resolve_global_layer_number_in_name('other.weight', prefix_map) == 'other.weight'
        )
        assert utils._resolve_global_layer_number_in_name('x.y', {}) == 'x.y'

    def test_extract_param_metadata(self, monkeypatch):
        ranks = {'tp': [0, 1], 'dp': [0, 2], 'pp': [0], 'ep': [0, 1], 'expt_tp': [0, 1]}
        monkeypatch.setattr(utils.dist, 'get_process_group_ranks', lambda grp: ranks[grp])
        monkeypatch.setattr(utils.dist, 'get_world_size', lambda: 4)
        pg = SimpleNamespace(tp='tp', dp='dp', pp='pp', ep='ep', expt_tp=None)
        p = nn.Parameter(torch.zeros(4, 8))
        p.tensor_model_parallel = True
        p.partition_dim = 1
        p.partition_stride = 2
        p.partition_sizes = (2, 6)
        cache = {}
        meta = utils.extract_param_metadata(
            p,
            'decoder.weight',
            2,
            pg,
            layer_module_prefix_map=None,
            rank_offset=10,
            _rank_list_cache=cache,
        )
        assert meta.name == 'decoder.weight' and meta.shape == (4, 8)
        assert meta.is_tp is True and meta.partition_dim == 1
        assert meta.partition_sizes == [2, 6] and meta.partition_stride == 2
        assert meta.tensor_parallel_group_ranks == [10, 11]
        assert meta.data_parallel_group_ranks == [10, 12]
        assert meta.pipeline_parallel_group_ranks == [10]
        assert meta.owner_rank == 2
        meta2 = utils.extract_param_metadata(
            p, 'decoder.weight', 2, pg, rank_offset=10, _rank_list_cache=cache
        )
        assert meta.tensor_parallel_group_ranks is meta2.tensor_parallel_group_ranks
        p_norm = nn.Parameter(torch.zeros(2))
        meta = utils.extract_param_metadata(p_norm, 'norm.weight', 0, pg)
        assert meta.is_tp is False and meta.tensor_parallel_group_ranks == [0, 1]
        assert meta.data_parallel_group_ranks == [0, 2]
        p_norm.allreduce = False
        meta = utils.extract_param_metadata(p_norm, 'experts.weight0', 1, pg, num_experts=4)
        assert meta.is_ep is True and meta.num_experts == 4
        assert meta.expert_parallel_group_ranks == [0, 1]
        assert meta.tensor_parallel_group_ranks == [0, 1]
        pg_no_pp = SimpleNamespace(tp='tp', dp='dp', ep='ep')
        meta = utils.extract_param_metadata(
            nn.Parameter(torch.zeros(1)), 'x', 0, pg_no_pp, rank_offset=1
        )
        assert meta.pipeline_parallel_group_ranks == [1, 2, 3, 4]
        assert meta.data_parallel_group_ranks == [1, 3]

    def test_filter_round_robin_and_balanced(self):
        src = [_meta(owner=0, ep_ranks=[0, 1]), _meta(owner=1, ep_ranks=[0, 1])]
        dst = _meta(owner=1, ep_ranks=[0, 1])
        filtered = utils._filter_by_ep_local_rank(src, dst, dst_rank=1)
        assert [m.owner_rank for m in filtered] == [1]
        dst_none = _meta(owner=0)
        assert utils._filter_by_ep_local_rank(src, dst_none, 0) is src
        dst_big = _meta(owner=0, ep_ranks=[0, 1, 2, 3])
        assert utils._filter_by_ep_local_rank(src, dst_big, 0) is src
        with pytest.raises(ValueError, match='No source metadata'):
            utils._filter_by_ep_local_rank([_meta(owner=1, ep_ranks=[0, 1])], dst, dst_rank=0)

        single_dp = [_meta(owner=0, dp_ranks=(0, 1))]
        assert utils._round_robin_dp(single_dp, 5) is single_dp[0]
        metas = [
            _meta(owner=0, dp_ranks=(0, 1)),
            _meta(owner=2, dp_ranks=(0, 1)),
            _meta(owner=1, dp_ranks=(2, 3)),
            _meta(owner=3, dp_ranks=(2, 3)),
        ]
        selected = [utils._round_robin_dp(metas, r).owner_rank for r in range(4)]
        assert selected == [0, 1, 2, 3]
        with pytest.raises(ValueError, match='non-empty'):
            utils.select_src_metadata_balanced([], _meta(), 0)
        local = utils.select_src_metadata_balanced(metas, _meta(), 2)
        assert local.owner_rank == 2
        selected = utils.select_src_metadata_balanced(metas, _meta(owner=99), 99)
        assert selected.owner_rank == 3
        # EP local rank filter applies before local-copy lookup.

    def test_plan_and_metadata_str(self):
        op = utils.TransferOp('w', 1, True, (slice(None),), (slice(None),))
        plan = utils.ReshardPlan(send_ops=[op], recv_ops=[])
        assert str(plan) == 'ReshardPlan(sends=1, recvs=0)'
        sd = utils.ShardingDescriptor('tp', 0, 1, 1, [0, 1], [0, 1])
        assert sd.name == 'tp'


class TestReshardTransforms:

    def test_base_transform_and_slice_helpers(self):
        t = transforms.ReshardTransform()
        assert t.should_transform('x') is False
        with pytest.raises(NotImplementedError):
            t.prepare_send('x', (slice(None),), torch.zeros(1))
        with pytest.raises(NotImplementedError):
            t.prepare_recv('x', (slice(None),))
        with pytest.raises(NotImplementedError):
            t.finalize_recv('x', (slice(None),), [])
        assert transforms._scale_slice_from_data_slice((slice(0, 32), slice(0, 32))) == (
            slice(0, 32),
            slice(0, 1),
        )
        assert transforms._scale_slice_from_data_slice((slice(None),)) == (slice(None),)
        assert transforms._scale_slice_from_data_slice((slice(0, 64), 32)) == (slice(0, 64), 1)
        with pytest.raises(AssertionError, match='aligned'):
            transforms._scale_slice_from_data_slice((slice(1, 32),))
        with pytest.raises(AssertionError, match='aligned'):
            transforms._scale_slice_from_data_slice((slice(0, 33),))

    def test_ensure_sendable(self, monkeypatch):
        p = nn.Parameter(torch.ones(2))
        out = transforms._ensure_sendable(p)
        assert torch.equal(out, p.data) and out.data_ptr() == p.data.data_ptr()
        monkeypatch.setattr(transforms, 'is_mxfp8tensor', lambda x: True)
        monkeypatch.setattr(transforms, 'dequantize_fp8_tensor', lambda x: 'deq')
        assert transforms._ensure_sendable(p) == 'deq'

    def test_mxfp8_transform_receiver_2d(self, monkeypatch):
        calls = []

        class FakeMX:
            @staticmethod
            def from_bf16(t):
                calls.append(tuple(t.shape))
                obj = SimpleNamespace(
                    data=t.clone() * 2, scale=torch.full((t.shape[0], t.shape[1] // 32), 3.0)
                )
                return obj

        monkeypatch.setattr(transforms, 'MXFP8Tensor', FakeMX)
        buf = SimpleNamespace(
            data=torch.zeros(2, 64, dtype=torch.bfloat16),
            scale=torch.zeros(2, 2, dtype=torch.float32),
        )
        tr = transforms.MXFP8ReshardTransform(
            {'decoder.weight'}, {'weight': buf}, buffer_key_prefix='decoder.'
        )
        assert tr.should_transform('decoder.weight') is True
        assert tr.should_transform('decoder.other') is False
        src = nn.Parameter(torch.arange(4 * 64, dtype=torch.float32).reshape(4, 64))
        send = tr.prepare_send('decoder.weight', (slice(0, 2), slice(0, 64)), src)
        assert len(send) == 1 and send[0].shape == (2, 64)
        recv = tr.prepare_recv('decoder.weight', (slice(0, 2), slice(0, 64)))
        assert len(recv) == 1 and recv[0].shape == (2, 64)
        recv[0].fill_(1.0)
        tr.finalize_recv('decoder.weight', (slice(0, 2), slice(0, 64)), recv)
        assert torch.allclose(buf.data, torch.full((2, 64), 2.0, dtype=torch.bfloat16))
        assert torch.allclose(buf.scale, torch.full((2, 2), 3.0))
        assert calls[-1] == (2, 64)

    def test_mxfp8_transform_sender_and_1d(self, monkeypatch):
        class FakeMX:
            @staticmethod
            def from_bf16(t):
                return SimpleNamespace(
                    data=t.clone() * 2,
                    scale=torch.full((t.shape[0], max(1, t.shape[1] // 32)), 5.0),
                )

        monkeypatch.setattr(transforms, 'MXFP8Tensor', FakeMX)
        buf = SimpleNamespace(
            data=torch.zeros(2, 64, dtype=torch.bfloat16),
            scale=torch.zeros(2, 2, dtype=torch.float32),
        )
        tr = transforms.MXFP8ReshardTransform({'w'}, {'w': buf}, convert_on_send=True)
        src = nn.Parameter(torch.ones(2, 64, dtype=torch.bfloat16))
        send = tr.prepare_send('w', (slice(None), slice(None)), src)
        assert len(send) == 2
        assert send[0].shape == (2, 64) and send[1].shape == (2, 2)
        recv = tr.prepare_recv('w', (slice(None), slice(None)))
        assert len(recv) == 2
        assert recv[0].shape == (2, 64) and recv[1].shape == (2, 2)
        recv[0].fill_(7.0)
        recv[1].fill_(9.0)
        tr.finalize_recv('w', (slice(None), slice(None)), recv)
        assert torch.allclose(buf.data, torch.full((2, 64), 7.0, dtype=torch.bfloat16))
        assert torch.allclose(buf.scale, torch.full((2, 2), 9.0))

        buf1d = SimpleNamespace(
            data=torch.zeros(2, 32, dtype=torch.bfloat16),
            scale=torch.zeros(32, dtype=torch.float32),
        )

        class FakeMX1D:
            @staticmethod
            def from_bf16(t):
                return SimpleNamespace(data=t.clone() * 2, scale=torch.full((t.shape[1],), 5.0))

        monkeypatch.setattr(transforms, 'MXFP8Tensor', FakeMX1D)
        tr1 = transforms.MXFP8ReshardTransform({'p'}, {'p': buf1d})
        with pytest.raises(NotImplementedError, match='1D swizzled'):
            transforms.MXFP8ReshardTransform(
                {'p'}, {'p': buf1d}, convert_on_send=True
            ).prepare_recv('p', (slice(None), slice(None)))
        recv = tr1.prepare_recv('p', (slice(None), slice(None)))
        assert len(recv) == 1 and recv[0].shape == (2, 32)
        assert recv[0].data_ptr() == tr1._pending_1d['p'][0].data_ptr()
        recv[0].fill_(4.0)
        tr1.finalize_recv('p', (slice(None), slice(None)), recv)
        assert 'p' not in tr1._pending_1d
        assert torch.allclose(buf1d.data, torch.full((2, 32), 8.0, dtype=torch.bfloat16))
        # Non-contiguous 1D slice falls back to a separate buffer.
        recv2 = tr1.prepare_recv('p', (slice(None), slice(0, 16)))
        assert len(recv2) == 1 and recv2[0].shape == (2, 16)
        # finalize without a prior pending entry rebuilds the accumulator.
        tr1._pending_1d.pop('p', None)
        full = [torch.ones(2, 32, dtype=torch.bfloat16)]
        tr1.finalize_recv('p', (slice(None), slice(None)), full)
        assert torch.allclose(buf1d.data, torch.full((2, 32), 2.0, dtype=torch.bfloat16))
