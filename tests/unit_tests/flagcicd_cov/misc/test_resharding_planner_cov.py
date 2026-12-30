# Copyright (c) 2026, BAAI. All rights reserved.
"""Pure transfer-planning helpers for resharding."""

import pytest

from megatron.core.resharding import planner
from megatron.core.resharding.utils import ParameterMetadata, ShardingDescriptor


def _meta(
    name='w',
    shape=(4, 4),
    is_tp=False,
    dim=0,
    stride=1,
    sizes=None,
    tp_ranks=None,
    dp_ranks=(0, 1),
    owner=0,
):
    return ParameterMetadata(
        name=name,
        shape=shape,
        dtype=None,
        element_size=4,
        is_tp=is_tp,
        partition_dim=dim,
        partition_stride=stride,
        partition_sizes=sizes,
        owner_rank=owner,
        tensor_parallel_group_ranks=tp_ranks,
        data_parallel_group_ranks=list(dp_ranks),
    )


class TestPlannerHelpers:

    def test_sort_ops_by_dst_offset(self):
        ops = [(0, (0,), (slice(4, 8),)), (1, (0,), (slice(0, 4),)), (2, (0,), (0,))]
        planner._sort_ops_by_dst_offset(ops, 0)
        assert [op[0] for op in ops] == [1, 2, 0]

    def test_build_descriptors_for_param(self):
        src = _meta(is_tp=True, tp_ranks=[0, 1])
        dst = _meta(is_tp=False, tp_ranks=[0, 1])
        descs = planner._build_descriptors_for_param(src, dst)
        assert len(descs) == 1
        d = descs[0]
        assert d.name == 'tp' and d.dim == 0
        assert d.src_stride == 1 and d.dst_stride == 1
        assert d.src_dim_ranks == [0, 1] and d.dst_dim_ranks == [0, 1]
        assert planner._build_descriptors_for_param(_meta(is_tp=False), _meta(is_tp=False)) == []
        assert planner._build_descriptors_for_param(_meta(is_tp=True, tp_ranks=None), dst) == []
        with pytest.raises(RuntimeError, match='Cannot build TP descriptor'):
            planner._build_descriptors_for_param(
                _meta(shape=(4, 4), is_tp=True, tp_ranks=[0, 1]),
                _meta(shape=(8, 4), is_tp=False, tp_ranks=[0, 1]),
            )

    def test_emit_lcm_block_ops(self):
        ops = []
        planner._emit_lcm_block_ops(
            param_name='w',
            src_shape=(8,),
            dst_shape=(8,),
            dim=0,
            src_world=2,
            dst_world=1,
            src_stride=1,
            dst_stride=1,
            full_block_len=8,
            dst_local_rank=0,
            src_dim_ranks=[10, 11],
            src_block_offset=0,
            dst_block_offset=0,
            block_label='TP',
            ops=ops,
        )
        assert ops == [(10, (slice(0, 4),), (slice(0, 4),)), (11, (slice(0, 4),), (slice(4, 8),))]
        with pytest.raises(RuntimeError, match='not divisible by LCM'):
            planner._emit_lcm_block_ops(
                param_name='w',
                src_shape=(7,),
                dst_shape=(7,),
                dim=0,
                src_world=2,
                dst_world=1,
                src_stride=1,
                dst_stride=1,
                full_block_len=7,
                dst_local_rank=0,
                src_dim_ranks=[0, 1],
                src_block_offset=0,
                dst_block_offset=0,
                block_label='TP',
                ops=[],
            )

    def test_tp_block_layout(self):
        d = ShardingDescriptor('tp', 0, 1, 1, [0, 1], [2])
        plain = planner._tp_block_layout(
            'w', _meta(shape=(4, 4), is_tp=True), _meta(shape=(8, 4), is_tp=True), d, (4, 4), (8, 4)
        )
        assert plain == [(0, 0, 8, 1, 1, 'TP dim0')]
        with pytest.raises(RuntimeError, match='size mismatch on TP dim0'):
            planner._tp_block_layout(
                'w',
                _meta(shape=(4, 4), is_tp=True),
                _meta(shape=(8, 4), is_tp=True),
                ShardingDescriptor('tp', 0, 1, 1, [0, 1], [2, 3]),
                (4, 4),
                (8, 4),
            )
        blocks = planner._tp_block_layout(
            'w',
            _meta(shape=(6, 4), is_tp=True, sizes=[2, 4]),
            _meta(shape=(12, 4), is_tp=True, sizes=None),
            ShardingDescriptor('tp', 0, 1, 1, [0, 1], [1]),
            (6, 4),
            (12, 4),
        )
        assert blocks == [(0, 0, 4, 1, 1, 'block 0'), (2, 4, 8, 1, 1, 'block 1')]
        blocks = planner._tp_block_layout(
            'w',
            _meta(shape=(6, 4), is_tp=True, sizes=None),
            _meta(shape=(12, 4), is_tp=True, sizes=[4, 8]),
            ShardingDescriptor('tp', 0, 1, 1, [0, 1], [1]),
            (6, 4),
            (12, 4),
        )
        assert blocks[0][2] == 4 and blocks[1][2] == 8
        with pytest.raises(RuntimeError, match='block 0 size mismatch'):
            planner._tp_block_layout(
                'w',
                _meta(shape=(6, 4), is_tp=True, sizes=[2, 4]),
                _meta(shape=(12, 4), is_tp=True, sizes=[3, 4]),
                ShardingDescriptor('tp', 0, 1, 1, [0, 1], [1]),
                (6, 4),
                (12, 4),
            )

    def test_plan_tp(self):
        src = _meta(shape=(4, 4), is_tp=True, tp_ranks=[0, 1])
        dst = _meta(shape=(4, 4), is_tp=True, tp_ranks=[2, 3])
        descs = planner._build_descriptors_for_param(src, dst)
        assert planner._plan_tp('w', src, dst, [], 2) == []
        with pytest.raises(NotImplementedError, match='TP-only'):
            planner._plan_tp('w', src, dst, [ShardingDescriptor('ep', 0, 1, 1, [0, 1], [2, 3])], 2)
        assert planner._plan_tp('w', src, dst, descs, 9) == []
        ops = planner._plan_tp('w', src, dst, descs, 2)
        assert ops == [(0, (slice(0, 4), slice(None)), (slice(0, 4), slice(None)))]
        ops = planner._plan_tp('w', src, dst, descs, 3)
        assert ops == [(1, (slice(0, 4), slice(None)), (slice(0, 4), slice(None)))]

    def test_finalize_dp_transfers_and_determine(self):
        src = _meta(dp_ranks=(0, 1), owner=0)
        dst = _meta(dp_ranks=(0, 1), owner=0)
        assert planner._finalize_dp_transfers('w', src, dst, 5) == []
        ops = planner._finalize_dp_transfers('w', src, dst, 1)
        full = (slice(None), slice(None))
        assert ops == [(1, full, full)]
        src2 = _meta(dp_ranks=(2, 3), owner=2)
        dst2 = _meta(dp_ranks=(0, 1), owner=0)
        ops = planner._finalize_dp_transfers('w', src2, dst2, 1)
        assert ops == [(2, full, full)]
        assert planner._determine_source_ranks_for_dst_param('w', src2, dst2, 1) == ops
        src_tp = _meta(shape=(4, 4), is_tp=True, tp_ranks=[0, 1], dp_ranks=(0, 1))
        dst_tp = _meta(shape=(4, 4), is_tp=True, tp_ranks=[2, 3], dp_ranks=(0, 1))
        ops = planner._determine_source_ranks_for_dst_param('w', src_tp, dst_tp, 2)
        assert ops == [(0, (slice(0, 4), slice(None)), (slice(0, 4), slice(None)))]
