# Copyright (c) 2026, BAAI. All rights reserved.
"""Mamba context-parallel slicing, collectives and load-balancing helpers."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm import mamba_context_parallel as mcp


class _Group:
    def __init__(self, size, rank=0):
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _make(
    cp_size=1, rank=0, d_inner=4, nheads=2, ngroups=1, d_state=2, d_has_hdim=False, conv=None
):
    conv = conv or nn.Conv1d(
        d_inner + 2 * ngroups * d_state,
        d_inner + 2 * ngroups * d_state,
        kernel_size=3,
        padding=1,
        groups=d_inner + 2 * ngroups * d_state,
    )
    return mcp.MambaContextParallel(
        cp_group=_Group(cp_size, rank),
        d_inner_local_tp=d_inner,
        nheads_local_tp=nheads,
        ngroups_local_tp=ngroups,
        d_state=d_state,
        conv1d_cp1=conv,
        dt_bias_cp1=torch.arange(nheads, dtype=torch.float32),
        A_log_cp1=torch.arange(nheads, dtype=torch.float32),
        D_cp1=torch.arange(d_inner, dtype=torch.float32),
        D_has_hdim=d_has_hdim,
    )


class TestMambaContextParallel:

    def test_cp1_constructor_and_passthrough(self):
        cp = _make(cp_size=1, d_inner=4, nheads=2, ngroups=1, d_state=2)
        assert cp.d_inner_local_tpcp == 4
        assert cp.nheads_local_tpcp == 2
        assert cp.ngroups_local_tpcp == 1
        x = torch.randn(3, 2, 4)
        assert cp.pre_conv_ssm(x) is x
        assert cp.post_conv_ssm(x) is x
        assert cp.conv1d_channels() == 8
        assert cp.get_conv1d_weight() is cp.conv1d_cp1.weight
        assert cp.get_conv1d_bias() is cp.conv1d_cp1.bias
        assert cp.get_dt_bias() is cp.dt_bias_cp1
        assert cp.get_A_log() is cp.A_log_cp1
        assert cp.get_D() is cp.D_cp1
        out = cp.conv1d(torch.randn(1, 8, 5))
        assert out.shape == (1, 8, 5)

    def test_cp_validation_errors(self):
        with pytest.raises(AssertionError, match='nheads must be evenly divisible'):
            _make(cp_size=2, d_inner=6, nheads=3, ngroups=1)
        with pytest.raises(AssertionError, match='cp_size must be evenly divisible'):
            _make(cp_size=3, d_inner=6, nheads=3, ngroups=2, d_state=2)
        with pytest.raises(AssertionError, match='ngroups must be evenly divisible'):
            _make(cp_size=2, d_inner=8, nheads=4, ngroups=3)

    def test_cp2_group_repeat_and_slicing(self, monkeypatch):
        monkeypatch.setattr(mcp, 'all_to_all', lambda group, x: x)
        cp = _make(cp_size=2, rank=1, d_inner=4, nheads=2, ngroups=1, d_state=2)
        assert cp.group_repeat_count == 2
        assert cp.nheads_local_tpcp == 1 and cp.ngroups_local_tpcp == 1
        assert cp.d_inner_local_tpcp == 2
        assert cp.conv1d_channels() == 6
        assert cp.get_conv1d_weight().shape == (6, 1, 3)
        assert cp.get_conv1d_bias().shape == (6,)
        assert cp.get_dt_bias().tolist() == [1.0]
        assert cp.get_A_log().tolist() == [1.0]
        assert cp.get_D().tolist() == [1.0]
        cp_h = _make(cp_size=2, rank=0, d_inner=4, nheads=2, ngroups=1, d_has_hdim=True)
        assert cp_h.get_D().tolist() == [0.0, 1.0]
        inp = torch.randn(2, 1, 4 + 4 + 2 + 2 + 2)
        out = cp.pre_conv_ssm(inp)
        assert out.shape == (4, 1, 2 + 2 + 2 + 2 + 1)
        out2 = cp.post_conv_ssm(out)
        assert out2.shape == (2, 1, 18)

    def test_cp2_ngroups_not_replicated(self, monkeypatch):
        monkeypatch.setattr(mcp, 'all_to_all', lambda group, x: x)
        cp = _make(cp_size=2, rank=0, d_inner=8, nheads=4, ngroups=2, d_state=2)
        assert cp.group_repeat_count == 1 and cp.ngroups_local_tpcp == 1
        assert cp.d_inner_local_tpcp == 4 and cp.nheads_local_tpcp == 2
        assert cp.get_conv1d_weight().shape == (8, 1, 3)

    def test_load_balancing_nonpacked(self):
        x = torch.arange(1, 7, dtype=torch.float32).view(6, 1)
        undone = mcp._undo_attention_load_balancing(x, 3)
        assert undone.squeeze(1).tolist() == [1.0, 3.0, 5.0, 6.0, 4.0, 2.0]
        redone = mcp._redo_attention_load_balancing(x, 3)
        assert redone.squeeze(1).tolist() == [1.0, 6.0, 2.0, 5.0, 3.0, 4.0]

    def test_load_balancing_packed_paths(self, monkeypatch):
        monkeypatch.setattr(mcp, 'tex', None)
        params = PackedSeqParams(
            qkv_format='thd', cu_seqlens_q=torch.tensor([0, 2, 6], dtype=torch.int32)
        )
        x = torch.arange(6, dtype=torch.float32).view(6, 1)
        with pytest.raises(AssertionError, match='Please update Transformer Engine'):
            mcp._undo_attention_load_balancing(x, 2, params)
        with pytest.raises(AssertionError, match='Please update Transformer Engine'):
            mcp._redo_attention_load_balancing(x, 2, params)

        class FakeTex:
            @staticmethod
            def thd_get_partitioned_indices(cu_seqlens, total_tokens, cp_size, cp_rank):
                if cp_rank == 0:
                    return torch.tensor([0, 2, 4], dtype=torch.int32)
                return torch.tensor([1, 3, 5], dtype=torch.int32)

        monkeypatch.setattr(mcp, 'tex', FakeTex)
        monkeypatch.setattr(mcp, 'is_te_min_version', lambda v: True)
        undone = mcp._undo_attention_load_balancing(x, 2, params)
        assert undone.squeeze(1).tolist() == [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        redone = mcp._redo_attention_load_balancing(x, 2, params)
        assert redone.squeeze(1).tolist() == [0.0, 2.0, 4.0, 1.0, 3.0, 5.0]
