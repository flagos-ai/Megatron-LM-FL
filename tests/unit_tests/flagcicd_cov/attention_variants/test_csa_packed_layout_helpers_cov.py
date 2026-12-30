# Copyright (c) 2026, BAAI. All rights reserved.
"""Packed CSA layout, CP metadata and sparse-attention pure-logic helpers."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    fused_sparse_attention as fsa,
    packed_layout,
    packed_sparse_attention as psa,
)


class TestPackedLayoutHelpers:

    def test_prefix_and_visible_groups(self):
        out = packed_layout._prefix(torch.tensor([2, 3], dtype=torch.int32))
        assert out.tolist() == [0, 2, 5] and out.dtype == torch.int32
        cu = torch.tensor([0, 4, 8], dtype=torch.int32)
        first, counts = packed_layout._visible_groups(cu, 0, 4, 4, 0)
        assert first.tolist() == [0, 0] and counts.tolist() == [1, 0]
        first, counts = packed_layout._visible_groups(cu, 2, 6, 4, 2)
        assert first.tolist() == [0, 0]
        assert counts.tolist()[0] == 1

    def test_compact_compressor_input_basic(self):
        hidden = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
        boundary = torch.empty((0, 2))
        cu = torch.tensor([0, 4], dtype=torch.int32)
        out = packed_layout.compact_compressor_input(hidden, boundary, cu, 0, 4, 0, 1, 1)
        gathered, group_ids, positions, comp_cu, row_map = out
        assert gathered.shape == (4, 2)
        assert torch.equal(gathered, hidden)
        assert group_ids.tolist() == [0]
        assert positions.tolist() == [0]
        assert comp_cu.tolist() == [0, 1]
        assert row_map.tolist() == [0]

    def test_compact_compressor_input_with_boundary_halo(self):
        hidden = torch.tensor([[10.0], [20.0]])
        boundary = torch.tensor([[1.0], [2.0], [3.0]])
        cu = torch.tensor([0, 4], dtype=torch.int32)
        out = packed_layout.compact_compressor_input(hidden, boundary, cu, 2, 2, 2, 2, 1)
        gathered, group_ids, positions, comp_cu, row_map = out
        assert gathered.tolist() == [[2.0], [3.0], [10.0], [20.0]]
        assert group_ids.tolist() == [0, 1]
        assert positions.tolist() == [0, 2]
        assert comp_cu.tolist() == [0, 2]
        assert row_map.tolist() == [0]

    def test_build_attention_indices_window_only(self):
        cu = torch.tensor([0, 4], dtype=torch.int32)
        indices, lengths, physical, padding_mask = packed_layout.build_attention_indices(
            cu, global_start=0, l_local=4, d_window=2, window_size=2, ratio=2, compressed_width=0
        )
        assert indices.tolist() == [[2, -1], [2, 3], [3, 4], [4, 5]]
        assert lengths.tolist() == [1, 2, 2, 2]
        assert physical is None and padding_mask is None

    def test_build_attention_indices_compressed_and_alignment(self):
        cu = torch.tensor([0, 4], dtype=torch.int32)
        cu_comp = torch.tensor([0, 2], dtype=torch.int32)
        seq_to_rank = torch.tensor([0, 1], dtype=torch.int32)
        indices, lengths, physical, padding_mask = packed_layout.build_attention_indices(
            cu,
            global_start=0,
            l_local=4,
            d_window=1,
            window_size=1,
            ratio=2,
            compressed_width=2,
            cu_seqlens_compressed=cu_comp,
            seq_to_rank_row=seq_to_rank,
            for_indexer_loss=True,
            compressed_rows=2,
            output_alignment=4,
        )
        assert indices.tolist() == [[-1, -1, 1, -1], [5, -1, 2, -1], [5, -1, 3, -1], [5, 6, 4, -1]]
        assert lengths is None and padding_mask is None
        assert physical.tolist() == [[-1, -1], [0, -1], [0, -1], [0, 1]]

    def test_build_attention_indices_empty_rank_map_and_padding_mask(self):
        cu = torch.tensor([0, 3], dtype=torch.int32)
        cu_comp = torch.tensor([0, 1], dtype=torch.int32)
        indices, lengths, physical, padding_mask = packed_layout.build_attention_indices(
            cu,
            global_start=0,
            l_local=3,
            d_window=0,
            window_size=1,
            ratio=2,
            compressed_width=1,
            cu_seqlens_compressed=cu_comp,
            seq_to_rank_row=torch.empty(0, dtype=torch.int32),
            for_indexer_loss=False,
            compressed_rows=1,
            cu_seqlens_unpadded=torch.tensor([0, 2], dtype=torch.int32),
        )
        # Padding row 2 is masked and has no valid window entry.
        assert padding_mask.tolist() == [False, False, True]
        assert lengths.tolist() == [1, 1, 0]
        assert (indices[2] == -1).all()
        assert physical is None

    def test_build_seq_lens(self):
        cu_q = torch.tensor([0, 2, 4], dtype=torch.int32)
        cu_kv = torch.tensor([0, 1, 2], dtype=torch.int32)
        out = packed_layout.build_seq_lens(cu_q, cu_kv, 4, 2)
        assert out.tolist() == [0, 1, 0, 1]
        out = packed_layout.build_seq_lens(
            cu_q, cu_kv, 5, 2, q_causal_offsets=torch.tensor([10, 0], dtype=torch.int32)
        )
        assert out.tolist() == [1, 1, 0, 1, 0]
        with pytest.raises(ValueError, match='ratio must be positive'):
            packed_layout.build_seq_lens(cu_q, cu_kv, 4, 0)

    def test_sanitize_topk(self):
        cand = torch.tensor([[0, 2, 5, 1]], dtype=torch.int32)
        scores = torch.tensor([[0.1, 0.2, float('inf'), 0.4]])
        seq_lens = torch.tensor([3], dtype=torch.int32)
        indices, lengths = packed_layout.sanitize_topk(cand, scores, seq_lens)
        assert indices.tolist() == [[0, -1, -1, 1]]
        assert lengths.tolist() == [2]
        indices, lengths = packed_layout.sanitize_topk(cand, scores, seq_lens, output_width=6)
        assert indices.tolist() == [[0, -1, -1, 1, -1, -1]]
        assert lengths.tolist() == [2]
        with pytest.raises(ValueError, match='at least one column'):
            packed_layout.sanitize_topk(cand, torch.empty(1, 0), seq_lens)
        with pytest.raises(ValueError, match='output_width cannot be smaller'):
            packed_layout.sanitize_topk(cand, scores, seq_lens, output_width=2)


class TestCpUtilsHelpers:

    def test_thd_cp_position_ids(self):
        cu = torch.tensor([0, 4, 8], dtype=torch.int32)
        pos = cp_utils._thd_cp_position_ids(cu, 2, 4)
        assert pos.tolist() == [2, 3, 0, 1]
        pos = cp_utils._thd_cp_position_ids(cu, 100, 2)
        assert pos.tolist() == [0, 0]

    def test_apply_thd_cp_local_rope_unfused_zero_rotation(self):
        x = torch.randn(2, 2, 4)
        rotary_pos_emb = torch.zeros(4, 1, 1, 2)
        cu = torch.tensor([0, 2], dtype=torch.int32)
        config = SimpleNamespace(rotary_interleaved=False)
        out = cp_utils.apply_thd_cp_local_rope_unfused(x, rotary_pos_emb, 2, 2, cu, 0, config)
        assert out.shape == x.shape
        assert torch.allclose(out, x)
        x4 = torch.randn(2, 1, 2, 4)
        out4 = cp_utils.apply_thd_cp_local_rope_unfused(x4, rotary_pos_emb, 2, 2, cu, 0, config)
        assert out4.shape == x4.shape
        x2 = torch.randn(2, 4)
        out2 = cp_utils.apply_thd_cp_local_rope_unfused(x2, rotary_pos_emb, 2, 2, cu, 0, config)
        assert out2.shape == x2.shape

    def test_prepare_cp_compressor_input_capacity(self, monkeypatch):
        calls = []

        def fake_compact(hidden, boundary, cu, global_start, ratio, halo, capacity, cp_size):
            calls.append((hidden.shape[0], ratio, halo, capacity, cp_size))
            return ('ok',)

        monkeypatch.setattr(cp_utils.packed_layout, 'compact_compressor_input', fake_compact)
        hidden = torch.zeros(4, 2)
        boundary = torch.zeros(0, 2)
        cu = torch.tensor([0, 4], dtype=torch.int32)
        out = cp_utils.prepare_cp_compressor_input(hidden, boundary, cu, 0, 1, 4)
        assert out == ('ok',)
        assert calls[-1] == (4, 4, 8, 8, 1)
        cp_utils.prepare_cp_compressor_input(torch.zeros(1, 2), boundary, cu, 0, 2, 3)
        assert calls[-1] == (1, 3, 3, 32, 2)
        cp_utils.prepare_cp_compressor_input(torch.zeros(5, 2), boundary, cu, 0, 1, 1)
        assert calls[-1] == (5, 1, 1, 32, 1)

    def test_compute_cp_indexer_topk_zero_and_empty(self):
        q = torch.zeros(2, 4)
        w = torch.zeros(2)
        k = torch.zeros(3, 4)
        out = cp_utils.compute_cp_indexer_topk(
            q, w, k, torch.tensor([0, 2]), torch.tensor([0, 1]), 0, 4, 0, 0.5, 4
        )
        assert out == (None, None)
        out = cp_utils.compute_cp_indexer_topk(
            q, w, torch.zeros(0, 4), torch.tensor([0, 2]), torch.tensor([0, 1]), 0, 4, 2, 0.5, 4
        )
        assert out == (None, None)
        with pytest.raises(RuntimeError, match='weights rows'):
            cp_utils.compute_cp_indexer_topk(
                q, torch.zeros(1), k, torch.tensor([0, 2]), torch.tensor([0, 1]), 0, 4, 2, 0.5, 4
            )

    def test_compute_cp_indexer_topk_zero_kv_and_normal(self, monkeypatch):
        layout = ('cuq', 'cuk', 'off')
        monkeypatch.setattr(cp_utils, 'build_cp_indexer_layout', lambda *a: layout)
        q = torch.zeros(2, 4)
        w = torch.zeros(2)
        k = torch.zeros(3, 4)
        topk, out_layout = cp_utils.compute_cp_indexer_topk(
            q, w, k, torch.tensor([0, 2]), torch.tensor([0, 1]), 0, 4, 2, 0.5, 0
        )
        assert topk.tolist() == [[-1, -1], [-1, -1]] and topk.dtype == torch.int32
        assert out_layout == layout
        captured = {}

        def fake_indexer_topk(q_, k_, w_, **kw):
            captured.update(kw)
            return torch.zeros(2, 2, dtype=torch.int32), None

        monkeypatch.setattr(cp_utils, 'indexer_topk', fake_indexer_topk)
        topk, out_layout = cp_utils.compute_cp_indexer_topk(
            q, w, k, torch.tensor([0, 2]), torch.tensor([0, 1]), 1, 4, 2, 0.5, 8
        )
        assert topk.shape == (2, 2) and out_layout == layout
        assert captured['topk'] == 2 and captured['ratio'] == 4
        assert captured['max_seqlen_q'] == 8 and captured['max_seqlen_kv'] == 2
        assert captured['cu_seqlens_q'] == 'cuq' and captured['cu_seqlens_kv'] == 'cuk'
        assert captured['q_causal_offsets'] == 'off'

    def test_validate_packed_inputs(self, monkeypatch):
        def fake_assert_async(cond, message):
            if not bool(cond.item()):
                raise ValueError(message)

        monkeypatch.setattr(torch, '_assert_async', fake_assert_async)
        q = torch.tensor([0, 2], dtype=torch.int32)
        cfg = SimpleNamespace(
            dsa_kernel_backend='cudnn', deterministic_mode=False, attention_cp_layout='contiguous'
        )
        group = SimpleNamespace(size=lambda: 1)
        params = PackedSeqParams(
            qkv_format='thd', cu_seqlens_q=q, cu_seqlens_kv=q, max_seqlen_q=2, max_seqlen_kv=2
        )
        assert cp_utils.validate_packed_inputs(params, cfg, group) is None
        with pytest.raises(ValueError, match='dsa_kernel_backend'):
            cp_utils.validate_packed_inputs(
                params, SimpleNamespace(**{**vars(cfg), 'dsa_kernel_backend': 'triton'}), group
            )
        with pytest.raises(NotImplementedError, match='deterministic_mode'):
            cp_utils.validate_packed_inputs(
                params, SimpleNamespace(**{**vars(cfg), 'deterministic_mode': True}), group
            )
        with pytest.raises(ValueError, match='qkv_format'):
            cp_utils.validate_packed_inputs(
                PackedSeqParams(
                    qkv_format='sbhd',
                    cu_seqlens_q=q,
                    cu_seqlens_kv=q,
                    max_seqlen_q=2,
                    max_seqlen_kv=2,
                ),
                cfg,
                group,
            )
        with pytest.raises(ValueError, match='explicit build-time CP'):
            cp_utils.validate_packed_inputs(params, cfg, None)
        dynamic_params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=q,
            cu_seqlens_kv=q,
            max_seqlen_q=2,
            max_seqlen_kv=2,
            local_cp_size=1,
            cp_group=group,
        )
        with pytest.raises(ValueError, match='Runtime CP1 metadata'):
            cp_utils.validate_packed_inputs(dynamic_params, cfg, group)
        dynamic_params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=q,
            cu_seqlens_kv=q,
            max_seqlen_q=2,
            max_seqlen_kv=2,
            local_cp_size=2,
            cp_group=group,
        )
        with pytest.raises(ValueError, match='matching process group'):
            cp_utils.validate_packed_inputs(dynamic_params, cfg, group)
        group2 = SimpleNamespace(size=lambda: 2)
        other2 = SimpleNamespace(size=lambda: 2)
        dynamic_params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=q,
            cu_seqlens_kv=q,
            max_seqlen_q=2,
            max_seqlen_kv=2,
            local_cp_size=2,
            cp_group=other2,
        )
        with pytest.raises(ValueError, match='static CP'):
            cp_utils.validate_packed_inputs(dynamic_params, cfg, group2)
        contiguous = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=q,
            cu_seqlens_kv=q,
            max_seqlen_q=2,
            max_seqlen_kv=2,
            local_cp_size=2,
            cp_group=group2,
        )
        assert cp_utils.validate_packed_inputs(contiguous, cfg, group2) is None
        with pytest.raises(ValueError, match='contiguous'):
            cp_utils.validate_packed_inputs(
                contiguous,
                SimpleNamespace(**{**vars(cfg), 'attention_cp_layout': 'zigzag'}),
                group2,
            )
        no_max = PackedSeqParams(qkv_format='thd', cu_seqlens_q=q, cu_seqlens_kv=q)
        with pytest.raises(ValueError, match='host-known maximum'):
            cp_utils.validate_packed_inputs(no_max, cfg, group)
        bad_cu = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int64),
            cu_seqlens_kv=torch.tensor([0, 2], dtype=torch.int64),
            max_seqlen_q=2,
            max_seqlen_kv=2,
        )
        with pytest.raises(ValueError, match='matching int32'):
            cp_utils.validate_packed_inputs(bad_cu, cfg, group)
        with pytest.raises(ValueError, match='query and KV cumulative'):
            cp_utils.validate_packed_inputs(
                PackedSeqParams(
                    qkv_format='thd',
                    cu_seqlens_q=q,
                    cu_seqlens_kv=None,
                    max_seqlen_q=2,
                    max_seqlen_kv=2,
                ),
                cfg,
                group,
            )
        with pytest.raises(ValueError, match='self attention only'):
            cp_utils.validate_packed_inputs(
                PackedSeqParams(
                    qkv_format='thd',
                    cu_seqlens_q=q,
                    cu_seqlens_kv=torch.tensor([0, 4], dtype=torch.int32),
                    max_seqlen_q=2,
                    max_seqlen_kv=2,
                ),
                cfg,
                group,
            )

    def test_exchange_cp_boundary_hidden_cp1_and_row_short_error(self):
        hidden = torch.zeros(3, 2, 4)
        cp_group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        out = cp_utils.exchange_cp_boundary_hidden(hidden, 4, 2, cp_group)
        assert out.shape == (8, 2, 4)
        assert (out == 0).all()
        cp_group2 = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
        with pytest.raises(RuntimeError, match='local rows >= D_window'):
            cp_utils.exchange_cp_boundary_hidden(hidden, 4, 2, cp_group2)


class TestFusedSparseAttentionHelpers:

    def test_teacher_lse_chunk_rows(self, monkeypatch):
        monkeypatch.setattr(fsa, '_CSA_TEACHER_LSE_CHUNK_MAX_BYTES', 100)
        assert fsa._teacher_lse_chunk_rows(10, 1, 1, 2) == 10
        assert fsa._teacher_lse_chunk_rows(10, 1, 1, 100) == 1
        assert fsa._teacher_lse_chunk_rows(10, 0, 0, 0, extra_bytes_per_row=1000) == 1

    def test_compute_csa_non_compressed_lse_validation(self):
        q = torch.ones(2, 2, 4)
        kv = torch.ones(3, 4)
        sink = torch.zeros(2)
        window = torch.tensor([[0, 1], [1, -1]])
        with pytest.raises(ValueError, match='query must have shape'):
            fsa._compute_csa_non_compressed_lse(q[0], kv, sink, window, 1.0)
        with pytest.raises(ValueError, match='kv_full must have shape'):
            fsa._compute_csa_non_compressed_lse(q, kv[:, :2], sink, window, 1.0)
        with pytest.raises(ValueError, match='window_indices must have shape'):
            fsa._compute_csa_non_compressed_lse(q, kv, sink, window[:1], 1.0)
        with pytest.raises(ValueError, match='attn_sink must contain'):
            fsa._compute_csa_non_compressed_lse(q, kv, torch.zeros(1), window, 1.0)
        with pytest.raises(ValueError, match='share a device'):
            fsa._compute_csa_non_compressed_lse(
                q, kv, sink, torch.empty(2, 2, dtype=torch.int64, device='meta'), 1.0
            )
        with pytest.raises(ValueError, match='cannot address an empty KV'):
            fsa._compute_csa_non_compressed_lse(q, torch.empty(0, 4), sink, window, 1.0)

    def test_compute_csa_non_compressed_lse_values(self):
        q = torch.ones(2, 2, 4)
        kv = torch.ones(3, 4)
        sink = torch.zeros(2)
        window = torch.tensor([[0, 1], [1, -1]])
        lse = fsa._compute_csa_non_compressed_lse(q, kv, sink, window, 1.0)
        assert lse.shape == (2, 2) and lse.dtype == torch.float32
        row0 = torch.logaddexp(torch.log(torch.tensor(2.0)) + 4.0, torch.tensor(0.0))
        row1 = torch.logaddexp(torch.tensor(4.0), torch.tensor(0.0))
        assert torch.allclose(lse[0], row0.expand(2))
        assert torch.allclose(lse[1], row1.expand(2))
        lse0 = fsa._compute_csa_non_compressed_lse(
            q, kv, sink, torch.empty(2, 0, dtype=torch.int64), 1.0
        )
        assert torch.allclose(lse0, torch.zeros(2, 2))
        empty = fsa._compute_csa_non_compressed_lse(
            torch.empty(0, 2, 4), kv, sink, torch.empty(0, 2, dtype=torch.int64), 1.0
        )
        assert empty.shape == (0, 2)

    def test_compute_dense_csa_teacher_lse_validation(self):
        q = torch.ones(1, 2, 2, 4)
        ckv = torch.ones(1, 1, 4)
        lse = torch.zeros(1, 2, 2)
        with pytest.raises(ValueError, match='ratio must be positive'):
            fsa._compute_dense_csa_teacher_lse(q, ckv, lse, 1.0, 0)
        with pytest.raises(ValueError, match='query must have shape'):
            fsa._compute_dense_csa_teacher_lse(q[0], ckv, lse, 1.0, 2)
        with pytest.raises(ValueError, match='exactly one compressed KV head'):
            fsa._compute_dense_csa_teacher_lse(q, torch.ones(1, 1, 2, 4), lse, 1.0, 2)
        with pytest.raises(ValueError, match='compressed_kv must have shape'):
            fsa._compute_dense_csa_teacher_lse(q, torch.ones(1, 4), lse, 1.0, 2)
        with pytest.raises(ValueError, match='head dimensions must match'):
            fsa._compute_dense_csa_teacher_lse(q, torch.ones(1, 1, 3), lse, 1.0, 2)
        with pytest.raises(ValueError, match='non_compressed_lse must have shape'):
            fsa._compute_dense_csa_teacher_lse(q, ckv, torch.zeros(1, 2, 1), 1.0, 2)

    def test_compute_dense_csa_teacher_lse_values(self):
        q = torch.ones(1, 2, 2, 4)
        ckv = torch.ones(1, 1, 4)
        lse = torch.zeros(1, 2, 2)
        out = fsa._compute_dense_csa_teacher_lse(q, ckv, lse, 1.0, 2)
        assert out.shape == (1, 2, 2)
        assert torch.allclose(out[0, 0], torch.zeros(2))
        assert torch.allclose(
            out[0, 1], torch.logaddexp(torch.tensor(4.0), torch.tensor(0.0)).expand(2)
        )
        ckv4 = ckv.unsqueeze(2)
        out4 = fsa._compute_dense_csa_teacher_lse(q, ckv4, lse, 1.0, 2)
        assert torch.allclose(out4, out)

    def test_compute_full_csa_teacher_lse(self, monkeypatch):
        q_bshd = torch.ones(1, 2, 2, 4)
        q_flat = torch.ones(2, 2, 4)
        full_kv = torch.ones(4, 4)
        ckv = torch.ones(1, 1, 4)
        sink = torch.zeros(2)
        window = torch.zeros(2, 1, dtype=torch.int64)
        monkeypatch.setattr(fsa, 'csa_teacher_lse_unsupported_reason', lambda *a: 'no kernel')
        with pytest.raises(RuntimeError, match='requires the Triton teacher-LSE'):
            fsa._compute_full_csa_teacher_lse(q_bshd, q_flat, full_kv, ckv, sink, window, 1.0, 4)
        captured = {}

        def fake_fused(*args, **kwargs):
            captured['args'] = args
            captured['kwargs'] = kwargs
            return 'teacher'

        monkeypatch.setattr(fsa, 'csa_teacher_lse_unsupported_reason', lambda *a: None)
        monkeypatch.setattr(fsa, 'fused_csa_teacher_lse', fake_fused)
        out = fsa._compute_full_csa_teacher_lse(q_bshd, q_flat, full_kv, ckv, sink, window, 1.0, 4)
        assert out == 'teacher'
        assert captured['kwargs'] == {'batch_size': 1, 'seqlen_q': 2}

    def test_local_to_global_flat_and_compact(self):
        local = torch.tensor(
            [[[0, 1], [2, -1], [3, 0]], [[1, 0], [0, -1], [2, 3]]], dtype=torch.int32
        )
        flat = fsa.local_to_global_flat(local, 2)
        assert flat.tolist() == [[0, 2], [3, 1], [4, -1], [1, -1], [6, 0], [5, 7]]
        assert flat.dtype == torch.int32
        with pytest.raises(AssertionError):
            fsa.local_to_global_flat(local, 3)
        compact, lengths = fsa._compact_flat_topk_idxs(
            torch.tensor([[3, -1, 1, -1], [-1, -1, -1, -1]])
        )
        assert compact.tolist() == [[3, 1, -1, -1], [-1, -1, -1, -1]]
        assert lengths.tolist() == [2, 0]
        with pytest.raises(ValueError, match='must be 2-D'):
            fsa._compact_flat_topk_idxs(torch.zeros(2, 2, 2, dtype=torch.int64))

    def test_build_flat_topk_idxs(self):
        g1 = torch.tensor([[[0, -1], [1, 0]], [[2, 3], [-1, 1]]], dtype=torch.int32)
        g2 = torch.tensor([[[1], [-1]], [[0], [2]]], dtype=torch.int32)
        idx, length = fsa.build_flat_topk_idxs(g1, g2, batch_size=2, compact=False)
        assert idx.shape == (4, 3) and length is None
        idx_c, length_c = fsa.build_flat_topk_idxs(g1, g2, batch_size=2, compact=True)
        assert idx_c.shape == (4, 3) and length_c.shape == (4,)
        assert length_c.dtype == torch.int32

    def test_sbhd_to_bshd_indexer_inputs(self):
        q = torch.randn(2, 3, 2, 4)
        k = torch.randn(5, 3, 4)
        w = torch.randn(2, 3, 2)
        qb, kb, wb, wb_scaled = fsa._sbhd_to_bshd_indexer_inputs(q, k, w, 1.0)
        assert qb.shape == (3, 2, 2, 4)
        assert kb.shape == (3, 5, 4)
        assert wb.shape == (3, 2, 2)
        assert wb_scaled is wb
        qb, kb, wb, wb_scaled = fsa._sbhd_to_bshd_indexer_inputs(q, k, w, 0.5)
        assert torch.allclose(wb_scaled, wb * 0.5)
        assert wb_scaled.dtype == wb.dtype

    def test_csa_sparse_attn_shape_validation(self):
        with pytest.raises(ValueError, match='Packed CSA requires query'):
            psa.csa_sparse_attn(
                torch.zeros(2, 2),
                torch.zeros(2, 2),
                torch.zeros(2),
                torch.zeros(2, 2, dtype=torch.int32),
                1.0,
            )
        with pytest.raises(ValueError, match='KV \\[tokens, dim\\]'):
            psa.csa_sparse_attn(
                torch.zeros(2, 2, 2),
                torch.zeros(2, 2, 2),
                torch.zeros(2),
                torch.zeros(2, 2, dtype=torch.int32),
                1.0,
            )

    def test_kl_loss_from_target_predict(self):
        target = torch.tensor([[[0.25, 0.75]]])
        predict = torch.tensor([[[0.5, 0.5]]])
        topk = torch.tensor([[[0, 1]]])
        loss = fsa._kl_loss_from_target_predict(target, predict, topk, 2.0)
        expected = 2.0 * (
            0.25 * torch.log(torch.tensor(0.25 / 0.5)) + 0.75 * torch.log(torch.tensor(0.75 / 0.5))
        )
        assert torch.allclose(loss, expected)
        per_token = fsa._kl_loss_from_target_predict(
            target, predict, topk, 1.0, calculate_per_token_loss=True
        )
        assert torch.allclose(per_token, expected / 2.0)
        invalid = torch.tensor([[[-1, -1]]])
        assert fsa._kl_loss_from_target_predict(target, predict, invalid, 2.0).item() == 0.0

    def test_kl_loss_from_dense_scores(self):
        attn = torch.tensor([[[1.0, 0.0]]])
        l1 = torch.tensor([[1.0]])
        idx_score = torch.tensor([[[0.0, float('-inf')]]])
        idx_lse = torch.tensor([[0.0]])
        loss = fsa._kl_loss_from_dense_scores(attn, l1, idx_score, idx_lse, 3.0)
        assert loss.item() == 0.0
        invalid = fsa._kl_loss_from_dense_scores(
            attn, torch.tensor([[0.0]]), idx_score, torch.tensor([[float('-inf')]]), 3.0
        )
        assert invalid.item() == 0.0
        attn2 = torch.tensor([[[0.5, 0.5]]])
        l1_2 = torch.tensor([[1.0]])
        idx2 = torch.tensor([[[0.0, 0.0]]])
        lse2 = torch.tensor([[0.0]])
        v = fsa._kl_loss_from_dense_scores(attn2, l1_2, idx2, lse2, 1.0)
        assert v.item() != 0.0
        per_token = fsa._kl_loss_from_dense_scores(
            torch.cat((attn2, attn2)),
            torch.cat((l1_2, l1_2)),
            torch.cat((idx2, idx2)),
            torch.cat((lse2, lse2)),
            1.0,
            calculate_per_token_loss=True,
        )
        assert torch.allclose(per_token, 2 * v)


class TestPackedSparseAttentionHelpers:

    def test_wait_for_deferred_reduce_scatter(self):
        state = psa._DeferredReduceScatterState('range')
        with pytest.raises(RuntimeError, match='not launched'):
            x0 = torch.ones(2, requires_grad=True)
            out = psa.defer_reduce_scatter_wait(x0, 'range')[0]
            out.backward(torch.ones(2))
        handle = SimpleNamespace(wait=lambda: torch.tensor([4.0, 5.0]))
        x = torch.ones(2, requires_grad=True)
        out, state = psa.defer_reduce_scatter_wait(x, 'custom_range')
        state.handle = handle
        out.backward(torch.ones(2))
        assert torch.equal(x.grad, torch.tensor([4.0, 5.0]))
        assert state.handle is None

    def test_validate_kv_reconstruction_parts(self):
        kv = torch.zeros(3, 2, 4)
        parts = (torch.zeros(0, 2, 4), torch.zeros(1, 2, 4), torch.zeros(2, 2, 4))
        psa._validate_kv_reconstruction_parts(kv, parts)
        with pytest.raises(ValueError, match='boundary, local, and compressed'):
            psa._validate_kv_reconstruction_parts(kv, parts[:2])
        with pytest.raises(TypeError, match='must be a torch.Tensor'):
            psa._validate_kv_reconstruction_parts(kv, (0, parts[1], parts[2]))
        with pytest.raises(ValueError, match='match kv device and dtype'):
            psa._validate_kv_reconstruction_parts(
                kv, (torch.zeros(0, 2, 4, dtype=torch.float64), parts[1], parts[2])
            )
        with pytest.raises(ValueError, match='incompatible shape'):
            psa._validate_kv_reconstruction_parts(
                kv, (torch.zeros(0, 2, 4), torch.zeros(1, 2, 3), parts[2])
            )
        with pytest.raises(ValueError, match='unexpected total row count'):
            psa._validate_kv_reconstruction_parts(
                kv, (torch.zeros(0, 2, 4), torch.zeros(1, 2, 4), torch.zeros(1, 2, 4))
            )

    def test_thd_to_fake_bshd_and_scale_indexer_grads(self):
        a, b = torch.zeros(2, 3, 4), torch.zeros(2, 4)
        out = psa._thd_to_fake_bshd(a, b)
        assert out[0].shape == (1, 2, 3, 4) and out[1].shape == (1, 2, 4)
        assert psa._scale_indexer_grads(torch.tensor(2.0)) == ()
        g1 = torch.ones(2, 2)
        g2 = torch.ones(2, 2, dtype=torch.float64)
        res = psa._scale_indexer_grads(torch.tensor(2.0), g1, g2)
        assert torch.allclose(res[0], torch.full((2, 2), 2.0))
        assert res[1].dtype == torch.float64
        assert torch.allclose(res[1], torch.full((2, 2), 2.0, dtype=torch.float64))
