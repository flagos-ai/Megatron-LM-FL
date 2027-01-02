# Copyright (c) 2026, BAAI. All rights reserved.
"""Pure helper coverage for cuDNN/FlashMLA DSA kernel wrappers."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels as dk


class TestDsaKernelHelpers:

    def test_assert_and_value_layout_helpers(self):
        dk._assert_supported_indexer_scoring(True)
        with pytest.raises(RuntimeError, match='dsa_indexer_scoring_relu=True'):
            dk._assert_supported_indexer_scoring(False)
        assert dk._supports_flash_mla_value_layout(512, 512) is True
        assert dk._supports_flash_mla_value_layout(1024, 512) is True
        assert dk._supports_flash_mla_value_layout(512, 256) is False
        assert dk._supports_flash_mla_value_layout(256, 512) is False

    def test_get_multi_packed_cp_thd_metadata(self):
        q = torch.tensor([0, 2], dtype=torch.int32)
        kv = torch.tensor([0, 3], dtype=torch.int32)
        packed = PackedSeqParams(
            qkv_format='thd', cu_seqlens_q=q, cu_seqlens_kv=kv, max_seqlen_q=2, max_seqlen_kv=3
        )
        assert dk._get_multi_packed_cp_thd_metadata(False, packed, False, 2) == (
            None,
            None,
            None,
            None,
        )
        assert dk._get_multi_packed_cp_thd_metadata(True, None, False, 2) == (
            None,
            None,
            None,
            None,
        )
        assert dk._get_multi_packed_cp_thd_metadata(True, packed, True, 2) == (
            None,
            None,
            None,
            None,
        )
        assert dk._get_multi_packed_cp_thd_metadata(True, packed, False, 1) == (
            None,
            None,
            None,
            None,
        )
        out_q, out_kv, max_q, max_kv = dk._get_multi_packed_cp_thd_metadata(True, packed, False, 2)
        assert out_q is q and out_kv is kv and max_q == 2 and max_kv == 3

    def test_bytes_chunk_and_causal_seq_lens(self):
        assert dk._bytes_to_chunk_rows(100, 10, 1000, 1) == 100
        assert dk._bytes_to_chunk_rows(100, 10, 1000, 512) == 100
        assert dk._bytes_to_chunk_rows(100, 10, 10000, 512) == 100
        assert dk._bytes_to_chunk_rows(100, 10, 4000, 512) == 100
        assert dk._bytes_to_chunk_rows(100, 10, 2000, 512) == 100
        assert dk._bytes_to_chunk_rows(100, 10, 1024, 512) == 100
        assert dk._bytes_to_chunk_rows(1000, 10, 51200, 512) == 1000
        assert dk._bytes_to_chunk_rows(1000, 10, 51200, 1) == 1000
        assert dk._bytes_to_chunk_rows(10, 0, 100, 1) == 10
        q_pos = torch.tensor([0, 1, 2, 3])
        assert dk._causal_seq_lens(q_pos, 2, 3).tolist() == [0, 1, 1, 2]
        assert dk._causal_seq_lens(torch.tensor([10]), 2, 3).tolist() == [3]

    def test_topk_tie_break_helpers(self):
        scores = torch.zeros(1, 4)
        biased = dk._add_indexer_topk_tie_break(scores)
        assert biased.shape == (1, 4)
        assert biased[0, 0] > biased[0, 1] > biased[0, 2] > biased[0, 3]
        assert (scores == 0).all()
        inplace = scores.clone()
        returned = dk._add_indexer_topk_tie_break(inplace, inplace=True)
        assert returned is inplace
        assert inplace[0, 0] > inplace[0, 1]
        assert dk._add_indexer_topk_tie_break(torch.zeros(1, 1)) is not None
        assert dk._use_dense_indexer_topk_tie_break(torch.zeros(1, 4), 2) is True
        assert dk._use_dense_indexer_topk_tie_break(torch.zeros(1, 4), 4) is False
        selected = biased[:, [0, 1, 2]]
        indices = torch.tensor([[0, 1, 2]])
        removed = dk._remove_indexer_topk_tie_break(selected, indices, 4)
        assert torch.allclose(removed, torch.zeros_like(removed), atol=1e-12)
        neg = torch.tensor([[-1, 2]])
        vals = torch.tensor([[1.0, 0.0]])
        assert torch.equal(dk._remove_indexer_topk_tie_break(vals, neg, 1), vals)
        assert torch.equal(dk._remove_indexer_topk_tie_break(vals, neg, 4)[0, 0], vals[0, 0])
        assert dk._remove_indexer_topk_tie_break(vals, neg, 4)[0, 1] < vals[0, 1]

    def test_compute_indexer_scores_chunk_with_global_rows(self):
        k = torch.ones(1, 4, 1, 4)
        q = torch.ones(1, 2, 2, 4)
        w = torch.ones(1, 2, 2)
        scores = dk._compute_indexer_scores_chunk_with_global_rows(
            q, k, w, row_start=0, indexer_ratio=2, sm_scale=0.5
        )
        assert scores.shape == (1, 2, 4)
        assert torch.isinf(scores[0, 0]).all() and (scores[0, 0] < 0).all()
        assert scores[0, 1, 0].item() == 4.0
        assert torch.isinf(scores[0, 1, 1:]).all() and (scores[0, 1, 1:] < 0).all()
        with pytest.raises(RuntimeError, match='ratio must be positive'):
            dk._compute_indexer_scores_chunk_with_global_rows(
                q, k, w, row_start=0, indexer_ratio=0, sm_scale=1.0
            )
        with pytest.raises(RuntimeError, match='one key head'):
            dk._compute_indexer_scores_chunk_with_global_rows(
                q, torch.ones(1, 4, 2, 4), w, row_start=0, indexer_ratio=2, sm_scale=1.0
            )
        with pytest.raises(RuntimeError, match='seq_lens must have shape'):
            dk._compute_indexer_scores_chunk_with_global_rows(
                q, k, w, row_start=0, indexer_ratio=2, sm_scale=1.0, seq_lens=torch.tensor([1])
            )
        explicit = dk._compute_indexer_scores_chunk_with_global_rows(
            q,
            k,
            w,
            row_start=0,
            indexer_ratio=2,
            sm_scale=1.0,
            seq_lens=torch.tensor([2, 4]),
            key_positions=torch.tensor([0, 1, 2, 3]),
        )
        assert torch.isfinite(explicit[0, 0, :2]).all()
        assert (explicit[0, 0, 2:] == float('-inf')).all()

    def test_indexer_top_k_wrapper_chunked(self, monkeypatch):
        calls = []

        def fake_topk(scores, seq_lens, top_k, next_n, return_val):
            calls.append((scores.shape[0], top_k, return_val))
            return {
                'indices': torch.zeros((scores.shape[0], top_k), dtype=torch.int32),
                'values': torch.ones((scores.shape[0], top_k)) if return_val else None,
            }

        dummy = SimpleNamespace(indexer_top_k_wrapper=fake_topk)
        monkeypatch.setattr(dk, '_cudnn_dsa', dummy)
        monkeypatch.setattr(dk, '_TOPK_WRAPPER_MAX_SCRATCH_BYTES', 4)
        monkeypatch.setattr(dk, '_TOPK_WRAPPER_ROW_ALIGNMENT', 1)
        scores = torch.zeros(4, 8)
        seq_lens = torch.full((4,), 8, dtype=torch.int32)
        out = dk._indexer_top_k_wrapper_chunked(scores, seq_lens, 2, False)
        assert out['indices'].shape == (4, 2) and out['values'] is None
        assert len(calls) > 1
        out = dk._indexer_top_k_wrapper_chunked(scores, seq_lens, 2, True)
        assert out['values'].shape == (4, 2)

        def fake_missing_values(scores, seq_lens, top_k, next_n, return_val):
            return {
                'indices': torch.zeros((scores.shape[0], top_k), dtype=torch.int32),
                'values': None,
            }

        monkeypatch.setattr(
            dk, '_cudnn_dsa', SimpleNamespace(indexer_top_k_wrapper=fake_missing_values)
        )
        with pytest.raises(RuntimeError, match='did not return values'):
            dk._indexer_top_k_wrapper_chunked(scores, seq_lens, 2, True)

    def test_local_global_and_topk_compaction(self):
        local = torch.tensor(
            [[[0, 1], [2, -1], [3, 0]], [[1, 0], [0, -1], [2, 3]]], dtype=torch.int32
        )
        flat = dk._local_to_global_flat(local, 2)
        assert flat.tolist() == [[0, 2], [3, 1], [4, -1], [1, -1], [6, 0], [5, 7]]
        assert dk._trailing_positions(torch.zeros(2, 3)).tolist() == [[0, 1, 2]]
        order = dk._stable_compaction_order(torch.tensor([[False, True, False, True]]))
        assert order.shape == (1, 4)
        compacted, lengths = dk._compact_valid_topk_indices(
            torch.tensor([[-1, 5, -1, 2]], dtype=torch.int32)
        )
        assert compacted.tolist() == [[5, 2, -1, -1]]
        assert lengths.tolist() == [2]
        with pytest.raises(RuntimeError, match='same shape'):
            dk._compact_valid_topk_indices_and_scores(
                torch.zeros(1, 2, dtype=torch.int32), torch.zeros(1, 3)
            )
        indices, lengths, scores = dk._compact_valid_topk_indices_and_scores(
            torch.tensor([[-1, 5, -1, 2]], dtype=torch.int32),
            torch.tensor([[-float('inf'), 0.5, 9.0, 0.2]]),
        )
        assert indices.tolist() == [[5, 2, -1, -1]]
        assert lengths.tolist() == [2]
        assert torch.allclose(scores[0, :2], torch.tensor([0.5, 0.2]))
        assert scores[0, 2].item() == torch.finfo(torch.float32).min

    def test_sort_prepare_and_bounds(self):
        sorted_idx = dk._sort_valid_topk_indices_by_index(
            torch.tensor([[3, 1, -1, -1]], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            4,
        )
        assert sorted_idx.tolist() == [[1, 3, -1, -1]]
        si, ss = dk._sort_valid_topk_indices_and_scores_by_index(
            torch.tensor([[3, 1, -1, -1]], dtype=torch.int32),
            torch.tensor([[0.3, 0.1, 0.9, 0.9]]),
            torch.tensor([2], dtype=torch.int32),
            4,
        )
        assert si.tolist() == [[1, 3, -1, -1]]
        assert torch.allclose(ss[0, :2], torch.tensor([0.1, 0.3]))
        assert ss[0, 2:].tolist() == [torch.finfo(torch.float32).min] * 2
        prepared, plen = dk._prepare_attention_topk_indices(
            torch.tensor([[-1, 3, 1, -1]], dtype=torch.int32), 4
        )
        assert prepared.tolist() == [[1, 3, -1, -1]]
        assert plen.tolist() == [2]
        assert prepared.dtype == torch.int32
        topk = torch.tensor([[[0, 2, -1, 5]]])
        seq_lens = torch.tensor([[2]])
        bounds = dk._topk_in_bounds(topk, None, None, None, seq_lens, False, 4, 1, 1)
        assert bounds.tolist() == [[[True, False, False, False]]]
        starts = torch.tensor([1])
        ends = torch.tensor([3])
        bounds = dk._topk_in_bounds(
            torch.tensor([[[0, 1, 2, 3]]]), starts, ends, None, torch.tensor([[4]]), True, 4, 1, 1
        )
        assert bounds.tolist() == [[[False, True, True, False]]]
        bounds = dk._topk_in_bounds(
            torch.tensor([[[0, 1, 2, 3]]]),
            torch.tensor([5]),
            torch.tensor([25]),
            torch.tensor([0, 10, 20, 30]),
            torch.tensor([[4]]),
            False,
            4,
            1,
            1,
        )
        assert bounds.tolist() == [[[False, True, True, False]]]

    def test_head_padding_helpers(self, monkeypatch):
        monkeypatch.setattr(dk, '_current_sm', lambda: (10, 0))
        assert dk._flash_mla_head_padding(64) == 64
        assert dk._flash_mla_head_padding(32) == 64
        assert dk._flash_mla_head_padding(128) == 128
        assert dk._flash_mla_head_padding(16) == 64
        assert dk._flash_mla_head_padding(96) is None
        assert dk._flash_mla_head_padding(256) == 256
        assert dk._get_head_padding(32) == 64
        with pytest.raises(RuntimeError, match='divide 128'):
            dk._get_head_padding(96)
        monkeypatch.setattr(dk, '_current_sm', lambda: (9, 0))
        assert dk._flash_mla_head_padding(32) == 64
        assert dk._flash_mla_head_padding(48) is None
        assert dk._get_head_padding(16) == 64
        with pytest.raises(RuntimeError, match='divide 64'):
            dk._get_head_padding(48)
        monkeypatch.setattr(dk, '_current_sm', lambda: (8, 0))
        assert dk._flash_mla_head_padding(64) is None
        with pytest.raises(RuntimeError, match='SM90\\+'):
            dk._get_head_padding(64)
        assert dk._flash_mla_supports_head_count(torch.zeros(1, 1, 3, 4)) is True

    def test_pad_and_slice_helpers(self):
        q = torch.ones(1, 2, 3, 4)
        w = torch.ones(1, 2, 3)
        qp, wp, actual = dk._pad_indexer_heads_for_backward(q, w)
        assert qp.shape == (1, 2, 64, 4) and wp.shape == (1, 2, 64)
        assert actual == 3
        assert (qp[:, :, :3] == 1).all() and (qp[:, :, 3:] == 0).all()
        q64 = torch.ones(1, 2, 64, 4)
        w64 = torch.ones(1, 2, 64)
        q_out, w_out, actual = dk._pad_indexer_heads_for_backward(q64, w64)
        assert q_out is q64 and w_out is w64 and actual == 64
        gq, gw = dk._slice_indexer_backward_head_grads(qp, wp, 3)
        assert gq.shape == (1, 2, 3, 4) and gw.shape == (1, 2, 3)
        same_q, same_w = dk._slice_indexer_backward_head_grads(q64, w64, 64)
        assert same_q is q64 and same_w is w64
        attn = torch.ones(1, 2, 3)
        idx = torch.ones(1, 2, 3)
        topk = torch.tensor([[[-1, 1, 2], [-1, 1, 2]]], dtype=torch.int32)
        a, i, t = dk._pad_sparse_backward_topk(attn, idx, topk, 4)
        assert a.shape == (1, 2, 4) and i.shape == (1, 2, 4) and t.shape == (1, 2, 4)
        assert t[0, 0, 0].item() == 0 and t[0, 0, 3].item() == 0
        a0, i0, t0 = dk._pad_sparse_backward_topk(attn, idx, topk, 3)
        assert t0.tolist() == [[[0, 1, 2], [0, 1, 2]]]

    def test_attn_target_head_padding_and_dense_lse(self, monkeypatch):
        q = torch.ones(1, 2, 3, 4)
        lse = torch.ones(1, 2, 3)
        qp, lp, padded = dk._pad_attn_target_heads(q, lse)
        assert padded == 8 and qp.shape == (1, 2, 8, 4) and lp.shape == (1, 2, 8)
        assert torch.isinf(lp[:, :, 3:]).all() and (lp[:, :, 3:] > 0).all()
        q8 = torch.ones(1, 2, 8, 4)
        lse8 = torch.ones(1, 2, 8)
        q_out, lse_out, padded = dk._pad_attn_target_heads(q8, lse8)
        assert q_out is q8 and lse_out is lse8 and padded == 8
        qa = torch.ones(1, 2, 2, 4)
        ka = torch.ones(1, 4, 1, 4)
        lse_out = dk._compute_dense_attn_lse(qa, ka, 1.0, 2)
        assert lse_out.shape == (1, 2, 2)
        assert torch.allclose(lse_out[0, 0], torch.full((2,), 4.0))
        assert torch.allclose(lse_out[0, 1], torch.full((2,), 4.0 + torch.log(torch.tensor(2.0))))
        with pytest.raises(RuntimeError, match='batch sizes must match'):
            dk._compute_dense_attn_lse(qa, torch.ones(2, 4, 1, 4), 1.0, 2)
        with pytest.raises(RuntimeError, match='query-head count must equal'):
            dk._compute_dense_attn_lse(qa, ka, 1.0, 1)
        assert dk._dense_attn_lse_chunk_rows(1, 2, 4, 3) >= 1

    def test_kl_loss_from_dense_scores_wrapper(self):
        attn = torch.tensor([[[1.0, 0.0]]])
        l1 = torch.tensor([[1.0]])
        idx_score = torch.tensor([[[0.0, float('-inf')]]])
        idx_lse = torch.tensor([[0.0]])
        loss = dk._kl_loss_from_dense_scores(attn, l1, idx_score, idx_lse, 3.0)
        assert loss.item() == 0.0
        invalid = dk._kl_loss_from_dense_scores(
            attn, torch.tensor([[0.0]]), idx_score, torch.tensor([[float('-inf')]]), 3.0
        )
        assert invalid.item() == 0.0
        attn2 = torch.tensor([[[0.5, 0.5]]])
        idx2 = torch.tensor([[[0.0, 0.0]]])
        v = dk._kl_loss_from_dense_scores(
            attn2, torch.tensor([[1.0]]), idx2, torch.tensor([[0.0]]), 1.0
        )
        assert v.item() != 0.0
        per_token = dk._kl_loss_from_dense_scores(
            torch.cat((attn2, attn2)),
            torch.tensor([[1.0], [1.0]]),
            torch.cat((idx2, idx2)),
            torch.tensor([[0.0], [0.0]]),
            1.0,
            calculate_per_token_loss=True,
        )
        assert torch.allclose(per_token, 2 * v)

    def test_run_fused_dsa_attention_early_returns(self, monkeypatch):
        config = SimpleNamespace(kv_lora_rank=512)
        q = torch.zeros(4, 1, 2, 16)
        key = torch.zeros(4, 1, 1, 512)
        val = torch.zeros(4, 2, 512)
        params = dict(
            config=config,
            query=q,
            key=key,
            value=None,
            up_v_weight=torch.zeros(2, 4, 512),
            q_indexer=torch.zeros(4, 1, 2, 8),
            k_indexer=torch.zeros(4, 1, 8),
            indexer_weights=torch.zeros(4, 1, 2),
            indexer_topk=2,
            softmax_scale=1.0,
            loss_coeff=0.0,
            sparse_loss=False,
            calculate_per_token_loss=False,
            absorbed_mla=True,
            cp_size=1,
            attn_mask_type=AttnMaskType.causal,
            packed_seq_params=None,
            varlen_starts=None,
            varlen_ends=None,
            key_positions=None,
            query_valid_rows=None,
            use_relu=True,
            pg_collection=None,
        )
        with pytest.raises(RuntimeError, match='dsa_indexer_scoring_relu=True'):
            dk.run_fused_dsa_attention(**{**params, 'use_relu': False})
        assert dk.run_fused_dsa_attention(**{**params, 'absorbed_mla': False}) is None
        assert dk.run_fused_dsa_attention(**{**params, 'value': val}) is None
        assert (
            dk.run_fused_dsa_attention(**{**params, 'attn_mask_type': AttnMaskType.no_mask}) is None
        )
        assert dk.run_fused_dsa_attention(**{**params, 'key': torch.zeros(4, 1, 2, 512)}) is None
        assert (
            dk.run_fused_dsa_attention(**{**params, 'config': SimpleNamespace(kv_lora_rank=0)})
            is None
        )
        assert dk.run_fused_dsa_attention(**{**params, 'up_v_weight': None}) is None
        assert dk.run_fused_dsa_attention(**{**params, 'key': torch.zeros(4, 1, 1, 256)}) is None
        assert (
            dk.run_fused_dsa_attention(
                **{**params, 'varlen_starts': torch.zeros(4, dtype=torch.int32)}
            )
            is None
        )
        assert (
            dk.run_fused_dsa_attention(
                **{
                    **params,
                    'varlen_starts': torch.zeros(4, dtype=torch.int32),
                    'varlen_ends': torch.ones(4, dtype=torch.int32),
                    'loss_coeff': 1.0,
                    'sparse_loss': False,
                }
            )
            is None
        )
        assert (
            dk.run_fused_dsa_attention(
                **{
                    **params,
                    'varlen_starts': torch.zeros(4, dtype=torch.int32),
                    'varlen_ends': torch.ones(4, dtype=torch.int32),
                    'key_positions': torch.arange(4),
                }
            )
            is None
        )
        assert dk.run_fused_dsa_attention(**{**params, 'key': torch.zeros(5, 1, 1, 512)}) is None

        captured = {}

        def fake_fused(*args, **kwargs):
            captured['args'] = args
            captured['kwargs'] = kwargs
            return torch.ones(args[0].shape[0], args[0].shape[1], args[0].shape[2], 512), None

        monkeypatch.setattr(dk, 'fused_indexer_sparse_attn', fake_fused)
        out = dk.run_fused_dsa_attention(**params)
        assert out is not None
        output, indexer_loss = out
        assert output.shape == (4, 1, 8)
        assert indexer_loss is None
        assert captured['args'][5] == 2
        assert captured['kwargs']['d_v'] == 512
        assert captured['kwargs']['tp_group'] is None

    def test_run_fused_qk_topk_early_returns(self):
        q = torch.zeros(4, 1, 2, 8)
        k = torch.zeros(4, 1, 8)
        w = torch.zeros(4, 1, 2)
        starts = torch.zeros(4, dtype=torch.int32)
        ends = torch.ones(4, dtype=torch.int32)
        with pytest.raises(RuntimeError, match='dsa_indexer_scoring_relu=True'):
            dk.run_fused_qk_topk(q, k, w, 2, starts, ends, 64, use_relu=False)
        assert dk.run_fused_qk_topk(q[0], k, w, 2, starts, ends, 64) is None
        assert dk.run_fused_qk_topk(q, torch.zeros(4, 2, 8), w, 2, starts, ends, 64) is None
        assert dk.run_fused_qk_topk(q, k, w[0], 2, starts, ends, 64) is None
        assert dk.run_fused_qk_topk(q, k, torch.zeros(4, 1, 3), 2, starts, ends, 64) is None
        assert dk.run_fused_qk_topk(q, k, w, 2, None, ends, 64) is None
