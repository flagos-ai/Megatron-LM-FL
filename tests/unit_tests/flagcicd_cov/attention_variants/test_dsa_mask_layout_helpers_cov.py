# Copyright (c) 2026, BAAI. All rights reserved.
"""Data-parallel and sparse-attention masking/layout pure-logic helpers."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant import dsa_layout, dsa_masking

DEV = torch.device('cpu')


class TestCausalMaskHelpers:

    def test_build_causal_mask_from_positions(self):
        q = torch.tensor([0, 2, 4], dtype=torch.int64)
        k = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64)
        mask = dsa_masking.build_causal_mask_from_positions(q, k)
        assert mask.shape == (3, 5)
        expected_valid = k.unsqueeze(0) <= q.unsqueeze(1)
        assert torch.equal(torch.isfinite(mask), expected_valid)
        assert (mask[~expected_valid] == float('-inf')).all()

    def test_build_causal_mask_from_positions_rejects_bad_inputs(self):
        with pytest.raises(AssertionError, match='integer tensor'):
            dsa_masking.build_causal_mask_from_positions(
                torch.tensor([0.0]), torch.tensor([0], dtype=torch.int64)
            )
        with pytest.raises(AssertionError, match='same device'):
            dsa_masking.build_causal_mask_from_positions(
                torch.tensor([0], dtype=torch.int64),
                torch.empty(2, dtype=torch.int64, device='meta'),
            )

    def test_generate_varlen_mask_params(self):
        cu = torch.tensor([0, 3, 5], dtype=torch.int32)
        starts, ends = dsa_masking.generate_varlen_mask_params(cu)
        assert starts.tolist() == [0, 0, 0, 3, 3]
        assert ends.tolist() == [1, 2, 3, 4, 5]
        assert starts.dtype == torch.int64 and ends.dtype == torch.int64
        with pytest.raises(AssertionError, match='invalid cu_seqlens'):
            dsa_masking.generate_varlen_mask_params(torch.tensor([0]))
        with pytest.raises(AssertionError, match='invalid cu_seqlens'):
            dsa_masking.generate_varlen_mask_params(torch.zeros((2, 2), dtype=torch.int64))

    def test_generate_varlen_mask_params_for_positions(self):
        cu = torch.tensor([0, 2, 5], dtype=torch.int64)
        pos = torch.tensor([1, 2, 4], dtype=torch.int32)
        starts, ends = dsa_masking.generate_varlen_mask_params_for_positions(cu, pos)
        assert starts.tolist() == [0, 2, 2]
        assert ends.tolist() == [2, 3, 5]
        with pytest.raises(AssertionError, match='integer'):
            dsa_masking.generate_varlen_mask_params_for_positions(cu, torch.tensor([1.0, 2.0]))

    def test_build_valid_mask_from_starts_ends(self):
        starts = torch.tensor([0, 2], dtype=torch.int32)
        ends = torch.tensor([2, 4], dtype=torch.int32)
        key_pos = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        valid = dsa_masking.build_valid_mask_from_starts_ends(starts, ends, key_pos)
        assert valid.dtype == torch.bool
        assert valid.tolist() == [[True, True, False, False], [False, False, True, True]]
        with pytest.raises(AssertionError, match='shape mismatch'):
            dsa_masking.build_valid_mask_from_starts_ends(starts[:1], ends, key_pos)
        with pytest.raises(AssertionError, match='starts must be int'):
            dsa_masking.build_valid_mask_from_starts_ends(starts.float(), ends, key_pos)

    def test_apply_starts_ends_mask_to_scores(self):
        starts = torch.tensor([0], dtype=torch.int64)
        ends = torch.tensor([2], dtype=torch.int64)
        key_pos = torch.tensor([0, 1, 2], dtype=torch.int64)
        scores3 = torch.zeros(2, 1, 3)
        out3 = dsa_masking.apply_starts_ends_mask_to_scores(scores3, starts, ends, key_pos)
        assert torch.isfinite(out3[..., :2]).all()
        assert (out3[..., 2] == float('-inf')).all()
        scores4 = torch.zeros(2, 2, 1, 3)
        out4 = dsa_masking.apply_starts_ends_mask_to_scores(scores4, starts, ends, key_pos)
        assert out4.shape == (2, 2, 1, 3)
        assert (out4[..., 2] == float('-inf')).all()
        with pytest.raises(ValueError, match='Unsupported scores ndim'):
            dsa_masking.apply_starts_ends_mask_to_scores(torch.zeros(1, 3), starts, ends, key_pos)


class TestTopKAndMaskPreparation:

    def test_sort_topk_by_index(self):
        indices = torch.tensor([[3, 1, 0], [0, 2, 5]], dtype=torch.int64)
        valid = torch.tensor([[True, False, True], [False, True, False]])
        scores = torch.tensor([[0.3, -1.0, 0.1], [9.0, 0.2, 8.0]])
        sorted_idx, sorted_scores = dsa_masking.sort_topk_by_index(
            indices, valid, sk=6, topk_scores=scores, invalid_score=-5.0
        )
        assert sorted_idx.tolist() == [[0, 3, -1], [2, -1, -1]]
        assert torch.allclose(sorted_scores, torch.tensor([[0.1, 0.3, -5.0], [0.2, -5.0, -5.0]]))
        sorted_only, none_scores = dsa_masking.sort_topk_by_index(indices, valid, sk=6)
        assert none_scores is None
        assert sorted_only.tolist() == [[0, 3, -1], [2, -1, -1]]

    def test_sort_topk_by_index_validation(self):
        indices = torch.zeros(1, 2, dtype=torch.int64)
        valid = torch.ones(1, 2, dtype=torch.bool)
        with pytest.raises(ValueError, match='valid_mask must be boolean'):
            dsa_masking.sort_topk_by_index(indices, valid.int(), sk=2)
        with pytest.raises(ValueError, match='valid_mask must be boolean'):
            dsa_masking.sort_topk_by_index(indices, torch.ones(2, 2, dtype=torch.bool), sk=2)
        with pytest.raises(ValueError, match='topk_scores must match'):
            dsa_masking.sort_topk_by_index(indices, valid, sk=2, topk_scores=torch.zeros(1, 3))

    def test_normalize_varlen_bounds(self):
        mask = torch.zeros(1, 2, 2)
        with pytest.raises(ValueError, match='mutually exclusive'):
            dsa_masking.normalize_varlen_bounds(
                mask=mask,
                varlen_starts=torch.zeros(2, dtype=torch.int64),
                varlen_ends=torch.ones(2, dtype=torch.int64),
                key_positions=None,
                sk=2,
                device=DEV,
            )
        assert dsa_masking.normalize_varlen_bounds(
            mask=None, varlen_starts=None, varlen_ends=None, key_positions=None, sk=2, device=DEV
        ) == (None, None, None)
        with pytest.raises(ValueError, match='varlen_ends is required'):
            dsa_masking.normalize_varlen_bounds(
                mask=None,
                varlen_starts=torch.zeros(2, dtype=torch.int32),
                varlen_ends=None,
                key_positions=None,
                sk=2,
                device=DEV,
            )
        starts, ends, key_pos = dsa_masking.normalize_varlen_bounds(
            mask=None,
            varlen_starts=torch.tensor([0, 1], dtype=torch.int32),
            varlen_ends=torch.tensor([1, 2], dtype=torch.int32),
            key_positions=None,
            sk=3,
            device=DEV,
        )
        assert starts.dtype == torch.int64 and ends.dtype == torch.int64
        assert key_pos.tolist() == [0, 1, 2]
        starts, ends, key_pos = dsa_masking.normalize_varlen_bounds(
            mask=None,
            varlen_starts=torch.tensor([0], dtype=torch.int32),
            varlen_ends=torch.tensor([1], dtype=torch.int32),
            key_positions=torch.tensor([4], dtype=torch.int32),
            sk=3,
            device=DEV,
        )
        assert key_pos.tolist() == [4]

    def test_prepare_additive_mask_variants(self):
        score_mask, attn_mask, index_mask, valid = dsa_masking.prepare_additive_mask(
            None, sq=2, sk=3, b=4, device=DEV
        )
        assert score_mask.shape == (2, 3)
        assert attn_mask.shape == (1, 1, 2, 3)
        assert index_mask.shape == (1, 2, 3)
        assert valid.shape == (4, 2, 3)
        mask2 = torch.zeros(2, 3)
        mask2[0, 2] = float('-inf')
        score_mask, attn_mask, index_mask, valid = dsa_masking.prepare_additive_mask(
            mask2, sq=2, sk=3, b=2, device=DEV
        )
        assert score_mask.shape == (2, 3)
        assert valid[0, 0, 2].item() is False
        mask3 = torch.zeros(2, 2, 3)
        mask3[1, 1, 2] = float('-inf')
        score_mask, attn_mask, index_mask, valid = dsa_masking.prepare_additive_mask(
            mask3, sq=2, sk=3, b=2, device=DEV
        )
        assert attn_mask.shape == (2, 1, 2, 3)
        assert index_mask.shape == (2, 2, 3)
        assert valid[1, 1, 2].item() is False
        with pytest.raises(AssertionError, match='mask dtype must be float32'):
            dsa_masking.prepare_additive_mask(
                torch.zeros(2, 3, dtype=torch.float16), sq=2, sk=3, b=1, device=DEV
            )
        with pytest.raises(AssertionError, match='mask must be 2D or 3D'):
            dsa_masking.prepare_additive_mask(torch.zeros(1, 1, 2, 3), sq=2, sk=3, b=1, device=DEV)
        with pytest.raises(AssertionError, match='mask shape mismatch'):
            dsa_masking.prepare_additive_mask(torch.zeros(2, 4), sq=2, sk=3, b=1, device=DEV)

    def test_prepare_sparse_mask_context_paths(self):
        index_mask, starts, ends, key_pos = dsa_masking.prepare_sparse_mask_context(
            mask=None,
            varlen_starts=torch.tensor([0], dtype=torch.int32),
            varlen_ends=torch.tensor([2], dtype=torch.int32),
            key_positions=None,
            sq=1,
            sk=3,
            b=1,
            device=DEV,
        )
        assert index_mask is None
        assert starts.tolist() == [0] and ends.tolist() == [2]
        assert key_pos.tolist() == [0, 1, 2]
        index_mask, starts, ends, key_pos = dsa_masking.prepare_sparse_mask_context(
            mask=torch.zeros(1, 3),
            varlen_starts=None,
            varlen_ends=None,
            key_positions=None,
            sq=1,
            sk=3,
            b=1,
            device=DEV,
        )
        assert index_mask.shape == (1, 1, 3)
        assert starts is None and ends is None and key_pos is None

    def test_apply_sparse_validity_to_index_mask(self):
        index_mask = torch.zeros(2, 3)
        out = dsa_masking.apply_sparse_validity_to_index_mask(
            index_mask,
            row_mask=None,
            varlen_starts=torch.tensor([0, 1], dtype=torch.int64),
            varlen_ends=torch.tensor([1, 3], dtype=torch.int64),
            key_positions=None,
        )
        assert out.shape == (1, 2, 3)
        assert torch.isfinite(out[0, 0, 0]) and out[0, 0, 1] == float('-inf')
        row_mask = torch.tensor([[0.0, float('-inf'), 0.0]])
        out = dsa_masking.apply_sparse_validity_to_index_mask(
            index_mask[:1],
            row_mask=row_mask,
            varlen_starts=None,
            varlen_ends=None,
            key_positions=None,
        )
        assert out[0, 1].item() == float('-inf')
        with pytest.raises(ValueError, match='row_mask is required'):
            dsa_masking.apply_sparse_validity_to_index_mask(
                index_mask, row_mask=None, varlen_starts=None, varlen_ends=None, key_positions=None
            )

    def test_gather_sparse_topk_validity_and_bias(self):
        idx = torch.tensor([[0, 2], [1, 2]], dtype=torch.int64)
        valid_t = torch.tensor([[True, True], [True, True]])
        out_valid, out_bias = dsa_masking.gather_sparse_topk_validity_and_bias(
            idx_topk=idx,
            valid_t=valid_t,
            bi=0,
            s0=0,
            s1=2,
            row_mask=None,
            varlen_starts=torch.tensor([0, 1], dtype=torch.int64),
            varlen_ends=torch.tensor([2, 2], dtype=torch.int64),
            key_positions=torch.tensor([0, 1, 2], dtype=torch.int64),
            dtype=torch.float32,
        )
        assert out_bias is None
        assert out_valid.tolist() == [[True, False], [True, False]]
        row_mask = torch.zeros(1, 2, 3)
        row_mask[0, 0, 2] = float('-inf')
        out_valid, out_bias = dsa_masking.gather_sparse_topk_validity_and_bias(
            idx_topk=idx,
            valid_t=valid_t,
            bi=0,
            s0=0,
            s1=2,
            row_mask=row_mask,
            varlen_starts=None,
            varlen_ends=None,
            key_positions=None,
            dtype=torch.float32,
        )
        assert out_valid.tolist() == [[True, False], [True, True]]
        assert out_bias[0, 1] == float('-inf')
        row_mask3 = torch.zeros(2, 2, 3)
        row_mask3[1, 1, 1] = float('-inf')
        out_valid, out_bias = dsa_masking.gather_sparse_topk_validity_and_bias(
            idx_topk=idx,
            valid_t=valid_t,
            bi=1,
            s0=0,
            s1=2,
            row_mask=row_mask3,
            varlen_starts=None,
            varlen_ends=None,
            key_positions=None,
            dtype=torch.float32,
        )
        assert out_valid[1, 0].item() is False
        assert out_bias[1, 0] == float('-inf')
        with pytest.raises(ValueError, match='varlen_ends is required'):
            dsa_masking.gather_sparse_topk_validity_and_bias(
                idx_topk=idx,
                valid_t=valid_t,
                bi=0,
                s0=0,
                s1=1,
                row_mask=None,
                varlen_starts=torch.tensor([0]),
                varlen_ends=None,
                key_positions=None,
                dtype=torch.float32,
            )
        with pytest.raises(ValueError, match='key_positions is required'):
            dsa_masking.gather_sparse_topk_validity_and_bias(
                idx_topk=idx,
                valid_t=valid_t,
                bi=0,
                s0=0,
                s1=1,
                row_mask=None,
                varlen_starts=torch.tensor([0]),
                varlen_ends=torch.tensor([1]),
                key_positions=None,
                dtype=torch.float32,
            )
        with pytest.raises(ValueError, match='row_mask is required'):
            dsa_masking.gather_sparse_topk_validity_and_bias(
                idx_topk=idx,
                valid_t=valid_t,
                bi=0,
                s0=0,
                s1=1,
                row_mask=None,
                varlen_starts=None,
                varlen_ends=None,
                key_positions=None,
                dtype=torch.float32,
            )

    def test_scatter_topk_into_index_mask(self):
        index_mask = torch.full((1, 3, 4), float('-inf'))
        topk = torch.tensor([[[0, 2], [1, -1], [3, 0]]], dtype=torch.int32)
        dsa_masking.scatter_topk_into_index_mask(index_mask, topk, seq_chunk_size=2)
        assert index_mask[0, 0, 0] == 0 and index_mask[0, 0, 2] == 0
        assert index_mask[0, 0, 1] == float('-inf')
        assert index_mask[0, 1, 1] == 0 and index_mask[0, 1, 0] == float('-inf')
        assert index_mask[0, 2, 3] == 0 and index_mask[0, 2, 0] == 0
        with pytest.raises(AssertionError, match='shape mismatch'):
            dsa_masking.scatter_topk_into_index_mask(
                index_mask, torch.zeros(1, 2, 2, dtype=torch.int64)
            )


class TestSoftmaxAndQueryRows:

    def test_masked_softmax_family(self):
        logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
        valid = torch.tensor([[True, True, False], [False, False, False]])
        probs = dsa_masking.masked_softmax(logits, valid)
        assert probs[0, 2].item() == 0.0
        assert abs(probs[0, :2].sum().item() - 1.0) < 1e-6
        assert (probs[1] == 0).all()
        probs_inplace = dsa_masking.masked_softmax_inplace(logits.clone(), valid)
        assert torch.allclose(probs, probs_inplace)
        log_probs = dsa_masking.masked_log_softmax(logits, valid)
        assert log_probs[0, 2].item() == 0.0
        assert (log_probs[1] == 0).all()
        assert abs(torch.logsumexp(log_probs[0, :2], dim=-1).item()) < 1e-6

    def test_masked_softmax_family_validation(self):
        with pytest.raises(TypeError, match='floating-point'):
            dsa_masking.masked_softmax(
                torch.ones(1, 2, dtype=torch.int64), torch.ones(1, 2, dtype=torch.bool)
            )
        with pytest.raises(ValueError, match='same shape'):
            dsa_masking.masked_softmax(torch.ones(1, 2), torch.ones(1, 3, dtype=torch.bool))
        with pytest.raises(TypeError, match='floating-point'):
            dsa_masking.masked_softmax_inplace(
                torch.ones(1, 2, dtype=torch.int64), torch.ones(1, 2, dtype=torch.bool)
            )
        with pytest.raises(ValueError, match='same shape'):
            dsa_masking.masked_softmax_inplace(torch.ones(1, 2), torch.ones(1, 3, dtype=torch.bool))
        with pytest.raises(TypeError, match='floating-point'):
            dsa_masking.masked_log_softmax(
                torch.ones(1, 2, dtype=torch.int64), torch.ones(1, 2, dtype=torch.bool)
            )
        with pytest.raises(ValueError, match='same shape'):
            dsa_masking.masked_log_softmax(torch.ones(1, 2), torch.ones(1, 3, dtype=torch.bool))

    def test_normalize_query_valid_rows(self):
        assert dsa_masking.normalize_query_valid_rows(None, b=2, sq=3, device=DEV) is None
        out = dsa_masking.normalize_query_valid_rows(torch.tensor([1, 0, 1]), b=2, sq=3, device=DEV)
        assert out.shape == (2, 3) and out.dtype == torch.bool
        out = dsa_masking.normalize_query_valid_rows(
            torch.tensor([[1, 0, 1]]), b=2, sq=3, device=DEV
        )
        assert out.shape == (2, 3)
        out = dsa_masking.normalize_query_valid_rows(
            torch.tensor([[1, 0, 1], [0, 1, 0]]), b=2, sq=3, device=DEV
        )
        assert out.shape == (2, 3)
        with pytest.raises(ValueError, match='length mismatch'):
            dsa_masking.normalize_query_valid_rows(torch.tensor([1, 0]), b=2, sq=3, device=DEV)
        with pytest.raises(ValueError, match='shape mismatch'):
            dsa_masking.normalize_query_valid_rows(
                torch.zeros(2, 2, dtype=torch.bool), b=2, sq=3, device=DEV
            )
        with pytest.raises(ValueError, match='1D or 2D'):
            dsa_masking.normalize_query_valid_rows(
                torch.zeros(1, 1, 3, dtype=torch.bool), b=1, sq=3, device=DEV
            )

    def test_extract_query_valid_rows_from_packed_seq_params(self):
        assert (
            dsa_masking.extract_query_valid_rows_from_packed_seq_params(None, b=1, sq=2, device=DEV)
            is None
        )
        params = SimpleNamespace(real_token_mask_q=None)
        assert (
            dsa_masking.extract_query_valid_rows_from_packed_seq_params(
                params, b=1, sq=2, device=DEV
            )
            is None
        )
        params = SimpleNamespace(real_token_mask_q=torch.tensor([True, False]))
        out = dsa_masking.extract_query_valid_rows_from_packed_seq_params(
            params, b=3, sq=2, device=DEV
        )
        assert out.shape == (3, 2) and out[2].tolist() == [True, False]


class TestForwardMaskBuilder:

    def test_plain_causal_mask(self):
        mask, varlen, is_plain = dsa_masking.build_dsattention_forward_mask(
            sq=3,
            skv=2,
            b=1,
            device=DEV,
            cp_size=1,
            cp_rank=0,
            cp_comm_type='p2p',
            cp_group=None,
            attn_mask_type=AttnMaskType.causal,
            attention_mask=None,
            position_ids=None,
            packed_seq_params=None,
        )
        assert mask is None and is_plain is True
        starts, ends, key_pos = varlen
        assert starts.tolist() == [0, 0, 0]
        assert ends.tolist() == [1, 2, 2]
        assert key_pos is None

    def test_nonpacked_custom_query_positions(self):
        mask, varlen, is_plain = dsa_masking.build_dsattention_forward_mask(
            sq=2,
            skv=4,
            b=1,
            device=DEV,
            cp_size=1,
            cp_rank=0,
            cp_comm_type='p2p',
            cp_group=None,
            attn_mask_type=AttnMaskType.causal,
            attention_mask=None,
            position_ids=None,
            packed_seq_params=None,
            nonpacked_query_positions=torch.tensor([2, 9]),
        )
        assert mask is None and is_plain is False
        starts, ends, key_pos = varlen
        assert starts.tolist() == [0, 0]
        assert ends.tolist() == [3, 4]
        assert key_pos is None

    def test_cp_causal_mask_from_position_ids_and_layout(self):
        position_ids = torch.tensor([[1, 2]])
        mask, varlen, is_plain = dsa_masking.build_dsattention_forward_mask(
            sq=2,
            skv=4,
            b=1,
            device=DEV,
            cp_size=2,
            cp_rank=0,
            cp_comm_type='allgather',
            cp_group=None,
            attn_mask_type=AttnMaskType.causal,
            attention_mask=None,
            position_ids=position_ids,
            packed_seq_params=None,
        )
        assert mask is None and is_plain is False
        starts, ends, key_pos = varlen
        assert starts.tolist() == [0, 0]
        assert ends.tolist() == [2, 3]
        assert key_pos is None
        mask, varlen, is_plain = dsa_masking.build_dsattention_forward_mask(
            sq=2,
            skv=4,
            b=1,
            device=DEV,
            cp_size=2,
            cp_rank=0,
            cp_comm_type='allgather',
            cp_group=None,
            attn_mask_type=AttnMaskType.causal,
            attention_mask=None,
            position_ids=None,
            packed_seq_params=None,
        )
        assert mask is None and is_plain is False
        starts, ends, key_pos = varlen
        assert starts.tolist() == [0, 0]
        assert ends.tolist() == [1, 4]

    def test_packed_thd_mask(self):
        packed = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            cu_seqlens_kv=torch.tensor([0, 2, 4], dtype=torch.int32),
        )
        mask, varlen, is_plain = dsa_masking.build_dsattention_forward_mask(
            sq=4,
            skv=4,
            b=1,
            device=DEV,
            cp_size=1,
            cp_rank=0,
            cp_comm_type='p2p',
            cp_group=None,
            attn_mask_type=AttnMaskType.causal,
            attention_mask=None,
            position_ids=None,
            packed_seq_params=packed,
        )
        assert mask is None and is_plain is False
        starts, ends, key_pos = varlen
        assert starts.tolist() == [0, 0, 2, 2]
        assert ends.tolist() == [1, 2, 3, 4]

    def test_additive_mask_and_errors(self):
        attn_mask = torch.tensor([[[[False, True], [False, False]]]])
        mask, varlen, is_plain = dsa_masking.build_dsattention_forward_mask(
            sq=2,
            skv=2,
            b=1,
            device=DEV,
            cp_size=1,
            cp_rank=0,
            cp_comm_type='p2p',
            cp_group=None,
            attn_mask_type=None,
            attention_mask=attn_mask,
            position_ids=None,
            packed_seq_params=None,
        )
        assert varlen is None and is_plain is False
        assert mask.shape == (1, 2, 2)
        assert mask[0, 0, 1].item() == float('-inf')
        assert mask[0, 0, 0].item() == 0.0
        with pytest.raises(AssertionError, match='Only causal mask'):
            dsa_masking.build_dsattention_forward_mask(
                sq=2,
                skv=2,
                b=1,
                device=DEV,
                cp_size=1,
                cp_rank=0,
                cp_comm_type='p2p',
                cp_group=None,
                attn_mask_type=AttnMaskType.no_mask,
                attention_mask=None,
                position_ids=None,
                packed_seq_params=None,
            )
        with pytest.raises(AssertionError, match='attention_mask is required'):
            dsa_masking.build_dsattention_forward_mask(
                sq=2,
                skv=2,
                b=1,
                device=DEV,
                cp_size=1,
                cp_rank=0,
                cp_comm_type='p2p',
                cp_group=None,
                attn_mask_type=None,
                attention_mask=None,
                position_ids=None,
                packed_seq_params=None,
            )
        with pytest.raises(AssertionError, match='attention_mask shape mismatch'):
            dsa_masking.build_dsattention_forward_mask(
                sq=2,
                skv=2,
                b=1,
                device=DEV,
                cp_size=1,
                cp_rank=0,
                cp_comm_type='p2p',
                cp_group=None,
                attn_mask_type=None,
                attention_mask=torch.zeros(1, 1, 2, 3, dtype=torch.bool),
                position_ids=None,
                packed_seq_params=None,
            )

    def test_build_fused_indexer_varlen_bounds_paths(self):
        bounds = dsa_masking.build_fused_indexer_varlen_bounds(
            sq=2,
            skv=3,
            device=DEV,
            mask=None,
            varlen_starts=None,
            varlen_ends=None,
            key_positions=None,
        )
        starts, ends = bounds
        assert starts.tolist() == [0, 0] and ends.tolist() == [1, 2]
        assert starts.dtype == torch.int32 and ends.dtype == torch.int32
        bounds = dsa_masking.build_fused_indexer_varlen_bounds(
            sq=2,
            skv=3,
            device=DEV,
            mask=None,
            varlen_starts=torch.tensor([0, 1]),
            varlen_ends=torch.tensor([2, 3]),
            key_positions=None,
        )
        assert bounds[0].tolist() == [0, 1] and bounds[1].tolist() == [2, 3]
        assert (
            dsa_masking.build_fused_indexer_varlen_bounds(
                sq=2,
                skv=3,
                device=DEV,
                mask=None,
                varlen_starts=torch.tensor([0, 1]),
                varlen_ends=torch.tensor([2, 3]),
                key_positions=torch.tensor([0, 1, 2]),
            )
            is None
        )
        assert (
            dsa_masking.build_fused_indexer_varlen_bounds(
                sq=2,
                skv=3,
                device=DEV,
                mask=torch.zeros(1, 2, 3),
                varlen_starts=None,
                varlen_ends=None,
                key_positions=None,
            )
            is None
        )


class TestLayoutHelpers:

    def test_normalize_cp_comm_type(self):
        assert dsa_layout.normalize_cp_comm_type(None) == 'p2p'
        assert dsa_layout.normalize_cp_comm_type('All_Gather') == 'allgather'
        assert dsa_layout.normalize_cp_comm_type('a2a') == 'a2a'

    def test_ensure_sbhd(self):
        x4 = torch.zeros(2, 3, 4, 5)
        out, packed = dsa_layout.ensure_sbhd(x4, 'x')
        assert out is x4 and packed is False
        x3 = torch.zeros(6, 4, 5)
        out, packed = dsa_layout.ensure_sbhd(x3, 'x')
        assert packed is True and out.shape == (6, 1, 4, 5)
        with pytest.raises(ValueError, match='must be 3D'):
            dsa_layout.ensure_sbhd(torch.zeros(4, 5), 'x')

    def test_zigzag_positions_and_reorder(self):
        pos = dsa_layout.build_zigzag_cp_local_positions(8, 1, 0, DEV)
        assert pos.tolist() == list(range(8))
        pos = dsa_layout.build_zigzag_cp_local_positions(8, 2, 0, DEV)
        assert pos.tolist() == [0, 1, 6, 7]
        pos = dsa_layout.build_zigzag_cp_local_positions(8, 2, 1, DEV)
        assert pos.tolist() == [2, 3, 4, 5]
        with pytest.raises(ValueError, match='divisible by 2 \\* cp_size'):
            dsa_layout.build_zigzag_cp_local_positions(7, 2, 0, DEV)
        reorder = dsa_layout.build_zigzag_allgather_cp_key_reorder(4, 2, DEV)
        assert reorder.tolist() == [0, 1, 4, 5, 6, 7, 2, 3]

    def test_get_cp_positions_from_layout(self):
        q, k = dsa_layout.get_cp_positions_from_layout(3, 5, 1, 0, 'p2p', DEV)
        assert q.tolist() == [0, 1, 2] and k.tolist() == [0, 1, 2, 3, 4]
        with pytest.raises(NotImplementedError, match='allgather only'):
            dsa_layout.get_cp_positions_from_layout(2, 4, 2, 0, 'p2p', DEV)
        q, k = dsa_layout.get_cp_positions_from_layout(2, 4, 2, 0, 'allgather', DEV)
        assert q.tolist() == [0, 3] and k.tolist() == [0, 1, 2, 3]
        q, k = dsa_layout.get_cp_positions_from_layout(2, 5, 2, 1, 'allgather', DEV)
        assert q.tolist() == [2, 3] and k.tolist() == [0, 1, 2, 3, 4]

    def test_build_packed_allgather_cp_local_positions(self):
        cu = torch.tensor([0, 4, 8], dtype=torch.int64)
        pos = dsa_layout.build_packed_allgather_cp_local_positions(cu, 1, 0, DEV)
        assert pos.tolist() == list(range(8))
        pos = dsa_layout.build_packed_allgather_cp_local_positions(cu, 1, 0, DEV, output_size=5)
        assert pos.tolist() == list(range(5))
        rank0 = dsa_layout.build_packed_allgather_cp_local_positions(cu, 2, 0, DEV)
        assert rank0.tolist() == [0, 3, 4, 7]
        rank1 = dsa_layout.build_packed_allgather_cp_local_positions(cu, 2, 1, DEV)
        assert rank1.tolist() == [1, 2, 5, 6]
        empty = dsa_layout.build_packed_allgather_cp_local_positions(
            torch.tensor([0, 0], dtype=torch.int64), 2, 0, DEV
        )
        assert empty.numel() == 0
        padded = dsa_layout.build_packed_allgather_cp_local_positions(
            torch.tensor([0, 4], dtype=torch.int64), 2, 0, DEV, output_size=3
        )
        assert padded.tolist() == [0, 3, 4]
        with pytest.raises(ValueError, match='divisible by cp_size'):
            dsa_layout.build_packed_allgather_cp_local_positions(
                torch.tensor([0, 3], dtype=torch.int64), 2, 0, DEV
            )
        with pytest.raises(ValueError, match='divisible by 2'):
            dsa_layout.build_packed_allgather_cp_local_positions(
                torch.tensor([0, 2], dtype=torch.int64), 2, 0, DEV
            )

    def test_build_packed_allgather_query_positions_and_key_reorder(self):
        qpos, reorder = dsa_layout.build_packed_allgather_cp_query_positions_and_key_reorder(
            torch.tensor([0, 4], dtype=torch.int64),
            torch.tensor([0, 4], dtype=torch.int64),
            1,
            0,
            DEV,
        )
        assert qpos.tolist() == [0, 1, 2, 3]
        assert reorder.tolist() == [0, 1, 2, 3]
        qpos, reorder = dsa_layout.build_packed_allgather_cp_query_positions_and_key_reorder(
            torch.tensor([0, 4], dtype=torch.int64),
            torch.tensor([0, 4], dtype=torch.int64),
            2,
            0,
            DEV,
            key_local_output_size=2,
        )
        assert qpos.tolist() == [0, 3]
        assert reorder.tolist() == [0, 2, 3, 1]
        with pytest.raises(RuntimeError, match='length mismatch'):
            dsa_layout.build_packed_allgather_cp_query_positions_and_key_reorder(
                torch.tensor([0, 4], dtype=torch.int64),
                torch.tensor([0, 4], dtype=torch.int64),
                1,
                0,
                DEV,
                global_output_size=5,
            )

    def test_extract_query_positions_from_position_ids(self):
        assert dsa_layout.extract_query_positions_from_position_ids(None, 3, DEV) is None
        assert (
            dsa_layout.extract_query_positions_from_position_ids(torch.tensor([0, 1]), 3, DEV)
            is None
        )
        pos = dsa_layout.extract_query_positions_from_position_ids(
            torch.tensor([2, 3, 4], dtype=torch.int32), 3, DEV
        )
        assert pos.tolist() == [2, 3, 4] and pos.dtype == torch.int64
        pos = dsa_layout.extract_query_positions_from_position_ids(
            torch.tensor([[1, 2], [1, 2]], dtype=torch.int64), 2, DEV
        )
        assert pos.tolist() == [1, 2]
        with pytest.raises(AssertionError, match='identical position_ids'):
            dsa_layout.extract_query_positions_from_position_ids(
                torch.tensor([[1, 2], [1, 3]], dtype=torch.int64), 2, DEV
            )
        with pytest.raises(ValueError, match='1D or 2D'):
            dsa_layout.extract_query_positions_from_position_ids(
                torch.zeros(1, 1, 2, dtype=torch.int64), 2, DEV
            )

    def test_get_packed_qk_cu_seqlens(self):
        q = torch.tensor([0, 2])
        kv = torch.tensor([0, 3])
        params = PackedSeqParams(qkv_format='thd', cu_seqlens_q=q, cu_seqlens_kv=kv)
        out_q, out_kv = dsa_layout.get_packed_qk_cu_seqlens(params)
        assert out_q is q and out_kv is kv
        params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=q,
            cu_seqlens_kv=kv,
            cu_seqlens_q_padded=torch.tensor([0, 4]),
            cu_seqlens_kv_padded=torch.tensor([0, 5]),
        )
        out_q, out_kv = dsa_layout.get_packed_qk_cu_seqlens(params)
        assert out_q.tolist() == [0, 4] and out_kv.tolist() == [0, 5]
        params = PackedSeqParams(qkv_format='thd', cu_seqlens_q=q, cu_seqlens_kv=None)
        out_q, out_kv = dsa_layout.get_packed_qk_cu_seqlens(params)
        assert out_q is q and out_kv is q
        params = PackedSeqParams(qkv_format='thd', cu_seqlens_q=None, cu_seqlens_kv=kv)
        out_q, out_kv = dsa_layout.get_packed_qk_cu_seqlens(params)
        assert out_q is kv and out_kv is kv
        with pytest.raises(ValueError, match='must provide cu_seqlens'):
            dsa_layout.get_packed_qk_cu_seqlens(PackedSeqParams(qkv_format='thd'))

    def test_build_packed_cp_indexer_layout_validation(self):
        cu = torch.tensor([0, 4], dtype=torch.int64)
        with pytest.raises(RuntimeError, match='valid CP rank'):
            dsa_layout.build_packed_cp_indexer_layout(cu, cu, cp_size=1, cp_rank=0, key_size=4)
        with pytest.raises(RuntimeError, match='valid CP rank'):
            dsa_layout.build_packed_cp_indexer_layout(cu, cu, cp_size=2, cp_rank=2, key_size=4)
        with pytest.raises(RuntimeError, match='matching non-empty'):
            dsa_layout.build_packed_cp_indexer_layout(
                torch.tensor([0]), cu, cp_size=2, cp_rank=0, key_size=4
            )
        with pytest.raises(RuntimeError, match='matching non-empty'):
            dsa_layout.build_packed_cp_indexer_layout(
                cu, torch.tensor([0, 4, 8]), cp_size=2, cp_rank=0, key_size=4
            )
        with pytest.raises(RuntimeError, match='divisible by 4'):
            dsa_layout.build_packed_cp_indexer_layout(cu, cu, cp_size=2, cp_rank=0, key_size=6)
        cu_multi = torch.tensor([0, 2, 4], dtype=torch.int64)
        with pytest.raises(RuntimeError, match='one sequence'):
            dsa_layout.build_packed_cp_indexer_layout(
                cu_multi, cu_multi, cp_size=2, cp_rank=0, key_size=4, local_key_layout=True
            )
