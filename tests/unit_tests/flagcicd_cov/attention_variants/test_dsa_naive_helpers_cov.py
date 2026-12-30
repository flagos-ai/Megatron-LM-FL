# Copyright (c) 2026, BAAI. All rights reserved.
"""Pure-logic helpers around DSA layer selection, naive scoring and indexer loss."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant import dsa as dsa_module
from megatron.core.transformer.experimental_attention_variant import dsa_masking


class TestDsaLayerAndOutputHelpers:

    def test_skip_topk_and_source_layer(self):
        assert dsa_module.is_dsa_skip_topk_layer(1, 0, 4) is False
        assert dsa_module.is_dsa_skip_topk_layer(2, 0, 4) is True
        assert dsa_module.is_dsa_skip_topk_layer(5, 0, 4) is False
        assert dsa_module.is_dsa_skip_topk_layer(1, 2, 3) is False
        assert dsa_module.is_dsa_skip_topk_layer(3, 2, 3) is True
        assert dsa_module.is_dsa_skip_topk_layer(5, 2, 3) is False
        with pytest.raises(ValueError, match='1-indexed'):
            dsa_module.is_dsa_skip_topk_layer(0, 0, 4)
        with pytest.raises(ValueError, match='non-negative'):
            dsa_module.is_dsa_skip_topk_layer(1, -1, 4)
        with pytest.raises(ValueError, match='positive'):
            dsa_module.is_dsa_skip_topk_layer(1, 0, 0)
        assert dsa_module.source_dsa_compute_layer(5, 2, 3) == 5
        assert dsa_module.source_dsa_compute_layer(4, 2, 3) == 2
        assert dsa_module.source_dsa_compute_layer(2, 2, 3) == 2
        assert dsa_module.source_dsa_compute_layer(3, 0, 4) == 1

    def test_normalize_dsattention_output_rank(self):
        out4 = torch.zeros(2, 1, 3, 4)
        out = dsa_module._normalize_dsattention_output_rank(out4, 2)
        assert out.shape == (2, 12)
        out = dsa_module._normalize_dsattention_output_rank(out4, 3)
        assert out.shape == (2, 1, 12)
        out2 = torch.zeros(2, 4)
        out = dsa_module._normalize_dsattention_output_rank(out2, 3)
        assert out.shape == (2, 1, 4)
        out3 = torch.zeros(2, 1, 4)
        out = dsa_module._normalize_dsattention_output_rank(out3, 2)
        assert out.shape == (2, 4)
        with pytest.raises(RuntimeError, match='expected x.ndim'):
            dsa_module._normalize_dsattention_output_rank(out2, 4)
        with pytest.raises(RuntimeError, match='unexpected output rank'):
            dsa_module._normalize_dsattention_output_rank(torch.zeros(4), 2)
        with pytest.raises(RuntimeError, match='non-singleton batch dim'):
            dsa_module._normalize_dsattention_output_rank(torch.zeros(2, 2, 4), 2)

    def test_validate_nonpacked_cp_uniform_length(self):
        assert (
            dsa_module._validate_nonpacked_cp_uniform_length(2, 4, 2, None, torch.device('cpu'))
            is None
        )
        assert (
            dsa_module._validate_nonpacked_cp_uniform_length(3, 3, 1, None, torch.device('cpu'))
            is None
        )
        with pytest.raises(RuntimeError, match='uniform per-rank'):
            dsa_module._validate_nonpacked_cp_uniform_length(2, 3, 2, None, torch.device('cpu'))

    def test_rotate_activation(self, monkeypatch):
        x = torch.ones(2, 4, dtype=torch.bfloat16)
        with pytest.raises(AssertionError, match='bf16 input'):
            dsa_module.rotate_activation(torch.ones(2, 4, dtype=torch.float32))
        monkeypatch.setattr(dsa_module, 'hadamard_transform', None)
        with pytest.raises(AssertionError, match='fast_hadamard_transform is not installed'):
            dsa_module.rotate_activation(x)
        captured = {}

        def fake_hadamard(t, scale):
            captured['scale'] = scale
            return t * scale

        monkeypatch.setattr(dsa_module, 'hadamard_transform', fake_hadamard)
        out = dsa_module.rotate_activation(x)
        assert out.shape == x.shape
        assert captured['scale'] == pytest.approx(4**-0.5)

    def test_unfused_absorbed_and_run_sparse_attention(self, monkeypatch):
        query = torch.zeros(2, 1, 2, 4)
        key = torch.zeros(3, 1, 1, 4)
        key[..., :2] = torch.tensor([1.0, 2.0])
        topk = torch.tensor([[[0, 1], [1, -1]]], dtype=torch.int64)
        out = dsa_module._unfused_absorbed_dsa_fn(query, key, topk, 1.0, 2)
        assert out.shape == (2, 1, 2, 2)
        assert torch.isfinite(out).all()
        with pytest.raises(AssertionError, match='MQA key head'):
            dsa_module._unfused_absorbed_dsa_fn(query, torch.zeros(3, 1, 2, 4), topk, 1.0, 2)
        with pytest.raises(AssertionError, match='latent value channels'):
            dsa_module._unfused_absorbed_dsa_fn(query, torch.zeros(3, 1, 1, 1), topk, 1.0, 2)
        cfg = SimpleNamespace(kv_lora_rank=2)
        captured = {}

        def fake_unfused(*args, **kwargs):
            captured['args'] = args
            return torch.ones(2, 1, 2, 4)

        monkeypatch.setattr(dsa_module.dsa_kernels, 'use_fused_dsa_kernels', lambda c: False)
        monkeypatch.setattr(dsa_module, 'unfused_dsa_fn', fake_unfused)
        out = dsa_module._run_sparse_attention(
            absorbed_mla=False,
            query=query,
            key=key,
            value=None,
            up_v_weight=None,
            topk_indices=topk,
            softmax_scale=1.0,
            config=cfg,
            mask=None,
            varlen_starts=None,
            varlen_ends=None,
            key_positions=None,
        )
        assert captured['args'][0] is query
        assert out.shape == (2, 1, 2, 4)
        with pytest.raises(RuntimeError, match='Invalid kv_lora_rank'):
            dsa_module._run_sparse_attention(
                absorbed_mla=True,
                query=query,
                key=key,
                value=None,
                up_v_weight=torch.ones(2, 3, 2),
                topk_indices=topk,
                softmax_scale=1.0,
                config=SimpleNamespace(kv_lora_rank=0),
                mask=None,
                varlen_starts=None,
                varlen_ends=None,
                key_positions=None,
            )
        with pytest.raises(RuntimeError, match='requires up_v_weight'):
            dsa_module._run_sparse_attention(
                absorbed_mla=True,
                query=query,
                key=key,
                value=None,
                up_v_weight=None,
                topk_indices=topk,
                softmax_scale=1.0,
                config=cfg,
                mask=None,
                varlen_starts=None,
                varlen_ends=None,
                key_positions=None,
            )
        with pytest.raises(RuntimeError, match='expects value=None'):
            dsa_module._run_sparse_attention(
                absorbed_mla=True,
                query=query,
                key=key,
                value=torch.ones(3, 1, 4),
                up_v_weight=torch.ones(2, 3, 2),
                topk_indices=topk,
                softmax_scale=1.0,
                config=cfg,
                mask=None,
                varlen_starts=None,
                varlen_ends=None,
                key_positions=None,
            )
        up = torch.ones(2, 3, 2)
        out = dsa_module._run_sparse_attention(
            absorbed_mla=True,
            query=query,
            key=key,
            value=None,
            up_v_weight=up,
            topk_indices=topk,
            softmax_scale=1.0,
            config=cfg,
            mask=None,
            varlen_starts=None,
            varlen_ends=None,
            key_positions=None,
        )
        assert out.shape == (2, 1, 6)


class TestDsaScoringHelpers:

    def test_index_scores(self):
        q = torch.ones(2, 1, 2, 2)
        k = torch.ones(3, 1, 2)
        w = torch.ones(2, 1, 2)
        scores = dsa_module._compute_index_scores(q, w, k, use_relu=True)
        assert scores.shape == (1, 2, 3)
        assert torch.allclose(scores, torch.full((1, 2, 3), 4.0))
        q_neg = -torch.ones(2, 1, 2, 2)
        assert torch.allclose(
            dsa_module._compute_index_scores(q_neg, w, k, use_relu=True), torch.zeros(1, 2, 3)
        )
        assert torch.allclose(
            dsa_module._compute_index_scores(q_neg, w, k, use_relu=False),
            torch.full((1, 2, 3), -4.0),
        )

    def test_fused_qk_topk_naive_paths(self):
        q = torch.ones(2, 1, 2, 2)
        k = torch.ones(3, 1, 2)
        w = torch.ones(2, 1, 2)
        scores, idx = dsa_module.fused_qk_topk_naive(q, k, w, 2)
        assert scores.shape == (1, 2, 3) and idx.shape == (1, 2, 2)
        assert idx.max().item() < 3
        scores, idx = dsa_module.fused_qk_topk_naive(q, k, w, 0)
        assert idx.shape == (1, 2, 0)
        mask = torch.zeros(1, 2, 3)
        mask[0, :, 2] = float('-inf')
        scores, idx = dsa_module.fused_qk_topk_naive(q, k, w, 3, mask=mask)
        assert (idx == 2).sum().item() == 0
        starts = torch.tensor([0, 1], dtype=torch.int64)
        ends = torch.tensor([2, 3], dtype=torch.int64)
        scores, idx = dsa_module.fused_qk_topk_naive(
            q, k, w, 3, varlen_starts=starts, varlen_ends=ends
        )
        assert torch.isinf(scores[0, 0, 2]) and scores[0, 0, 2] < 0
        assert (idx == -1).sum().item() >= 1
        with pytest.raises(AssertionError, match='Mask dtype must match'):
            dsa_module.fused_qk_topk_naive(q, k, w, 1, mask=mask.double())

    def test_teacher_probabilities_and_normalization(self):
        scores = torch.randn(1, 2, 2, 3)
        valid = torch.tensor([[[True, True, False], [True, False, False]]])
        probs = dsa_module._compute_indexer_teacher_probabilities(scores, valid)
        assert probs.shape == (1, 2, 2, 3)
        assert (probs[..., 2] == 0).all()
        lse = torch.zeros(1, 2, 2)
        probs2 = dsa_module._compute_indexer_teacher_probabilities(
            scores, valid, non_compressed_lse=lse
        )
        assert probs2.shape == probs.shape
        with pytest.raises(ValueError, match='non_compressed_lse must have shape'):
            dsa_module._compute_indexer_teacher_probabilities(
                scores, valid, non_compressed_lse=torch.zeros(1, 2)
            )
        with pytest.raises(ValueError, match='same device'):
            dsa_module._compute_indexer_teacher_probabilities(
                scores, valid, non_compressed_lse=torch.zeros(1, 2, 2, device='meta')
            )
        with pytest.raises(ValueError, match='must be detached'):
            dsa_module._compute_indexer_teacher_probabilities(
                scores, valid, non_compressed_lse=torch.zeros(1, 2, 2, requires_grad=True)
            )
        all_masked = torch.zeros(1, 2, 3, dtype=torch.bool)
        probs_masked = dsa_module._compute_indexer_teacher_probabilities(
            scores, all_masked, non_compressed_lse=torch.zeros(1, 2, 2)
        )
        assert (probs_masked == 0).all()
        target = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
        norm = dsa_module._normalize_indexer_teacher_target(target, torch.zeros(1, 1, 2))
        assert norm.tolist() == [[[0.5, 0.5], [0.0, 0.0]]]
        legacy = dsa_module._normalize_indexer_teacher_target(target, None)
        assert legacy.shape == target.shape

    def test_naive_indexer_loss_forward_backward(self):
        q = torch.randn(2, 1, 2, 4)
        weights = torch.randn(2, 1, 2)
        k = torch.randn(3, 1, 4)
        query = torch.randn(2, 1, 2, 4)
        key = torch.randn(3, 1, 2, 4)
        pg = SimpleNamespace(tp=SimpleNamespace(size=lambda: 1))
        topk_idx, loss = dsa_module.fwd_fused_indexer_loss_naive(
            q, weights, k, query, key, 2, 1.0, 1.0, None, False, pg
        )
        assert topk_idx.shape == (1, 2, 2)
        assert loss.ndim == 0 and torch.isfinite(loss)
        grad_loss = torch.tensor(1.0)
        for sparse_loss in (False, True):
            gq, gw, gk = dsa_module.bwd_fused_indexer_loss_naive(
                q, weights, k, query, key, topk_idx, 1.0, 1.0, sparse_loss, None, grad_loss, pg
            )
            assert gq.shape == q.shape and gw.shape == weights.shape and gk.shape == k.shape
            assert torch.isfinite(gq).all() and torch.isfinite(gw).all()
            assert torch.isfinite(gk).all()
        valid_rows = torch.tensor([True, False])
        topk_idx, loss_pt = dsa_module.fwd_fused_indexer_loss_naive(
            q,
            weights,
            k,
            query,
            key,
            2,
            1.0,
            1.0,
            None,
            False,
            pg,
            query_valid_rows=valid_rows,
            calculate_per_token_loss=True,
        )
        assert loss_pt.ndim == 0
        gq, gw, gk = dsa_module.bwd_fused_indexer_loss_naive(
            q,
            weights,
            k,
            query,
            key,
            topk_idx,
            1.0,
            1.0,
            False,
            None,
            grad_loss,
            pg,
            query_valid_rows=valid_rows,
            calculate_per_token_loss=True,
        )
        assert gq.shape == q.shape and torch.isfinite(gq).all()
