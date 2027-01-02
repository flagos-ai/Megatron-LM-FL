# Copyright (c) 2026, BAAI. All rights reserved.
"""Pure torch/CP helpers for GatedDeltaNet."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.ssm import gated_delta_net as gdn


class TestGatedDeltaNetHelpers:

    def test_unpack_sequence(self):
        x = torch.arange(20).reshape(2, 2, 5).float()
        parts = gdn._unpack_sequence(x, torch.tensor([0, 2, 5]), dim=2)
        assert len(parts) == 2
        assert parts[0].shape == (2, 2, 2) and parts[1].shape == (2, 2, 3)
        assert torch.equal(parts[0], x[:, :, :2])
        assert torch.equal(parts[1], x[:, :, 2:])

    def test_get_parameter_local_cp(self):
        param = torch.arange(12).reshape(4, 3)
        group1 = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        assert gdn.get_parameter_local_cp(param, 0, group1) is param
        group2 = SimpleNamespace(size=lambda: 2, rank=lambda: 1)
        local = gdn.get_parameter_local_cp(param, 0, group2)
        assert torch.equal(local, param[2:4])
        local = gdn.get_parameter_local_cp(
            param, 0, SimpleNamespace(size=lambda: 2, rank=lambda: 0), split_sections=[2, 2]
        )
        assert torch.equal(local, torch.cat((param[0:1], param[2:3]), dim=0))

    def test_tensor_a2a_cp2hp_hp2cp_cp1_and_validation(self):
        x = torch.randn(4, 2, 3)
        group1 = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        assert gdn.tensor_a2a_cp2hp(x, 0, -1, group1) is x
        assert gdn.tensor_a2a_hp2cp(x, 0, -1, group1) is x
        group2 = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
        with pytest.raises(AssertionError, match='seq_dim == 0'):
            gdn.tensor_a2a_cp2hp(x, 1, -1, group2)
        with pytest.raises(AssertionError, match='head_dim == -1 or 2'):
            gdn.tensor_a2a_cp2hp(x, 0, 1, group2)
        with pytest.raises(AssertionError, match='3-d input'):
            gdn.tensor_a2a_cp2hp(x[0], 0, -1, group2)
        with pytest.raises(AssertionError, match='seq_dim == 0'):
            gdn.tensor_a2a_hp2cp(x, 1, -1, group2)
        with pytest.raises(AssertionError, match='head_dim == -1 or 2'):
            gdn.tensor_a2a_hp2cp(x, 0, 1, group2)
        with pytest.raises(AssertionError, match='3-d input'):
            gdn.tensor_a2a_hp2cp(x[0], 0, -1, group2)

    def test_tensor_a2a_with_mocked_collectives(self, monkeypatch):
        calls = []

        def fake_cp2hp(t, group):
            calls.append(('cp2hp', t.shape))
            return t.repeat(2, 1, 1)

        def fake_hp2cp(t, group):
            calls.append(('hp2cp', t.shape))
            return t[: t.shape[0] // 2]

        monkeypatch.setattr(gdn, '_all_to_all_cp2hp', fake_cp2hp)
        monkeypatch.setattr(gdn, '_all_to_all_hp2cp', fake_hp2cp)
        monkeypatch.setattr(gdn, '_undo_attention_load_balancing', lambda t, cp: t * 1.0)
        monkeypatch.setattr(gdn, '_redo_attention_load_balancing', lambda t, cp: t * 1.0)
        group2 = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
        x = torch.arange(24).reshape(2, 2, 6).float()
        out = gdn.tensor_a2a_cp2hp(x, 0, 2, group2)
        assert out.shape == (4, 2, 6)
        assert calls[-1] == ('cp2hp', (2, 2, 6))
        out = gdn.tensor_a2a_cp2hp(x, 0, 2, group2, split_sections=[2, 4])
        assert out.shape == (4, 2, 6)
        assert len([c for c in calls if c[0] == 'cp2hp']) == 3
        out = gdn.tensor_a2a_hp2cp(x, 0, 2, group2, redo_attention_load_balancing=False)
        assert out.shape == (1, 2, 6)
        out = gdn.tensor_a2a_hp2cp(x, 0, 2, group2, split_sections=[2, 4])
        assert out.shape == (1, 2, 6)

    def test_split_tensor_factory_validation(self):
        with pytest.raises(AssertionError):
            gdn._split_tensor_factory(torch.zeros(2, 2), [2], ['a'], 0)

    def test_torch_chunk_gated_delta_rule_zero_beta(self):
        b, sq, h, d = 1, 4, 1, 2
        q = torch.randn(b, sq, h, d)
        k = torch.randn(b, sq, h, d)
        v = torch.randn(b, sq, h, d)
        beta = torch.zeros(b, sq, h)
        g = torch.zeros(b, sq, h)
        out, state = gdn.torch_chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=2, output_final_state=True
        )
        assert out.shape == (b, sq, h, d)
        assert state is not None and state.shape == (b, h, d, d)
        assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)
        assert torch.allclose(state, torch.zeros_like(state), atol=1e-6)

    def test_torch_chunk_gated_delta_rule_nonzero_and_options(self, monkeypatch):
        def fake_l2norm(x, dim=-1, eps=1e-6):
            return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)

        monkeypatch.setattr(gdn, 'l2norm', fake_l2norm)
        b, sq, h, d = 1, 4, 1, 2
        torch.manual_seed(0)
        q = torch.randn(b, sq, h, d)
        k = torch.randn(b, sq, h, d)
        v = torch.randn(b, sq, h, d)
        beta = torch.full((b, sq, h), 0.5)
        g = torch.full((b, sq, h), -0.1)
        out, state = gdn.torch_chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=2, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        assert out.shape == (b, sq, h, d) and torch.isfinite(out).all()
        assert state is not None and torch.isfinite(state).all()
        out2, state2 = gdn.torch_chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            chunk_size=2,
            output_final_state=False,
            initial_state=torch.zeros(b, h, d, d),
        )
        assert out2.shape == out.shape and state2 is None
        with pytest.raises(AssertionError, match='cu_seqlens is not supported'):
            gdn.torch_chunk_gated_delta_rule(
                q, k, v, g, beta, chunk_size=2, cu_seqlens=torch.tensor([0, 2, 4])
            )
