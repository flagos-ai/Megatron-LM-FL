# Copyright (c) 2026, BAAI. All rights reserved.
"""Ascend plugin helper coverage: parser choices, FP8 recipes, softmax and RNG patches."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Literal, Optional, Union

import pytest
import torch

from megatron.core.transformer.enums import AttnMaskType
from megatron.plugin.Ascend.distributed.fsdp import param_and_grad_buffer as ascend_fsdp
from megatron.plugin.Ascend.fusions import fused_softmax
from megatron.plugin.Ascend.tensor_parallel import random as ascend_random
from megatron.plugin.Ascend.transformer import parser_utils


class _FakeTensor:
    def __init__(self, size):
        self._size = tuple(size)
        self.viewed = None
        self.contiguous_called = False
        self.bool_called = False
        self.npu_called = False

    def size(self):
        return self._size

    def view(self, shape):
        self.viewed = shape
        return self

    def contiguous(self):
        self.contiguous_called = True
        return self

    def bool(self):
        self.bool_called = True
        return self

    def npu(self):
        self.npu_called = True
        return self


class _FakeOutput:
    def __init__(self):
        self.viewed = None
        self.contiguous_called = False

    def view(self, shape):
        self.viewed = shape
        return self

    def contiguous(self):
        self.contiguous_called = True
        return self


def test_parser_utils_extends_literal_and_optional_literal(monkeypatch):
    attr = SimpleNamespace(type=Literal['a', 'b'])
    original = attr.type
    assert parser_utils.add_field_literal_choice(attr, 'a') is attr
    assert attr.type is original
    assert parser_utils.add_field_literal_choice(attr, 'c') is attr
    assert set(parser_utils.get_args(attr.type)) == {'a', 'b', 'c'}

    optional_attr = SimpleNamespace(type=Optional[Literal['x']])
    assert parser_utils.add_field_literal_choice(optional_attr, 'y') is optional_attr
    assert parser_utils.get_origin(optional_attr.type) is Union
    non_none = [t for t in parser_utils.get_args(optional_attr.type) if t is not type(None)]
    assert len(non_none) == 1
    assert set(parser_utils.get_args(non_none[0])) == {'x', 'y'}


def test_parser_utils_rejects_unsupported_and_mixed_literals():
    with pytest.raises(AssertionError, match='Unsupported type'):
        parser_utils.add_field_literal_choice(SimpleNamespace(type=int), 'x')
    with pytest.raises(AssertionError, match='Unsupported type'):
        parser_utils.add_field_literal_choice(SimpleNamespace(type=Optional[Union[int, str]]), 'x')
    with pytest.raises(AssertionError, match='Type of each choice'):
        parser_utils.add_field_literal_choice(SimpleNamespace(type=Literal['a', 1]), 'b')


def test_ascend_softmax_helpers_cover_all_masks(monkeypatch):
    calls = []
    outputs = []

    def fake_npu_softmax(*args):
        calls.append(args)
        out = _FakeOutput()
        outputs.append(out)
        return out

    fake_torch = SimpleNamespace(zeros=lambda size: _FakeTensor(size))
    monkeypatch.setattr(fused_softmax, 'torch', fake_torch)
    monkeypatch.setattr(
        fused_softmax, 'torch_npu', SimpleNamespace(npu_scaled_masked_softmax=fake_npu_softmax)
    )

    input_ = _FakeTensor((2, 3, 4, 8))
    out = fused_softmax.ScaledUpperTriangMaskedSoftmax.apply(input_, 0.5)
    assert isinstance(out, _FakeOutput)
    assert input_.viewed == (1, 2, 3, 4, 8)
    assert calls[-1][1].bool_called is True and calls[-1][1].npu_called is True
    assert calls[-1][2:] == (0.5, True)

    mask = _FakeTensor((2, 3, 4, 8))
    out2 = fused_softmax.ScaledMaskedSoftmax.apply(input_, mask, 2.0)
    assert isinstance(out2, _FakeOutput)
    assert calls[-1][1] is mask and calls[-1][2:] == (2.0, False)

    out3 = fused_softmax.ScaledSoftmax.apply(input_, 3.0)
    assert isinstance(out3, _FakeOutput)
    assert calls[-1][1].bool_called and calls[-1][1].npu_called
    assert calls[-1][2:] == (3.0, False)

    for flag, sk, sq, expected in [
        (False, 64, 16, False),
        (True, 64, 17, False),
        (True, 64, 16, True),
    ]:
        self_obj = SimpleNamespace(scaled_masked_softmax_fusion=flag, input_in_float16=True)
        assert fused_softmax.is_kernel_available(self_obj, mask, 1, 1, sq, sk) is expected
    assert (
        fused_softmax.is_kernel_available(
            SimpleNamespace(scaled_masked_softmax_fusion=True, input_in_float16=False),
            mask,
            1,
            1,
            16,
            64,
        )
        is False
    )
    assert (
        fused_softmax.is_kernel_available(
            SimpleNamespace(scaled_masked_softmax_fusion=True, input_in_float16=True),
            mask,
            1,
            1,
            16,
            4097,
        )
        is False
    )


def test_ascend_forward_fused_softmax_branches(monkeypatch):
    calls = []
    monkeypatch.setattr(
        fused_softmax,
        'torch_npu',
        SimpleNamespace(npu_scaled_masked_softmax=lambda *a: calls.append(a) or 'out'),
    )
    monkeypatch.setattr(
        fused_softmax, 'torch', SimpleNamespace(zeros=lambda size: _FakeTensor(size))
    )

    causal_self = SimpleNamespace(scale=None, attn_mask_type=AttnMaskType.causal)
    input_ok = _FakeTensor((1, 2, 4, 4))
    mask = _FakeTensor((1, 2, 4, 4))
    assert fused_softmax.forward_fused_softmax(causal_self, input_ok, mask) == 'out'
    assert calls[-1][2:] == (1.0, True)
    with pytest.raises(AssertionError, match='causal mask'):
        fused_softmax.forward_fused_softmax(causal_self, _FakeTensor((1, 2, 4, 8)), mask)

    other_self = SimpleNamespace(scale=0.25, attn_mask_type=AttnMaskType.padding)
    assert fused_softmax.forward_fused_softmax(other_self, input_ok, mask) == 'out'
    assert calls[-1][2] == 0.25 and calls[-1][3] is False
    result = fused_softmax.forward_fused_softmax(other_self, input_ok, None)
    assert result == 'out'
    assert calls[-1][3] is False
    # mask=None path goes through ScaledSoftmax.apply which builds a dummy mask.
    assert calls[-1][1].npu_called is True


def test_ascend_rng_state_uses_legacy_callback(monkeypatch):
    applied = []

    class FakeC:
        def _cuda_setRNGState(self, state):
            applied.append(('legacy', state))

    @contextmanager
    def fake_device(idx):
        applied.append(('ctx', idx))
        yield

    monkeypatch.setattr(ascend_random, '_C', FakeC())
    monkeypatch.setattr(ascend_random, 'device_ctx_manager', fake_device)
    monkeypatch.setattr(ascend_random, '_lazy_call', lambda cb: cb())
    state = torch.tensor([1, 2])
    ascend_random._set_cuda_rng_state(state, device=3)
    assert applied == [('ctx', 3), ('legacy', state)]


def test_ascend_rng_state_uses_default_generators(monkeypatch):
    calls = []

    class Gen:
        def set_state(self, state):
            calls.append(('set', state))

        def graphsafe_set_state(self, state):
            calls.append(('graph', state))

    class Dev:
        def __init__(self, index):
            self.index = index

    def fake_device(*args):
        if len(args) == 1 and args[0] == 'cuda':
            return Dev(None)
        if len(args) == 1 and isinstance(args[0], str):
            return Dev(2)
        return Dev(args[1] if len(args) > 1 else None)

    fake_torch = SimpleNamespace(
        device=fake_device,
        cuda=SimpleNamespace(current_device=lambda: 0),
        npu=SimpleNamespace(default_generators=[Gen(), Gen(), Gen()]),
    )
    monkeypatch.setattr(ascend_random, '_C', object())
    monkeypatch.setattr(ascend_random, 'torch', fake_torch)
    monkeypatch.setattr(ascend_random, '_lazy_call', lambda cb: cb())
    state = torch.tensor([3])
    ascend_random._set_cuda_rng_state(state, device=-1)
    assert calls[-1] == ('set', state)
    ascend_random._set_cuda_rng_state(state, device='cuda:2', graph_safe=True)
    assert calls[-1] == ('graph', state)
    ascend_random._set_cuda_rng_state(state, device=1)
    assert calls[-1] == ('set', state)
    ascend_random._set_cuda_rng_state(state, device=2, graph_safe=True)
    assert calls[-1] == ('graph', state)


def test_ascend_fsdp_gradient_reduce_preprocessing(monkeypatch):
    grad = SimpleNamespace(calls=[], mul_=lambda factor: grad.calls.append(factor))
    fake_torch = SimpleNamespace(
        no_grad=lambda: (lambda fn: fn),
        distributed=SimpleNamespace(ReduceOp=SimpleNamespace(SUM='SUM', AVG='AVG')),
    )
    monkeypatch.setattr(ascend_fsdp, 'torch', fake_torch)
    assert (
        ascend_fsdp.gradient_reduce_preprocessing(
            grad, None, SimpleNamespace(average_in_collective=False)
        )
        == 'SUM'
    )
    assert grad.calls == []
    assert (
        ascend_fsdp.gradient_reduce_preprocessing(
            grad, 0.5, SimpleNamespace(average_in_collective=True)
        )
        == 'AVG'
    )
    assert grad.calls == []
    assert (
        ascend_fsdp.gradient_reduce_preprocessing(
            grad, 0.5, SimpleNamespace(average_in_collective=False)
        )
        == 'SUM'
    )
    assert grad.calls == [0.5]
