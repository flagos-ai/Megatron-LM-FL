# Copyright (c) 2026, FlagOS contributors. All rights reserved.
"""Exercise the fixed packed solve and FLA gradients on ragged sequences."""

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA requires CUDA")
def test_fixed_packed_gdn():
    """Compare two runs bitwise and compare the result to standard FLA."""
    pytest.importorskip("fla", minversion="0.4.2")
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    from megatron.core.ssm.packed_gdn import packed_delta_rule

    generator = torch.Generator(device="cuda").manual_seed(42)
    bounds = torch.tensor([0, 17, 81, 210], device="cuda", dtype=torch.int32)
    shape = (1, 210, 4)

    def sample(*dims):
        return torch.randn(*shape, *dims, generator=generator, device="cuda")

    q, k = [F.normalize(sample(128), dim=-1).bfloat16() for _ in range(2)]
    v = sample(128).bfloat16()
    inputs = (q, k, v, -sample().sigmoid(), sample().sigmoid())
    for tensor in inputs:
        tensor.requires_grad_()
    grad_output = sample(128).bfloat16()

    def evaluate(output):
        return (output.detach(), *torch.autograd.grad(output, inputs, grad_output))

    reference = evaluate(chunk_gated_delta_rule(*inputs, cu_seqlens=bounds)[0])
    first = evaluate(packed_delta_rule(*inputs, bounds))
    second = evaluate(packed_delta_rule(*inputs, bounds))
    for actual, repeat, expected in zip(first, second, reference):
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
        assert torch.equal(
            actual.contiguous().view(torch.uint8), repeat.contiguous().view(torch.uint8)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA requires CUDA")
def test_fixed_solve_launch(monkeypatch):
    """A warm autotune cache could conceal an accidental return to timing-based selection."""
    from unittest.mock import MagicMock

    pytest.importorskip("fla", minversion="0.4.2")
    from megatron.core.ssm import packed_gdn

    wrapper = MagicMock()
    monkeypatch.setattr(packed_gdn, "merge_16x16_to_64x64_inverse_kernel", wrapper)
    matrix = torch.zeros(1, 70, 2, 64)
    bounds = torch.tensor([0, 70])
    indices = torch.tensor([[0, 0], [0, 1]])
    output = packed_gdn._solve_tril(matrix, bounds, indices, torch.bfloat16)

    kernel = wrapper.fn.fn
    kernel.__getitem__.assert_called_once_with((2, 2))
    launch = kernel.__getitem__.return_value
    launch.assert_called_once()
    args = launch.call_args.kwargs
    assert args["Ai"] is output and output.dtype == torch.bfloat16
    assert (args["num_warps"], args["num_stages"], args["DOT_PRECISION"]) == (2, 2, "ieee")
    wrapper.__getitem__.assert_not_called()
