# Copyright (c) 2026, BAAI. All rights reserved.
"""MetaX FSDP communication stream selection: active stream on MACA graph mode."""

from types import SimpleNamespace

import torch

from megatron.plugin.metax.distributed.fsdp import param_and_grad_buffer as metax_buffer


class _Platform:
    def current_stream(self):
        return "current-stream"


def _ddp_config(graph_mode):
    return SimpleNamespace(megatron_fsdp_cuda_graph_mode=graph_mode)


def test_get_communication_stream_uses_current_stream_when_stream_is_none(monkeypatch):
    monkeypatch.setattr(metax_buffer, "get_platform", lambda: _Platform())

    result = metax_buffer._get_communication_stream(None, _ddp_config(False))

    assert result == "current-stream"


def test_get_communication_stream_keeps_supplied_stream_without_maca(monkeypatch):
    monkeypatch.delattr(torch.version, "maca", raising=False)

    result = metax_buffer._get_communication_stream("supplied", _ddp_config(True))

    assert result == "supplied"


def test_get_communication_stream_keeps_supplied_stream_when_graph_mode_disabled(monkeypatch):
    monkeypatch.setattr(torch.version, "maca", "3.10.1", raising=False)
    monkeypatch.setattr(metax_buffer, "get_platform", lambda: _Platform())

    result = metax_buffer._get_communication_stream("supplied", _ddp_config(False))

    assert result == "supplied"


def test_get_communication_stream_uses_current_stream_on_maca_graph_mode(monkeypatch):
    monkeypatch.setattr(torch.version, "maca", "3.10.1", raising=False)
    monkeypatch.setattr(metax_buffer, "get_platform", lambda: _Platform())

    result = metax_buffer._get_communication_stream("supplied", _ddp_config(True))

    assert result == "current-stream"
