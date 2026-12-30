# Copyright (c) 2026, BAAI. All rights reserved.
"""Keep CUDA graph RNG tracker choices local to each graph test."""

import pytest

import megatron.core.tensor_parallel.random as tensor_parallel_random


@pytest.fixture(autouse=True)
def isolated_rng_tracker(monkeypatch):
    # Graph tests select TE or inference trackers. Restore the previous tracker
    # afterwards so later native checkpoint tests use their configured RNG mode.
    monkeypatch.setattr(tensor_parallel_random, '_CUDA_RNG_STATE_TRACKER', None)
    monkeypatch.setattr(tensor_parallel_random, '_CUDA_RNG_STATE_TRACKER_INITIALIZED', False)
