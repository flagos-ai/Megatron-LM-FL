# Copyright (c) 2026, BAAI. All rights reserved.
"""Model-parallel state for component tests inside the existing torchrun world."""

import pytest

from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.test_utilities import Utils


@pytest.fixture
def model_parallel_state():
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    try:
        model_parallel_cuda_manual_seed(1234)
        yield
    finally:
        Utils.destroy_model_parallel()
