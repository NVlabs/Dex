"""Refuse required GPU runs that collect no GPU tests."""

import os

import pytest

_REQUIRE_GPU = "DEXTRAH_REQUIRE_GPU_TESTS"


def test_gpu_gate_requires_a_gpu_test_to_have_been_collected(request) -> None:
    if os.environ.get(_REQUIRE_GPU) != "1":
        pytest.skip(f"{_REQUIRE_GPU} is not set")

    if not any(item.get_closest_marker("gpu") is not None for item in request.session.items):
        pytest.fail(
            f"{_REQUIRE_GPU}=1 but no `gpu`-marked test was collected. "
            "The selection excluded every GPU test. "
            "Include them in the run on a GPU machine."
        )
