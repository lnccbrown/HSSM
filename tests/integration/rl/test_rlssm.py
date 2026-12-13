"""Sampling smoke test for RLSSM with a custom config."""

import pytest

from hssm.rl import RLSSM
from tests.helpers.rl import load_rldm_data, make_rlssm_config, precision


@pytest.fixture(scope="module", autouse=True)
def _float32_precision_guard():
    """Pin float32 for this module and restore prior precision settings."""
    with precision("float32"):
        yield


@pytest.mark.slow
def test_rlssm_sample_smoke() -> None:
    """Minimal sampling run should return an InferenceData object."""
    model = RLSSM(data=load_rldm_data(), model_config=make_rlssm_config())
    trace = model.sample(
        draws=4, tune=50, chains=1, cores=1, sampler="numpyro", target_accept=0.9
    )
    assert trace is not None
