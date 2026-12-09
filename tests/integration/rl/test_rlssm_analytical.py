"""Parameter recovery for the RLSSM with an analytical decision likelihood."""

import arviz as az
import numpy as np
import pytest
from ssms import rl

from tests.helpers.rl import RW_DDM_TRUTH, analytical_model, precision


@pytest.fixture(scope="module", autouse=True)
def _float64_precision_guard():
    """Pin float64 for this module and restore prior precision settings."""
    with precision("float64"):
        yield


@pytest.mark.slow
def test_parameter_recovery():
    """The analytical RLSSM recovers the generating parameters.

    Simulated at delta_t = 1e-4, which shrinks the ~0.02 Euler bias in `a` that
    ssms's default 1 ms step gives the exact likelihood to about 0.005; either is
    below the 3-SD tolerance at this sample size, so the check targets gross errors.
    The r-hat bound is a smoke-test 1.1, not the 1.01 of a final analysis: with
    2 chains of 500 draws the estimate itself reached 1.0106 on CI's Linux runners,
    and the test must stay short.
    """
    config = rl.preset.get("2AB_RW_DDM")
    config.ssm_kwargs = {"delta_t": 1e-4, "max_t": 20.0}
    trials = rl.Simulator(config).simulate(
        theta=RW_DDM_TRUTH, n_trials=200, n_participants=5, random_state=3
    )

    idata = analytical_model(trials).sample(
        sampler="numpyro", chains=2, tune=500, draws=500, random_seed=3
    )

    posterior = idata["posterior"]
    for name, value in RW_DDM_TRUTH.items():
        draws = np.asarray(posterior[name]).ravel()
        assert abs(draws.mean() - value) < 3 * draws.std(), name
    assert int(idata["sample_stats"]["diverging"].sum()) == 0
    rhat = az.rhat(idata["posterior"].dataset, var_names=list(RW_DDM_TRUTH))
    assert float(rhat.to_array().max()) <= 1.1
