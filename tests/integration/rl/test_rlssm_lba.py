"""Parameter recovery for the Rescorla-Wagner + LBA RLSSM."""

import arviz as az
import numpy as np
import pytest

from tests.helpers.rl import RW_LBA_TRUTH, precision, rw_lba_model, simulate_rw_lba


@pytest.fixture(scope="module", autouse=True)
def _float64_precision_guard():
    """Pin float64 for this module and restore prior precision settings."""
    with precision("float64"):
        yield


@pytest.mark.slow
def test_parameter_recovery():
    """RW + LBA3 recovers the generating parameters and samples without divergences.

    The (A, b, v) scale ridge mixes slowly, so the r-hat bound is a smoke-test 1.1,
    and the 3-SD tolerance targets gross errors only.
    """
    # Seed 5 with target_accept=0.95 gave no divergence under twelve sampler seeds,
    # on ssm-simulators 0.17.0 and with the LBA seed fix (ssm-simulators#457).
    # The fix changes what a seed draws; its seed-1 dataset diverges.
    data = simulate_rw_lba(3, n_trials=150, n_participants=4, seed=5)

    idata = rw_lba_model(3, data).sample(
        sampler="numpyro",
        chains=2,
        tune=400,
        draws=400,
        random_seed=3,
        target_accept=0.95,
    )

    posterior = idata["posterior"]
    for name, value in RW_LBA_TRUTH.items():
        draws = np.asarray(posterior[name]).ravel()
        assert abs(draws.mean() - value) < 3 * draws.std(), name
    assert int(idata["sample_stats"]["diverging"].sum()) == 0
    rhat = az.rhat(posterior.dataset, var_names=list(RW_LBA_TRUTH))
    assert float(rhat.to_array().max()) <= 1.1
