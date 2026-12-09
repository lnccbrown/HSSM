"""RLSSM with the analytical LBA (lba2, lba3, lba4) as decision process.

The learner is ssms's ``RescorlaWagnerRaceDrifts``: one drift ``v_i = scaler * q_i``
per arm, responses coded ``0, ..., n - 1``. ssms ships no RW + LBA preset, so the
model is an ``ssms.rl.ModelConfig`` passed through ``RLSSMConfig.from_ssms_model``.
"""

import numpy as np
import pymc as pm
import pytest

from hssm.likelihoods.analytical import logp_lba_jax
from tests.helpers.rl import (
    RW_LBA_TRUTH,
    isolate_registries,
    precision,
    rw_lba_model,
    simulate_rw_lba,
)


@pytest.fixture(scope="module", autouse=True)
def _float64_precision_guard():
    """Pin float64 for this module and restore prior precision settings."""
    with precision("float64"):
        yield


@pytest.fixture(autouse=True)
def isolated_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate global registries and start every test with an empty logp cache."""
    isolate_registries(monkeypatch)


def _reference_logp(n, data, rl_alpha, scaler, A, b):
    """Sum of logp: a NumPy Rescorla-Wagner learner plus `logp_lba_jax`."""
    drifts = []
    for _, trials in data.groupby("participant_id", sort=False):
        q = np.full(n, 0.5)
        for response, reward in zip(trials["response"], trials["feedback"]):
            drifts.append(scaler * q)
            q[int(response)] += rl_alpha * (reward - q[int(response)])
    v = np.array(drifts).T
    obs = data[["rt", "response"]].to_numpy()
    return float(np.sum(logp_lba_jax(obs, A, b, *v)))


def _observed_logp(model):
    """Compile the observed log-likelihood as a function of the named parameters."""
    pymc_model = model.pymc_model
    obs = pymc_model.observed_RVs[0]
    logp = pm.logp(obs, pymc_model.rvs_to_values[obs]).sum()
    fn = pm.compile(inputs=[pymc_model[name] for name in RW_LBA_TRUTH], outputs=logp)
    return lambda point: fn(*(np.asarray(point[name]) for name in RW_LBA_TRUTH))


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize(
    "point", [RW_LBA_TRUTH, {**RW_LBA_TRUTH, "rl_alpha": 0.6, "A": 0.45}]
)
def test_observed_logp_matches_reference(n, point):
    """The model's likelihood is the RW race learner composed with the LBA."""
    data = simulate_rw_lba(n, n_trials=40, n_participants=2, seed=n)

    logp = _observed_logp(rw_lba_model(n, data))(point)

    np.testing.assert_allclose(logp, _reference_logp(n, data, **point), atol=1e-9)


def test_start_satisfies_b_greater_than_A():
    """The model starts at ssms's defaults (A 0.3, b 0.5), not the box midpoints.

    Both midpoints are 0.5, where the LBA's log-likelihood is -inf. A user's
    prior keeps its own start, which the default (0.5) may lie outside of.
    """
    data = simulate_rw_lba(3, n_trials=40, n_participants=2, seed=0)

    initvals = rw_lba_model(3, data).initvals
    user_prior = {"name": "Uniform", "lower": 0.8, "upper": 0.95}
    user = rw_lba_model(3, data, include=[{"name": "b", "prior": user_prior}]).initvals

    np.testing.assert_allclose([initvals["A"], initvals["b"]], [0.3, 0.5], atol=0.02)
    assert np.isfinite(
        _observed_logp(rw_lba_model(3, data))({**RW_LBA_TRUTH, **initvals})
    )
    np.testing.assert_allclose([user["A"], user["b"]], [0.3, 0.875], atol=0.02)
