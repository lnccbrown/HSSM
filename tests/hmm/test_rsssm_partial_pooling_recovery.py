"""Slow recovery tests for RSSSM under partial pooling (#957, design §11.2).

One fit per pull request of the hierarchical release, at slow-test size (6
people, 2 chains x (500 tuning + 500 draws), nutpie), each shared by that PR's
tests through a module-scoped fixture.  At that size ESS is low, so recovery is
checked loosely and the gate numbers are never asserted: those come from the
target-size runs of ``scripts/rsssm_recovery.py``.

Per block the model fits per person: at least half the values inside their
equal-tailed 90% intervals, a posterior-mean RMSE below the stated bound (twice
what the fit gave when the test was written: a regression guard), and every
R-hat below 1.1.
"""

from __future__ import annotations

import logging

import jax
import pytensor
import pytest

import hssm
from hssm import RSSSM
from hssm.hmm import PartialPooling
from hssm.hmm._recovery import (
    SLOW_TEST_SAMPLING,
    RecoveryPopulation,
    convergence_report,
    recovery_report,
    simulate_rsssm_population,
)

pytestmark = pytest.mark.slow

SEED = 1
N_PEOPLE = 6
N_TRIALS = 100

_log = logging.getLogger(__name__)


@pytest.fixture(autouse=True, scope="module")
def _float64():
    """Fit in float64, the precision the bounds were set in (see PR 1's test)."""
    prev_floatx = pytensor.config.floatX
    prev_x64 = jax.config.jax_enable_x64
    hssm.set_floatX("float64", update_jax=True)
    yield
    hssm.set_floatX(prev_floatx)
    jax.config.update("jax_enable_x64", prev_x64)


def _check(idata, truth, max_rmse, group_vars, person_vars):
    """Assert §11.2's loose recovery on the blocks of ``max_rmse``."""
    rec = recovery_report(idata, truth, blocks=tuple(max_rmse))
    counts = {
        name: (f"{b['n_covered']}/{b['n_values']}", round(b["rmse"], 3))
        for name, b in rec.items()
    }
    conv = convergence_report(idata, group_vars, person_vars)
    _log.info(
        "coverage and RMSE %s; divergences %d; max R-hat group %.3f, person %.3f",
        counts,
        conv["divergences"],
        conv["group"]["max_rhat"],
        conv["person"]["max_rhat"],
    )
    for name, bound in max_rmse.items():
        assert rec[name]["n_covered"] >= rec[name]["n_values"] / 2, counts
        assert rec[name]["rmse"] < bound, counts
    for level in ("group", "person"):
        assert conv[level]["max_rhat"] < 1.1, conv[level]["worst"]
    return rec, conv


# ---------------------------------------------------------------------------
# PR 3: pooling v
# ---------------------------------------------------------------------------

#: PR 3's population: a switches but is the same for everyone, as are z and t.
POOLED_V_POPULATION = RecoveryPopulation(
    sd_log_a=0.0, sd_shift=0.0, sd_logit_z=0.0, sd_log_t=0.0
)
# Twice the posterior-mean RMSE of v this fit gave in float64 (0.188; nutpie
# 0.16.11, PyMC 6.4): a regression guard.  It covered v 11/12, with no
# divergences and R-hat at most 1.026 (group) and 1.005 (person); the regime
# paths were 0.888 accurate.  Both tests took 133 s together, sharing 4 CPUs
# with other work.
POOLED_V_MAX_RMSE = {"v": 0.38}


@pytest.fixture(scope="module")
def pooled_v_fit():
    """Pooled v (a, z, t global) on PR 3's population, 6 people x 100 trials."""
    data, truth = simulate_rsssm_population(
        SEED, N_PEOPLE, N_TRIALS, POOLED_V_POPULATION
    )
    model = RSSSM(
        data=data,
        model="ddm",
        K=2,
        switching_params=["v", "a"],
        pooling=PartialPooling(params=("v",)),
    )
    idata = model.sample(**SLOW_TEST_SAMPLING, random_seed=SEED, progressbar=False)
    return model, idata, truth


def test_pooled_v_recovers_v(pooled_v_fit):
    """Each person's v is recovered, ordered, with the population nodes."""
    _, idata, truth = pooled_v_fit
    post = idata.posterior
    assert post["v"].dtype == "float64"
    assert post["v"].shape[-2:] == (N_PEOPLE, 2)
    assert bool((post["v"].values[..., 0] < post["v"].values[..., 1]).all())
    group = ["v_mu", "v_sigma", "v_gap_mu", "v_gap_sigma", "a", "z", "t", "P"]
    _check(idata, truth, POOLED_V_MAX_RMSE, group, ["v"])


def test_pooled_v_regimes_and_log_likelihood(pooled_v_fit):
    """Regime recovery and the per-trial log-likelihood run on the fit."""
    model, idata, truth = pooled_v_fit
    regimes = model.infer_regimes(idata, n_draws=50, seed=SEED)
    freq = regimes["posterior_regimes"]["regime_sample_frequency"].values
    p1 = freq[..., 1]
    accuracy = ((p1 > 0.5) == truth.regimes.astype(bool)).mean()
    _log.info("regime accuracy %.3f", accuracy)
    assert accuracy > 0.8
    ll = model.compute_log_likelihood(idata)["log_likelihood"]["obs"]
    assert ll.shape[-1] == N_PEOPLE * N_TRIALS
