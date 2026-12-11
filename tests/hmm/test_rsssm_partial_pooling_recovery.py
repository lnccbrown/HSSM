"""Slow recovery tests for hierarchical RSSSM (#957, design §11.2).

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
import numpy as np
import pytensor
import pytest

import hssm
from hssm import RSSSM
from hssm.hmm import LogisticNormalTransitions, PartialPooling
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


# ---------------------------------------------------------------------------
# PR 4: pooling a, the same in every regime
# ---------------------------------------------------------------------------

#: PR 4's population: a the same in both regimes (no shift), z and t the same
#: for everyone.
POOLED_A_POPULATION = RecoveryPopulation(
    mu_shift=0.0, sd_shift=0.0, sd_logit_z=0.0, sd_log_t=0.0
)
# Twice the posterior-mean RMSE this fit gave in float64 (v 0.267, a 0.076):
# a regression guard.  It covered v 11/12 and a 12/12, with no divergences and
# R-hat at most 1.012 (group) and 1.005 (person); the 90% interval of a_sigma
# was [0.114, 0.362], around the population's 0.15 (0.199 among these six
# people).  It took 88 s, sharing 4 CPUs with other work.
POOLED_A_MAX_RMSE = {"v": 0.54, "a": 0.16}


@pytest.fixture(scope="module")
def pooled_a_fit():
    """Pooled v and a (a not switching) on PR 4's population."""
    data, truth = simulate_rsssm_population(
        SEED, N_PEOPLE, N_TRIALS, POOLED_A_POPULATION
    )
    model = RSSSM(
        data=data,
        model="ddm",
        K=2,
        switching_params=["v"],
        pooling=PartialPooling(params=("v", "a")),
    )
    idata = model.sample(**SLOW_TEST_SAMPLING, random_seed=SEED, progressbar=False)
    return model, idata, truth


def test_pooled_a_recovers_v_and_a(pooled_a_fit):
    """Each person's v and a are recovered, with a's spread across people."""
    _, idata, truth = pooled_a_fit
    post = idata.posterior
    assert post["a"].shape[-1:] == (N_PEOPLE,)
    group = ["v_mu", "v_sigma", "v_gap_mu", "v_gap_sigma", "a_mu", "a_sigma"]
    group += ["z", "t", "P"]
    _check(idata, truth, POOLED_A_MAX_RMSE, group, ["v", "a"])
    # The spread of log a across people: its 90% interval covers the truth's.
    sigma = post["a_sigma"].values.ravel()
    lo, hi = np.quantile(sigma, [0.05, 0.95])
    true_sd = float(np.std(np.log(truth.a[:, 0])))
    _log.info("a_sigma 90%% interval [%.3f, %.3f]; truth's SD %.3f", lo, hi, true_sd)
    assert lo < POOLED_A_POPULATION.sd_log_a < hi


# ---------------------------------------------------------------------------
# PR 5: pooling a that switches, a baseline plus a same-sign shift
# ---------------------------------------------------------------------------

#: PR 5's population: the default one, with z and t the same for everyone.
SWITCHING_A_POPULATION = RecoveryPopulation(sd_logit_z=0.0, sd_log_t=0.0)
# Twice the posterior-mean RMSE this fit gave in float64 (v 0.209, a 0.149):
# a regression guard.  It covered v 11/12 and a 11/12, with no divergences and
# R-hat at most 1.014 (group) and 1.008 (person); the shift log a(n, 1) -
# log a(n, 0) had RMSE 0.120, one person's true shift being -0.026, which the
# model's positive shift cannot reach.  It took 133 s, sharing 4 CPUs with
# other work.
SWITCHING_A_MAX_RMSE = {"v": 0.42, "a": 0.30}


@pytest.fixture(scope="module")
def switching_a_fit():
    """Pooled v and a, both switching, on PR 5's population."""
    data, truth = simulate_rsssm_population(
        SEED, N_PEOPLE, N_TRIALS, SWITCHING_A_POPULATION
    )
    model = RSSSM(
        data=data,
        model="ddm",
        K=2,
        switching_params=["v", "a"],
        pooling=PartialPooling(params=("v", "a")),
    )
    idata = model.sample(**SLOW_TEST_SAMPLING, random_seed=SEED, progressbar=False)
    return model, idata, truth


def test_switching_a_recovers_v_and_a(switching_a_fit):
    """Each person's v and a(n, k) are recovered, with a larger in regime 1."""
    _, idata, truth = switching_a_fit
    post = idata.posterior
    a = post["a"].values
    assert a.shape[-2:] == (N_PEOPLE, 2)
    assert bool((a[..., 1] > a[..., 0]).all())
    group = ["v_mu", "v_sigma", "v_gap_mu", "v_gap_sigma", "a_mu", "a_sigma"]
    group += ["a_shift_mu", "a_shift_sigma", "z", "t", "P"]
    _check(idata, truth, SWITCHING_A_MAX_RMSE, group, ["v", "a"])
    shift = np.log(a[..., 1]) - np.log(a[..., 0])
    rmse = float(np.sqrt(np.mean((shift.mean(axis=(0, 1)) - truth.log_a_shift) ** 2)))
    _log.info("shift RMSE %.3f; true shifts %s", rmse, np.round(truth.log_a_shift, 3))


# ---------------------------------------------------------------------------
# PR 6: pooling z and t, the same in every regime
# ---------------------------------------------------------------------------

#: PR 6's population: the default one, every spread nonzero, no lapses.
POOLED_ALL_POPULATION = RecoveryPopulation()
# Twice the posterior-mean RMSE this fit gave in float64 (v 0.342, a 0.231,
# z 0.056, t 0.037): a regression guard.  It covered v 10/12, a 10/12, z 4/6
# and t 5/6, with 2 divergences and R-hat at most 1.010 (group) and 1.007
# (person); t's largest draw stayed 0.022-0.087 s below each person's fastest
# RT.  It took 141 s, sharing 4 CPUs with other work.
POOLED_ALL_MAX_RMSE = {"v": 0.68, "a": 0.46, "z": 0.11, "t": 0.074}


@pytest.fixture(scope="module")
def pooled_all_fit():
    """Pooled v, a, z and t, v and a switching, on the default population."""
    data, truth = simulate_rsssm_population(
        SEED, N_PEOPLE, N_TRIALS, POOLED_ALL_POPULATION
    )
    model = RSSSM(
        data=data,
        model="ddm",
        K=2,
        switching_params=["v", "a"],
        pooling=PartialPooling(params=("v", "a", "z", "t")),
    )
    idata = model.sample(**SLOW_TEST_SAMPLING, random_seed=SEED, progressbar=False)
    return model, data, idata, truth


def test_pooled_all_recovers_v_a_z_and_t(pooled_all_fit):
    """Each person's v, a, z and t are recovered; t stays below every fastest RT."""
    _, data, idata, truth = pooled_all_fit
    post = idata.posterior
    for name in ("z", "t"):
        assert post[name].shape[-1:] == (N_PEOPLE,)
    group = ["v_mu", "v_sigma", "v_gap_mu", "v_gap_sigma", "a_mu", "a_sigma"]
    group += ["a_shift_mu", "a_shift_sigma", "z_mu", "z_sigma", "t_mu", "t_sigma"]
    _check(idata, truth, POOLED_ALL_MAX_RMSE, group + ["P"], ["v", "a", "z", "t"])
    # Divergences cannot show whether t crosses the soft floor (math §8.9).
    fastest = data.groupby("participant_id")["rt"].min().to_numpy()
    margin = post["t"].values.max(axis=(0, 1)) - fastest
    _log.info("largest draw of t minus fastest RT, per person %s", np.round(margin, 4))
    assert np.all(margin < 0), margin


# ---------------------------------------------------------------------------
# PR 8: a transition matrix per participant
# ---------------------------------------------------------------------------

#: PR 8's population: the default one, stay logits spread 0.5 across people,
#: one of the six with a small v gap.
PERSON_P_POPULATION = RecoveryPopulation()
# Twice the posterior-mean RMSE this fit gave in float64 (v 0.395, a 0.189,
# z 0.047, t 0.052, P(stay) 0.037): a regression guard.  It covered v 11/12,
# a 12/12, z 5/6, t 5/6 and P(stay) 12/12, with 12 divergences and R-hat at
# most 1.010 (group) and 1.035 (person).  It took 142 s, sharing 4 CPUs with
# other work.
PERSON_P_MAX_RMSE = {"v": 0.79, "a": 0.38, "z": 0.094, "t": 0.10, "p_stay": 0.074}


@pytest.fixture(scope="module")
def person_p_fit():
    """No pooling of v, a, z and t, with one logistic-normal P per person."""
    data, truth = simulate_rsssm_population(
        SEED, N_PEOPLE, N_TRIALS, PERSON_P_POPULATION
    )
    model = RSSSM(
        data=data,
        model="ddm",
        K=2,
        switching_params=["v", "a"],
        pooling="none",
        transition_prior=LogisticNormalTransitions(),
    )
    idata = model.sample(**SLOW_TEST_SAMPLING, random_seed=SEED, progressbar=False)
    return model, idata, truth


def test_person_p_recovers_stay_probabilities(person_p_fit):
    """Each person's P(stay) is recovered, with the other blocks."""
    _, idata, truth = person_p_fit
    post = idata.posterior
    assert post["P"].shape[-3:] == (N_PEOPLE, 2, 2)
    np.testing.assert_allclose(post["P"].values.sum(axis=-1), 1.0, rtol=1e-12)
    group = ["switch_logit_mu", "switch_logit_sigma"]
    _check(idata, truth, PERSON_P_MAX_RMSE, group, ["v", "a", "z", "t", "P"])
    stay = np.diagonal(post["P"].values, axis1=-2, axis2=-1).mean(axis=(0, 1))
    _log.info(
        "P(stay) posterior means %s; truth %s",
        np.round(stay, 3).tolist(),
        np.round(truth.p_stay, 3).tolist(),
    )
