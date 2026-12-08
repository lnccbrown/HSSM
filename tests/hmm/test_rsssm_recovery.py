"""Slow recovery tests for RSSSM on the recovery population (#957).

v and a switch by regime, fitted to the population of ``hssm.hmm._recovery`` at
the slow-test size: 6 people, 150 trials, 2 chains x (500 tuning + 500 draws).
At that size ESS is low, so these tests check recovery loosely, as 90%
intervals covering the truth plus generous bounds on the error of the posterior
means. They never assert the gate numbers: those come from the target-size runs
of ``scripts/rsssm_recovery.py`` (20 people, 300 trials, 4 x 1,000 draws).

Full pooling is judged only on a population where everyone is the same.
"""

from __future__ import annotations

import numpy as np
import pytest

from hssm import RSSSM
from hssm.hmm._recovery import (
    SLOW_TEST_SAMPLING,
    SLOW_TEST_SIZE,
    RecoveryPopulation,
    convergence_report,
    recovery_report,
    simulate_rsssm_population,
)

pytestmark = pytest.mark.slow

SEED = 1


def _fit(pooling, population):
    data, truth = simulate_rsssm_population(
        SEED, **SLOW_TEST_SIZE, population=population
    )
    model = RSSSM(
        data=data, model="ddm", K=2, switching_params=["v", "a"], pooling=pooling
    )
    idata = model.sample(**SLOW_TEST_SAMPLING, random_seed=SEED)
    return model, idata, truth


def _summary(rec):
    return {
        name: (f"{b['n_covered']}/{b['n_values']}", round(b["rmse"], 3))
        for name, b in rec.items()
    }


def test_no_pooling_recovers_v_and_a_switching():
    """Today's no pooling on the target population, at the slow-test size.

    One of the 6 people has a small v gap (0.3); the model has one global P
    while the population's P varies by person, so P(stay) is not checked.
    """
    model, idata, truth = _fit("none", RecoveryPopulation())
    assert truth.small_gap_people == (2,)
    post = idata.posterior
    assert post["v"].shape[-2:] == (6, 2) and post["a"].shape[-2:] == (6, 2)
    # Each person is ordered on v, so regime 0 is the low-drift regime.
    assert bool((post["v"].values[..., 0] < post["v"].values[..., 1]).all())

    conv = convergence_report(idata, ["P"], ["v", "a", "z", "t"])
    assert conv["person"]["max_rhat"] < 1.1, conv["person"]["worst"]
    assert conv["group"]["max_rhat"] < 1.1, conv["group"]["worst"]

    # Loose: at least half of each block inside its 90% interval, and the
    # posterior means within about twice the errors of this fit (v 8/12, a
    # 10/12, z 5/6, t 6/6 covered; RMSE 0.30, 0.30, 0.065, 0.046 with
    # numpyro 0.22). Flipped or misassigned regimes miss most values.
    rec = recovery_report(idata, truth, blocks=("v", "a", "z", "t"))
    summary = _summary(rec)
    for name in ("v", "a", "z", "t"):
        assert rec[name]["n_covered"] >= rec[name]["n_values"] / 2, summary
    for name, max_rmse in {"v": 0.6, "a": 0.6, "z": 0.15, "t": 0.15}.items():
        assert rec[name]["rmse"] < max_rmse, summary


def test_full_pooling_recovers_an_identical_population():
    """Full pooling on a population where everyone is the same.

    Every person has the population means and one global P, so the model is
    the data's own; every value, including P(stay), is checked.
    """
    model, idata, truth = _fit("full", RecoveryPopulation.identical())
    conv = convergence_report(idata, ["v", "a", "z", "t", "P"], [])
    assert conv["group"]["max_rhat"] < 1.05, conv["group"]["worst"]

    rec = recovery_report(idata, truth, blocks=("v", "a", "z", "t", "p_stay"))
    summary = _summary(rec)
    # Every person shares the same values, so count each value once: v, a and
    # P(stay) per regime, z and t, 8 values in all (this fit covers all 8,
    # with RMSE 0.043, 0.045, 0.010, 0.011 and 0.022).
    n_covered = sum(rec[name]["n_covered"] // truth.n_participants for name in rec)
    assert n_covered >= 6, summary
    for name, max_rmse in {
        "v": 0.2,
        "a": 0.2,
        "z": 0.05,
        "t": 0.05,
        "p_stay": 0.1,
    }.items():
        assert rec[name]["rmse"] < max_rmse, summary
