"""Slow recovery test for RSSSM on the recovery population (#957).

v and a switch by regime, fitted with today's no pooling to the default
population of ``hssm.hmm._recovery`` at the slow-test size: 6 people, 150
trials, 2 chains x (500 tuning + 500 draws). At that size ESS is low, so the
test checks recovery loosely (design §11.2) and never asserts the gate numbers:
those come from the target-size runs of ``scripts/rsssm_recovery.py`` (20
people, 300 trials, 4 x 1,000 draws).
"""

from __future__ import annotations

import logging

import jax
import pytensor
import pytest

import hssm
from hssm import RSSSM
from hssm.hmm._recovery import (
    SLOW_TEST_SAMPLING,
    SLOW_TEST_SIZE,
    convergence_report,
    recovery_report,
    simulate_rsssm_population,
)

pytestmark = pytest.mark.slow

SEED = 1

# Twice the posterior-mean RMSE this fit gives in float64 (v 0.175, a 0.122,
# z 0.032, t 0.022; numpyro 0.22, PyMC 6.4, JAX 0.12): a regression guard. It
# covered v 12/12, a 12/12, z 6/6 and t 6/6, with 3 divergences and R-hat at
# most 1.008. Giving everyone the population value scores a 0.300, z 0.061 and
# t 0.029 on these data, so the bounds for z and t catch only gross
# regressions; coverage is the recovery check.
MAX_RMSE = {"v": 0.35, "a": 0.24, "z": 0.064, "t": 0.044}


@pytest.fixture(autouse=True, scope="module")
def _float64():
    """Fit in float64, the precision the bounds were set in.

    Other test modules call ``hssm.set_floatX("float32")`` at import time,
    which pytest runs at collection, so in a full run this module would
    otherwise fit in float32. Module scope also covers module-scoped fit
    fixtures. The previous setting is restored afterwards.
    """
    prev_floatx = pytensor.config.floatX
    prev_x64 = jax.config.jax_enable_x64
    hssm.set_floatX("float64", update_jax=True)
    yield
    hssm.set_floatX(prev_floatx)
    jax.config.update("jax_enable_x64", prev_x64)


def test_no_pooling_recovers_v_and_a_switching():
    """Today's no pooling on the default population, at the slow-test size.

    Per block the model fits per person (v, a, z, t): at least half the values
    inside their equal-tailed 90% intervals, posterior-mean RMSE below
    ``MAX_RMSE``, and every R-hat below 1.1. P is global while the population's
    P varies by person, so P(stay) is not asserted. One of the 6 people has a
    small v gap (0.3). The coverage counts are logged.
    """
    data, truth = simulate_rsssm_population(SEED, **SLOW_TEST_SIZE)
    assert truth.small_gap_people == (2,)
    model = RSSSM(
        data=data, model="ddm", K=2, switching_params=["v", "a"], pooling="none"
    )
    idata = model.sample(**SLOW_TEST_SAMPLING, random_seed=SEED)

    post = idata.posterior
    assert post["v"].dtype == "float64"
    assert post["v"].shape[-2:] == (6, 2) and post["a"].shape[-2:] == (6, 2)
    # Each person is ordered on v, so regime 0 is the low-drift regime.
    assert bool((post["v"].values[..., 0] < post["v"].values[..., 1]).all())

    rec = recovery_report(idata, truth, blocks=tuple(MAX_RMSE))
    counts = {
        name: (f"{b['n_covered']}/{b['n_values']}", round(b["rmse"], 3))
        for name, b in rec.items()
    }
    conv = convergence_report(idata, ["P"], list(MAX_RMSE))
    logging.getLogger(__name__).info(
        "coverage and RMSE %s; divergences %d; max R-hat group %.3f, person %.3f",
        counts,
        conv["divergences"],
        conv["group"]["max_rhat"],
        conv["person"]["max_rhat"],
    )
    for name, max_rmse in MAX_RMSE.items():
        assert rec[name]["n_covered"] >= rec[name]["n_values"] / 2, counts
        assert rec[name]["rmse"] < max_rmse, counts

    for level in ("group", "person"):
        assert conv[level]["max_rhat"] < 1.1, conv[level]["worst"]
