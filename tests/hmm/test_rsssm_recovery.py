"""Slow recovery test for RSSSM on the recovery population (#957).

v and a switch by regime, fitted with today's no pooling to the default
population of ``hssm.hmm._recovery`` at the slow-test size: 6 people, 150
trials, 2 chains x (500 tuning + 500 draws). At that size ESS is low, so the
test checks recovery loosely (design §11.2) and never asserts the gate numbers:
those come from the target-size runs of ``scripts/rsssm_recovery.py`` (20
people, 300 trials, 4 x 1,000 draws).
"""

from __future__ import annotations

import pytest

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

# Twice the posterior-mean RMSE this fit gives (v 0.300, a 0.303, z 0.065,
# t 0.046; numpyro 0.22, PyMC 6.4, JAX 0.12): a regression guard.
MAX_RMSE = {"v": 0.60, "a": 0.61, "z": 0.13, "t": 0.092}


def test_no_pooling_recovers_v_and_a_switching():
    """Today's no pooling on the default population, at the slow-test size.

    Per block the model fits per person (v, a, z, t): at least half the values
    inside their equal-tailed 90% intervals, posterior-mean RMSE below
    ``MAX_RMSE``, and every R-hat below 1.1. P is global while the population's
    P varies by person, so P(stay) is not asserted. One of the 6 people has a
    small v gap (0.3).
    """
    data, truth = simulate_rsssm_population(SEED, **SLOW_TEST_SIZE)
    assert truth.small_gap_people == (2,)
    model = RSSSM(
        data=data, model="ddm", K=2, switching_params=["v", "a"], pooling="none"
    )
    idata = model.sample(**SLOW_TEST_SAMPLING, random_seed=SEED)

    post = idata.posterior
    assert post["v"].shape[-2:] == (6, 2) and post["a"].shape[-2:] == (6, 2)
    # Each person is ordered on v, so regime 0 is the low-drift regime.
    assert bool((post["v"].values[..., 0] < post["v"].values[..., 1]).all())

    rec = recovery_report(idata, truth, blocks=tuple(MAX_RMSE))
    counts = {
        name: (f"{b['n_covered']}/{b['n_values']}", round(b["rmse"], 3))
        for name, b in rec.items()
    }
    for name, max_rmse in MAX_RMSE.items():
        assert rec[name]["n_covered"] >= rec[name]["n_values"] / 2, counts
        assert rec[name]["rmse"] < max_rmse, counts

    conv = convergence_report(idata, ["P"], list(MAX_RMSE))
    for level in ("group", "person"):
        assert conv[level]["max_rhat"] < 1.1, conv[level]["worst"]
