"""Fast tests for the RSSSM recovery simulator and gate numbers (#957).

The simulator (``hssm.hmm._recovery.simulator``) draws the population that the
RSSSM recovery runs are judged on; the gate numbers
(``hssm.hmm._recovery.gates``) are what those runs report. The recovery fits
themselves are slow tests (``test_rsssm_recovery.py``) and target-size scripts
(``scripts/rsssm_recovery.py``).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from typing import get_args

import numpy as np
import pytest
import xarray as xr
from scipy.special import expit, logit

from hssm import RSSSM
from hssm.hmm import LogisticNormalTransitions, PartialPooling
from hssm.hmm._recovery import (
    DDM_DELTA_T,
    DDM_MAX_T,
    GATE_THRESHOLDS,
    K,
    LAPSE_UPPER,
    SLOW_TEST_SIZE,
    TARGET_SIZE,
    RecoveryPopulation,
    balanced_accuracy,
    chain_shift_intervals,
    count_of,
    coverage_threshold,
    flips_against_truth,
    gate_report,
    judge_gates,
    judged_nodes,
    person_draws,
    pooled_recovery_gate,
    posterior_summary,
    recovery_report,
    regime_path_flips,
    seed_verdict,
    shift_flips_between_chains,
    simulate_regime_paths,
    simulate_rsssm_population,
)
from hssm.hmm.specs import GapDistribution

from .conftest import draws_around, fit_like

SLOW_N, SLOW_T = SLOW_TEST_SIZE["n_participants"], SLOW_TEST_SIZE["n_trials"]
TARGET_N, TARGET_T = TARGET_SIZE["n_participants"], TARGET_SIZE["n_trials"]

PERSON_BLOCKS = ("v", "a", "z", "t", "log_a_baseline", "log_a_shift", "p_stay")


@pytest.fixture(scope="module")
def target():
    """One data set at target size from the target population."""
    return simulate_rsssm_population(1, TARGET_N, TARGET_T)


@pytest.fixture
def no_ddm_trials(monkeypatch):
    """Skip simulating the DDM trials: each comes back as RT 1 s, response 1.

    For tests that read only true values and throw the trials away. The true
    values come from their own random streams, which the trials do not draw
    from, so they do not change; the trials take most of the simulation time.
    """
    from hssm.hmm._recovery import simulator as sim

    def constant_trials(*, theta, **kwargs):
        return np.ones((len(theta["t"]), 2))

    monkeypatch.setattr(sim, "simulate_data", constant_trials)


# ---------------------------------------------------------------------------
# The simulator
# ---------------------------------------------------------------------------


def test_same_seed_gives_the_same_data_and_truth():
    data, truth = simulate_rsssm_population(1, SLOW_N, 60)
    data2, truth2 = simulate_rsssm_population(1, SLOW_N, 60)
    assert data.equals(data2)
    for name in (*PERSON_BLOCKS, "regimes", "lapses"):
        np.testing.assert_array_equal(getattr(truth, name), getattr(truth2, name))
    assert truth.small_gap_people == truth2.small_gap_people

    data3, truth3 = simulate_rsssm_population(2, SLOW_N, 60)
    assert not np.array_equal(data["rt"], data3["rt"])
    assert not np.array_equal(truth.v, truth3.v)


def test_shapes_and_layout(target):
    data, truth = target
    N, T = TARGET_N, TARGET_T
    assert list(data.columns) == ["participant_id", "trial", "rt", "response"]
    assert len(data) == N * T
    np.testing.assert_array_equal(data["participant_id"], np.repeat(np.arange(N), T))
    np.testing.assert_array_equal(data["trial"], np.tile(np.arange(T), N))
    assert truth.n_participants == N and truth.n_trials == T
    for name in ("v", "a", "p_stay"):
        assert getattr(truth, name).shape == (N, K)
    for name in ("z", "t", "log_a_baseline", "log_a_shift", "v_gap"):
        assert getattr(truth, name).shape == (N,)
    assert truth.regimes.shape == truth.lapses.shape == (N, T)
    assert truth.P.shape == (N, K, K)


@pytest.mark.parametrize(
    ("fraction", "n", "expected"),
    [(0.2, 20, 4), (0.2, 6, 1), (0.2, 3, 1), (0.2, 2, 0), (0.5, 5, 3), (0.0, 20, 0)],
)
def test_count_of_rounds_half_up(fraction, n, expected):
    assert count_of(fraction, n) == expected


@pytest.mark.usefixtures("no_ddm_trials")
@pytest.mark.parametrize("n_participants", [SLOW_N, TARGET_N])
def test_small_gap_people_scale_with_n_and_get_the_set_gap(n_participants):
    pop = RecoveryPopulation()
    _, truth = simulate_rsssm_population(3, n_participants, 20, pop)
    small = list(truth.small_gap_people)
    # 20% of the population, as in the spike's 4 of 20.
    assert len(small) == count_of(0.2, n_participants) == round(0.2 * n_participants)
    np.testing.assert_allclose(truth.v_gap[small], pop.small_gap, rtol=0, atol=1e-12)
    others = np.setdiff1d(np.arange(n_participants), small)
    assert np.all(np.abs(truth.v_gap[others] - pop.small_gap) > 1e-6)
    assert np.all(truth.v_gap > 0)  # regime 0 is the low-drift regime

    no_small = RecoveryPopulation(n_small_gap=0)
    _, none = simulate_rsssm_population(3, n_participants, 20, no_small)
    assert none.small_gap_people == ()
    np.testing.assert_array_equal(none.v[others], truth.v[others])

    _, three = simulate_rsssm_population(
        3, n_participants, 20, RecoveryPopulation(n_small_gap=3)
    )
    assert len(three.small_gap_people) == 3
    np.testing.assert_allclose(three.v_gap[list(three.small_gap_people)], pop.small_gap)
    with pytest.raises(ValueError, match="exceeds"):
        simulate_rsssm_population(3, 2, 20, RecoveryPopulation(n_small_gap=3))


@pytest.mark.usefixtures("no_ddm_trials")
def test_mixed_sign_population_changes_only_the_shift():
    _, truth = simulate_rsssm_population(1, TARGET_N, 20)
    pop = RecoveryPopulation.mixed_sign()
    assert (pop.mu_shift, pop.sd_shift) == (0.15, 0.3)
    _, mixed = simulate_rsssm_population(1, TARGET_N, 20, pop)
    # The same standard-normal draws, on the new mean and spread.
    np.testing.assert_allclose(
        (mixed.log_a_shift - 0.15) / 0.3, (truth.log_a_shift - 0.3) / 0.15
    )
    # Both signs occur; the sign decides which regime has the larger a.
    neg = list(mixed.negative_shift_people)
    assert len(truth.negative_shift_people) < len(neg) < TARGET_N
    np.testing.assert_array_equal(neg, np.flatnonzero(mixed.log_a_shift < 0))
    np.testing.assert_array_equal(
        np.sign(mixed.a[:, 1] - mixed.a[:, 0]), np.sign(mixed.log_a_shift)
    )
    # Every other block is unchanged.
    for name in ("v", "z", "t", "log_a_baseline", "p_stay", "regimes"):
        np.testing.assert_array_equal(getattr(mixed, name), getattr(truth, name))
    # About a third of people have a negative shift: P(N(0.15, 0.3) < 0) = 0.31.
    shifts = np.concatenate(
        [
            simulate_rsssm_population(s, TARGET_N, 2, pop)[1].log_a_shift
            for s in range(10)
        ]
    )
    assert 0.2 < np.mean(shifts < 0) < 0.42


# Each population mean and spread, the block it sets, and how to read it back.
_MEANS = {
    "mu_v0": ("v", lambda t: t.v[:, 0]),
    "mu_log_gap": ("v", lambda t: np.log(t.v_gap)),
    "mu_log_a": ("log_a_baseline", lambda t: t.log_a_baseline),
    "mu_shift": ("log_a_shift", lambda t: t.log_a_shift),
    "mu_logit_z": ("z", lambda t: logit(t.z)),
    "mu_log_t": ("t", lambda t: np.log(t.t)),
}
_SPREADS = {
    "sd_v0": "mu_v0",
    "sd_log_gap": "mu_log_gap",
    "sd_log_a": "mu_log_a",
    "sd_shift": "mu_shift",
    "sd_logit_z": "mu_logit_z",
    "sd_log_t": "mu_log_t",
}


@pytest.mark.usefixtures("no_ddm_trials")
@pytest.mark.parametrize("mean", sorted(_MEANS))
def test_each_population_mean_sets_its_block(target, mean):
    _, truth = target
    pop = RecoveryPopulation(n_small_gap=0)
    _, base = simulate_rsssm_population(1, TARGET_N, 20, pop)
    moved = RecoveryPopulation(n_small_gap=0, **{mean: getattr(pop, mean) + 0.5})
    _, shifted = simulate_rsssm_population(1, TARGET_N, 20, moved)
    read = _MEANS[mean][1]
    np.testing.assert_allclose(read(shifted) - read(base), 0.5)


@pytest.mark.usefixtures("no_ddm_trials")
@pytest.mark.parametrize("spread", sorted(_SPREADS))
def test_each_population_spread_sets_its_block(spread):
    pop = RecoveryPopulation(n_small_gap=0)
    read = _MEANS[_SPREADS[spread]][1]
    mean = getattr(pop, _SPREADS[spread])
    _, base = simulate_rsssm_population(1, TARGET_N, 20, pop)
    _, wide = simulate_rsssm_population(
        1,
        TARGET_N,
        20,
        RecoveryPopulation(n_small_gap=0, **{spread: 2 * getattr(pop, spread)}),
    )
    np.testing.assert_allclose(read(wide) - mean, 2 * (read(base) - mean))
    _, flat = simulate_rsssm_population(
        1, TARGET_N, 20, RecoveryPopulation(n_small_gap=0, **{spread: 0.0})
    )
    np.testing.assert_allclose(read(flat), mean)


@pytest.mark.usefixtures("no_ddm_trials")
def test_no_shift_makes_a_the_same_in_both_regimes():
    _, truth = simulate_rsssm_population(
        1, TARGET_N, 20, RecoveryPopulation(mu_shift=0.0, sd_shift=0.0)
    )
    np.testing.assert_array_equal(truth.a[:, 0], truth.a[:, 1])


@pytest.mark.usefixtures("no_ddm_trials")
@pytest.mark.parametrize("stay_logit_sd", [0.0, 0.5, 1.0])
def test_stay_logit_spread_sets_the_spread_of_p(stay_logit_sd):
    pop = RecoveryPopulation(stay_logit_sd=stay_logit_sd, stay_logit_mean=(2.0, 3.0))
    _, truth = simulate_rsssm_population(1, TARGET_N, 20, pop)
    _, base = simulate_rsssm_population(1, TARGET_N, 20, RecoveryPopulation())
    eps = (logit(base.p_stay) - np.array([2.2, 2.9])) / 0.5
    np.testing.assert_allclose(
        logit(truth.p_stay), np.array([2.0, 3.0]) + stay_logit_sd * eps, atol=1e-9
    )


def test_a_is_baseline_plus_centred_shift(target):
    _, truth = target
    b, d = truth.log_a_baseline, truth.log_a_shift
    np.testing.assert_allclose(np.log(truth.a), np.stack([b - d / 2, b + d / 2], 1))
    # The target population draws shifts around a positive mean: d < 0 has
    # probability 0.023, so 5 or more negatives of 20 has probability 1e-4.
    assert np.sum(d < 0) <= 4


@pytest.mark.usefixtures("no_ddm_trials")
def test_spreads_of_zero_give_identical_people():
    pop = RecoveryPopulation.identical()
    _, truth = simulate_rsssm_population(5, 8, 50, pop)
    for name in PERSON_BLOCKS:
        values = getattr(truth, name)
        np.testing.assert_array_equal(values, np.broadcast_to(values[0], values.shape))
    np.testing.assert_allclose(truth.v[0], [0.5, 0.5 + 1.5])
    np.testing.assert_allclose(
        truth.a[0], np.exp([math.log(1.4) - 0.15, math.log(1.4) + 0.15])
    )
    np.testing.assert_allclose(truth.z[0], expit(0.1))
    np.testing.assert_allclose(truth.t[0], 0.3)
    np.testing.assert_allclose(truth.p_stay[0], expit([2.2, 2.9]))
    assert truth.small_gap_people == () and truth.negative_shift_people == ()


@pytest.mark.usefixtures("no_ddm_trials")
def test_options_leave_the_other_blocks_unchanged(target):
    _, truth = target
    # Fewer trials: the same people.
    _, short = simulate_rsssm_population(1, TARGET_N, 40)
    for name in PERSON_BLOCKS:
        np.testing.assert_array_equal(getattr(short, name), getattr(truth, name))
    # Fewer people: the first people's continuous draws are unchanged.
    _, few = simulate_rsssm_population(1, SLOW_N, 20)
    for name in ("z", "t", "log_a_baseline", "log_a_shift", "p_stay"):
        np.testing.assert_array_equal(getattr(few, name), getattr(truth, name)[:SLOW_N])
    np.testing.assert_array_equal(few.v[:, 0], truth.v[:SLOW_N, 0])
    # A global P changes P only.
    _, global_p = simulate_rsssm_population(
        1, TARGET_N, 20, RecoveryPopulation(stay_logit_sd=0.0)
    )
    np.testing.assert_allclose(
        global_p.p_stay, np.broadcast_to(expit([2.2, 2.9]), (20, 2))
    )
    for name in ("v", "a", "z", "t"):
        np.testing.assert_array_equal(getattr(global_p, name), getattr(truth, name))


def test_parameters_stay_in_support(target):
    data, truth = target
    assert np.all(np.isfinite(truth.v)) and np.all(np.diff(truth.v, axis=1) > 0)
    assert np.all(truth.a > 0)
    assert np.all((truth.z > 0) & (truth.z < 1))
    assert np.all(truth.t > 0)
    assert np.all((truth.p_stay > 0) & (truth.p_stay < 1))
    np.testing.assert_allclose(truth.P.sum(axis=-1), 1.0)
    assert set(np.unique(truth.regimes)) == {0, 1}
    rt = data["rt"].to_numpy().reshape(TARGET_N, TARGET_T)
    assert np.all(np.isfinite(rt)) and np.all(rt > 0)
    # Without lapses every response comes after the non-decision time.
    assert not truth.lapses.any()
    assert np.all(rt > truth.t[:, None])
    assert set(np.unique(data["response"])) == {-1.0, 1.0}


def test_lapses_replace_trials_with_uniform_responses(target):
    data, truth = target
    pop = RecoveryPopulation(p_outlier=0.05)
    lapsed, lapse_truth = simulate_rsssm_population(1, TARGET_N, TARGET_T, pop)
    lapses = lapse_truth.lapses.ravel()
    # 5% of 6,000 trials: 300, with a binomial SD of about 17.
    assert 0.035 < lapses.mean() < 0.065
    rt = lapsed["rt"].to_numpy()
    assert np.all((rt[lapses] >= 0) & (rt[lapses] <= LAPSE_UPPER))
    assert set(np.unique(lapsed["response"].to_numpy()[lapses])) == {-1.0, 1.0}
    # Every lapsed trial is redrawn: a new RT and a coin-flip response.
    assert np.all(rt[lapses] != data["rt"].to_numpy()[lapses])
    response, base_response = lapsed["response"].to_numpy(), data["response"].to_numpy()
    assert 0.35 < np.mean(response[lapses] != base_response[lapses]) < 0.65
    # Uniform(0, 20): mean 10 (SE about 0.35 for 300 lapses), reaching near 20.
    assert abs(rt[lapses].mean() - LAPSE_UPPER / 2) < 1.5
    assert rt[lapses].max() > 0.75 * LAPSE_UPPER
    # Trials that did not lapse, and every true value, are unchanged.
    np.testing.assert_array_equal(rt[~lapses], data["rt"].to_numpy()[~lapses])
    for name in (*PERSON_BLOCKS, "regimes"):
        np.testing.assert_array_equal(getattr(lapse_truth, name), getattr(truth, name))


def test_regime_paths_follow_P():
    """A loose statistical check at a fixed seed: transition and start counts."""
    rng = np.random.default_rng(0)
    N, T = 40, 2000
    p_stay = rng.uniform(0.7, 0.97, size=(N, 2))
    P = np.stack(
        [
            np.stack([p_stay[:, 0], 1 - p_stay[:, 0]], 1),
            np.stack([1 - p_stay[:, 1], p_stay[:, 1]], 1),
        ],
        axis=1,
    )
    s = simulate_regime_paths(P, T, np.random.default_rng(1))
    assert s.shape == (N, T)
    for n in range(N):
        for k in range(2):
            prev = s[n, :-1] == k
            n_from = prev.sum()
            stay = (s[n, 1:][prev] == k).mean()
            se = math.sqrt(p_stay[n, k] * (1 - p_stay[n, k]) / n_from)
            assert abs(stay - p_stay[n, k]) < 5 * se

    # The first regime is uniform: 4,000 people, SD of the share about 0.008.
    starts = simulate_regime_paths(np.tile(P[:1], (4000, 1, 1)), 2, rng)[:, 0]
    assert abs(starts.mean() - 0.5) < 0.04


def test_regime_paths_of_the_simulator_follow_its_P(target):
    _, truth = target
    s = truth.regimes
    for k in range(2):
        prev = s[:, :-1] == k
        stay = (s[:, 1:] == k)[prev].mean()
        # Pooled over people, weighted by time spent in regime k.
        expected = np.average(truth.p_stay[:, k], weights=prev.sum(axis=1))
        assert abs(stay - expected) < 0.02


def test_regime_paths_validate_P():
    with pytest.raises(ValueError, match="shape"):
        simulate_regime_paths(np.eye(2), 5, np.random.default_rng(0))
    with pytest.raises(ValueError, match="probability"):
        simulate_regime_paths(np.full((1, 2, 2), 0.6), 5, np.random.default_rng(0))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"sd_v0": -0.1}, "sd_v0"),
        ({"stay_logit_sd": -1.0}, "stay_logit_sd"),
        ({"n_small_gap": -1}, "n_small_gap"),
        ({"n_small_gap": 1.5}, "n_small_gap"),
        ({"n_small_gap": True}, "n_small_gap"),
        ({"small_gap": 0.0}, "small_gap"),
        ({"small_gap": math.inf}, "small_gap"),
        ({"p_outlier": 1.0}, "p_outlier"),
        ({"p_outlier": math.nan}, "p_outlier"),
        ({"stay_logit_mean": (2.0, 2.0, 2.0)}, "stay_logit_mean"),
        ({"stay_logit_mean": (2.0, math.nan)}, "stay_logit_mean"),
        ({"mu_v0": math.nan}, "mu_v0"),
        ({"mu_log_a": math.inf}, "mu_log_a"),
        ({"sd_v0": math.inf}, "sd_v0"),
    ],
)
def test_population_rejects_invalid_values(changes, match):
    with pytest.raises(ValueError, match=match):
        RecoveryPopulation(**changes)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"seed": -1}, "seed"),
        ({"seed": 1.5}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": 1, "n_participants": 0}, "n_participants"),
        ({"seed": 1, "n_participants": 3.9}, "n_participants"),
        ({"seed": 1, "n_participants": True}, "n_participants"),
        ({"seed": 1, "n_trials": 1}, "n_trials"),
        ({"seed": 1, "n_trials": 10.7}, "n_trials"),
    ],
)
def test_simulate_rejects_invalid_sizes(kwargs, match):
    with pytest.raises(ValueError, match=match):
        simulate_rsssm_population(**kwargs)


def test_truth_to_dict_is_json_ready(target):
    _, truth = target
    d = json.loads(json.dumps(truth.to_dict()))
    assert d["seed"] == 1 and d["n_participants"] == TARGET_N
    assert len(d["v"]) == TARGET_N and len(d["regimes"][0]) == TARGET_T
    assert d["small_gap_people"] == list(truth.small_gap_people)
    assert d["population"]["n_small_gap"] is None
    assert len(d["small_gap_people"]) == 4


def test_default_population_is_the_design_table():
    """The defaults are the default population of design §11.4, value by value."""
    assert asdict(RecoveryPopulation()) == {
        "mu_v0": 0.5,
        "sd_v0": 0.3,
        "mu_log_gap": math.log(1.5),
        "sd_log_gap": 0.3,
        "small_gap": 0.3,
        "n_small_gap": None,
        "mu_log_a": math.log(1.4),
        "sd_log_a": 0.15,
        "mu_shift": 0.3,
        "sd_shift": 0.15,
        "mu_logit_z": 0.1,
        "sd_logit_z": 0.2,
        "mu_log_t": math.log(0.3),
        "sd_log_t": 0.2,
        "stay_logit_mean": (2.2, 2.9),
        "stay_logit_sd": 0.5,
        "p_outlier": 0.0,
    }


@pytest.mark.usefixtures("no_ddm_trials")
def test_small_gap_option_sets_the_gap():
    _, truth = simulate_rsssm_population(
        3, TARGET_N, 2, RecoveryPopulation(small_gap=0.1)
    )
    np.testing.assert_allclose(truth.v_gap[list(truth.small_gap_people)], 0.1)


def test_trials_use_each_persons_values_and_a_fine_euler_step(monkeypatch):
    """One simulator call and one seed per person, at a 1e-4 s step.

    At ssm-simulators' default step of 1 ms the Euler scheme inflates a by
    about 0.018 against the analytical likelihood.
    """
    from hssm.hmm._recovery import simulator as sim

    calls = []
    real = sim.simulate_data

    def spy(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(sim, "simulate_data", spy)
    T = 40
    _, truth = simulate_rsssm_population(1, SLOW_N, T)
    assert len(calls) == SLOW_N
    assert len({c["random_state"] for c in calls}) == SLOW_N
    for n, call in enumerate(calls):
        regimes = truth.regimes[n]
        np.testing.assert_array_equal(call["theta"]["v"], truth.v[n, regimes])
        np.testing.assert_array_equal(call["theta"]["a"], truth.a[n, regimes])
        np.testing.assert_array_equal(call["theta"]["z"], np.full(T, truth.z[n]))
        np.testing.assert_array_equal(call["theta"]["t"], np.full(T, truth.t[n]))
        assert call["delta_t"] == DDM_DELTA_T == 1e-4
        assert call["max_t"] == DDM_MAX_T == 100.0


def test_a_persons_trials_change_only_with_their_own_values():
    T = 60
    data, truth = simulate_rsssm_population(1, SLOW_N, T)
    data0, _ = simulate_rsssm_population(
        1, SLOW_N, T, RecoveryPopulation(n_small_gap=0)
    )
    rt = data["rt"].to_numpy().reshape(SLOW_N, T)
    rt0 = data0["rt"].to_numpy().reshape(SLOW_N, T)
    small = list(truth.small_gap_people)
    others = np.setdiff1d(np.arange(SLOW_N), small)
    np.testing.assert_array_equal(rt[others], rt0[others])
    assert not np.array_equal(rt[small], rt0[small])


def test_trials_without_a_response_or_cut_at_the_walk_limit_raise(monkeypatch):
    from hssm.hmm._recovery import simulator as sim

    t = np.array([0.3])
    sim._check_ddm_trials(np.array([[0.8, DDM_MAX_T - 1.5]]), t)
    with pytest.raises(RuntimeError, match="limit"):
        sim._check_ddm_trials(np.array([[0.8, DDM_MAX_T - 0.5]]), t)
    with pytest.raises(RuntimeError, match="without a response"):
        sim._check_ddm_trials(np.array([[-999.0, 0.8]]), t)
    # With walks cut at 3 s, slow trials come back at the limit and raise.
    monkeypatch.setattr(sim, "DDM_MAX_T", 3.0)
    with pytest.raises(RuntimeError, match="limit"):
        simulate_rsssm_population(1, 2, 300)


def test_population_values_are_stored_as_python_numbers():
    pop = RecoveryPopulation(
        n_small_gap=np.int64(1),
        mu_v0=np.float32(0.5),
        stay_logit_mean=np.array([2.0, 3.0]),
    )
    assert type(pop.n_small_gap) is int and type(pop.mu_v0) is float
    assert pop.stay_logit_mean == (2.0, 3.0)
    hash(pop)  # frozen and hashable, even from an array
    _, truth = simulate_rsssm_population(1, 3, 5, pop)
    assert json.loads(json.dumps(truth.to_dict()))["population"]["n_small_gap"] == 1


# ---------------------------------------------------------------------------
# The simulated data as RSSSM data
# ---------------------------------------------------------------------------


def _truth_posterior(truth, pooling, n_draws=2, **overrides):
    """A one-chain posterior holding the true values (and P) at every draw."""
    values = {
        "v": truth.v,
        "a": truth.a,
        "z": truth.z,
        "t": truth.t,
        "P": truth.P[0],  # one global P: the population has stay_logit_sd = 0
    }
    if pooling == "full":
        values.update({k: values[k][0] for k in ("v", "a", "z", "t")})
    values.update(overrides)
    data_vars = {}
    for name, value in values.items():
        value = np.asarray(value, dtype=float)
        dims = ("chain", "draw", *(f"{name}_dim_{i}" for i in range(value.ndim)))
        data_vars[name] = (dims, np.broadcast_to(value, (1, n_draws, *value.shape)))
    ds = xr.Dataset(data_vars, coords={"chain": [0], "draw": np.arange(n_draws)})
    return xr.DataTree.from_dict({"posterior": ds})


@pytest.fixture(scope="module")
def no_pooling_case():
    """Slow-test-size data with one global P, and RSSSM under no pooling."""
    pop = RecoveryPopulation(stay_logit_sd=0.0)
    data, truth = simulate_rsssm_population(4, SLOW_N, SLOW_T, pop)
    model = RSSSM(
        data=data, model="ddm", K=2, switching_params=["v", "a"], pooling="none"
    )
    return model, truth


def test_simulated_data_builds_an_rsssm(no_pooling_case):
    model, truth = no_pooling_case
    assert model.n_participants == SLOW_N and model.n_trials == SLOW_T
    assert model.switching_params == ["v", "a"]
    assert model._mask.all()
    logp = model.pymc_model.compile_logp()(model.pymc_model.initial_point())
    assert np.isfinite(logp)


def _total_loglik(model, idata):
    model.compute_log_likelihood(idata)
    return float(idata.log_likelihood["obs"].values[0, 0].sum())


def test_log_likelihood_prefers_the_truth(no_pooling_case):
    """The per-trial log-likelihood on simulated data is highest at the truth.

    Mirroring the DDM (v -> -v, z -> 1 - z) or swapping a's regimes must fit
    worse, which ties the simulator's response coding and regime labels to
    the model's.
    """
    model, truth = no_pooling_case
    at_truth = _total_loglik(model, _truth_posterior(truth, "none"))
    assert np.isfinite(at_truth)
    mirrored = _truth_posterior(truth, "none", v=-truth.v[:, ::-1], z=1 - truth.z)
    swapped_a = _truth_posterior(truth, "none", a=truth.a[:, ::-1])
    assert at_truth > _total_loglik(model, mirrored) + 50
    assert at_truth > _total_loglik(model, swapped_a) + 10


def test_infer_regimes_recovers_the_simulated_regimes(no_pooling_case):
    """At the true values, FFBS beats guessing each person's majority regime.

    Not for the small-gap person, whose regimes differ by only 0.3 in drift
    (and by a's shift).
    """
    model, truth = no_pooling_case
    idata = _truth_posterior(truth, "none", n_draws=100)
    reg = model.infer_regimes(idata, n_draws=100, seed=0)
    freq = reg.posterior_regimes["regime_sample_frequency"].values  # (N, T, K)
    accuracy = (freq.argmax(axis=-1) == truth.regimes).mean(axis=1)
    share_1 = truth.regimes.mean(axis=1)
    majority = np.maximum(share_1, 1 - share_1)
    big_gap = np.setdiff1d(np.arange(SLOW_N), truth.small_gap_people)
    # Margins from a sweep of 500 data seeds (none failed): a person's
    # accuracy can fall just under their majority share at T = 150.
    assert np.all(accuracy[big_gap] > majority[big_gap] - 0.1)
    assert accuracy[big_gap].mean() > 0.75


def test_identical_population_under_full_pooling():
    data, truth = simulate_rsssm_population(
        4, SLOW_N, 60, RecoveryPopulation.identical()
    )
    model = RSSSM(data=data, model="ddm", K=2, switching_params=["v", "a"])
    assert np.isfinite(_total_loglik(model, _truth_posterior(truth, "full")))
    # 100 FFBS paths: with 2, accuracy fell below 0.8 on a third of data seeds;
    # with 100, none of 1,000 fell below 0.7.
    idata = _truth_posterior(truth, "full", n_draws=100)
    reg = model.infer_regimes(idata, n_draws=100, seed=0)
    freq = reg.posterior_regimes["regime_sample_frequency"].values
    assert (freq.argmax(axis=-1) == truth.regimes).mean() > 0.7


# ---------------------------------------------------------------------------
# The gate numbers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_truth():
    return simulate_rsssm_population(2, 10, 20)[1]


def _well_mixed_draws(truth, rng):
    """Well-mixed draws around ``truth``: v, a, z and t at SD 0.05, P at SD 0.01."""
    draws = {
        name: draws_around(getattr(truth, name), 0.05, rng)
        for name in ("v", "a", "z", "t")
    }
    draws["P"] = draws_around(truth.P[0], 0.01, rng)
    return draws


def test_shift_flips_between_chains_need_two_chains_on_opposite_sides():
    rng = np.random.default_rng(0)
    C, D = 4, 400
    a = np.empty((C, D, 3, 2))
    a[..., 0] = 1.0
    # Person 0: every chain confident that a(1) > a(0).
    a[:, :, 0, 1] = 1.5 + 0.05 * rng.standard_normal((C, D))
    # Person 1: two chains confident on opposite sides.
    a[:, :, 1, 1] = 1.0 + 0.05 * rng.standard_normal((C, D))
    a[0, :, 1, 1] += 0.5
    a[1, :, 1, 1] -= 0.5
    # Person 2: one chain confident, the others straddle zero (not a flip).
    a[:, :, 2, 1] = 1.0 + 0.3 * rng.standard_normal((C, D))
    a[0, :, 2, 1] += 1.0
    assert shift_flips_between_chains(a) == [1]
    # One a shared by everybody is one unit, reported as person 0.
    assert shift_flips_between_chains(a[:, :, 1, :]) == [0]
    with pytest.raises(ValueError, match="shape"):
        shift_flips_between_chains(a[..., :1])


def test_person_draws_broadcasts_global_nodes(small_truth):
    rng = np.random.default_rng(1)
    post = fit_like(
        {
            "v": draws_around(small_truth.v[0], 0.1, rng),
            "P": rng.random((4, 500, 2, 2)),
        }
    )["posterior"].to_dataset()
    v = person_draws(post, "v", small_truth.v.shape)
    assert v.shape == (4, 500, *small_truth.v.shape)
    np.testing.assert_array_equal(v[:, :, 3], v[:, :, 0])
    p_stay = person_draws(post, "p_stay", small_truth.p_stay.shape)
    np.testing.assert_array_equal(
        p_stay[:, :, 0], np.diagonal(post["P"].values, axis1=-2, axis2=-1)
    )
    with pytest.raises(ValueError, match="matches neither"):
        person_draws(post, "v", (10, 3))
    with pytest.raises(KeyError):
        person_draws(post, "z", small_truth.z.shape)


def test_recovery_report_counts_coverage_and_rmse(small_truth):
    rng = np.random.default_rng(2)
    t = small_truth
    good = {name: draws_around(getattr(t, name), 0.05, rng) for name in ("v", "a", "z")}
    # t is off by 10 SDs everywhere: nothing covered, RMSE about 0.5.
    good["t"] = draws_around(t.t, 0.05, rng, shift=0.5)
    rec = recovery_report(fit_like(good), t, blocks=("v", "a", "z", "t", "p_stay"))
    assert "p_stay" not in rec  # no P in this posterior
    assert rec["v"]["n_values"] == 20 and rec["z"]["n_values"] == 10
    assert rec["v"]["n_covered"] >= 16
    assert rec["t"]["n_covered"] == 0 and len(rec["t"]["uncovered"]) == 10
    assert rec["t"]["rmse"] == pytest.approx(0.5, abs=0.01)
    assert rec["v"]["rmse"] < 0.01 and len(rec["v"]["rmse_per_regime"]) == 2
    small = rec["v"]["small_gap_people"]
    assert small["people"] == list(t.small_gap_people)
    assert small["gap_n_covered"] == len(t.small_gap_people)


def test_gate_report_passes_well_mixed_chains_and_flags_failures(small_truth):
    rng = np.random.default_rng(3)
    t = small_truth
    draws = _well_mixed_draws(t, rng)
    probs = np.broadcast_to(t.regimes, (4, *t.regimes.shape)).astype(float)
    report = gate_report(
        fit_like(draws),
        t,
        group_vars=["P"],
        person_vars=["v", "a", "z", "t"],
        regime_probs=probs,
    )
    gates = report["gates"]
    for name in (
        "divergences",
        "group_rhat",
        "group_ess",
        "person_ess",
        "person_rhat",
        "person_rhat_above_1.02",
        "label_flips",
    ):
        assert gates[name]["pass"] is True, name
    assert report["pass"] is True and report["only_ess_failed"] is False
    assert not any(name.startswith("coverage") for name in gates)  # over seeds
    assert report["recovery"]["v"]["n_values"] == 20
    assert report["convergence"]["person"]["n_values"] == 60
    # People who never visit a regime in these 20 trials are not judged.
    accuracy = np.asarray(report["regime_paths"]["balanced_accuracy"])
    np.testing.assert_allclose(accuracy[~np.isnan(accuracy)], 1.0)
    never = np.flatnonzero(np.isnan(accuracy).all(axis=0))
    assert report["regime_paths"]["not_judged"] == never.tolist() != []

    # Divergences, a stuck chain and a swapped regime path in one chain fail.
    stuck = {k: v.copy() for k, v in draws.items()}
    stuck["z"][0] += 0.3
    swapped = probs.copy()
    # A person who visits both regimes in these 20 trials, swapped in chain 2.
    n1 = t.regimes.sum(axis=1)
    person = int(np.flatnonzero((n1 > 0) & (n1 < t.n_trials))[0])
    swapped[2, person] = 1.0 - swapped[2, person]
    bad = gate_report(
        fit_like(stuck, divergences=3),
        t,
        group_vars=["P"],
        person_vars=["v", "a", "z", "t"],
        regime_probs=swapped,
    )
    assert bad["pass"] is False and bad["only_ess_failed"] is False
    assert bad["gates"]["divergences"] == {"value": 3, "threshold": 0, "pass": False}
    assert bad["gates"]["person_rhat"]["pass"] is False
    assert bad["gates"]["label_flips"]["value"] == [person]
    assert bad["regime_paths"]["per_chain"] == [[], [], [person], []]


_GATE_NAMES = (
    "divergences",
    "group_rhat",
    "group_ess",
    "person_ess",
    "person_rhat",
    "person_rhat_above_1.02",
    "label_flips",
)


@pytest.mark.parametrize(
    ("failed", "unjudged", "not_applicable", "expected"),
    [
        ((), (), (), False),
        (("person_ess",), (), (), True),
        (("group_ess", "person_ess"), (), (), True),
        (("person_ess", "person_rhat"), (), (), False),
        (("person_ess", "person_rhat_above_1.02"), (), (), False),
        (("group_ess", "group_rhat"), (), (), False),
        (("person_ess", "divergences"), (), (), False),
        (("label_flips",), (), (), False),
        # A gate that applies but was not judged: not "only ESS".
        (("person_ess",), ("label_flips",), (), False),
        # Full pooling: no person-level nodes, so those gates do not apply.
        (
            ("group_ess",),
            ("person_ess", "person_rhat", "person_rhat_above_1.02"),
            ("person_ess", "person_rhat", "person_rhat_above_1.02"),
            True,
        ),
    ],
)
def test_only_ess_failed_marks_a_seed_for_the_2000_draw_rerun(
    failed, unjudged, not_applicable, expected
):
    from hssm.hmm._recovery.gates import _only_ess_failed

    gates = {
        name: {"pass": None if name in unjudged else name not in failed}
        for name in _GATE_NAMES
    }
    assert _only_ess_failed(gates, not_applicable) is expected


def test_gate_report_without_group_or_person_nodes(small_truth):
    rng = np.random.default_rng(4)
    t = small_truth
    draws = {name: draws_around(getattr(t, name)[0], 0.05, rng) for name in ("v", "z")}
    report = gate_report(fit_like(draws), t, group_vars=["v", "z"], person_vars=[])
    assert report["convergence"]["person"] is None
    assert report["gates"]["person_ess"]["pass"] is None
    assert report["gates"]["group_rhat"]["pass"] is True
    assert set(report["shifts"]) == {"v"}  # no a in the posterior
    assert set(report["recovery"]) == {"v", "z"}


def test_balanced_accuracy_of_regime_paths():
    true = np.array([[0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0]])
    exact = true.astype(float)
    # Person 1 never visits regime 1: no balanced accuracy, not judged.
    assert balanced_accuracy(exact, true)[0] == 1.0
    assert np.isnan(balanced_accuracy(exact, true)[1])
    assert np.isnan(balanced_accuracy(np.zeros_like(exact), true)[1])
    assert balanced_accuracy(1.0 - exact, true)[0] == 0.0
    # Calling everything one regime scores 0.5, however unbalanced the path.
    assert balanced_accuracy(np.ones_like(exact), true)[0] == 0.5
    assert balanced_accuracy(np.zeros_like(exact), true)[0] == 0.5
    # One miss in each regime: (2/3 + 4/5) / 2.
    p = exact.copy()
    p[0, 0], p[0, 3] = 0.9, 0.1
    assert balanced_accuracy(p, true)[0] == pytest.approx((2 / 3 + 4 / 5) / 2)
    # The 0.5 threshold is strict: 0.5 calls regime 0, 0.51 regime 1.
    assert balanced_accuracy(np.full((2, 8), 0.5), true)[0] == 0.5
    q = np.where(true == 1, 0.51, 0.5)
    assert balanced_accuracy(q, true)[0] == 1.0
    # Extra leading axes are chains; a minimum count can be raised.
    assert balanced_accuracy(np.full((3, 2, 8), 0.5), true).shape == (3, 2)
    assert np.isnan(balanced_accuracy(exact, true, min_trials=4)[0])
    assert balanced_accuracy(exact, true, min_trials=3)[0] == 1.0
    with pytest.raises(ValueError, match="finite"):
        balanced_accuracy(np.where(true == 1, np.nan, 0.0), true)
    with pytest.raises(ValueError, match="shape"):
        balanced_accuracy(exact[:, :5], true)


def test_regime_path_flips_below_0_4_in_any_chain():
    accuracy = np.array([[0.9, 0.45, 0.39], [0.95, 0.38, 0.8]])
    flips = regime_path_flips(accuracy)
    assert flips["flipped"] == [1, 2]
    assert flips["per_chain"] == [[2], [1]]


@pytest.mark.parametrize(
    ("n", "expected"), [(120, 100), (60, 48), (200, 170), (100, 82), (40, 31)]
)
def test_coverage_threshold_is_the_binomial_first_percentile(n, expected):
    assert coverage_threshold(n) == expected


def test_pooled_recovery_gate_counts_over_seeds():
    def rep(v, a, rmse_v):
        return {
            "recovery": {
                "v": {"n_covered": v, "n_values": 40, "rmse": rmse_v},
                "a": {"n_covered": a, "n_values": 40, "rmse": 0.2},
                "p_stay": {"n_covered": 10, "n_values": 40, "rmse": 0.05},
            }
        }

    reports = [rep(34, 33, 0.20), rep(33, 34, 0.25), rep(33, 32, 0.30)]
    pooled = pooled_recovery_gate(reports, blocks=("v", "a"))
    assert pooled["blocks"]["v"]["n_covered"] == 100
    assert pooled["blocks"]["v"]["threshold"] == 100
    assert pooled["blocks"]["v"]["coverage_pass"] is True
    assert pooled["blocks"]["a"]["coverage_pass"] is False  # 99 of 120
    assert pooled["pass"] is False
    assert pooled["blocks"]["v"]["rmse_mean"] == pytest.approx(0.25)
    assert pooled["blocks"]["p_stay"]["gated"] is False  # reported, not gated
    assert "threshold" not in pooled["blocks"]["p_stay"]

    # Against a baseline: the geometric mean over seeds of the RMSE ratio.
    base = [rep(40, 40, 0.20), rep(40, 40, 0.20), rep(40, 40, 0.30)]
    vs = pooled_recovery_gate(reports, blocks=("v",), baselines=base)
    ratio = (1.0 * 1.25 * 1.0) ** (1 / 3)
    assert vs["blocks"]["v"]["rmse_ratio_geomean"] == pytest.approx(ratio)
    assert vs["blocks"]["v"]["rmse_pass"] is (ratio <= 1.10)
    assert vs["pass"] is True


def test_shifts_per_chain_and_against_the_truth():
    rng = np.random.default_rng(5)
    C, D = 3, 400
    x = np.empty((C, D, 3, 2))
    x[..., 0] = 0.0
    x[:, :, 0, 1] = 0.5 + 0.05 * rng.standard_normal((C, D))  # sure, positive
    x[:, :, 1, 1] = -0.5 + 0.05 * rng.standard_normal((C, D))  # sure, negative
    x[:, :, 2, 1] = 0.0 + 0.5 * rng.standard_normal((C, D))  # unsure
    intervals = chain_shift_intervals(x)
    assert np.shape(intervals["lo"]) == np.shape(intervals["hi"]) == (C, 3)
    assert np.all(np.asarray(intervals["lo"])[:, 0] > 0)
    assert np.all(np.asarray(intervals["hi"])[:, 1] < 0)

    # True shifts all positive: person 1 is flipped, person 2 is merely unsure.
    against = flips_against_truth(x, np.array([0.4, 0.4, 0.4]))
    assert against["flipped"] == [1]
    p_sign = np.asarray(against["prob_sign_as_truth"])
    assert p_sign[0] == 1.0 and p_sign[1] == 0.0 and 0.3 < p_sign[2] < 0.7
    # A negative true shift: person 0 is flipped instead.
    assert flips_against_truth(x, np.array([-0.4, -0.4, 0.4]))["flipped"] == [0]


def test_posterior_summary_and_99_coverage(small_truth):
    rng = np.random.default_rng(6)
    t = small_truth
    fit = fit_like(
        {"a": draws_around(t.a, 0.05, rng), "z": draws_around(t.z[0], 0.01, rng)}
    )
    summary = posterior_summary(fit, t, blocks=("a", "z", "t"))
    assert set(summary) == {"a", "z"}  # no t in the posterior
    assert set(summary["a"]) == {
        "truth",
        "mean",
        "per_person",
        "q0.005",
        "q0.05",
        "q0.5",
        "q0.95",
        "q0.995",
    }
    np.testing.assert_allclose(summary["a"]["truth"], t.a)
    assert np.shape(summary["z"]["mean"]) == (10,)  # a global z, per person
    lo, hi = np.asarray(summary["a"]["q0.005"]), np.asarray(summary["a"]["q0.995"])
    rec = recovery_report(fit, t, blocks=("a",))
    assert rec["a"]["n_covered_99"] == int(((t.a >= lo) & (t.a <= hi)).sum())
    assert rec["a"]["n_covered_99"] >= rec["a"]["n_covered"]


def test_gate_report_keeps_what_other_gate_definitions_need(small_truth):
    rng = np.random.default_rng(7)
    t = small_truth
    draws = _well_mixed_draws(t, rng)
    report = gate_report(
        fit_like(draws), t, group_vars=["P"], person_vars=["v", "a", "z", "t"]
    )
    assert len(report["diagnostics"]["person"]) == 60
    assert len(report["diagnostics"]["group"]) == 4
    for name in ("v", "a"):
        shift = report["shifts"][name]
        assert np.shape(shift["chain_intervals"]["lo"]) == (4, 10)
        assert shift["flips_between_chains"] == []
        assert shift["against_truth"]["flipped"] == []
    assert set(report["posterior_summary"]) == {"v", "a", "z", "t", "p_stay"}
    assert report["regime_paths"] is None  # no regime paths given


# ---------------------------------------------------------------------------
# Each gate failing on its own
# ---------------------------------------------------------------------------


def _rows(n, r_hat=1.0, bulk=1000.0, tail=1000.0):
    return [
        {"param": f"x[{i}]", "ess_bulk": bulk, "ess_tail": tail, "r_hat": r_hat}
        for i in range(n)
    ]


def _conv(group_rows=None, person_rows=None, divergences=0):
    from hssm.hmm._recovery.gates import _summarise

    group_rows = _rows(4) if group_rows is None else group_rows
    person_rows = _rows(20) if person_rows is None else person_rows
    return {
        "divergences": divergences,
        "group": _summarise(group_rows),
        "person": _summarise(person_rows),
    }


def _with(rows, i, **values):
    rows = [dict(r) for r in rows]
    rows[i].update(values)
    return rows


_NO_FLIPS = {"flipped": []}

# Each case: the convergence summary, the regime paths, the gate that fails.
_ALONE = {
    "divergences": (lambda: _conv(divergences=1), _NO_FLIPS),
    "group_rhat": (
        lambda: _conv(group_rows=_with(_rows(4), 2, r_hat=1.021)),
        _NO_FLIPS,
    ),
    "group_rhat_nan": (
        lambda: _conv(group_rows=_with(_rows(4), 2, r_hat=math.nan)),
        _NO_FLIPS,
    ),
    "group_ess_bulk": (
        lambda: _conv(group_rows=_with(_rows(4), 1, ess_bulk=399.0)),
        _NO_FLIPS,
    ),
    "group_ess_tail": (
        lambda: _conv(group_rows=_with(_rows(4), 1, ess_tail=399.0)),
        _NO_FLIPS,
    ),
    "person_ess_bulk": (
        lambda: _conv(person_rows=_with(_rows(20), 7, ess_bulk=399.0)),
        _NO_FLIPS,
    ),
    "person_ess_tail": (
        lambda: _conv(person_rows=_with(_rows(20), 7, ess_tail=399.0)),
        _NO_FLIPS,
    ),
    "person_ess_nan": (
        lambda: _conv(person_rows=_with(_rows(20), 7, ess_tail=math.nan)),
        _NO_FLIPS,
    ),
    # One of 20 values above 1.05: 5% above 1.02, which the 5% rule allows.
    "person_rhat": (
        lambda: _conv(person_rows=_with(_rows(20), 3, r_hat=1.051)),
        _NO_FLIPS,
    ),
    # Two of 20 values at 1.03: 10% above 1.02, none above 1.05.
    "person_rhat_above_1.02": (
        lambda: _conv(
            person_rows=_with(_with(_rows(20), 3, r_hat=1.03), 4, r_hat=1.03)
        ),
        _NO_FLIPS,
    ),
    "label_flips": (lambda: _conv(), {"flipped": [3]}),
}


@pytest.mark.parametrize("case", sorted(_ALONE))
def test_each_gate_fails_on_its_own(case):
    from hssm.hmm._recovery.gates import _only_ess_failed

    conv, paths = _ALONE[case][0](), _ALONE[case][1]
    gates = judge_gates(conv, paths)
    failing = case.removesuffix("_bulk").removesuffix("_tail").removesuffix("_nan")
    assert gates[failing]["pass"] is False
    assert all(g["pass"] is True for name, g in gates.items() if name != failing)
    assert seed_verdict(gates) is False
    assert _only_ess_failed(gates) is (failing in ("group_ess", "person_ess"))


def test_gates_at_their_thresholds_pass():
    rows = _with(_with(_rows(20, bulk=400.0, tail=400.0), 3, r_hat=1.05), 4, r_hat=1.0)
    conv = _conv(
        group_rows=_rows(4, r_hat=1.02, bulk=400.0, tail=400.0), person_rows=rows
    )
    gates = judge_gates(conv, _NO_FLIPS)
    assert all(g["pass"] is True for g in gates.values())
    assert seed_verdict(gates) is True
    # 1 of 20 values above 1.02 is exactly the 5% the rule allows.
    assert gates["person_rhat_above_1.02"]["value"] == 0.05


def test_a_seed_is_undecided_without_regime_paths_and_levels_can_be_empty():
    gates = judge_gates(_conv(), None)
    assert gates["label_flips"]["pass"] is None
    assert seed_verdict(gates) is None
    # Full pooling: no person-level nodes, so those gates do not apply.
    conv = {"divergences": 0, "group": _conv()["group"], "person": None}
    gates = judge_gates(conv, _NO_FLIPS)
    na = ["person_ess", "person_rhat", "person_rhat_above_1.02"]
    assert all(gates[name]["pass"] is None for name in na)
    assert seed_verdict(gates, na) is True


def test_gate_thresholds_are_read_when_called(monkeypatch):
    monkeypatch.setitem(GATE_THRESHOLDS, "flip_balanced_accuracy_min", 0.6)
    assert regime_path_flips(np.array([[0.55, 0.65]]))["flipped"] == [0]
    gates = judge_gates(_conv(), {"flipped": []})
    assert gates["label_flips"]["threshold"] == 0.6
    monkeypatch.setitem(GATE_THRESHOLDS, "coverage_quantile", 0.05)
    assert coverage_threshold(120) == 102
    monkeypatch.setitem(GATE_THRESHOLDS, "regime_prob_threshold", 0.95)
    true = np.array([[0, 0, 1, 1]])
    assert balanced_accuracy(np.array([[0.1, 0.1, 0.9, 0.9]]), true)[0] == 0.5


def test_gate_report_alone_on_ess_marks_the_seed_for_a_rerun(small_truth):
    """Autocorrelated chains (AR(1), phi 0.8): bulk ESS under 400, R-hat fine."""
    rng = np.random.default_rng(11)
    t = small_truth
    draws = _well_mixed_draws(t, rng)
    phi, eps = 0.8, rng.standard_normal((4, 500, 10))
    ar = np.empty_like(eps)
    ar[:, 0] = eps[:, 0]
    for i in range(1, 500):
        ar[:, i] = phi * ar[:, i - 1] + math.sqrt(1 - phi**2) * eps[:, i]
    draws["z"] = t.z + 0.01 * ar
    probs = np.broadcast_to(t.regimes, (4, *t.regimes.shape)).astype(float)
    report = gate_report(
        fit_like(draws),
        t,
        group_vars=["P"],
        person_vars=["v", "a", "z", "t"],
        regime_probs=probs,
    )
    failed = [name for name, g in report["gates"].items() if g["pass"] is False]
    assert failed == ["person_ess"], report["gates"]
    assert report["pass"] is False and report["only_ess_failed"] is True


def test_gate_report_fails_group_rhat_from_one_shifted_chain(small_truth):
    rng = np.random.default_rng(12)
    t = small_truth
    draws = _well_mixed_draws(t, rng)
    draws["P"][1] += 0.01  # one chain sits 1 SD away
    report = gate_report(
        fit_like(draws), t, group_vars=["P"], person_vars=["v", "a", "z", "t"]
    )
    assert report["gates"]["group_rhat"]["pass"] is False
    assert report["convergence"]["group"]["max_rhat"] > 1.02
    assert report["only_ess_failed"] is False


# ---------------------------------------------------------------------------
# Interval widths, signs and inputs
# ---------------------------------------------------------------------------


def _at_quantile(truth_value, q, rng, n_chains=4, n_draws=500):
    """Draws whose empirical ``q`` quantile is exactly the truth, per value."""
    value = np.asarray(truth_value, dtype=float)
    noise = rng.standard_normal((n_chains, n_draws, *value.shape))
    noise -= np.quantile(noise.reshape(-1, *value.shape), q, axis=0)
    return value + noise


def test_coverage_counts_the_set_interval_width(small_truth):
    rng = np.random.default_rng(13)
    t = small_truth
    # The truth at the 3rd percentile: outside 90% and 93%, inside 95% and 99%.
    fit = fit_like({"a": _at_quantile(t.a, 0.03, rng)})
    rec = recovery_report(fit, t, blocks=("a",))
    assert rec["a"]["n_covered"] == 0 and rec["a"]["n_covered_99"] == 20
    assert recovery_report(fit, t, blocks=("a",), prob=0.93)["a"]["n_covered"] == 0
    assert recovery_report(fit, t, blocks=("a",), prob=0.95)["a"]["n_covered"] == 20
    summary = posterior_summary(fit, t, blocks=("a",))["a"]
    assert np.all(np.asarray(summary["q0.05"]) > t.a)
    assert np.all(np.asarray(summary["q0.005"]) < t.a)


def test_shift_intervals_use_the_set_width():
    rng = np.random.default_rng(14)
    x = np.zeros((2, 500, 1, 2))
    # Chain 0: zero at the 3rd percentile of the shift; chain 1: at the 97th.
    x[0, :, 0, 1] = _at_quantile(0.0, 0.03, rng, n_chains=1)[0]
    x[1, :, 0, 1] = _at_quantile(0.0, 0.97, rng, n_chains=1)[0]
    lo = np.asarray(chain_shift_intervals(x)["lo"])
    np.testing.assert_allclose(lo[:, 0], np.quantile(x[..., 0, 1], 0.05, axis=1))
    assert lo[0, 0] > 0 and np.asarray(chain_shift_intervals(x, 0.99)["lo"])[0, 0] < 0
    assert shift_flips_between_chains(x) == [0]
    assert shift_flips_between_chains(x, prob=0.99) == []
    one = x[:1]
    assert flips_against_truth(one, np.array([-0.1]))["flipped"] == [0]
    assert flips_against_truth(one, np.array([-0.1]), prob=0.99)["flipped"] == []


def test_prob_sign_as_truth_uses_the_true_sign():
    rng = np.random.default_rng(15)
    x = np.zeros((2, 400, 2, 2))
    x[:, :, 0, 1] = 0.5 + 0.05 * rng.standard_normal((2, 400))
    x[:, :, 1, 1] = -0.5 + 0.05 * rng.standard_normal((2, 400))
    p = flips_against_truth(x, np.array([-0.4, -0.4]))["prob_sign_as_truth"]
    assert p == [0.0, 1.0]


def test_named_nodes_must_exist(small_truth):
    rng = np.random.default_rng(16)
    t = small_truth
    draws = {name: draws_around(getattr(t, name), 0.05, rng) for name in ("v", "z")}
    draws["P"] = draws_around(t.P[0], 0.01, rng)
    fit = fit_like(draws)
    with pytest.raises(KeyError, match="typo"):
        gate_report(fit, t, group_vars=["P"], person_vars=["v", "typo"])
    with pytest.raises(KeyError, match=r"\['p'\]"):
        gate_report(fit, t, group_vars=["p"], person_vars=["v"])
    with pytest.raises(ValueError, match="at least one"):
        gate_report(fit, t, group_vars=[], person_vars=[])


def test_shapes_that_fit_both_readings_need_to_be_named():
    """With N = K = 2, a node of shape (2,) is per person or per regime."""
    _, truth = simulate_rsssm_population(1, 2, 20)
    rng = np.random.default_rng(17)
    one_a = np.stack([np.full((4, 50), 1.0), np.full((4, 50), 2.0)], axis=-1)
    post = fit_like({"a": one_a, "v": draws_around(truth.v, 0.05, rng, n_draws=50)})[
        "posterior"
    ].to_dataset()
    with pytest.raises(ValueError, match="fits both"):
        person_draws(post, "a", truth.a.shape)
    per_person = person_draws(post, "a", truth.a.shape, per_person=True)
    np.testing.assert_array_equal(per_person[0, 0], [[1.0, 1.0], [2.0, 2.0]])
    shared = person_draws(post, "a", truth.a.shape, per_person=False)
    np.testing.assert_array_equal(shared[0, 0], [[1.0, 2.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="not one shared value"):
        person_draws(post, "v", truth.v.shape, per_person=False)


def test_a_node_the_same_in_both_regimes_is_per_person(small_truth):
    t = small_truth
    a = np.broadcast_to(t.a[:, 0], (4, 500, 10)).copy()
    post = fit_like({"a": a})["posterior"].to_dataset()
    x = person_draws(post, "a", t.a.shape)
    np.testing.assert_array_equal(x[0, 0, :, 1], t.a[:, 0])


def test_regime_paths_are_checked_and_counted(small_truth):
    rng = np.random.default_rng(18)
    t = small_truth
    draws = _well_mixed_draws(t, rng)
    fit = fit_like(draws)
    nodes = {"group_vars": ["P"], "person_vars": ["v", "a", "z", "t"]}
    probs = np.broadcast_to(t.regimes, (4, *t.regimes.shape)).astype(float)
    with pytest.raises(ValueError, match="chain, N, T"):
        gate_report(fit, t, **nodes, regime_probs=probs[0])
    nan = probs.copy()
    nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        gate_report(fit, t, **nodes, regime_probs=nan)
    paths = gate_report(fit, t, **nodes, regime_probs=probs)["regime_paths"]
    n1 = t.regimes.sum(axis=1)
    np.testing.assert_array_equal(
        paths["n_trials_per_regime"], np.stack([20 - n1, n1], 1)
    )
    few = np.flatnonzero(np.minimum(20 - n1, n1) < 10)
    assert paths["few_trials"] == few.tolist() and len(few) > 0
    never = np.flatnonzero(np.minimum(20 - n1, n1) == 0)
    assert paths["not_judged"] == never.tolist()


def test_regime_path_flips_leave_unjudged_people_out():
    accuracy = np.array([[0.9, np.nan, 0.3], [0.8, np.nan, 0.7]])
    flips = regime_path_flips(accuracy)
    assert flips["flipped"] == [2] and flips["not_judged"] == [1]
    with pytest.raises(ValueError, match="chain, N"):
        regime_path_flips(accuracy[0])


def test_pooled_recovery_gate_refuses_what_it_cannot_judge():
    def rep(blocks):
        return {
            "recovery": {
                b: {"n_covered": 36, "n_values": 40, "rmse": 0.2} for b in blocks
            }
        }

    with pytest.raises(ValueError, match="at least one"):
        pooled_recovery_gate([])
    with pytest.raises(ValueError, match="missing from 1 of 2"):
        pooled_recovery_gate([rep("va"), rep("v")], blocks=("v", "a"))
    with pytest.raises(ValueError, match="missing from 2 of 2"):
        pooled_recovery_gate([rep("v"), rep("v")], blocks=("v", "a"))
    with pytest.raises(ValueError, match="baselines"):
        pooled_recovery_gate([rep("v"), rep("v")], blocks=("v",), baselines=[rep("v")])
    # Full pooling: no block fitted per person, so recovery is not gated.
    pooled = pooled_recovery_gate([rep("va")], blocks=())
    assert pooled["pass"] is None and pooled["blocks"]["v"]["gated"] is False


def test_rmse_ratio_gate_fails_above_1_10():
    def rep(rmse):
        return {"recovery": {"v": {"n_covered": 40, "n_values": 40, "rmse": rmse}}}

    base = [rep(0.2), rep(0.2), rep(0.2)]
    worse = pooled_recovery_gate([rep(0.24)] * 3, blocks=("v",), baselines=base)
    assert worse["blocks"]["v"]["rmse_ratio_geomean"] == pytest.approx(1.2)
    assert worse["blocks"]["v"]["rmse_pass"] is False and worse["pass"] is False
    edge = pooled_recovery_gate([rep(0.22)] * 3, blocks=("v",), baselines=base)
    assert edge["blocks"]["v"]["rmse_pass"] is True and edge["pass"] is True


_ALL = ("v", "a", "z", "t")


@pytest.mark.parametrize(
    ("pooling", "person_P"),
    [
        *(
            pytest.param(
                PartialPooling(params=_ALL, gap=gap), True, id=f"{gap}-person P"
            )
            for gap in get_args(GapDistribution)
        ),
        pytest.param(
            PartialPooling(params=("v", "a")), False, id="v a pooled-shared P"
        ),
        pytest.param("none", False, id="none-shared P"),
        pytest.param("full", True, id="full-person P"),
    ],
)
def test_every_free_node_but_the_offsets_is_judged(panel, pooling, person_P):
    """``judged_nodes`` judges every free node of a built model but the offsets.

    A population node the model creates outside ``POPULATION_NODES`` would go
    unjudged by the recovery gates.
    """
    model = RSSSM(
        data=panel,
        model="ddm",
        K=K,
        switching_params=["v", "a"],
        pooling=pooling,
        transition_prior=LogisticNormalTransitions() if person_P else None,
    ).pymc_model
    # One draw of every node at the node's rank: judged_nodes reads only the
    # names and the ranks.
    posterior = xr.Dataset(
        {
            var.name: (
                ("chain", "draw", *(f"{var.name}_{i}" for i in range(var.ndim))),
                np.zeros((1, 1) + (1,) * var.ndim),
            )
            for var in [*model.free_RVs, *model.deterministics]
        }
    )
    partial = isinstance(pooling, PartialPooling)
    group, person = judged_nodes(
        "partial" if partial else pooling,
        posterior,
        pooling.params if partial else None,
    )
    free = {rv.name for rv in model.free_RVs if not rv.name.endswith("_offset")}
    assert free <= set(group) | set(person)
    assert set(group) & set(person) == set()
