"""Fast tests for the RSSSM recovery simulator and gate numbers (#957).

The simulator (``hssm.hmm._recovery.simulator``) draws the population that the
RSSSM recovery runs are judged on; the gate numbers
(``hssm.hmm._recovery.gates``) are what those runs report. The recovery fits
themselves are slow tests (``test_rsssm_recovery.py``) and target-size scripts
(``scripts/rsssm_recovery.py``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr
from scipy.special import expit

from hssm import RSSSM
from hssm.hmm._recovery import (
    K,
    LAPSE_UPPER,
    SLOW_TEST_SIZE,
    TARGET_SIZE,
    RecoveryPopulation,
    chain_shift_intervals,
    count_of,
    flips_against_truth,
    gate_report,
    label_flips,
    person_draws,
    posterior_summary,
    recovery_report,
    simulate_regime_paths,
    simulate_rsssm_population,
)

SLOW_N, SLOW_T = SLOW_TEST_SIZE["n_participants"], SLOW_TEST_SIZE["n_trials"]
TARGET_N, TARGET_T = TARGET_SIZE["n_participants"], TARGET_SIZE["n_trials"]

PERSON_BLOCKS = ("v", "a", "z", "t", "log_a_baseline", "log_a_shift", "p_stay")


@pytest.fixture(scope="module")
def target():
    """One data set at target size from the target population."""
    return simulate_rsssm_population(1, TARGET_N, TARGET_T)


# ---------------------------------------------------------------------------
# The simulator
# ---------------------------------------------------------------------------


def test_same_seed_gives_the_same_data_and_truth(target):
    data, truth = target
    data2, truth2 = simulate_rsssm_population(1, TARGET_N, TARGET_T)
    assert data.equals(data2)
    for name in (*PERSON_BLOCKS, "regimes", "lapses"):
        np.testing.assert_array_equal(getattr(truth, name), getattr(truth2, name))
    assert truth.small_gap_people == truth2.small_gap_people

    data3, truth3 = simulate_rsssm_population(2, TARGET_N, TARGET_T)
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

    no_small = RecoveryPopulation(small_gap_fraction=0.0)
    _, none = simulate_rsssm_population(3, n_participants, 20, no_small)
    assert none.small_gap_people == ()
    np.testing.assert_array_equal(none.v[others], truth.v[others])


def test_negative_shifts_negate_only_the_chosen_shifts(target):
    _, truth = target
    pop = RecoveryPopulation(negative_shift_fraction=0.5)
    _, mixed = simulate_rsssm_population(1, TARGET_N, TARGET_T, pop)
    neg = list(mixed.negative_shift_people)
    assert len(neg) == TARGET_N // 2
    assert truth.negative_shift_people == ()
    expected = truth.log_a_shift.copy()
    expected[neg] *= -1
    np.testing.assert_array_equal(mixed.log_a_shift, expected)
    # Both signs occur, and the sign decides which regime has the larger a.
    assert (mixed.log_a_shift > 0).any() and (mixed.log_a_shift < 0).any()
    np.testing.assert_array_equal(
        np.sign(mixed.a[:, 1] - mixed.a[:, 0]), np.sign(mixed.log_a_shift)
    )
    # Every other block is unchanged.
    for name in ("v", "z", "t", "log_a_baseline", "p_stay", "regimes"):
        np.testing.assert_array_equal(getattr(mixed, name), getattr(truth, name))


def test_a_is_baseline_plus_centred_shift(target):
    _, truth = target
    b, d = truth.log_a_baseline, truth.log_a_shift
    np.testing.assert_allclose(np.log(truth.a), np.stack([b - d / 2, b + d / 2], 1))
    # The target population draws shifts around a positive mean.
    assert np.mean(d > 0) > 0.9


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


def test_options_leave_the_other_blocks_unchanged(target):
    _, truth = target
    # Fewer trials: the same people.
    _, short = simulate_rsssm_population(1, TARGET_N, 40)
    for name in PERSON_BLOCKS:
        np.testing.assert_array_equal(getattr(short, name), getattr(truth, name))
    # Fewer people: the first people's continuous draws are unchanged.
    _, few = simulate_rsssm_population(1, SLOW_N, TARGET_T)
    for name in ("z", "t", "log_a_baseline", "log_a_shift", "p_stay"):
        np.testing.assert_array_equal(getattr(few, name), getattr(truth, name)[:SLOW_N])
    np.testing.assert_array_equal(few.v[:, 0], truth.v[:SLOW_N, 0])
    # A global P changes P only.
    _, global_p = simulate_rsssm_population(
        1, TARGET_N, TARGET_T, RecoveryPopulation(stay_logit_sd=0.0)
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
        ({"small_gap_fraction": 1.5}, "small_gap_fraction"),
        ({"negative_shift_fraction": -0.1}, "negative_shift_fraction"),
        ({"small_gap": 0.0}, "small_gap"),
        ({"p_outlier": 1.0}, "p_outlier"),
        ({"stay_logit_mean": (2.0, 2.0, 2.0)}, "stay_logit_mean"),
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
        ({"seed": 1, "n_participants": 0}, "n_participants"),
        ({"seed": 1, "n_trials": 1}, "n_trials"),
    ],
)
def test_simulate_rejects_invalid_sizes(kwargs, match):
    with pytest.raises(ValueError, match=match):
        simulate_rsssm_population(**kwargs)


def test_truth_to_dict_is_json_ready(target):
    import json

    _, truth = target
    d = json.loads(json.dumps(truth.to_dict()))
    assert d["seed"] == 1 and d["n_participants"] == TARGET_N
    assert len(d["v"]) == TARGET_N and len(d["regimes"][0]) == TARGET_T
    assert d["small_gap_people"] == list(truth.small_gap_people)
    assert d["population"]["small_gap_fraction"] == 0.2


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

    Not for the small-gap people, whose regimes differ by 0.3 in drift only.
    """
    model, truth = no_pooling_case
    idata = _truth_posterior(truth, "none", n_draws=100)
    reg = model.infer_regimes(idata, n_draws=100, seed=0)
    freq = reg.posterior_regimes["regime_sample_frequency"].values  # (N, T, K)
    accuracy = (freq.argmax(axis=-1) == truth.regimes).mean(axis=1)
    share_1 = truth.regimes.mean(axis=1)
    majority = np.maximum(share_1, 1 - share_1)
    big_gap = np.setdiff1d(np.arange(SLOW_N), truth.small_gap_people)
    assert np.all(accuracy[big_gap] > majority[big_gap])
    assert accuracy[big_gap].mean() > 0.8


def test_identical_population_under_full_pooling():
    data, truth = simulate_rsssm_population(
        4, SLOW_N, 60, RecoveryPopulation.identical()
    )
    model = RSSSM(data=data, model="ddm", K=2, switching_params=["v", "a"])
    idata = _truth_posterior(truth, "full")
    assert np.isfinite(_total_loglik(model, idata))
    reg = model.infer_regimes(idata, n_draws=2, seed=0)
    freq = reg.posterior_regimes["regime_sample_frequency"].values
    assert (freq.argmax(axis=-1) == truth.regimes).mean() > 0.8


# ---------------------------------------------------------------------------
# The gate numbers
# ---------------------------------------------------------------------------


def _fit_like(draws: dict, divergences=0, n_chains=4, n_draws=500):
    """A DataTree with the given posterior draws and a diverging stat."""
    data_vars = {}
    for name, value in draws.items():
        dims = ("chain", "draw", *(f"{name}_dim_{i}" for i in range(value.ndim - 2)))
        data_vars[name] = (dims, value)
    diverging = np.zeros((n_chains, n_draws), dtype=bool)
    diverging.flat[:divergences] = True
    return xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(data_vars),
            "sample_stats": xr.Dataset({"diverging": (("chain", "draw"), diverging)}),
        }
    )


def _draws_around(truth_value, sd, rng, n_chains=4, n_draws=500, shift=0.0):
    value = np.asarray(truth_value, dtype=float)
    noise = rng.standard_normal((n_chains, n_draws, *value.shape))
    return value + shift + sd * noise


@pytest.fixture(scope="module")
def small_truth():
    return simulate_rsssm_population(2, 10, 20)[1]


def test_label_flips_need_two_chains_on_opposite_sides():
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
    assert label_flips(a) == [1]
    # One a shared by everybody is one unit, reported as person 0.
    assert label_flips(a[:, :, 1, :]) == [0]
    with pytest.raises(ValueError, match="shape"):
        label_flips(a[..., :1])


def test_person_draws_broadcasts_global_nodes(small_truth):
    rng = np.random.default_rng(1)
    post = _fit_like(
        {
            "v": _draws_around(small_truth.v[0], 0.1, rng),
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
    good = {
        name: _draws_around(getattr(t, name), 0.05, rng) for name in ("v", "a", "z")
    }
    # t is off by 10 SDs everywhere: nothing covered, RMSE about 0.5.
    good["t"] = _draws_around(t.t, 0.05, rng, shift=0.5)
    rec = recovery_report(_fit_like(good), t, blocks=("v", "a", "z", "t", "p_stay"))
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
    draws = {
        name: _draws_around(getattr(t, name), 0.05, rng)
        for name in ("v", "a", "z", "t")
    }
    draws["P"] = _draws_around(t.P[0], 0.01, rng)
    report = gate_report(
        _fit_like(draws),
        t,
        group_vars=["P"],
        person_vars=["v", "a", "z", "t"],
    )
    gates = report["gates"]
    for name in ("divergences", "group_rhat", "group_ess", "person_ess", "person_rhat"):
        assert gates[name]["pass"] is True, name
    assert gates["label_flips_a"]["pass"] is True
    assert gates["coverage_v"]["value"].endswith("/20")
    assert "coverage_p_stay" not in gates  # P(stay) is judged by RMSE only
    assert "p_stay" in report["recovery"]
    assert report["convergence"]["person"]["n_values"] == 60

    # Divergences, a stuck chain and a worse RMSE than the baseline all fail.
    stuck = {k: v.copy() for k, v in draws.items()}
    stuck["z"][0] += 0.3
    bad = gate_report(
        _fit_like(stuck, divergences=3),
        t,
        group_vars=["P"],
        person_vars=["v", "a", "z", "t"],
        baseline_rmse={"v": 0.0, "a": 1.0},
    )
    assert bad["pass"] is False
    assert bad["gates"]["divergences"] == {"value": 3, "threshold": 0, "pass": False}
    assert bad["gates"]["person_rhat"]["pass"] is False
    assert bad["gates"]["rmse_v"]["pass"] is False
    assert bad["gates"]["rmse_a"]["pass"] is True


def test_gate_report_without_group_or_person_nodes(small_truth):
    rng = np.random.default_rng(4)
    t = small_truth
    draws = {name: _draws_around(getattr(t, name)[0], 0.05, rng) for name in ("v", "z")}
    report = gate_report(_fit_like(draws), t, group_vars=["v", "z"], person_vars=[])
    assert report["convergence"]["person"] is None
    assert report["gates"]["person_ess"]["pass"] is None
    assert report["gates"]["group_rhat"]["pass"] is True
    assert report["label_flips_a"] == []  # no a in the posterior
    assert "coverage_a" not in report["gates"]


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
    fit = _fit_like(
        {"a": _draws_around(t.a, 0.05, rng), "z": _draws_around(t.z[0], 0.01, rng)}
    )
    summary = posterior_summary(fit, t, blocks=("a", "z", "t"))
    assert set(summary) == {"a", "z"}  # no t in the posterior
    assert set(summary["a"]) == {
        "truth",
        "mean",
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
    draws = {
        name: _draws_around(getattr(t, name), 0.05, rng)
        for name in ("v", "a", "z", "t")
    }
    draws["P"] = _draws_around(t.P[0], 0.01, rng)
    report = gate_report(
        _fit_like(draws), t, group_vars=["P"], person_vars=["v", "a", "z", "t"]
    )
    assert len(report["diagnostics"]["person"]) == 60
    assert len(report["diagnostics"]["group"]) == 4
    for name in ("v", "a"):
        shift = report["shifts"][name]
        assert np.shape(shift["chain_intervals"]["lo"]) == (4, 10)
        assert shift["flips_between_chains"] == []
        assert shift["against_truth"]["flipped"] == []
    assert set(report["posterior_summary"]) == {"v", "a", "z", "t", "p_stay"}
