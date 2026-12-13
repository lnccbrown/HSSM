"""Partial (hierarchical) pooling of RSSSM parameters (design doc §11).

Fast tests: the spec, the population nodes and their shapes, each participant's
order, parity with full and no pooling at matched values (on the
``hmm_loglik`` Potential, rtol 1e-12), the post-hoc functions, the default
sampler, and every ``NotImplementedError`` of the design's §11.2.
"""

from __future__ import annotations

import logging

import numpy as np
import pymc as pm
import pytest
import xarray as xr
from scipy import optimize, special

import hssm
from hssm.hmm import hierarchy
from hssm.hmm.specs import (
    FullPooling,
    NoOrdering,
    OrderByParam,
    PartialPooling,
    resolve_pooling,
)

from .conftest import (
    eval_at_point,
    hmm_loglik_at,
    make_panel,
    point_from_values,
)

pytestmark = pytest.mark.usefixtures("pin_float64")

N_PEOPLE, T_EACH = 3, 25
P_FIXED = np.array([[0.9, 0.1], [0.2, 0.8]])


@pytest.fixture(scope="module")
def panel():
    """Three participants of DDM data."""
    return make_panel(N_PEOPLE, T_EACH, seed=3)


def _model(data, K=2, switching=("v", "a"), pooling=None, model="ddm", **kwargs):
    return hssm.RSSSM(
        data=data,
        model=model,
        K=K,
        switching_params=list(switching),
        pooling=pooling if pooling is not None else PartialPooling(params=("v",)),
        **kwargs,
    )


def _truncated_mu(median, sigma):
    """The ``mu`` whose normal(mu, sigma), truncated at zero, has this median.

    A zero gap offset is the median of the truncated normal, so this ``mu``
    gives every participant the gap ``median`` at zero offsets.
    """

    def excess(mu):
        return (
            special.ndtr((median - mu) / sigma) - 1.0 + 0.5 * special.ndtr(mu / sigma)
        )

    lo, hi = median - 10.0 * sigma, median + 10.0 * sigma
    return optimize.brentq(excess, lo, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps)


def _pooled_values(
    model, *, v_mu, v_gap, v_offset=None, gap_offset=None, gap="truncated", **rest
):
    """Constrained values of a pooled-v model with the gap given as a gap.

    With the default zero offsets, every participant has the gap ``v_gap``
    under each gap distribution (``|eps| = 1`` for the half-normal one).
    """
    N, K = model.n_participants, model.K
    values = {
        "v_mu": v_mu,
        "v_sigma": 0.5,
        "v_offset": np.zeros(N) if v_offset is None else v_offset,
        "v_gap_sigma": np.full(K - 1, 0.3),
        "v_gap_offset": (np.zeros((N, K - 1)) if gap_offset is None else gap_offset),
    }
    if gap == "truncated":
        values["v_gap_mu"] = np.full(K - 1, _truncated_mu(v_gap, 0.3))
    elif gap == "lognormal":
        values["v_gap_mu"] = np.log(np.full(K - 1, v_gap))
    elif gap == "softplus":
        values["v_gap_mu"] = np.log(np.expm1(np.full(K - 1, v_gap)))
    else:
        values["v_gap_sigma"] = np.full(K - 1, v_gap)
        if gap_offset is None:
            values["v_gap_offset"] = np.ones((N, K - 1))
    values.update(rest)
    return values


# ---------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------


def test_partial_pooling_spec_normalises_and_checks():
    """`PartialPooling` takes one name or a sequence, and checks its options."""
    assert PartialPooling(params="v").params == ("v",)
    assert PartialPooling(params=["v"]).params == ("v",)
    with pytest.raises(ValueError, match="at least one"):
        PartialPooling(params=())
    with pytest.raises(ValueError, match="repeats"):
        PartialPooling(params=("v", "v"))
    with pytest.raises(ValueError, match="gap distribution"):
        PartialPooling(params=("v",), gap="gamma")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shift_direction"):
        PartialPooling(params=("v",), shift_direction="up")  # type: ignore[arg-type]


def test_resolve_pooling_takes_the_spec_and_has_no_partial_shorthand():
    """A spec passes through; the string "partial" points at the spec."""
    spec = PartialPooling(params=("v",))
    assert resolve_pooling(spec) is spec
    with pytest.raises(ValueError, match=r"PartialPooling\(params="):
        resolve_pooling("partial")


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("K", [2, 3])
def test_pooled_v_nodes_and_shapes(panel, K):
    """Pooled v has its population nodes, offsets and (N, K) deterministic."""
    model = _model(panel, K=K, switching=("v",))
    names = {rv.name: rv for rv in model.pymc_model.free_RVs}
    N = N_PEOPLE
    expected = {
        "v_mu": (),
        "v_sigma": (),
        "v_offset": (N,),
        "v_gap_mu": (K - 1,),
        "v_gap_sigma": (K - 1,),
        "v_gap_offset": (N, K - 1),
    }
    for name, shape in expected.items():
        assert tuple(names[name].shape.eval()) == shape, name
    assert "v" not in names  # a deterministic of the nodes above
    point = model.pymc_model.initial_point()
    v = eval_at_point(model, model.pymc_model["v"], point)
    assert v.shape == (N, K)
    means = eval_at_point(model, model.pymc_model["v_regime_mean"], point)
    assert means.shape == (K,)
    assert model._person_params == frozenset({"v"})
    assert model._regime_params >= {"v"}
    assert "partial (v; truncated gaps)" in repr(model)


@pytest.mark.parametrize("direction", ["asc", "desc"])
@pytest.mark.parametrize("gap", ["truncated", "lognormal", "halfnormal", "softplus"])
def test_each_participant_is_ordered(panel, direction, gap):
    """Every participant's v is ordered, whatever the offsets."""
    model = _model(
        panel,
        K=3,
        switching=("v",),
        pooling=PartialPooling(params=("v",), gap=gap),
        ordering=OrderByParam("v", direction=direction),
    )
    rng = np.random.default_rng(0)
    point = model.pymc_model.initial_point()
    for name in ("v_offset", "v_gap_offset", "v_mu"):
        if name in point:
            point[name] = rng.normal(0.0, 2.0, size=np.shape(point[name]))
    if "v_gap_offset_log__" in point:  # half-normal offsets
        shape = np.shape(point["v_gap_offset_log__"])
        point["v_gap_offset_log__"] = rng.normal(0.0, 2.0, size=shape)
    v = eval_at_point(model, model.pymc_model["v"], point)
    steps = np.diff(v, axis=1)
    assert np.all(steps > 0) if direction == "asc" else np.all(steps < 0)


@pytest.mark.parametrize("direction", ["asc", "desc"])
def test_zero_offsets_match_full_pooling(panel, direction):
    """Everyone at the population values is the full-pooling model."""
    ordering = OrderByParam("v", direction=direction)
    pooled = _model(panel, ordering=ordering)
    full = _model(panel, pooling=FullPooling(), ordering=ordering)
    sign = 1.0 if direction == "asc" else -1.0
    v_mu, gap = 0.4, 1.3
    shared = {"a": np.array([0.9, 1.2]), "z": 0.45, "t": 0.2, "P": P_FIXED}
    got = hmm_loglik_at(pooled, _pooled_values(pooled, v_mu=v_mu, v_gap=gap, **shared))
    v = np.array([v_mu, v_mu + sign * gap])
    full_values = dict(shared)
    if direction == "asc":
        full_values["v"] = v
    else:  # the descending anchor is the negated ascending `v_ordered`
        full_values["v_ordered"] = -v
    want = hmm_loglik_at(full, full_values)
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_offsets_match_no_pooling_at_the_same_person_values(panel):
    """Pooled v is the no-pooling emission at the same per-person v."""
    pooled = _model(panel)
    none = _model(panel, pooling="none")
    rng = np.random.default_rng(1)
    v_offset = rng.normal(size=N_PEOPLE)
    gap_offset = rng.normal(size=(N_PEOPLE, 1))
    a, z, t = np.array([0.9, 1.2]), 0.45, 0.2
    values = _pooled_values(
        pooled,
        v_mu=0.2,
        v_gap=1.1,
        v_offset=v_offset,
        gap_offset=gap_offset,
        a=a,
        z=z,
        t=t,
        P=P_FIXED,
    )
    got = hmm_loglik_at(pooled, values)
    v = eval_at_point(pooled, pooled.pymc_model["v"], point_from_values(pooled, values))
    want = hmm_loglik_at(
        none,
        {
            "v": v,
            "a": np.tile(a, (N_PEOPLE, 1)),
            "z": np.full(N_PEOPLE, z),
            "t": np.full(N_PEOPLE, t),
            "P": P_FIXED,
        },
    )
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize("gap", ["lognormal", "halfnormal", "softplus"])
def test_regime_means_are_the_gaps_population_means(panel, gap):
    """`v_regime_mean` adds each gap's population mean in turn."""
    model = _model(
        panel, K=3, switching=("v",), pooling=PartialPooling(params=("v",), gap=gap)
    )
    point = model.pymc_model.initial_point()
    rng = np.random.default_rng(2)
    if "v_gap_mu" in point:
        point["v_gap_mu"] = np.array([0.2, -0.4])
    point["v_gap_sigma_log__"] = np.log([0.3, 0.7])
    point["v_mu"] = np.array(0.25)
    means = eval_at_point(model, model.pymc_model["v_regime_mean"], point)
    # Monte Carlo of the gaps' population distributions.
    eps = rng.normal(size=(400_000, 2))
    sigma = np.array([0.3, 0.7])
    if gap == "lognormal":
        draws = np.exp(np.array([0.2, -0.4]) + sigma * eps)
    elif gap == "softplus":
        draws = np.logaddexp(0.0, np.array([0.2, -0.4]) + sigma * eps)
    else:
        draws = sigma * np.abs(eps)
    want = 0.25 + np.concatenate([[0.0], np.cumsum(draws.mean(axis=0))])
    np.testing.assert_allclose(means, want, rtol=5e-3)


def test_softplus_normal_mean_quadrature():
    """The Gauss-Hermite mean of a softplus-normal matches Monte Carlo."""
    got = hierarchy.softplus_normal_mean(np.array([[0.3]]), np.array([[0.8]])).eval()
    eps = np.random.default_rng(3).normal(size=2_000_000)
    np.testing.assert_allclose(got, np.logaddexp(0, 0.3 + 0.8 * eps).mean(), rtol=2e-3)


def test_population_priors_default_and_override(panel):
    """Population priors default to math §3.2's, and `priors=` overrides them."""
    model = _model(
        panel,
        pooling=PartialPooling(
            params=("v",), priors={"v_sigma": {"name": "HalfNormal", "sigma": 1.5}}
        ),
    )
    sigma_rv = model.pymc_model["v_sigma"]
    assert float(sigma_rv.owner.inputs[-1].eval()) == pytest.approx(1.5)
    mu_rv = model.pymc_model["v_mu"]
    assert float(mu_rv.owner.inputs[-1].eval()) == pytest.approx(2.0)  # N(0, 2)
    with pytest.raises(ValueError, match=r"does not have.*v_gap_mu"):
        _model(panel, pooling=PartialPooling(params=("v",), priors={"z_mu": {}}))


def test_spreads_start_small_and_offsets_are_jittered(panel):
    """Spreads start at 0.1; offsets and the means of v and its gap get jitter."""
    model = _model(panel)
    point = model.pymc_model.initial_point()
    assert np.exp(point["v_sigma_log__"]) == pytest.approx(hierarchy.INIT_SPREAD)
    assert np.allclose(np.exp(point["v_gap_sigma_log__"]), hierarchy.INIT_SPREAD)
    assert model._jitter_names == ["v_mu", "v_offset", "v_gap_mu", "v_gap_offset"]


@pytest.mark.usefixtures("also_compiled_when_slow")
@pytest.mark.parametrize("gap", ["truncated", "lognormal", "halfnormal", "softplus"])
def test_gradient_is_finite_at_the_start(panel, gap):
    """The log-density's gradient is finite at the starting point."""
    model = _model(panel, pooling=PartialPooling(params=("v",), gap=gap))
    grad = model.pymc_model.compile_dlogp()(model.pymc_model.initial_point())
    assert np.all(np.isfinite(grad))


# ---------------------------------------------------------------------------
# Post-hoc: regime recovery and per-trial log-likelihood
# ---------------------------------------------------------------------------


def _posterior(model, rng, n_chains=2, n_draws=4):
    """Return a hand-built posterior of a pooled-v model (v per person)."""
    N, K = model.n_participants, model.K
    lead = (n_chains, n_draws)
    v = np.sort(rng.normal(0.5, 0.8, size=lead + (N, K)), axis=-1)
    data = {
        "v": (("chain", "draw", "p", "v_dim"), v),
        "a": (("chain", "draw", "a_dim"), rng.uniform(0.7, 1.1, lead + (K,))),
        "z": (("chain", "draw"), rng.uniform(0.4, 0.6, lead)),
        "t": (("chain", "draw"), rng.uniform(0.05, 0.15, lead)),
        "P": (
            ("chain", "draw", "P0", "P1"),
            np.broadcast_to(P_FIXED, lead + (K, K)).copy(),
        ),
    }
    coords = {"chain": np.arange(n_chains), "draw": np.arange(n_draws)}
    return xr.DataTree.from_dict({"posterior": xr.Dataset(data, coords=coords)})


def test_posthoc_matches_no_pooling_at_the_same_values(panel):
    """Post-hoc functions match no pooling given the same per-person values."""
    pooled = _model(panel)
    none = _model(panel, pooling="none")
    idata = _posterior(pooled, np.random.default_rng(4))
    post = idata["posterior"].to_dataset()
    N = N_PEOPLE
    none_post = xr.Dataset(
        {
            "v": post["v"],
            "a": post["a"].expand_dims(p=N, axis=2),
            "z": post["z"].expand_dims(p=N, axis=2),
            "t": post["t"].expand_dims(p=N, axis=2),
            "P": post["P"],
        }
    )
    none_idata = xr.DataTree.from_dict({"posterior": none_post})
    got = pooled.compute_log_likelihood(idata)["log_likelihood"]["obs"].values
    want = none.compute_log_likelihood(none_idata)["log_likelihood"]["obs"].values
    np.testing.assert_allclose(got, want, rtol=1e-12)
    reg = pooled.infer_regimes(idata, n_draws=8, seed=1)
    reg_none = none.infer_regimes(none_idata, n_draws=8, seed=1)
    np.testing.assert_array_equal(
        reg["posterior_regimes"]["regimes"].values,
        reg_none["posterior_regimes"]["regimes"].values,
    )


# ---------------------------------------------------------------------------
# The sampler
# ---------------------------------------------------------------------------


def test_sampler_defaults(panel, monkeypatch, caplog):
    """Partial pooling defaults to nutpie (ImportError if missing), else numpyro."""
    pooled = _model(panel)
    assert pooled._resolve_nuts_sampler(None) == "nutpie"
    assert _model(panel, pooling=FullPooling())._resolve_nuts_sampler(None) == (
        "numpyro"
    )
    with caplog.at_level(logging.WARNING, logger="hssm"):
        assert pooled._resolve_nuts_sampler("numpyro") == "numpyro"
    assert "default is nutpie" in caplog.text
    real_find_spec = hssm.hmm.rsssm.importlib.util.find_spec
    monkeypatch.setattr(
        hssm.hmm.rsssm.importlib.util,
        "find_spec",
        lambda name: None if name == "nutpie" else real_find_spec(name),
    )
    with pytest.raises(ImportError, match=r"hssm\[nutpie\]"):
        pooled._resolve_nuts_sampler(None)


def test_sample_passes_nutpie_and_its_jitter(panel, monkeypatch):
    """`sample` runs nutpie and jitters only the offsets and two means."""
    pooled = _model(panel)
    seen = {}

    def fake_sample(**kwargs):
        seen.update(kwargs)
        return "idata"

    monkeypatch.setattr(pm, "sample", fake_sample)
    assert pooled.sample(draws=5, tune=5, chains=1) == "idata"
    assert seen["nuts_sampler"] == "nutpie"
    jitter = {rv.name for rv in seen["compile_kwargs"]["jitter_rvs"]}
    assert jitter == {"v_mu", "v_offset", "v_gap_mu", "v_gap_offset"}
    # A user's own jitter choice wins.
    pooled._inference_obj = None
    pooled.sample(draws=5, tune=5, chains=1, compile_kwargs={"jitter_rvs": set()})
    assert seen["compile_kwargs"]["jitter_rvs"] == set()


# ---------------------------------------------------------------------------
# What partial pooling does not support (design doc §11.2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"pooling": PartialPooling(params=("sv",))}, ValueError, "not a parameter"),
        (
            {"pooling": PartialPooling(params=("p_outlier",)), "p_outlier": [0.1, 0.1]},
            NotImplementedError,
            "never pooled",
        ),
        ({"ordering": NoOrdering()}, NotImplementedError, "NoOrdering"),
        (
            {"ordering": OrderByParam("a")},
            NotImplementedError,
            "anchor other than `v`",
        ),
        ({"switching": ("a",)}, NotImplementedError, "`v` in switching_params"),
        (
            {"switching": ("v", "p_outlier")},
            NotImplementedError,
            "switching .*`p_outlier`",
        ),
        (
            {"loglik_kind": "approx_differentiable"},
            NotImplementedError,
            "analytical likelihoods only",
        ),
        ({"v": [0.1, 1.0]}, NotImplementedError, "fixed per regime"),
        (
            {"pooling": PartialPooling(params=("v", "z")), "switching": ("v", "z")},
            NotImplementedError,
            "same in every regime only",
        ),
        (
            {"pooling": PartialPooling(params=("v", "t")), "switching": ("v", "t")},
            NotImplementedError,
            "same in every regime only",
        ),
        ({"v": {"name": "Normal", "mu": 0, "sigma": 1}}, NotImplementedError, "priors"),
    ],
)
def test_unsupported_raises(panel, kwargs, error, match):
    """Each unsupported combination of §11.2 raises."""
    kwargs = dict(kwargs)
    switching = kwargs.pop("switching", ("v", "a"))
    with pytest.raises(error, match=match):
        _model(panel, switching=switching, **kwargs)


def test_pooled_parameter_cannot_be_fixed(panel):
    """A pooled parameter cannot also be given a fixed value."""
    with pytest.raises(ValueError, match="cannot also be fixed"):
        _model(panel, switching=("v",), pooling=PartialPooling(params=("v",)), v=0.5)


def test_not_yet_poolable_parameter_raises(panel):
    """Naming a parameter that is not yet poolable raises."""
    with pytest.raises(NotImplementedError, match="cannot be pooled yet"):
        _model(panel, model="ddm_sdv", pooling=PartialPooling(params=("v", "sv")))


def test_fixed_p_outlier_vector_is_allowed(panel):
    """A fixed length-K `p_outlier` stays allowed under partial pooling."""
    model = _model(panel, p_outlier=[0.05, 0.05])
    assert "p_outlier" in model.list_params
    assert "p_outlier" not in {rv.name for rv in model.pymc_model.free_RVs}


# ---------------------------------------------------------------------------
# Pooled a, the same in every regime (PR 4)
# ---------------------------------------------------------------------------


def _pooled_va(data, gap="truncated", **kwargs):
    pooling = PartialPooling(params=("v", "a"), gap=gap)
    return _model(data, switching=("v",), pooling=pooling, **kwargs)


def test_pooled_a_nodes_shapes_and_support(panel):
    """Pooled a has one positive value per participant, through a log link."""
    model = _pooled_va(panel)
    shapes = {rv.name: tuple(rv.shape.eval()) for rv in model.pymc_model.free_RVs}
    assert shapes["a_mu"] == () and shapes["a_sigma"] == ()
    assert shapes["a_offset"] == (N_PEOPLE,)
    assert "a" not in shapes
    assert model._person_params == frozenset({"v", "a"})
    assert "a" not in model._regime_params
    point = model.pymc_model.initial_point()
    point["a_offset"] = np.random.default_rng(0).normal(0.0, 3.0, N_PEOPLE)
    point["a_mu"] = np.array(-2.0)
    a = eval_at_point(model, model.pymc_model["a"], point)
    assert a.shape == (N_PEOPLE,) and np.all(a > 0)
    np.testing.assert_allclose(
        np.log(a), -2.0 + hierarchy.INIT_SPREAD * point["a_offset"], rtol=1e-12
    )


def test_pooled_a_zero_offsets_match_pooled_v_with_global_a(panel):
    """At zero offsets every participant has a = exp(a_mu): PR 3's model."""
    pooled_va = _pooled_va(panel)
    pooled_v = _model(panel, switching=("v",))
    a_mu = np.log(1.1)
    shared = {"z": 0.45, "t": 0.2, "P": P_FIXED}
    values_va = _pooled_values(
        pooled_va,
        v_mu=0.3,
        v_gap=1.2,
        a_mu=a_mu,
        a_sigma=0.4,
        a_offset=np.zeros(N_PEOPLE),
        **shared,
    )
    values_v = _pooled_values(pooled_v, v_mu=0.3, v_gap=1.2, a=1.1, **shared)
    np.testing.assert_allclose(
        hmm_loglik_at(pooled_va, values_va),
        hmm_loglik_at(pooled_v, values_v),
        rtol=1e-12,
    )


def test_pooled_a_posthoc_matches_no_pooling(panel):
    """Post-hoc functions read each participant's a from the posterior."""
    pooled = _pooled_va(panel)
    none = _model(panel, switching=("v",), pooling="none")
    rng = np.random.default_rng(6)
    idata = _posterior(pooled, rng)
    post = idata["posterior"].to_dataset().drop_vars("a")
    a = rng.uniform(0.7, 1.2, (2, 4, N_PEOPLE))
    post["a"] = (("chain", "draw", "p"), a)
    idata = xr.DataTree.from_dict({"posterior": post})
    none_post = xr.Dataset(
        {
            "v": post["v"],
            "a": post["a"],
            "z": post["z"].expand_dims(p=N_PEOPLE, axis=2),
            "t": post["t"].expand_dims(p=N_PEOPLE, axis=2),
            "P": post["P"],
        }
    )
    none_idata = xr.DataTree.from_dict({"posterior": none_post})
    got = pooled.compute_log_likelihood(idata)["log_likelihood"]["obs"].values
    want = none.compute_log_likelihood(none_idata)["log_likelihood"]["obs"].values
    np.testing.assert_allclose(got, want, rtol=1e-12)


# ---------------------------------------------------------------------------
# Switching a under pooling: a baseline plus a same-sign shift (PR 5)
# ---------------------------------------------------------------------------


def _switching_a(data, gap="truncated", direction="asc", **kwargs):
    pooling = PartialPooling(params=("v", "a"), gap=gap, shift_direction=direction)
    return _model(data, switching=("v", "a"), pooling=pooling, **kwargs)


def _shift_values(gap, log_magnitude):
    """Values of a's shift nodes giving every participant one magnitude."""
    if gap == "truncated":  # the signed shift d = mu + sigma * eps, with eps = 0
        mu = np.exp(log_magnitude)
        return {"a_shift_mu": mu, "a_shift_sigma": 0.3, "a_shift_offset": np.zeros(3)}
    if gap == "halfnormal":  # d = sigma * |eps|, with |eps| = 1
        return {"a_shift_sigma": np.exp(log_magnitude), "a_shift_offset": np.ones(3)}
    if gap == "softplus":  # softplus(x) = m  <=>  x = log(expm1(m))
        mu = np.log(np.expm1(np.exp(log_magnitude)))
        return {"a_shift_mu": mu, "a_shift_sigma": 0.3, "a_shift_offset": np.zeros(3)}
    return {
        "a_shift_mu": log_magnitude,
        "a_shift_sigma": 0.3,
        "a_shift_offset": np.zeros(3),
    }


@pytest.mark.parametrize("gap", ["lognormal", "halfnormal", "softplus"])
@pytest.mark.parametrize("direction", ["asc", "desc"])
def test_switching_a_has_the_shift_of_the_chosen_sign(panel, gap, direction):
    """The shift log a(n, 1) - log a(n, 0) = s * d(n) has d(n) > 0 for everyone."""
    model = _switching_a(panel, gap=gap, direction=direction)
    shapes = {rv.name: tuple(rv.shape.eval()) for rv in model.pymc_model.free_RVs}
    assert shapes["a_offset"] == (N_PEOPLE,)
    assert shapes["a_shift_offset"] == (N_PEOPLE,)
    assert "a" in model._regime_params and "a" in model._person_params
    rng = np.random.default_rng(7)
    point = model.pymc_model.initial_point()
    for name in ("a_offset", "a_shift_offset", "a_shift_mu"):
        if name in point:
            point[name] = rng.normal(0.0, 2.0, size=np.shape(point[name]))
    if "a_shift_offset_log__" in point:
        point["a_shift_offset_log__"] = rng.normal(0.0, 2.0, size=N_PEOPLE)
    a = eval_at_point(model, model.pymc_model["a"], point)
    assert a.shape == (N_PEOPLE, 2) and np.all(a > 0)
    shift = np.log(a[:, 1]) - np.log(a[:, 0])
    assert np.all(shift > 0) if direction == "asc" else np.all(shift < 0)


@pytest.mark.parametrize("gap", ["truncated", "lognormal", "halfnormal", "softplus"])
def test_switching_a_without_shift_matches_pooled_a(panel, gap):
    """A shift of exp(-50) is PR 4's model, a the same in both regimes."""
    switching = _switching_a(panel, gap=gap)
    shared_a = _pooled_va(panel, gap=gap)
    common = {
        "a_mu": np.log(1.1),
        "a_sigma": 0.2,
        "a_offset": np.array([0.3, -1.0, 0.8]),
        "z": 0.45,
        "t": 0.2,
        "P": P_FIXED,
    }
    values = _pooled_values(switching, v_mu=0.3, v_gap=1.2, gap=gap, **common)
    values.update(_shift_values(gap, -50.0))
    got = hmm_loglik_at(switching, values)
    shared_values = _pooled_values(shared_a, v_mu=0.3, v_gap=1.2, gap=gap, **common)
    want = hmm_loglik_at(shared_a, shared_values)
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_switching_a_matches_no_pooling_at_the_same_person_values(panel):
    """The switching-a construction feeds each participant's a(n, k) through."""
    model = _switching_a(panel)
    none = _model(panel, pooling="none")
    values = _pooled_values(
        model,
        v_mu=0.3,
        v_gap=1.2,
        a_mu=0.1,
        a_sigma=0.2,
        a_offset=np.array([0.3, -1.0, 0.8]),
        a_shift_mu=np.log(0.4),
        a_shift_sigma=0.5,
        a_shift_offset=np.array([1.0, 0.0, -2.0]),
        z=0.45,
        t=0.2,
        P=P_FIXED,
    )
    got = hmm_loglik_at(model, values)
    point = point_from_values(model, values)
    v = eval_at_point(model, model.pymc_model["v"], point)
    a = eval_at_point(model, model.pymc_model["a"], point)
    want = hmm_loglik_at(
        none,
        {
            "v": v,
            "a": a,
            "z": np.full(N_PEOPLE, 0.45),
            "t": np.full(N_PEOPLE, 0.2),
            "P": P_FIXED,
        },
    )
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_switching_a_needs_two_regimes(panel):
    """Same-sign shifts are defined for K = 2 only."""
    with pytest.raises(NotImplementedError, match="K = 2"):
        _model(panel, K=3, pooling=PartialPooling(params=("v", "a")))


def test_switching_a_priors_can_be_set(panel):
    """The shift nodes of a take `priors=` like the other population nodes."""
    pooling = PartialPooling(
        params=("v", "a"),
        priors={"a_shift_mu": {"name": "Normal", "mu": -1.0, "sigma": 0.5}},
    )
    model = _model(panel, pooling=pooling)
    rv = model.pymc_model["a_shift_mu"]
    assert float(rv.owner.inputs[-2].eval()) == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# Pooled z and t, the same in every regime (PR 6)
# ---------------------------------------------------------------------------

POOL_ALL = ("v", "a", "z", "t")


def _pooled_all(data, switching=("v", "a"), **kwargs):
    pooling = PartialPooling(params=POOL_ALL)
    return _model(data, switching=switching, pooling=pooling, **kwargs)


def _all_values(model, **overrides):
    """Values of every pooled node, a's shift included, at nonzero offsets."""
    values = _pooled_values(
        model,
        v_mu=0.3,
        v_gap=1.2,
        v_offset=np.array([0.5, -1.0, 1.5]),
        a_mu=0.1,
        a_sigma=0.2,
        a_offset=np.array([0.3, -1.0, 0.8]),
        a_shift_mu=np.log(0.4),
        a_shift_sigma=0.5,
        a_shift_offset=np.array([1.0, 0.0, -2.0]),
        z_mu=0.2,
        z_sigma=0.3,
        z_offset=np.array([0.5, -1.0, 1.5]),
        t_mu=np.log(0.15),
        t_sigma=0.2,
        t_offset=np.array([-1.0, 0.5, 0.2]),
        P=P_FIXED,
    )
    values.update(overrides)
    return values


def _person_values(model, values):
    """Each participant's v, a, z and t at ``values``."""
    point = point_from_values(model, values)
    return {
        name: eval_at_point(model, model.pymc_model[name], point) for name in POOL_ALL
    }


def test_pooled_z_and_t_nodes_shapes_and_support(panel):
    """Pooled z and t get one value per person, inside (0, 1) and (0, inf)."""
    model = _pooled_all(panel)
    shapes = {rv.name: tuple(rv.shape.eval()) for rv in model.pymc_model.free_RVs}
    for name in ("z", "t"):
        assert shapes[f"{name}_mu"] == () and shapes[f"{name}_sigma"] == ()
        assert shapes[f"{name}_offset"] == (N_PEOPLE,)
        assert name not in shapes and name not in model._regime_params
    assert model._person_params == frozenset(POOL_ALL)
    assert {"z_offset", "t_offset"} <= set(model._jitter_names)
    point = model.pymc_model.initial_point()
    rng = np.random.default_rng(8)
    for name in ("z_offset", "t_offset"):
        point[name] = rng.normal(0.0, 30.0, N_PEOPLE)
    point["z_mu"], point["t_mu"] = np.array(3.0), np.array(-3.0)
    z = eval_at_point(model, model.pymc_model["z"], point)
    t = eval_at_point(model, model.pymc_model["t"], point)
    assert z.shape == t.shape == (N_PEOPLE,)
    assert np.all((z > 0) & (z < 1)) and np.all(t > 0)
    np.testing.assert_allclose(
        np.log(z / (1 - z)), 3.0 + hierarchy.INIT_SPREAD * point["z_offset"]
    )
    np.testing.assert_allclose(
        np.log(t), -3.0 + hierarchy.INIT_SPREAD * point["t_offset"], rtol=1e-12
    )


def test_pooled_t_starts_below_every_fastest_rt(panel):
    """Each participant's t starts at 0.025, as under no pooling."""
    model = _pooled_all(panel)
    point = model.pymc_model.initial_point()
    t = eval_at_point(model, model.pymc_model["t"], point)
    np.testing.assert_allclose(t, hierarchy.INIT_T, rtol=1e-12)
    fastest = panel.groupby("participant_id")["rt"].min().to_numpy()
    assert np.all(t < fastest)


def test_pooled_z_and_t_zero_offsets_match_global_z_and_t(panel):
    """At zero offsets z = sigmoid(z_mu) and t = exp(t_mu) for everyone."""
    pooled = _pooled_all(panel)
    global_zt = _switching_a(panel)
    shared = {
        "a_mu": 0.1,
        "a_sigma": 0.2,
        "a_offset": np.array([0.3, -1.0, 0.8]),
        "a_shift_mu": np.log(0.4),
        "a_shift_sigma": 0.5,
        "a_shift_offset": np.array([1.0, 0.0, -2.0]),
        "P": P_FIXED,
    }
    values = _pooled_values(
        pooled,
        v_mu=0.3,
        v_gap=1.2,
        z_mu=np.log(0.45 / 0.55),
        z_sigma=0.4,
        z_offset=np.zeros(N_PEOPLE),
        t_mu=np.log(0.2),
        t_sigma=0.3,
        t_offset=np.zeros(N_PEOPLE),
        **shared,
    )
    global_values = _pooled_values(
        global_zt, v_mu=0.3, v_gap=1.2, z=0.45, t=0.2, **shared
    )
    np.testing.assert_allclose(
        hmm_loglik_at(pooled, values),
        hmm_loglik_at(global_zt, global_values),
        rtol=1e-12,
    )


@pytest.mark.parametrize("p_outlier", [None, [0.05, 0.05]])
def test_pooled_z_and_t_match_no_pooling_at_the_same_person_values(panel, p_outlier):
    """Every pooled parameter reaches the emission per participant, with lapses."""
    lapses = {} if p_outlier is None else {"p_outlier": p_outlier}
    model = _pooled_all(panel, **lapses)
    none = _model(panel, pooling="none", **lapses)
    values = _all_values(model)
    got = hmm_loglik_at(model, values)
    assert np.isfinite(got)
    person = _person_values(model, values)
    want = hmm_loglik_at(none, {**person, "P": P_FIXED})
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_lapses_absorb_a_trial_faster_than_t(panel):
    """With a fixed p_outlier, t past a fastest RT costs a lapse, not the floor."""
    no_lapse = _pooled_all(panel)
    lapse = _pooled_all(panel, p_outlier=[0.05, 0.05])
    fastest = panel.groupby("participant_id")["rt"].min().to_numpy()
    # Person 0's t sits just past their fastest RT; the others' well below.
    t_mu = np.log(fastest[0] + 0.01)
    values = _all_values(no_lapse, t_offset=np.array([0.0, -20.0, -20.0]))
    values["t_mu"] = t_mu
    t = _person_values(no_lapse, values)["t"]
    assert t[0] > fastest[0] and np.all(t[1:] < fastest[1:])
    below = dict(values, t_mu=np.log(fastest[0] - 0.01))
    floor_cost = hmm_loglik_at(no_lapse, below) - hmm_loglik_at(no_lapse, values)
    lapse_cost = hmm_loglik_at(lapse, below) - hmm_loglik_at(lapse, values)
    assert floor_cost > 30.0
    assert lapse_cost < floor_cost / 2


def test_pooled_z_and_t_posthoc_matches_no_pooling(panel):
    """Post-hoc functions read each participant's z and t from the posterior."""
    pooled = _pooled_all(panel, switching=("v",))
    none = _model(panel, switching=("v",), pooling="none")
    rng = np.random.default_rng(9)
    post = _posterior(pooled, rng)["posterior"].to_dataset().drop_vars(["a", "z", "t"])
    shape = (2, 4, N_PEOPLE)
    post["a"] = (("chain", "draw", "p"), rng.uniform(0.7, 1.2, shape))
    post["z"] = (("chain", "draw", "p"), rng.uniform(0.4, 0.6, shape))
    post["t"] = (("chain", "draw", "p"), rng.uniform(0.05, 0.15, shape))
    idata = xr.DataTree.from_dict({"posterior": post})
    none_idata = xr.DataTree.from_dict({"posterior": post.copy()})
    got = pooled.compute_log_likelihood(idata)["log_likelihood"]["obs"].values
    want = none.compute_log_likelihood(none_idata)["log_likelihood"]["obs"].values
    np.testing.assert_allclose(got, want, rtol=1e-12)
    reg = pooled.infer_regimes(idata, n_draws=8, seed=1)
    reg_none = none.infer_regimes(none_idata, n_draws=8, seed=1)
    np.testing.assert_array_equal(
        reg["posterior_regimes"]["regimes"].values,
        reg_none["posterior_regimes"]["regimes"].values,
    )


def test_pooled_z_and_t_priors_can_be_set(panel):
    """The nodes of z and t take `priors=`; t_mu starts at log 0.025."""
    pooling = PartialPooling(
        params=POOL_ALL, priors={"t_sigma": {"name": "HalfNormal", "sigma": 0.2}}
    )
    model = _model(panel, pooling=pooling)
    rv = model.pymc_model["t_sigma"]
    assert float(rv.owner.inputs[-1].eval()) == pytest.approx(0.2)
    point = model.pymc_model.initial_point()
    np.testing.assert_allclose(point["t_mu"], np.log(hierarchy.INIT_T))


# ---------------------------------------------------------------------------
# The default gap (gap="truncated"): v's gap from N(mu, sigma) truncated at
# zero, through its quantile function; a's shift signed
# ---------------------------------------------------------------------------


def test_signed_shift_takes_both_signs(panel):
    """The shift log a(n, 1) - log a(n, 0) can take either sign."""
    model = _switching_a(panel, gap="truncated")
    rng = np.random.default_rng(7)
    point = model.pymc_model.initial_point()
    signs: set[float] = set()
    for _ in range(20):
        for name in ("a_offset", "a_shift_offset", "a_shift_mu"):
            point[name] = rng.normal(0.0, 2.0, size=np.shape(point[name]))
        a = eval_at_point(model, model.pymc_model["a"], point)
        assert a.shape == (N_PEOPLE, 2) and np.all(a > 0)
        signs |= set(np.sign(np.log(a[:, 1]) - np.log(a[:, 0])).tolist())
    assert signs >= {-1.0, 1.0}


def test_merged_regimes_make_the_transition_matrix_irrelevant(panel):
    """A zero gap and a zero shift merge the two regimes: P no longer matters.

    The gap reaches zero only as its offset goes to minus infinity.
    """
    model = _switching_a(panel, gap="truncated")
    values = {
        "v_mu": 0.3,
        "v_sigma": 0.5,
        "v_offset": np.array([0.3, -1.0, 0.8]),
        "v_gap_mu": np.array([1.2]),
        "v_gap_sigma": np.array([0.4]),
        "v_gap_offset": np.full((N_PEOPLE, 1), -40.0),  # a zero gap
        "a_mu": np.log(1.1),
        "a_sigma": 0.2,
        "a_offset": np.array([0.3, -1.0, 0.8]),
        "a_shift_mu": 0.3,
        "a_shift_sigma": 0.1,
        "a_shift_offset": np.full(N_PEOPLE, -3.0),  # shift 0.3 - 0.1 * 3 = 0
        "z": 0.45,
        "t": 0.2,
    }
    other_P = np.array([[0.5, 0.5], [0.7, 0.3]])
    got = [hmm_loglik_at(model, {**values, "P": P}) for P in (P_FIXED, other_P)]
    assert np.isfinite(got[0])
    np.testing.assert_allclose(got[0], got[1], rtol=1e-12)


def test_truncated_gap_is_the_truncated_normal_quantile():
    """The offset maps through the quantile function of the truncated normal.

    Positive, increasing, zero in the limit: one gap per offset, no mirror.
    """
    from scipy.special import ndtr
    from scipy.stats import truncnorm

    mu, sigma = 1.1, 0.7
    eps = np.linspace(-6.0, 6.0, 121)
    got = hierarchy.truncated_normal_from_offset(mu, sigma, eps).eval()
    dist = truncnorm(-mu / sigma, np.inf, loc=mu, scale=sigma)
    want = np.where(eps < 0, dist.ppf(ndtr(eps)), dist.isf(ndtr(-eps)))
    # scipy's own tail quantiles agree to about 1e-9.
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-12)
    assert np.all(got > 0) and np.all(np.diff(got) > 0)
    low = hierarchy.truncated_normal_from_offset(mu, sigma, np.array(-40.0)).eval()
    assert abs(float(low)) < 1e-12
    # Far from zero, the truncation is negligible: the gap is mu + sigma * eps.
    far = hierarchy.truncated_normal_from_offset(5.0, 0.5, eps[40:81]).eval()
    np.testing.assert_allclose(far, 5.0 + 0.5 * eps[40:81], rtol=1e-6)


def test_truncated_normal_mean_matches_scipy():
    """The truncated normal's mean in closed form matches scipy."""
    from scipy.stats import truncnorm

    mu = np.array([0.0, 0.4, 1.5, 3.0])
    sigma = np.array([0.5, 0.8, 0.3, 1.1])
    got = hierarchy.truncated_normal_mean(mu, sigma).eval()
    want = truncnorm.mean(-mu / sigma, np.inf, loc=mu, scale=sigma)
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_truncated_gap_regime_means_add_the_truncated_means(panel):
    """`v_regime_mean` is v_mu plus each truncated gap's population mean in turn."""
    from scipy.stats import truncnorm

    model = _model(
        panel,
        K=3,
        switching=("v",),
        pooling=PartialPooling(params=("v",), gap="truncated"),
    )
    point = model.pymc_model.initial_point()
    point["v_mu"] = np.array(0.25)
    point["v_gap_mu_log__"] = np.log([0.4, 1.1])
    point["v_gap_sigma_log__"] = np.log([0.3, 0.7])
    means = eval_at_point(model, model.pymc_model["v_regime_mean"], point)
    mu, sigma = np.array([0.4, 1.1]), np.array([0.3, 0.7])
    gaps = truncnorm.mean(-mu / sigma, np.inf, loc=mu, scale=sigma)
    want = 0.25 + np.concatenate([[0.0], np.cumsum(gaps)])
    np.testing.assert_allclose(means, want, rtol=1e-12)
