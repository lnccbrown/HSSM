"""A transition matrix per participant: ``LogisticNormalTransitions`` (#957, PR 8).

Fast tests: the spec, the nodes and their shapes, rows that sum to 1, zero
offsets giving the global matrix ``softmax(switch_logit_mu)`` under every
pooling (on the ``hmm_loglik`` Potential, rtol 1e-12), parity with one
single-participant model per person, the stationary start per person, the
post-hoc functions and the default sampler.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
import xarray as xr

import hssm
from hssm.hmm import LogisticNormalTransitions, PartialPooling
from hssm.hmm.hierarchy import INIT_SPREAD
from hssm.hmm.specs import NoPooling, resolve_transition_prior

from .conftest import (
    PANEL_PEOPLE,
    eval_at_point,
    hand_built_posterior,
    hmm_loglik_at,
    point_from_values,
)

pytestmark = pytest.mark.usefixtures("pin_float64")

N_PEOPLE = PANEL_PEOPLE  # in conftest's `panel`


def _model(data, K=2, pooling="none", transitions=None, switching=("v",), **kwargs):
    return hssm.RSSSM(
        data=data,
        model="ddm",
        K=K,
        switching_params=list(switching),
        pooling=pooling,
        transition_prior=(
            LogisticNormalTransitions() if transitions is None else transitions
        ),
        **kwargs,
    )


def _softmax_rows(switch_logit_mu):
    """Return the matrix with row j = softmax(0 at j, switch_logit_mu[j] off it)."""
    K = switch_logit_mu.shape[0]
    logits = np.zeros((K, K))
    for j in range(K):
        logits[j, [k for k in range(K) if k != j]] = switch_logit_mu[j]
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    return P / P.sum(axis=1, keepdims=True)


def _emission_values(model, rng):
    """Constrained values of the emission parameters, in ``model``'s pooling."""
    K, N = model.K, model.n_participants
    spec = model.model_config.pooling
    if isinstance(spec, PartialPooling):
        return {
            "v_mu": 0.3,
            "v_sigma": 0.5,
            "v_offset": rng.normal(size=N),
            "v_gap_mu": np.log(np.full(K - 1, 1.2)),
            "v_gap_sigma": np.full(K - 1, 0.3),
            "v_gap_offset": rng.normal(size=(N, K - 1)),
            "a": 1.1,
            "z": 0.45,
            "t": 0.2,
        }
    person = (N,) if isinstance(spec, NoPooling) else ()
    return {
        "v": np.sort(rng.normal(0.5, 0.8, size=person + (K,)), axis=-1),
        "a": rng.uniform(0.8, 1.2, size=person),
        "z": rng.uniform(0.4, 0.6, size=person),
        "t": rng.uniform(0.1, 0.2, size=person),
    }


# ---------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------


def test_spec_checks_its_priors():
    """`priors` names population nodes only; the spec passes through resolve."""
    spec = LogisticNormalTransitions(
        priors={"switch_logit_sigma": {"name": "HalfNormal", "sigma": 1.0}}
    )
    assert resolve_transition_prior(spec) is spec
    with pytest.raises(ValueError, match="population nodes"):
        LogisticNormalTransitions(priors={"P": {"name": "Normal"}})


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("K", [2, 3])
def test_nodes_shapes_and_rows(panel, K):
    """Each participant has a row-stochastic (K, K) matrix; spreads start small."""
    model = _model(panel, K=K)
    shapes = {rv.name: tuple(rv.shape.eval()) for rv in model.pymc_model.free_RVs}
    assert shapes["switch_logit_mu"] == (K, K - 1)
    assert shapes["switch_logit_sigma"] == (K,)
    assert shapes["switch_logit_offset"] == (N_PEOPLE, K, K - 1)
    assert "P" not in shapes
    assert model._jitter_names == ["switch_logit_offset"]
    point = model.pymc_model.initial_point()
    np.testing.assert_allclose(
        point["switch_logit_sigma_log__"], np.log(np.full(K, INIT_SPREAD))
    )
    point["switch_logit_offset"] = np.random.default_rng(0).normal(
        0.0, 20.0, (N_PEOPLE, K, K - 1)
    )
    P = eval_at_point(model, model.pymc_model["P"], point)
    assert P.shape == (N_PEOPLE, K, K)
    assert np.all(P > 0)
    np.testing.assert_allclose(P.sum(axis=-1), 1.0, rtol=1e-12)
    assert "one per participant" in repr(model)


def test_two_regimes_are_stay_logits(panel):
    """At K = 2, logit P[n, k, k] = -(mu_k + sigma_k * eps[n, k])."""
    model = _model(panel)
    rng = np.random.default_rng(1)
    mu = np.array([[-2.0], [-3.0]])
    sigma = np.array([0.5, 0.8])
    eps = rng.normal(size=(N_PEOPLE, 2, 1))
    point = point_from_values(
        model,
        {
            "switch_logit_mu": mu,
            "switch_logit_sigma": sigma,
            "switch_logit_offset": eps,
            **_emission_values(model, rng),
        },
    )
    P = eval_at_point(model, model.pymc_model["P"], point)
    stay_logit = -(mu[None, :, 0] + sigma[None, :] * eps[..., 0])
    np.testing.assert_allclose(
        np.log(P[:, [0, 1], [0, 1]] / (1 - P[:, [0, 1], [0, 1]])),
        stay_logit,
        rtol=1e-12,
    )


@pytest.mark.parametrize("K", [2, 3])
@pytest.mark.parametrize(
    "pooling", ["none", "full", PartialPooling(params=("v",))], ids=str
)
def test_zero_offsets_give_the_global_softmax(panel, K, pooling):
    """At zero offsets everyone has softmax(switch_logit_mu): a global P."""
    person = _model(panel, K=K, pooling=pooling)
    global_P = hssm.RSSSM(
        data=panel,
        model="ddm",
        K=K,
        switching_params=["v"],
        pooling=pooling,
    )
    rng = np.random.default_rng(2)
    mu = rng.normal(-2.0, 0.7, size=(K, K - 1))
    emission = _emission_values(person, rng)
    values = {
        "switch_logit_mu": mu,
        "switch_logit_sigma": np.full(K, 0.6),
        "switch_logit_offset": np.zeros((N_PEOPLE, K, K - 1)),
        **emission,
    }
    want = hmm_loglik_at(global_P, {"P": _softmax_rows(mu), **emission})
    np.testing.assert_allclose(hmm_loglik_at(person, values), want, rtol=1e-12)


def test_matches_one_model_per_participant(panel):
    """Distinct matrices: the sum of one single-participant model per person."""
    model = _model(panel, K=3)
    rng = np.random.default_rng(3)
    values = {
        "switch_logit_mu": rng.normal(-2.0, 0.5, size=(3, 2)),
        "switch_logit_sigma": np.array([0.4, 0.9, 0.6]),
        "switch_logit_offset": rng.normal(size=(N_PEOPLE, 3, 2)),
        **_emission_values(model, rng),
    }
    point = point_from_values(model, values)
    P = eval_at_point(model, model.pymc_model["P"], point)
    want = 0.0
    for n in range(N_PEOPLE):
        one = panel[panel["participant_id"] == n].reset_index(drop=True)
        single = hssm.RSSSM(
            data=one, model="ddm", K=3, switching_params=["v"], pooling="none"
        )
        person = {name: values[name][n : n + 1] for name in ("v", "a", "z", "t")}
        want += hmm_loglik_at(single, {"P": P[n], **person})
    np.testing.assert_allclose(hmm_loglik_at(model, values), want, rtol=1e-12)


@pytest.mark.parametrize("pooling", ["none", PartialPooling(params=("v",))], ids=str)
def test_centered_is_the_same_model(panel, pooling):
    """Centred logits l = mu + sigma * eps give the non-centred model's density.

    The likelihood is equal; the joint log density differs by the Jacobian of
    eps -> l, the sum of log sigma over the offsets.
    """
    K = 3
    nc = _model(panel, K=K, pooling=pooling)
    c = _model(
        panel,
        K=K,
        pooling=pooling,
        transitions=LogisticNormalTransitions(centered=True),
    )
    shapes = {rv.name: tuple(rv.shape.eval()) for rv in c.pymc_model.free_RVs}
    assert shapes["switch_logit"] == (N_PEOPLE, K, K - 1)
    assert "switch_logit_offset" not in shapes
    assert c._jitter_names[-1] == "switch_logit"
    rng = np.random.default_rng(5)
    mu = rng.normal(-2.0, 0.5, size=(K, K - 1))
    sigma = np.array([0.4, 0.9, 0.6])
    eps = rng.normal(size=(N_PEOPLE, K, K - 1))
    emission = _emission_values(nc, rng)
    common = {"switch_logit_mu": mu, "switch_logit_sigma": sigma, **emission}
    nc_values = {**common, "switch_logit_offset": eps}
    c_values = {**common, "switch_logit": mu + sigma[None, :, None] * eps}
    np.testing.assert_allclose(
        hmm_loglik_at(c, c_values), hmm_loglik_at(nc, nc_values), rtol=1e-12
    )
    jacobian = N_PEOPLE * (K - 1) * np.log(sigma).sum()
    logp_nc = nc.pymc_model.compile_logp()(point_from_values(nc, nc_values))
    logp_c = c.pymc_model.compile_logp()(point_from_values(c, c_values))
    np.testing.assert_allclose(logp_c, logp_nc - jacobian, rtol=1e-10)


def test_stationary_start_per_participant(panel):
    """With "stationary", each participant starts from the pi0 of their own P."""
    model = _model(panel, K=3, initial_distribution="stationary")
    point = model.pymc_model.initial_point()
    point["switch_logit_offset"] = np.random.default_rng(4).normal(
        0.0, 5.0, (N_PEOPLE, 3, 2)
    )
    P = eval_at_point(model, model.pymc_model["P"], point)
    pi0 = eval_at_point(model, model.pymc_model["pi0"], point)
    assert pi0.shape == (N_PEOPLE, 3)
    np.testing.assert_allclose(pi0.sum(axis=-1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(np.einsum("nj,njk->nk", pi0, P), pi0, atol=1e-14)


def test_priors_can_be_set(panel):
    """`priors=` replaces the population nodes' priors by name."""
    spec = LogisticNormalTransitions(
        priors={"switch_logit_mu": {"name": "Normal", "mu": -1.0, "sigma": 0.5}}
    )
    model = _model(panel, transitions=spec)
    rv = model.pymc_model["switch_logit_mu"]
    np.testing.assert_allclose(rv.owner.inputs[-2].eval(), -1.0)
    np.testing.assert_allclose(rv.owner.inputs[-1].eval(), 0.5)


# ---------------------------------------------------------------------------
# Post-hoc functions and the sampler
# ---------------------------------------------------------------------------


def test_posthoc_reads_each_participants_P(panel):
    """A tiled per-person P gives the global-P model's numbers."""
    person = _model(panel)
    global_P = hssm.RSSSM(
        data=panel, model="ddm", K=2, switching_params=["v"], pooling="none"
    )
    idata = hand_built_posterior(global_P)
    post = idata["posterior"].to_dataset()
    tiled = post.copy()
    tiled["P"] = post["P"].expand_dims(p=N_PEOPLE, axis=2)
    person_idata = xr.DataTree.from_dict({"posterior": tiled})
    got = person.compute_log_likelihood(person_idata)["log_likelihood"]["obs"]
    want = global_P.compute_log_likelihood(idata)["log_likelihood"]["obs"]
    np.testing.assert_allclose(got.values, want.values, rtol=1e-12)
    reg = person.infer_regimes(person_idata, n_draws=6, seed=2)
    reg_global = global_P.infer_regimes(idata, n_draws=6, seed=2)
    np.testing.assert_array_equal(
        reg["posterior_regimes"]["regimes"].values,
        reg_global["posterior_regimes"]["regimes"].values,
    )


def test_defaults_to_nutpie(panel):
    """A transition matrix per participant is hierarchical: nutpie by default."""
    model = _model(panel)
    assert model._is_hierarchical()
    assert model._resolve_nuts_sampler(None) == "nutpie"
    global_P = hssm.RSSSM(
        data=panel, model="ddm", K=2, switching_params=["v"], pooling="none"
    )
    assert global_P._resolve_nuts_sampler(None) == "numpyro"


def test_lan_emissions_raise(panel):
    """Per-person P is untested with LAN emissions, so it raises before any build."""
    with pytest.raises(NotImplementedError, match="untested in hierarchical models"):
        _model(panel, loglik_kind="approx_differentiable")


def _pooling_notes(caplog):
    """The warning and info messages ``warn_about_pooling`` logged, by level."""
    return [
        (rec.levelno, rec.message)
        for rec in caplog.records
        if "not partially pooled" in rec.message or "leaves out" in rec.message
    ]


@pytest.mark.parametrize(
    ("pooling", "named", "info"),
    [
        ("none", "v, a, z and t are", False),
        (PartialPooling(params=("v", "a", "z")), "t is", True),
    ],
    ids=["none", "partial"],
)
def test_warns_unless_v_a_z_t_are_pooled(panel, caplog, pooling, named, info):
    """A matrix per participant warns until every free v, a, z and t is pooled."""
    with caplog.at_level(logging.INFO, logger="hssm"):
        _model(panel, pooling=pooling, switching=("v", "a"))
    notes = _pooling_notes(caplog)
    assert notes[0][0] == logging.WARNING
    assert f"{named} not partially pooled" in notes[0][1]
    # PartialPooling also says that it shares what it leaves out.
    assert [level for level, _ in notes[1:]] == ([logging.INFO] if info else [])


def test_no_pooling_notes_when_every_free_parameter_is_pooled(panel, caplog):
    """Pooled or fixed, every one of v, a, z and t: nothing to warn about."""
    with caplog.at_level(logging.INFO, logger="hssm"):
        _model(
            panel,
            pooling=PartialPooling(params=("v", "a", "z", "t")),
            switching=("v", "a"),
        )
        _model(panel, pooling=PartialPooling(params=("v", "a", "t")), z=0.5)
        # One participant has nothing to pool.
        _model(panel[panel["participant_id"] == 0])
    assert _pooling_notes(caplog) == []


def test_partial_pooling_notes_what_it_shares(panel, caplog):
    """Under one shared P, PartialPooling names what it shares, at info level."""
    with caplog.at_level(logging.INFO, logger="hssm"):
        hssm.RSSSM(
            data=panel,
            model="ddm",
            K=2,
            switching_params=["v", "a"],
            pooling=PartialPooling(params=("v", "a")),
        )
    assert _pooling_notes(caplog) == [
        (
            logging.INFO,
            "PartialPooling leaves out z and t, so all participants share them. If "
            "participants differ in z and t, sharing biases the pooled parameters, "
            "as Part 9 of the hierarchical RSSSM tutorial shows for t.",
        )
    ]
