"""Default starts must respect prior support without changing parameter bounds."""

import logging

import numpy as np
import pymc as pm
import pytest

import hssm

hssm.set_floatX("float32", update_jax=True)


@pytest.fixture
def bounded_prior_data():
    """Responses whose non-decision time supports the bounded-prior examples."""
    return hssm.simulate_data(
        model="ddm",
        theta=dict(v=0.5, a=1.5, z=0.5, t=0.5),
        size=200,
        random_state=1,
    )


@pytest.mark.parametrize(
    ("name", "lower", "upper"),
    [("t", 0.3, 0.7), ("a", 2.0, 3.0), ("v", 1.0, 2.0)],
)
def test_default_start_inside_prior_support(
    bounded_prior_data, caplog, name, lower, upper
):
    """A default excluded by a prior keeps PyMC's supported start (#449)."""
    caplog.set_level(logging.INFO, logger="hssm")
    model = hssm.HSSM(
        data=bounded_prior_data,
        model="ddm",
        loglik_kind="analytical",
        include=[
            {"name": name, "prior": {"name": "Uniform", "lower": lower, "upper": upper}}
        ],
        initval_jitter=0.0,
    )

    start = model.initvals[name]
    assert lower < start < upper
    np.testing.assert_array_equal(start, model.initial_point()[name])
    assert np.isfinite(pm.logp(model.pymc_model[name], start).eval()).all()
    default = hssm.defaults.INITVAL_SETTINGS[None][name]
    assert any(
        record.levelno == logging.INFO
        and name in record.getMessage()
        and str(default) in record.getMessage()
        and str(float(start)) in record.getMessage()
        and "PyMC" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize("link_settings", [None, "log_logit"])
def test_identity_intercept_start_inside_prior_support(
    bounded_prior_data, link_settings
):
    """An identity-link intercept uses the same prior-support fallback."""
    model = hssm.HSSM(
        data=bounded_prior_data,
        model="ddm",
        loglik_kind="analytical",
        include=[
            {
                "name": "t",
                "formula": "t ~ 1",
                "link": "identity",
                "prior": {"Intercept": {"name": "Uniform", "lower": 0.3, "upper": 0.7}},
            }
        ],
        link_settings=link_settings,
        initval_jitter=0.0,
    )

    start = model.initvals["t_Intercept"]
    assert 0.3 < start < 0.7
    np.testing.assert_array_equal(start, model.initial_point()["t_Intercept"])


@pytest.mark.parametrize(
    ("name", "lower", "upper"),
    [("t", 0.3, 0.7), ("a", 2.0, 3.0), ("v", 1.0, 2.0)],
)
@pytest.mark.slow
def test_bounded_prior_samples_with_pymc(bounded_prior_data, name, lower, upper):
    """A prior excluding the default no longer causes bad initial energy."""
    model = hssm.HSSM(
        data=bounded_prior_data,
        model="ddm",
        loglik_kind="analytical",
        include=[
            {"name": name, "prior": {"name": "Uniform", "lower": lower, "upper": upper}}
        ],
    )

    idata = model.sample(
        sampler="pymc",
        draws=5,
        tune=5,
        chains=1,
        cores=1,
        random_seed=1,
        progressbar=False,
    )
    samples = idata["posterior"][name].values
    assert np.isfinite(samples).all()
    assert ((lower < samples) & (samples < upper)).all()


@pytest.mark.parametrize("loglik_kind", ["analytical", "approx_differentiable"])
@pytest.mark.slow
def test_bounded_prior_numpyro_chain_moves(bounded_prior_data, loglik_kind):
    """NumPyro must move, rather than silently freeze outside the prior."""
    model = hssm.HSSM(
        data=bounded_prior_data,
        model="ddm",
        loglik_kind=loglik_kind,
        t={"prior": {"name": "Uniform", "lower": 0.3, "upper": 0.7}},
    )

    idata = model.sample(
        sampler="numpyro",
        draws=10,
        tune=10,
        chains=1,
        cores=1,
        random_seed=1,
        progressbar=False,
    )
    samples = idata["posterior"]["t"].values
    assert samples.std() > 0
    assert ((0.3 < samples) & (samples < 0.7)).all()


@pytest.mark.parametrize("loglik_kind", ["analytical", "approx_differentiable"])
@pytest.mark.parametrize(
    ("spec", "expected_t"),
    [
        ({}, 0.025),
        ({"t": {"prior": {"name": "Normal", "mu": 0.5, "sigma": 0.1}}}, 0.025),
        ({"t": {"bounds": (0.3, 2.0)}}, 0.3 + 0.05 * (2.0 - 0.3)),
    ],
    ids=["default", "positive-density", "clamped"],
)
def test_supported_defaults_keep_existing_start(
    bounded_prior_data, loglik_kind, spec, expected_t
):
    """Supported defaults and bounds clamping stay unchanged, including LANs."""
    model = hssm.HSSM(
        data=bounded_prior_data,
        model="ddm",
        loglik_kind=loglik_kind,
        initval_jitter=0.0,
        **spec,
    )

    for name, expected in {"v": 0.0, "a": 1.5, "t": expected_t}.items():
        np.testing.assert_allclose(model.initvals[name], expected, rtol=1e-6)


def test_lan_prior_support_does_not_replace_training_bounds(bounded_prior_data):
    """Checking the start must leave the LAN's bounds and truncation intact."""
    model = hssm.HSSM(
        data=bounded_prior_data,
        model="ddm",
        loglik_kind="approx_differentiable",
        a={"prior": {"name": "Uniform", "lower": 0.1, "upper": 5.0}},
    )

    assert model.params["a"].bounds == (0.3, 2.5)
    assert np.isneginf(pm.logp(model.pymc_model["a"], 3.0).eval())
    np.testing.assert_allclose(model.initvals["a"], 1.5)
