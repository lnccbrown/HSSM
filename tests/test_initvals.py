import numpy as np
import pandas as pd
import pymc as pm
import pytest
import hssm
import logging
import os
import subprocess
import sys
from copy import deepcopy

from hssm.param.utils import _clamp_default_initval_to_bounds

hssm.set_floatX("float32", update_jax=True)
logger = logging.getLogger("hssm")

parameter_names = "loglik_kind, model, sampler, initvals"
parameter_grid = [
    ("approx_differentiable", "ddm", "numpyro", "map"),
    ("analytical", "ddm", "numpyro", "map"),
    ("approx_differentiable", "angle", "numpyro", "map"),
    (
        "approx_differentiable",
        "ddm",
        "pymc",
        "map",
    ),
    ("analytical", "ddm", "pymc", "map"),
    (
        "approx_differentiable",
        "angle",
        "pymc",
        "map",
    ),
    ("approx_differentiable", "ddm", "numpyro", "initial_point"),
    ("analytical", "ddm", "numpyro", "initial_point"),
    ("approx_differentiable", "angle", "numpyro", "initial_point"),
    ("approx_differentiable", "ddm", "pymc", "initial_point"),
    ("analytical", "ddm", "pymc", "initial_point"),
    ("approx_differentiable", "angle", "pymc", "initial_point"),
]


@pytest.mark.slow
@pytest.mark.parametrize(parameter_names, parameter_grid)
def test_sample_map(caplog, loglik_kind, model, sampler, initvals):
    """Test sampling from MAP starting point."""
    logger.info(
        "\nTesting starting point setting at sampler level, \n"
        "for model=%s, loglik_kind=%s, sampler=%s, initvals=%s",
        model,
        loglik_kind,
        sampler,
        initvals,
    )
    cav_data = hssm.load_data("cavanagh_theta")
    caplog.set_level(logging.INFO)
    model_on = hssm.HSSM(
        data=cav_data,
        model=model,
        loglik_kind=loglik_kind,
        process_initvals=True,
    )

    initial_point = model_on.initial_point(transformed=True)

    if initvals == "initial_point":
        model_on.sample(
            sampler=sampler,
            initvals=initial_point,
            chains=1,
            cores=1,
            draws=10,
            tune=10,
            progressbar=False,
        )
    if initvals == "map":
        model_on.sample(
            sampler=sampler,
            initvals=initvals,
            chains=1,
            cores=1,
            draws=10,
            tune=10,
            progressbar=False,
        )


def _check_initval_defaults_correctness(model) -> None:
    """Check if initial values from default dictionary are correctly applied."""
    # Consider case where link functions are set to 'log_logit'
    # or 'None'
    if model.link_settings not in ["log_logit", None]:
        return None

    # Set initial values for particular parameters
    for name_, starting_value in model._initvals.items():
        # If the user actively supplies a link function, the user
        # should also have supplied an initial value insofar it matters.
        if model.params[model._get_prefix(name_)].is_regression:
            param_link_setting = model.link_settings
        else:
            param_link_setting = None

        # Go through parameters that are specified in the initial value defaults
        # If not specified in there, we won't touch the parameter during post-processing
        # anyways
        if name_ in hssm.defaults.INITVAL_SETTINGS[param_link_setting]:
            # Figure out if user specified a custom initial value for the parameter

            # If yes, we need to check it this custom value successfully overrode our
            # global defaults
            # If not, we want to check if our defaults where successfully applied
            user_initval = model._check_if_initval_user_supplied(
                name_, return_value=True
            )

            if user_initval is not None:
                # If the user specified custom initial values for anything
                # in our INITVAL_DEFAULTS dictionary, we need to check if
                # the user's initial value was successfully applied
                model_initial_point = model._initvals[name_]
                assert np.allclose(
                    model_initial_point, user_initval, atol=1e-3
                ), f"""User supplied initial value for {name_} is {user_initval},
                    which does not match the initial point set by model,
                    which is {model_initial_point}"""
            else:
                # If the user did not specify custom initial values,
                # we need to check that our INITVAL_DEFAULTS
                # were successfully applied
                model_initial_point = model._initvals[name_]
                default_initial_point = hssm.defaults.INITVAL_SETTINGS[
                    param_link_setting
                ][name_]

                assert np.allclose(
                    model_initial_point,
                    default_initial_point,
                    atol=1e-3,
                ), f"""Initial value for {name_} is supposed to be {default_initial_point},
                       and does not match the initial point set by model,
                       which is {model_initial_point}."""
        else:
            pass


@pytest.mark.parametrize(
    ("link_settings", "expected_link", "expected_initval"),
    [(None, "identity", 1.5), ("log_logit", "log", 0.0)],
)
def test_valid_link_settings_preserve_regression_initvals(
    cavanagh_test, link_settings, expected_link, expected_initval
):
    """Both valid presets retain their documented deterministic starts."""
    model = hssm.HSSM(
        data=cavanagh_test.iloc[:12],
        include=[{"name": "a", "formula": "a ~ 1 + theta"}],
        v=0.0,
        z=0.5,
        t=0.2,
        p_outlier=0.0,
        prior_settings=None,
        link_settings=link_settings,
        process_initvals=True,
        initval_jitter=0.0,
    )

    assert model.params["a"].link == expected_link
    np.testing.assert_allclose(model._initvals["a_Intercept"], expected_initval)


_USER_V_PRIOR = {"name": "Normal", "mu": 1.0, "sigma": 0.5, "initval": 1.0}


@pytest.mark.parametrize(
    ("spec", "name", "truncated", "expected"),
    [
        pytest.param(
            {
                "t": {
                    "name": "TruncatedNormal",
                    "mu": 0.1,
                    "sigma": 0.1,
                    "lower": 0.0,
                    "upper": 0.5,
                    "initval": 0.1,
                }
            },
            "t",
            True,
            0.1,
            id="bounded-t",
        ),
        # `v` is the parent, whose prior is not wrapped in a regression dict.
        pytest.param({"v": _USER_V_PRIOR}, "v", False, 1.0, id="parent-v"),
        pytest.param(
            {"include": [{"name": "v", "prior": _USER_V_PRIOR, "bounds": (-3, 3)}]},
            "v",
            True,
            1.0,
            id="bounded-parent-v",
        ),
    ],
)
def test_postprocessing_preserves_user_initvals(
    cavanagh_test, spec, name, truncated, expected
):
    """A user initval survives postprocessing, with or without bounds."""
    model = hssm.HSSM(
        data=cavanagh_test.iloc[:12],
        model="ddm",
        p_outlier=0.0,
        prior_settings=None,
        process_initvals=True,
        initval_jitter=0.0,
        **spec,
    )

    assert model.params[name].prior.is_truncated is truncated
    np.testing.assert_allclose(model.initvals[name], expected, rtol=1e-6)


_BOUNDED_T_INTERCEPT = {
    "Intercept": hssm.Prior("Normal", mu=0.3, sigma=0.1, bounds=(0, 2), initval=0.2),
    "theta": {"name": "Normal", "mu": 0.0, "sigma": 0.05},
}
# Bambi applies a `common` wildcard to every common term, the intercept included.
_COMMON_T_PRIOR = {
    "common": {"name": "Normal", "mu": 0.3, "sigma": 0.05, "initval": 0.3}
}


@pytest.mark.parametrize("t_is_parent", [True, False], ids=["t-parent", "v-parent"])
@pytest.mark.parametrize(
    ("t_prior", "expected"),
    [
        pytest.param(_BOUNDED_T_INTERCEPT, 0.2, id="bounded-intercept"),
        pytest.param(_COMMON_T_PRIOR, 0.3, id="common-wildcard"),
    ],
)
def test_postprocessing_preserves_regression_user_initvals(
    cavanagh_test, t_is_parent, t_prior, expected
):
    """A user initval on a regression intercept survives postprocessing."""
    include = [{"name": "t", "formula": "t ~ 1 + theta", "prior": deepcopy(t_prior)}]
    if not t_is_parent:
        include.append({"name": "v", "formula": "v ~ 1 + theta"})
    model = hssm.HSSM(
        data=cavanagh_test.iloc[:12],
        model="ddm",
        include=include,
        p_outlier=0.0,
        process_initvals=True,
        initval_jitter=0.0,
    )

    assert (model._parent == "t") is t_is_parent
    np.testing.assert_allclose(model.initvals["t_Intercept"], expected, rtol=1e-6)


@pytest.mark.parametrize(
    ("prior_settings", "t_prior"),
    [
        pytest.param(
            None,
            {"theta": {"name": "Normal", "mu": 0.0, "sigma": 0.05}},
            id="no-intercept-entry",
        ),
        pytest.param(
            "safe",
            {"common": {"name": "Normal", "mu": 0.3, "sigma": 0.05}},
            id="common-wildcard",
        ),
    ],
)
def test_regression_intercept_without_user_initval_gets_default(
    cavanagh_test, prior_settings, t_prior
):
    """An intercept whose prior gives no initval gets the default one."""
    model = hssm.HSSM(
        data=cavanagh_test.iloc[:12],
        model="ddm",
        include=[{"name": "t", "formula": "t ~ 1 + theta", "prior": deepcopy(t_prior)}],
        p_outlier=0.0,
        prior_settings=prior_settings,
        process_initvals=True,
        initval_jitter=0.0,
    )

    np.testing.assert_allclose(
        model.initvals["t_Intercept"],
        hssm.defaults.INITVAL_SETTINGS[None]["t_Intercept"],
        rtol=1e-6,
    )


@pytest.mark.slow
def test_basic_model(caplog):
    """Test basic model with p_outlier distribution defined."""
    caplog.set_level(logging.INFO)
    logger.info("\nTesting most basic model.")
    cav_data = hssm.load_data("cavanagh_theta")
    model = hssm.HSSM(
        data=cav_data,
        model="ddm",
        process_initvals=True,
    )
    _check_initval_defaults_correctness(model)


@pytest.mark.slow
def test_basic_model_p_outlier(caplog):
    """Test basic model with p_outlier distribution defined."""
    caplog.set_level(logging.INFO)
    logger.info("\nTesting basic model with p_outlier distribution defined.")
    cav_data = hssm.load_data("cavanagh_theta")
    model = hssm.HSSM(
        data=cav_data,
        model="ddm",
        process_initvals=True,
        p_outlier={"name": "Uniform", "lower": 0.0001, "upper": 0.5},
    )
    _check_initval_defaults_correctness(model)


@pytest.mark.slow
def test_basic_model_p_outlier_initval(caplog):
    """Test basic model with p_outlier distribution defined."""
    caplog.set_level(logging.INFO)
    logger.info(
        """\nTesting basic model with p_outlier distribution
                and initval defined."""
    )
    cav_data = hssm.load_data("cavanagh_theta")
    model = hssm.HSSM(
        data=cav_data,
        model="ddm",
        process_initvals=True,
        p_outlier={"name": "Uniform", "lower": 0.0001, "upper": 0.5, "initval": 0.5},
    )
    _check_initval_defaults_correctness(model)


@pytest.mark.slow
def test_reg_model(caplog):
    """Test regression model, with regression on all parameters."""
    caplog.set_level(logging.INFO)
    logger.info("\nTesting regression model.")
    cav_data = hssm.load_data("cavanagh_theta")
    model = hssm.HSSM(
        data=cav_data,
        model="ddm",
        process_initvals=True,
        include=[
            {"name": "v", "formula": "v ~ 1 + (1|participant_id)"},
            {"name": "a", "formula": "a ~ 1 + (1|participant_id)"},
            {"name": "z", "formula": "z ~ 1 + (1|participant_id)"},
            {"name": "t", "formula": "t ~ 1 + (1|participant_id)"},
        ],
    )
    _check_initval_defaults_correctness(model)


@pytest.mark.slow
def test_reg_model_subset(caplog):
    """Test regression model, with subset of parameters being regressions."""
    caplog.set_level(logging.INFO)
    logger.info(
        "\nTesting regression model with subset of parameters being regressions."
    )
    cav_data = hssm.load_data("cavanagh_theta")
    model = hssm.HSSM(
        data=cav_data,
        model="ddm",
        process_initvals=True,
        include=[
            {"name": "v", "formula": "v ~ 1 + (1|participant_id)"},
            {"name": "a", "formula": "a ~ 1 + (1|participant_id)"},
        ],
    )


@pytest.mark.slow
def test_angle_model_reg(caplog):
    """Test with angle model regression."""
    caplog.set_level(logging.INFO)
    logger.info(
        """\nTesting regression model with subset of parameters being regressions,
        for angle model."""
    )
    cav_data = hssm.load_data("cavanagh_theta")
    model = hssm.HSSM(
        data=cav_data,
        model="angle",
        process_initvals=True,
        include=[
            {"name": "v", "formula": "v ~ 1 + (1|participant_id)"},
            {"name": "a", "formula": "a ~ 1 + (1|participant_id)"},
        ],
    )
    _check_initval_defaults_correctness(model)


@pytest.mark.slow
def test_angle_model(caplog):
    """Test with angle model basic."""
    caplog.set_level(logging.INFO)
    logger.info("\nTesting basic angle model.")
    cav_data = hssm.load_data("cavanagh_theta")
    model = hssm.HSSM(
        data=cav_data,
        model="angle",
        process_initvals=True,
    )
    _check_initval_defaults_correctness(model)


@pytest.mark.slow
def test_process_no_process(caplog):
    """Test mismatch with and without preprocessing."""
    caplog.set_level(logging.INFO)
    logger.info(
        """\nTesting that turning initval-processing off,
                doesn't change initial values."""
    )

    cav_data = hssm.load_data("cavanagh_theta")
    model_on = hssm.HSSM(
        data=cav_data,
        model="angle",
        process_initvals=True,
    )

    model_off = hssm.HSSM(
        data=cav_data,
        model="angle",
        process_initvals=False,
    )

    assert (
        model_on.initvals != model_off.initvals
    ), """Initial values should not be the same when
    initval processing is turned off vs. turned on."""


def test_default_initval_clamped_into_bounds():
    """A default initval outside the declared bounds is moved inside them."""
    # Below the lower bound -> moved inside by 5% of the bound width.
    clamped_low = _clamp_default_initval_to_bounds(0.025, "t", (0.25, 2.25))
    assert clamped_low == 0.25 + 0.05 * 2.0

    # Above the upper bound -> moved inside.
    clamped_high = _clamp_default_initval_to_bounds(5.0, "a", (0.3, 2.5))
    assert 0.3 < clamped_high < 2.5

    # Inside the bounds -> returned unchanged.
    assert _clamp_default_initval_to_bounds(0.4, "t", (0.25, 2.25)) == 0.4

    # No bounds declared -> returned unchanged.
    assert _clamp_default_initval_to_bounds(0.025, "t", None) == 0.025


@pytest.mark.parametrize(
    ("bounds", "value"),
    [
        ((0.0, np.inf), -1.0),
        ((0.3, np.inf), 0.025),
        ((-np.inf, 1.0), 5.0),
    ],
)
def test_default_initval_clamped_into_one_sided_bounds(bounds, value):
    """Bounds with an infinite endpoint still yield a finite interior value.

    Shipped configs declare one-sided bounds - a: (0, inf) and t: (0, inf) in
    the analytical likelihoods, sz/st: (0, inf) in full_ddm - and a user may
    merge their own. A margin proportional to an infinite width would return
    +/-inf, which is a worse starting value than the unclamped default.
    """
    lower, upper = bounds
    result = _clamp_default_initval_to_bounds(value, "t", bounds)
    assert np.isfinite(result)
    assert lower < result < upper


def test_doubly_infinite_bounds_leave_finite_default_untouched():
    """A doubly-infinite bound already contains every finite default."""
    assert _clamp_default_initval_to_bounds(0.0, "v", (-np.inf, np.inf)) == 0.0


def test_clamp_logs_the_parameter_and_replacement_at_info(caplog):
    """Moving a default is announced, so a surprising start is traceable."""
    caplog.set_level(logging.INFO, logger="hssm")

    _clamp_default_initval_to_bounds(0.025, "t", (0.25, 2.25))

    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.INFO
    message = caplog.records[0].getMessage()
    assert "HSSM's default initial value 0.025 for t" in message
    assert "outside this model's bounds (0.25, 2.25)" in message
    assert "starting at 0.35" in message
    assert "Pass initvals=... to sample() to choose another." in message


@pytest.mark.parametrize(
    ("model", "name", "bounds"),
    [
        # A finite two-sided bound excluding the shared default t = 0.025.
        ("ddm", "t", (0.25, 2.0)),
        ("ddm_sdv", "t", (0.25, 2.0)),
        ("angle", "t", (0.25, 2.0)),
        # A one-sided bound, whose infinite width still yields a finite start.
        ("ddm", "t", (0.3, np.inf)),
        # A bound that already contains the default, which stays untouched.
        ("ddm", "t", (0.0, 2.0)),
        # An _Intercept name resolves to its base parameter's bounds.
        ("ddm", "t_Intercept", (0.25, 2.0)),
    ],
)
def test_declared_bounds_reach_the_initial_value(cavanagh_test, model, name, bounds):
    """Bounds passed through ``include=`` land on the resulting initial value.

    ``include=[{"name": ..., "bounds": ...}]`` stores bounds on the ``Param``,
    not on ``model_config``, and it is the only route by which a user of a
    shipped model can declare a bound that excludes a default initval.
    """
    lower, upper = bounds
    spec: dict = {"name": "t", "bounds": bounds}
    if name.endswith("_Intercept"):
        spec["formula"] = "t ~ 1"

    fitted = hssm.HSSM(
        data=cavanagh_test.iloc[:12],
        model=model,
        include=[spec],
        p_outlier=0.0,
        prior_settings=None,
        link_settings=None,
        process_initvals=True,
        initval_jitter=0.0,
    )

    assert fitted.params["t"].bounds == bounds
    initval = fitted._initvals[name]
    assert np.isfinite(initval)
    assert lower < initval < upper

    # A default that is already inside its bounds is passed through as-is.
    default = hssm.defaults.INITVAL_SETTINGS[None][name]
    if lower < default < upper:
        assert initval == np.array(default).astype(initval.dtype)


def test_identity_link_override_clamps_into_bounds(caplog, cavanagh_test):
    """An explicit identity link puts the default on the natural scale.

    ``link_settings="log_logit"`` is model-wide, but a regression may override
    the link for one parameter. Under identity the default is natural-scale, so
    the declared bounds apply to it and it is clamped into them.
    """
    model = hssm.HSSM(
        data=cavanagh_test,
        model="ddm",
        link_settings="log_logit",
        initval_jitter=0,
        include=[
            {
                "name": "t",
                "formula": "t ~ 1 + stim",
                "link": "identity",
                "bounds": (0.25, 2.0),
            }
        ],
    )
    assert getattr(model.params["t"].link, "name", model.params["t"].link) == "identity"
    initval = float(np.asarray(model._initvals["t_Intercept"]))
    # the link-space default of -4.0 would be far outside these bounds
    assert 0.25 < initval < 2.0
    assert initval == pytest.approx(0.25 + 0.05 * (2.0 - 0.25))


@pytest.mark.parametrize(
    ("name", "bounds", "expected_initval"),
    [
        # Not re-routed to the log_logit table, which would start a at 0.0.
        ("a", None, 1.5),
        # Not clamped either: under a log link 0.025 is a link-space value, so
        # bounds that exclude it on the natural scale say nothing about it.
        ("t", (0.25, 2.0), 0.025),
    ],
)
def test_explicit_log_link_keeps_default_start(
    cavanagh_test, name, bounds, expected_initval
):
    """An explicit log link under ``link_settings=None`` leaves the start alone.

    Such a regression has always started from the ``None`` table of
    ``INITVAL_SETTINGS``. Clamping natural-scale defaults must not change that
    start, neither by switching tables nor by clamping it.
    """
    spec: dict = {"name": name, "formula": f"{name} ~ 1 + stim", "link": "log"}
    if bounds is not None:
        spec["bounds"] = bounds

    model = hssm.HSSM(
        data=cavanagh_test,
        model="ddm",
        link_settings=None,
        initval_jitter=0,
        include=[spec],
    )

    assert model.params[name].link == "log"
    initval = model._initvals[f"{name}_Intercept"]
    assert initval == np.array(expected_initval).astype(initval.dtype)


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


@pytest.mark.parametrize("n_choices", [2, 3, 4])
@pytest.mark.parametrize(
    "include",
    [None, [{"name": "b", "formula": "b ~ 1 + x"}]],
    ids=["simple", "b-regression"],
)
def test_lba_default_start_has_finite_logp(n_choices, include):
    """The default start satisfies the LBA's b > A, so log p is finite (#1426).

    ``p_outlier=None``: the default lapse mixture keeps log p finite even when
    the LBA term is -inf.
    """
    data = pd.DataFrame(
        {
            "rt": np.tile([0.35, 0.5], n_choices),
            "response": np.repeat(np.arange(n_choices), 2),
            "x": np.linspace(-1.0, 1.0, 2 * n_choices),
        }
    )
    model = hssm.HSSM(data, model=f"lba{n_choices}", include=include, p_outlier=None)
    start = pm.initial_point.make_initial_point_fn(
        model=model.pymc_model, overrides=model.initvals, jitter_rvs=set()
    )(None)

    assert np.isfinite(model.pymc_model.compile_logp()(start))


_SEEDED_HIER_FIT = """
import hashlib
import numpy as np
import pandas as pd
import hssm

frames = []
for s in range(3):
    d = hssm.simulate_data(
        model="ddm", theta=dict(v=0.5 + 0.1 * s, a=1.5, z=0.5, t=0.3),
        size=20, random_state=s + 1,
    )
    d["subject"] = str(s)
    frames.append(d)
data = pd.concat(frames, ignore_index=True)
data["x"] = np.random.default_rng(1).normal(size=len(data))
model = hssm.HSSM(
    data=data, model="ddm",
    include=[{"name": "v", "formula": "v ~ 1 + x + (1|subject)"}],
)
post = model.sample(
    draws=5, tune=5, chains=1, cores=1, random_seed=1, progressbar=False
)["posterior"].to_dataset()
for name in sorted(post.data_vars):
    arr = np.ascontiguousarray(post[name].values)
    print(name, hashlib.sha1(arr.tobytes()).hexdigest())
"""


def test_seeded_hierarchical_sample_reproducible_across_processes():
    """Same random_seed in two fresh processes gives the same posterior.

    The initval jitter used the unseeded global numpy RNG, so group-term
    offsets started (and the posterior ended) differently in every process.
    """
    # PyTensor's numba backend compiles with fast-math, and newly compiled code
    # rounds differently from code loaded from its on-disk cache. A process
    # that finds the other's cache entries would then disagree with it, so
    # turn fast-math off and compare HSSM's own seeding only.
    flags = ",".join(
        filter(None, [os.environ.get("PYTENSOR_FLAGS"), "numba__fastmath=False"])
    )
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTENSOR_FLAGS": flags}
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _SEEDED_HIER_FIT],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    outs = [p.communicate(timeout=600) for p in procs]
    for p, (_, err) in zip(procs, outs):
        assert p.returncode == 0, err
    assert "v_1|subject_offset" in outs[0][0]
    assert outs[0][0] == outs[1][0]
