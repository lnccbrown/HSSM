"""Tests for the HSSM public model interface."""

from copy import deepcopy
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytest
import xarray as xr
from pymc.model.transform.optimization import freeze_dims_and_data
from pymc.variational import Approximation

import hssm
from hssm import HSSM
from hssm.base import HSSMBase
from hssm.likelihoods import DDM, logp_ddm

hssm.set_floatX("float32", update_jax=True)

param_v = {
    "name": "v",
    "prior": {
        "Intercept": {"name": "Uniform", "lower": -3.0, "upper": 3.0},
        "x": {"name": "Uniform", "lower": -0.50, "upper": 0.50},
        "y": {"name": "Uniform", "lower": -0.50, "upper": 0.50},
    },
    "formula": "v ~ 1 + x + y",
}

param_a = param_v | dict(name="a", formula="a ~ 1 + x + y")


class _EqualitySpoof:
    """Object that compares equal to every preset string."""

    def __eq__(self, other):
        return True


@pytest.mark.slow
@pytest.mark.parametrize(
    "include, expected_exception",
    [
        pytest.param(
            [param_v],
            None,
        ),
        pytest.param(
            [
                param_v,
                param_a,
            ],
            None,
        ),
        (
            [{"name": "invalid_param", "prior": "invalid_param"}],
            ValueError,
        ),
        (
            [
                {
                    "name": "v",
                    "prior": {
                        "Intercept": {"name": "Uniform", "lower": -3.0, "upper": 3.0}
                    },
                    "formula": "v ~ 1",
                    "invalid_key": "identity",
                }
            ],
            TypeError,
        ),
        pytest.param(
            [
                {
                    "name": "v",
                    "prior": {
                        "Intercept": {"name": "Uniform", "lower": -3.0, "upper": 3.0}
                    },
                    "formula": "invalid_formula",
                }
            ],
            # RHS-only shorthand is normalised to ``v ~ invalid_formula``, so the
            # unknown column is reported as a ValueError naming the parameter.
            ValueError,
        ),
    ],
)
def test_transform_params_general(data_ddm_reg, include, expected_exception):
    """Validate include specifications and reject malformed entries."""
    if expected_exception is not None:
        with pytest.raises(expected_exception):
            HSSM(data=data_ddm_reg, include=include)
    else:
        model = HSSM(data=data_ddm_reg, include=include)
        # Check model properties using a loop
        param_names = ["v", "a", "z", "t", "p_outlier"]
        model_param_names = list(model.params.keys())
        assert model_param_names == param_names
        assert len(model.params) == 5


def test_unknown_formula_column_names_term_and_param(data_ddm_reg):
    """A formula term that names no column is reported with its parameter."""
    with pytest.raises(ValueError, match=r"parameter `v` references 'not_a_col'"):
        HSSM(data=data_ddm_reg, include=[{"name": "v", "formula": "v ~ not_a_col"}])


def test_transform_key_error_is_not_reported_as_missing_column(data_ddm_reg):
    """A KeyError raised inside a formula transform propagates unchanged."""

    def lookup(x):
        raise KeyError("level")

    with pytest.raises(KeyError, match="level"):
        HSSM(
            data=data_ddm_reg,
            include=[{"name": "v", "formula": "v ~ lookup(x)"}],
            extra_namespace={"lookup": lookup},
        )


@pytest.mark.slow
def test_custom_model(data_ddm):
    """Validate custom-model configuration requirements."""
    with pytest.raises(
        ValueError, match="When using a custom model, please provide a `loglik_kind.`"
    ):
        HSSM(data=data_ddm, model="custom")

    with pytest.raises(ValueError, match=r"^Please provide `list_params`"):
        HSSM(data=data_ddm, model="custom", loglik_kind="analytical")

    with pytest.raises(ValueError, match=r"^Please provide `list_params`"):
        HSSM(data=data_ddm, model="custom", loglik=DDM, loglik_kind="analytical")

    with pytest.raises(
        ValueError,
        match=r"^Please provide `list_params`",
    ):
        HSSM(
            data=data_ddm,
            model="custom",
            loglik=DDM,
            loglik_kind="analytical",
            model_config={},
        )

    model = HSSM(
        data=data_ddm,
        model="custom",
        model_config={
            "list_params": ["v", "a", "z", "t"],
            "choices": [-1, 1],
            "bounds": {
                "v": (-3.0, 3.0),
                "a": (0.3, 2.5),
                "z": (0.1, 0.9),
                "t": (0.0, 2.0),
            },
        },
        loglik=logp_ddm,
        loglik_kind="analytical",
    )

    assert model.model_config.model_name == "custom"
    assert model.model_config.loglik_kind == "analytical"
    assert model.model_config.list_params == ["v", "a", "z", "t", "p_outlier"]


def test_custom_model_int_choices(data_ddm):
    """`choices=2` reaches the model as the (-1, 1) labels."""
    model = HSSM(
        data=data_ddm,
        model="custom",
        model_config={
            "list_params": ["v", "a", "z", "t"],
            "bounds": {
                "v": (-3.0, 3.0),
                "a": (0.3, 2.5),
                "z": (0.1, 0.9),
                "t": (0.0, 2.0),
            },
        },
        choices=2,
        loglik=logp_ddm,
        loglik_kind="analytical",
    )

    assert model.choices == (-1, 1)
    assert model.n_choices == 2


def test_check_lapse_p_outlier_append_is_idempotent():
    """`_check_lapse` must not duplicate a `p_outlier` already last in list_params.

    The normal flow never feeds it a `p_outlier`-terminated `list_params` (named
    models reset it from the SSM default, and no shipped config ships
    `p_outlier`), but the append must still be idempotent so a custom config that
    already ends in `p_outlier` is not given a second one.
    """

    class _Fake:
        is_choice_only = False
        n_choices = 2
        has_lapse = True
        # A lapse needs exactly one categorical response column.
        response_domains = {"response": {"kind": "categorical", "values": (-1, 1)}}
        _check_lapse = HSSMBase._check_lapse

    fake = _Fake()
    fake.list_params = ["v", "a", "z", "t", "p_outlier"]
    fake._check_lapse(None)
    assert fake.list_params == ["v", "a", "z", "t", "p_outlier"]
    assert fake.list_params.count("p_outlier") == 1

    # No-lapse path leaves list_params untouched.
    fake2 = _Fake()
    fake2.has_lapse = False
    fake2.list_params = ["v", "a", "z", "t"]
    fake2._check_lapse(None)
    assert fake2.list_params == ["v", "a", "z", "t"]


@pytest.mark.slow
def test_model_definition_outside_include(data_ddm):
    """Accept parameter definitions outside include and reject duplicates."""
    model_with_one_param_fixed = HSSM(data_ddm, a=0.5)

    assert "a" in model_with_one_param_fixed.params
    assert model_with_one_param_fixed.params["a"].prior == 0.5

    model_with_one_param = HSSM(
        data_ddm, a={"prior": {"name": "Normal", "mu": 0.5, "sigma": 0.1}}
    )

    assert "a" in model_with_one_param.params
    assert model_with_one_param.params["a"].prior.name == "Normal"

    with pytest.raises(
        ValueError, match="Parameter `a` specified in both `include` and `kwargs`."
    ):
        HSSM(data_ddm, include=[{"name": "a", "prior": 0.5}], a=0.5)


@pytest.mark.slow
def test_sample_prior_predictive(data_ddm_reg):
    """Generate prior-predictive DataTrees across regression structures."""
    data_ddm_reg = data_ddm_reg.iloc[:10, :]

    model_no_regression = HSSM(data=data_ddm_reg)
    rng = np.random.default_rng()

    prior_predictive_1 = model_no_regression.sample_prior_predictive(draws=10)
    prior_predictive_2 = model_no_regression.sample_prior_predictive(
        draws=10, random_seed=rng
    )
    for prior_predictive in (prior_predictive_1, prior_predictive_2):
        assert isinstance(prior_predictive, xr.DataTree)
        assert {"prior", "prior_predictive", "observed_data"} <= set(
            prior_predictive.children
        )
        assert prior_predictive["prior_predictive"].sizes["draw"] == 10
        # The fixed default `p_outlier` is a constant, not a prior draw (#1329).
        assert "p_outlier" not in prior_predictive["prior"]
        assert {"v", "a", "z", "t"} <= set(prior_predictive["prior"].data_vars)

    model_regression = HSSM(
        data=data_ddm_reg, include=[dict(name="v", formula="v ~ 1 + x")]
    )
    model_regression.sample_prior_predictive(draws=10)

    model_regression_a = HSSM(
        data=data_ddm_reg, include=[dict(name="a", formula="a ~ 1 + x")]
    )
    model_regression_a.sample_prior_predictive(draws=10)

    model_regression_multi = HSSM(
        data=data_ddm_reg,
        include=[
            dict(name="v", formula="v ~ 1 + x"),
            dict(name="a", formula="a ~ 1 + y"),
        ],
    )
    model_regression_multi.sample_prior_predictive(draws=10)

    data_ddm_reg.loc[:, "subject_id"] = np.arange(10)

    model_regression_random_effect = HSSM(
        data=data_ddm_reg,
        include=[
            dict(name="v", formula="v ~ (1|subject_id) + x"),
            dict(name="a", formula="a ~ (1|subject_id) + y"),
        ],
    )
    model_regression_random_effect.sample_prior_predictive(draws=10)


@pytest.mark.slow
@pytest.mark.parametrize("model", ["gamma_drift", "gamma_drift_angle"])
def test_gamma_drift_prior_predictive_simulates_every_trial(data_ddm, model):
    """One simulated (rt, response) pair per trial, under the default lapse.

    As `shape`, the parameter now called `k` was read as PyMC's `shape`
    keyword, which built the response as a single trial (#1456).
    """
    data = data_ddm.iloc[:20]
    prior_predictive = HSSM(data=data, model=model).sample_prior_predictive(draws=3)

    draws = prior_predictive["prior_predictive"]["rt,response"]
    assert draws.shape[-2:] == (len(data), 2)


def test_misspelled_parameter_names_the_model_parameters(data_ddm):
    """A keyword that is neither a parameter nor a bambi argument is named."""
    with pytest.raises(TypeError, match=r"\['vv'\] are not parameters of model 'ddm'"):
        HSSM(data=data_ddm, vv=0.5)


@pytest.mark.slow
def test_override_default_link(caplog, data_ddm_reg):
    """Honor custom links while warning about unusual bounds."""
    param_v = {
        "name": "v",
        "prior": {
            "Intercept": {"name": "Uniform", "lower": -3.0, "upper": 3.0},
            "x": {"name": "Uniform", "lower": -0.50, "upper": 0.50},
            "y": {"name": "Uniform", "lower": -0.50, "upper": 0.50},
        },
        "formula": "v ~ 1 + x + y",
    }
    param_v = param_v | dict(bounds=(-np.inf, np.inf))
    param_a = param_v | dict(name="a", formula="a ~ 1 + x + y", bounds=(0, np.inf))
    param_z = param_v | dict(name="z", formula="z ~ 1 + x + y", bounds=(0, 1))
    param_t = param_v | dict(name="t", formula="t ~ 1 + x + y", bounds=(0.1, np.inf))

    model = HSSM(
        data=data_ddm_reg,
        include=[param_v, param_a, param_z, param_t],
        link_settings="log_logit",
    )

    assert model.params["v"].link == "identity"
    assert model.params["a"].link == "log"
    assert model.params["z"].link.name == "gen_logit"
    assert model.params["t"].link == "identity"

    assert "t" in caplog.records[0].message
    assert "strange" in caplog.records[0].message


@pytest.mark.slow
def test_resampling(data_ddm):
    """Replace attached traces when a model is sampled again."""
    model = HSSM(data=data_ddm)
    sample_1 = model.sample(draws=10, chains=1, tune=0, progressbar=False)
    assert sample_1 is model.traces

    sample_2 = model.sample(draws=10, chains=1, tune=0, progressbar=False)
    assert sample_2 is model.traces

    assert sample_1 is not sample_2


@pytest.mark.slow
def test_add_likelihood_parameters_to_data(data_ddm):
    """Test if the likelihood parameters are added to the DataTree object."""
    model = HSSM(data=data_ddm)
    sample_1 = model.sample(draws=10, chains=1, tune=10, progressbar=False)
    sample_1_copy = deepcopy(sample_1)
    model.add_likelihood_parameters_to_datatree(inplace=True)

    # Get distributional components (make sure to take the right aliases)
    distributional_component_names = [
        key_ if key_ not in model._aliases else model._aliases[key_]
        for key_ in model.model.conditional_parameters.keys()
    ]

    # Check that after computing the likelihood parameters
    # all respective parameters appear in the DataTree object
    assert np.all(
        [
            component_ in model.traces.posterior.data_vars
            for component_ in distributional_component_names
        ]
    )

    # Check that before computing the likelihood parameters
    # at least one parameter is missing (in the simplest case
    # this is the {parent}_mean parameter if nothing received a regression)

    assert not np.all(
        [
            component_ in sample_1_copy.posterior.data_vars
            for component_ in distributional_component_names
        ]
    )


@pytest.mark.parametrize(
    ("loglik_kind", "backend", "expected_compile_mode"),
    [
        ("analytical", None, None),
        ("approx_differentiable", "pytensor", None),
        ("approx_differentiable", "jax", "JAX"),
        ("blackbox", None, "cvm"),
    ],
)
def test_log_likelihood_uses_likelihood_compile_mode(
    data_ddm, monkeypatch, loglik_kind, backend, expected_compile_mode
):
    """Attached traces stay immutable and use the likelihood's compiler."""
    model = HSSM(data=data_ddm)
    model.loglik_kind = loglik_kind
    model.model_config.backend = backend
    traces = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"v": (("chain", "draw"), np.array([[0.5]]))})}
    )
    model._inference_obj = traces
    calls = []

    def fake_compute_log_likelihood(
        bambi_model, dt, data, inplace, *, compile_mode, random_seed
    ):
        """Record the compiler and seed forwarded by the public method."""
        calls.append((bambi_model, dt, data, inplace, compile_mode, random_seed))
        result = dt.copy(deep=True)
        result["log_likelihood"] = xr.Dataset(
            {"rt,response": (("chain", "draw"), np.array([[-1.0]]))}
        )
        return result

    monkeypatch.setattr(
        "hssm.base._compute_log_likelihood", fake_compute_log_likelihood
    )

    result = model.log_likelihood(
        inplace=False,
        keep_likelihood_params=True,
        random_seed=5,
    )

    assert len(calls) == 1
    assert calls[0][0] is model.model
    assert calls[0][1] is traces
    assert calls[0][2] is None
    assert calls[0][3] is False
    assert calls[0][4] == expected_compile_mode
    assert calls[0][5] == 5
    assert result is not traces
    assert isinstance(result, xr.DataTree)
    assert "log_likelihood" in result
    assert "log_likelihood" not in traces


def test_add_likelihood_parameters_requires_traces(data_ddm):
    """Likelihood parameters need supplied or previously attached traces."""
    model = HSSM(data=data_ddm)

    with pytest.raises(
        ValueError,
        match="No datatree provided and model not yet sampled!",
    ):
        model.add_likelihood_parameters_to_datatree()


def test_add_likelihood_parameters_accepts_explicit_datatree(data_ddm, monkeypatch):
    """An explicit DataTree is copied before likelihood parameters are added."""
    model = HSSM(data=data_ddm)
    traces = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"v": (("chain", "draw"), np.array([[0.5]]))})}
    )
    received = []

    def fake_predict(dt, kind, inplace):
        assert kind == "response_params"
        assert inplace is True
        received.append(dt)
        dt["posterior"] = dt["posterior"].ds.assign(
            v_mean=(("chain", "draw"), np.array([[0.5]]))
        )

    monkeypatch.setattr(model.model, "predict", fake_predict)

    result = model.add_likelihood_parameters_to_datatree(dt=traces, inplace=False)

    assert len(received) == 1
    assert received[0] is not traces
    assert result is received[0]
    assert isinstance(result, xr.DataTree)
    assert "v_mean" in result["posterior"].data_vars
    assert "v_mean" not in traces["posterior"].data_vars


# Setting any parameter to a fixed value should work:
@pytest.mark.slow
def test_model_creation_constant_parameter(data_ddm):
    """Allow any non-parent parameter to be fixed."""
    for param_name in ["v", "a", "z", "t"]:
        model = HSSM(data=data_ddm, **{param_name: 1.0})
        assert model._parent != param_name
        assert model.params[param_name].prior == 1.0


# Setting any single parameter to a regression should respect the default bounds:
@pytest.mark.slow
@pytest.mark.parametrize(
    "param_name, dist_name",
    [("v", "Normal"), ("a", "Gamma"), ("z", "Beta"), ("t", "Gamma")],
)
def test_model_creation_single_regression(data_ddm_reg, param_name, dist_name):
    """Use bounded default priors for one regression parameter."""
    model = HSSM(
        data=data_ddm_reg,
        include=[{"name": param_name, "formula": f"{param_name} ~ 1 + x"}],
    )
    assert model.params[param_name].prior["Intercept"].name == dist_name
    assert model.params[param_name].prior["x"].name == "Normal"


# Setting all parameters to fixed values should throw an error:
def test_model_creation_all_parameters_constant(data_ddm):
    """Reject models without any free parameters."""
    with pytest.raises(ValueError):
        HSSM(data=data_ddm, v=1.0, a=1.0, z=1.0, t=1.0)


# Prior settings
@pytest.mark.parametrize(
    ("setting_name", "preset"),
    [("prior_settings", "safe"), ("link_settings", "log_logit")],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        pytest.param("SAFE", id="wrong-case-safe"),
        pytest.param("LOG_LOGIT", id="wrong-case-log-logit"),
        pytest.param("banana", id="arbitrary-string"),
        pytest.param(False, id="false"),
        pytest.param(True, id="true"),
        pytest.param(0, id="zero"),
        pytest.param(1, id="one"),
        pytest.param(1.5, id="float"),
        pytest.param({}, id="mapping"),
        pytest.param([], id="sequence"),
        pytest.param((), id="tuple"),
        pytest.param(np.array(["safe"]), id="array"),
        pytest.param(_EqualitySpoof(), id="equality-spoof"),
        pytest.param(object(), id="object"),
    ],
)
def test_invalid_setting_presets_fail_before_model_preparation(
    cavanagh_test, setting_name, preset, invalid_value
):
    """Reject invalid presets before parameter or Bambi model construction."""
    with patch("hssm.base.Params.from_user_specs") as make_params:
        with pytest.raises(
            ValueError,
            match=rf"`{setting_name}` must be either '{preset}' or None",
        ):
            HSSM(
                data=cavanagh_test,
                p_outlier=0.0,
                process_initvals=False,
                **{setting_name: invalid_value},
            )

    make_params.assert_not_called()


def test_valid_prior_settings_preserve_regression_and_simple_prior_scope(
    cavanagh_test,
):
    """None delegates regression terms while simple HSSM defaults remain."""
    model_kwargs = {
        "data": cavanagh_test.iloc[:12],
        "include": [{"name": "v", "formula": "v ~ 1 + theta"}],
        "p_outlier": 0.0,
        "process_initvals": False,
        "initval_jitter": 0.0,
    }

    delegated_model = HSSM(**model_kwargs, prior_settings=None)
    safe_model = HSSM(**model_kwargs, prior_settings="safe")

    assert delegated_model.params["v"].prior is None
    assert delegated_model.model.parameters["v"].intercept_term.prior is not None
    assert isinstance(safe_model.params["v"].prior, dict)

    for name in ("a", "z", "t"):
        delegated_prior = delegated_model.params[name].prior
        safe_prior = safe_model.params[name].prior
        assert delegated_prior is not None
        assert safe_prior is not None
        assert delegated_prior == safe_prior


def test_valid_link_settings_preserve_links_precedence_and_repr(cavanagh_test):
    """Valid link presets retain assignment, explicit precedence, and repr behavior."""
    model_kwargs = {
        "data": cavanagh_test.iloc[:12],
        "include": [{"name": "a", "formula": "a ~ 1 + theta"}],
        "v": 0.0,
        "z": 0.5,
        "t": 0.2,
        "p_outlier": 0.0,
        "prior_settings": None,
        "process_initvals": False,
        "initval_jitter": 0.0,
    }

    identity_model = HSSM(**model_kwargs, link_settings=None)
    transformed_model = HSSM(**model_kwargs, link_settings="log_logit")
    explicit_model = HSSM(
        **(
            model_kwargs
            | {
                "include": [
                    {"name": "a", "formula": "a ~ 1 + theta", "link": "identity"}
                ]
            }
        ),
        link_settings="log_logit",
    )

    assert identity_model.params["a"].link == "identity"
    assert transformed_model.params["a"].link == "log"
    assert explicit_model.params["a"].link == "identity"
    assert "(ignored due to link function)" not in repr(identity_model)
    assert "(ignored due to link function)" in repr(transformed_model)


@pytest.mark.slow
def test_prior_settings_basic(cavanagh_test):
    """Apply requested prior-setting modes."""
    model_1 = HSSM(
        data=cavanagh_test,
        global_formula="y ~ 1 + (1|participant_id)",
        prior_settings=None,
    )

    assert model_1.params["v"].prior is None, (
        "Default prior doesn't yield Nonetype for 'v'!"
    )

    model_2 = HSSM(
        data=cavanagh_test,
        global_formula="y ~ 1 + (1|participant_id)",
        prior_settings="safe",
    )

    assert isinstance(model_2.params[model_2._parent].prior, dict), (
        "Prior assigned to parent is not a dict!"
    )


@pytest.mark.slow
def test_compile_logp(cavanagh_test):
    """Compile log probability at the model's initial point."""
    model_1 = HSSM(
        data=cavanagh_test,
        global_formula="y ~ 1 + (1|participant_id)",
        prior_settings=None,
    )

    out = model_1.compile_logp(model_1.initial_point(transformed=False))
    assert out is not None


@pytest.mark.slow
class TestFixedVectorParams:
    """Tests for passing np.ndarray as a fixed vector parameter."""

    def test_fixed_vector_non_parent(self, data_ddm):
        """A fixed vector for v (non-parent) should build successfully."""
        n_obs = len(data_ddm)
        v_fixed = np.random.uniform(0.3, 0.7, size=n_obs)
        model = HSSM(
            data=data_ddm,
            model="ddm",
            include=[{"name": "v", "prior": v_fixed}],
        )

        # v should not be parent; another param takes that role
        assert model.params.parent != "v"
        # v is fixed (scalar constant to Bambi, vector substituted in logp)
        assert model.params["v"].is_fixed
        assert model.params["v"].is_trialwise

    def test_fixed_vector_length_mismatch(self, data_ddm):
        """Vector length != n_obs should raise ValueError."""
        wrong_length = np.random.uniform(0.3, 0.7, size=len(data_ddm) + 5)
        with pytest.raises(ValueError, match="has length"):
            HSSM(
                data=data_ddm,
                model="ddm",
                include=[{"name": "v", "prior": wrong_length}],
            )

    def test_fixed_vector_bounds_validation(self, data_ddm):
        """Vector values outside bounds should raise ValueError."""
        n_obs = len(data_ddm)
        out_of_bounds = np.full(n_obs, 2.0)  # z bounds are (0, 1)
        with pytest.raises(ValueError):
            HSSM(
                data=data_ddm,
                model="ddm",
                include=[{"name": "z", "prior": out_of_bounds}],
            )

    def test_fixed_vector_sampling(self, data_ddm):
        """Sampling with a fixed vector should succeed and exclude it from posterior."""
        n_obs = len(data_ddm)
        v_fixed = np.random.uniform(0.3, 0.7, size=n_obs)
        model = HSSM(
            data=data_ddm,
            model="ddm",
            include=[{"name": "v", "prior": v_fixed}],
        )
        idata = model.sample(draws=10, chains=1, tune=10, progressbar=False)

        # v must not appear in the posterior (it's a constant, not sampled)
        assert "v" not in idata.posterior.data_vars
        # The other params must be present
        for param in ["a", "z", "t"]:
            assert param in idata.posterior.data_vars

    def test_fixed_vector_multiple_params(self, data_ddm):
        """Fixing multiple parameters to vectors should work."""
        n_obs = len(data_ddm)
        v_fixed = np.random.uniform(0.3, 0.7, size=n_obs)
        t_fixed = np.random.uniform(0.1, 0.4, size=n_obs)
        model = HSSM(
            data=data_ddm,
            model="ddm",
            include=[
                {"name": "v", "prior": v_fixed},
                {"name": "t", "prior": t_fixed},
            ],
        )
        idata = model.sample(draws=10, chains=1, tune=10, progressbar=False)

        # Both fixed params excluded from posterior
        assert "v" not in idata.posterior.data_vars
        assert "t" not in idata.posterior.data_vars
        # Remaining params present
        assert "a" in idata.posterior.data_vars
        assert "z" in idata.posterior.data_vars


def test_fixed_vector_with_distribution_loglik_raises(data_ddm):
    """A `pm.Distribution` class as `loglik` would use 0.0 for a fixed vector (#1453).

    HSSM uses such a class as given, so neither its logp nor its RV receives
    the vector in place of Bambi's scalar placeholder.
    """
    with pytest.raises(NotImplementedError, match="pm.Distribution"):
        HSSM(
            data=data_ddm,
            model="ddm",
            loglik=DDM,
            loglik_kind="analytical",
            t=np.full(len(data_ddm), 0.3),
        )


@pytest.mark.slow
def test_sample_do(data_ddm):
    """Return intervention samples and the intervened PyMC model."""
    model = HSSM(data=data_ddm)
    sample_do, do_model = model.sample_do(
        params={"v": 1.0}, draws=10, return_model=True
    )
    assert isinstance(do_model, pm.Model)
    assert sample_do is not None
    assert "v_mean" in sample_do.prior.data_vars
    assert set(sample_do.prior_predictive.dims) == {
        "chain",
        "draw",
        "__obs__",
        "rt,response_dim",
    }
    assert set(sample_do.prior_predictive.coords) == {
        "chain",
        "draw",
        "__obs__",
        "rt,response_dim",
    }
    assert np.unique(sample_do.prior["v_mean"].values) == [1.0]


def _do_data():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "rt": 1.0,
            "response": 1.0,
            "x": rng.uniform(0, 10, 200),
            "stim": rng.choice(["A", "B", "C"], 200),
        }
    )


@pytest.mark.parametrize("center_predictors", [True, False])
def test_sample_do_intercepts_on_original_scale(center_predictors):
    """Stated intercepts are simulated as stated, with or without centering."""
    data = _do_data()
    model = HSSM(
        data=data,
        model="ddm",
        p_outlier=0,
        center_predictors=center_predictors,
        include=[
            {"name": "v", "formula": "v ~ 1 + x + C(stim)"},
            {"name": "a", "formula": "a ~ 1 + x"},
        ],
    )
    params = {
        "v_Intercept": 0.3,
        "v_x": 0.1,
        "v_C(stim)": np.array([0.4, -0.1], dtype=pytensor.config.floatX),
        "a_Intercept": 1.0,
        "a_x": 0.05,
        "z": 0.5,
        "t": 0.3,
    }

    sim = model.sample_do(params=params, draws=1, random_seed=1)

    stim_effect = data["stim"].map({"A": 0.0, "B": 0.4, "C": -0.1})
    np.testing.assert_allclose(
        sim["prior"]["v"].values.ravel(), 0.3 + 0.1 * data["x"] + stim_effect, rtol=1e-5
    )
    np.testing.assert_allclose(
        sim["prior"]["a"].values.ravel(), 1.0 + 0.05 * data["x"], rtol=1e-5
    )
    assert params["v_Intercept"] == 0.3  # the caller's dict is not modified


def test_sample_do_warns_when_intercept_is_fixed_without_its_slopes(caplog):
    """A fixed intercept with an unfixed slope cannot be translated."""
    model = HSSM(
        data=_do_data(),
        model="ddm",
        p_outlier=0,
        include=[{"name": "v", "formula": "v ~ 1 + x"}],
    )

    model.sample_do(params={"v_Intercept": 0.0}, draws=1)

    assert "v_Intercept is fixed but ['v_x'] are not" in caplog.text


def test_sample_do_strict_lists_unfixed_variables(data_ddm):
    """strict=True refuses to draw unfixed free variables from their priors."""
    model = HSSM(data=data_ddm)

    with pytest.raises(ValueError, match=r"would be drawn from their priors: \['a'"):
        model.sample_do(params={"v": 1.0}, draws=1, strict=True)


@pytest.mark.parametrize(
    ("method_name", "expected_message"),
    [
        (
            "plot_trace",
            "HSSM.plot_trace has been deprecated. Please use az.plot_trace_dist from "
            "ArviZ directly. For example: "
            "`az.plot_trace_dist(model.traces, var_names=[...])`.",
        ),
        (
            "summary",
            "HSSM.summary has been deprecated. Please use az.summary from ArviZ "
            "directly. For example: `az.summary(model.traces, var_names=[...])`.",
        ),
    ],
)
def test_deprecated_inference_helpers_raise_documented_error(
    data_ddm, method_name, expected_message
):
    """Removed inference helpers direct users to their ArviZ replacements."""
    model = HSSM(data=data_ddm)

    with pytest.raises(NotImplementedError) as error:
        getattr(model, method_name)()

    assert str(error.value) == expected_message


@pytest.mark.parametrize(
    "config_backend, backend_arg, expected_backend",
    [
        (None, None, "numba"),
        ("jax", None, "jax"),
        ("pytensor", None, "c"),
        ("jax", "numba", "numba"),
        ("pytensor", "numba", "numba"),
        ("pytensor", "jax", "jax"),
    ],
)
def test_vi_passes_backend_to_pm_fit(
    data_ddm, monkeypatch, config_backend, backend_arg, expected_backend
):
    """The resolved backend is forwarded to `pm.fit`, with the jax shim active.

    The shim assertion guards against the `_vi_compat.static_shape_vi_params`
    gate being dropped or gated on the wrong variable (regression of the
    #1059/#1060 merge): whenever the *resolved* backend is "jax", the
    static-shape patch must be active at the moment `pm.fit` runs.
    """
    from pymc.variational import approximations

    model = HSSM(data=data_ddm, model="ddm")
    model.model_config.backend = config_backend

    captured = {}

    def fake_fit(*args, **kwargs):
        captured["backend"] = kwargs.get("backend")
        # The shim wraps create_shared_params with functools.wraps, so the
        # patched method carries __wrapped__ while the context is active.
        captured["shim_active"] = hasattr(
            approximations.MeanFieldGroup.create_shared_params, "__wrapped__"
        )
        captured["frozen"] = set(kwargs.get("more_replacements") or {})

    monkeypatch.setattr("hssm.base.pm.fit", fake_fit)
    # Skip post-processing since fake_fit returns no approximation object.
    monkeypatch.setattr(model, "_clean_posterior_group", lambda dt=None: None)

    # An explicit `more_replacements=None` is valid for pymc and must merge
    # cleanly with the jax freeze.
    model.vi(niter=1, draws=1, backend=backend_arg, more_replacements=None)

    assert captured["backend"] == expected_backend
    assert captured["shim_active"] == (expected_backend == "jax")
    # The patch is scoped: always reverted after vi() returns.
    assert not hasattr(
        approximations.MeanFieldGroup.create_shared_params, "__wrapped__"
    )
    # The jax backend also freezes the model's shared data and dim lengths
    # (#1328); the other backends trace them live.
    if expected_backend == "jax":
        assert model.pymc_model.dim_lengths["__obs__"] in captured["frozen"]
    else:
        assert captured["frozen"] == set()


def test_vi_idata_rejects_attached_approximation(data_ddm):
    """VI approximations must be sampled before they can be exposed as DataTrees."""
    model = HSSM(data=data_ddm)
    model._inference_obj_vi = Mock(spec=Approximation)

    with pytest.raises(ValueError, match="attached variational inference object"):
        _ = model.vi_idata


def test_clean_posterior_keeps_covariates_named_mean(data_ddm):
    """Only the parent's `_mean` alias is dropped, not any name containing `_mean`."""
    data = data_ddm.assign(rt_mean=np.linspace(-1, 1, len(data_ddm)))
    model = HSSM(data=data, include=[{"name": "v", "formula": "v ~ 1 + rt_mean"}])
    # bambi only emits `v_mean` for an all-simple model, so add it by hand.
    names = ["v_mean"] + [
        var_.name
        for var_ in model.pymc_model.free_RVs + model.pymc_model.deterministics
    ]
    assert "v_rt_mean" in names
    traces = xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                {name: (("chain", "draw"), np.zeros((1, 1))) for name in names}
            )
        }
    )

    model._clean_posterior_group(dt=traces)

    assert "v_rt_mean" in traces["posterior"].data_vars
    assert "v_mean" not in traces["posterior"].data_vars


def test_clean_predictive_datatree_requires_datatree(data_ddm):
    """Posterior cleanup rejects a missing trace object."""
    model = HSSM(data=data_ddm)

    with pytest.raises(
        ValueError,
        match=r"Please provide a DataTree \(traces\) object\.",
    ):
        model._clean_predictive_datatree(None)


def test_clean_predictive_datatree_renames_response_mean(data_ddm):
    """Posterior cleanup restores the model's response-parameter name."""
    model = HSSM(data=data_ddm)
    traces = xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                {
                    "rt,response_mean": (
                        ("chain", "draw"),
                        np.array([[0.5]]),
                    )
                }
            )
        }
    )

    result = model._clean_predictive_datatree(traces)

    assert result is traces
    assert model._parent in result["posterior"].data_vars
    assert "rt,response_mean" not in result["posterior"].data_vars
    np.testing.assert_array_equal(
        result["posterior"][model._parent].values,
        np.array([[0.5]]),
    )


def test_clean_predictive_datatree_renames_bambi_response_dim(data_ddm):
    """bambi's `rt_response_dim` becomes `rt,response_dim` in every group."""
    model = HSSM(data=data_ddm)
    values = (("__obs__", "rt_response_dim"), np.zeros((2, 2)))
    traces = xr.DataTree.from_dict(
        {
            "observed_data": xr.Dataset({"rt,response": values}),
            "posterior_predictive": xr.Dataset({"rt,response": values}),
        }
    )

    model._clean_predictive_datatree(traces)

    for group in ("observed_data", "posterior_predictive"):
        assert traces[group]["rt,response"].dims == ("__obs__", "rt,response_dim")


def test_is_choice_only_and_deadline(data_ddm):
    """Expose choice-only and deadline response metadata."""
    config_choice_only = {"response": ["response"]}

    model = HSSM(data=data_ddm, model="ddm", model_config=config_choice_only)
    assert model.model_config.is_choice_only
    assert model._obs_dim == 1
    assert model.response_c == "response"
    assert model.response_str == "response"

    data_deadline = data_ddm.copy()
    data_deadline["deadline"] = 0

    model_with_deadline = HSSM(
        data=data_deadline, model="ddm", model_config=config_choice_only, deadline=True
    )

    assert model_with_deadline.is_choice_only
    assert model_with_deadline.deadline
    assert model_with_deadline.response is not None
    assert len(model_with_deadline.response) == 2
    assert model_with_deadline.response_c == "c(response, deadline)"
    assert model_with_deadline.response_str == "response,deadline"
    assert model_with_deadline._obs_dim == 1


@pytest.mark.parametrize("mode", [None, "JAX"], ids=["default", "jax_linker"])
def test_jax_callable_non_trialwise_params_logp(data_ddm, mode):
    """A custom JAX likelihood must see non-trialwise params as scalars (#1092).

    ``v`` is the parent (trialwise); ``a``, ``z`` and ``t`` are fixed, so PyMC
    hands them to the Op as ``(1,)``-shaped tensors. Before #1092 those reached
    the single-trial callable un-squeezed, so each trial produced a ``(1,)``
    value and the vmapped result was ``(n_obs, 1)`` instead of ``(n_obs,)``.
    Nothing caught it: the default backend read the oversized buffer back as
    uninitialised memory, and the JAX linker broadcast it to ``(n_obs, n_obs)``
    -- both silently wrong. This pins the values against a NumPy reference on
    both linkers.
    """
    import jax.numpy as jnp

    a_fixed, z_fixed, t_fixed = 1.3, 0.5, 0.2

    def single_trial_logp(data, v, a, z, t):
        rt = data[0]
        mu = jnp.log(a) - jnp.log(v**2 + 0.25) + t + z
        log_rt = jnp.log(jnp.maximum(rt, 1e-6))
        return -log_rt - 0.5 * ((log_rt - mu) / 0.45) ** 2 - 0.8

    model = HSSM(
        data=data_ddm,
        model="ddm",
        loglik=single_trial_logp,
        loglik_kind="approx_differentiable",
        model_config={"backend": "jax"},
        p_outlier=0,
        a=a_fixed,
        z=z_fixed,
        t=t_fixed,
    )

    # bambi >= 0.20 keeps the observation count as shared data, which the JAX
    # linker cannot trace; freeze it the way PyMC's own JAX samplers do.
    pymc_model = freeze_dims_and_data(model.pymc_model)
    value_vars = list(pymc_model.value_vars)
    assert [v.name for v in value_vars] == ["v_interval__"], (
        "only the parent should be free; the rest are fixed constants"
    )

    # Evaluate at an arbitrary point in the unconstrained space, then map it
    # back through the model's own transform to build the reference.
    unconstrained_v = np.array(0.3, dtype=pytensor.config.floatX)
    rv = pymc_model.values_to_rvs[value_vars[0]]
    transform = pymc_model.rvs_to_transforms[rv]
    v = float(np.asarray(transform.backward(unconstrained_v, *rv.owner.inputs).eval()))

    rt = data_ddm["rt"].to_numpy()
    mu = np.log(a_fixed) - np.log(v**2 + 0.25) + t_fixed + z_fixed
    log_rt = np.log(np.maximum(rt, 1e-6))
    expected = -log_rt - 0.5 * ((log_rt - mu) / 0.45) ** 2 - 0.8
    # HSSM replaces the log-likelihood with LOGP_LB where rt <= t.
    expected = np.where(rt - t_fixed <= 1e-15, -66.1, expected)

    observed_logp = pymc_model.logp(sum=False)[-1]
    fn = pytensor.function(
        value_vars, observed_logp, mode=mode, on_unused_input="ignore"
    )
    actual = np.asarray(fn(unconstrained_v))

    assert actual.shape == (len(data_ddm),)
    # Loose rtol so the test is valid under either floatX; the pre-fix failures
    # it guards against are off by ~300 orders of magnitude or a whole axis.
    np.testing.assert_allclose(actual, expected, rtol=1e-4)


def test_ssms_registered_model_with_onnx(
    registered_ssms_model, fixture_path, no_hf_hub_download
):
    """A model registered in ssm-simulators needs only its name and a network.

    Its list_params, bounds and choices come from the registered ssms config,
    and the ONNX `loglik` picks the "jax" backend (#1467).
    """
    name = registered_ssms_model["name"]
    obs = hssm.simulate_data(
        model=name,
        theta=dict(v=0.5, a=1.5, z=0.5, t=0.3),
        size=100,
        random_state=1,
    )

    model = HSSM(
        data=obs,
        model=name,
        loglik=fixture_path / "ddm.onnx",
        loglik_kind="approx_differentiable",
        p_outlier=0,
    )

    assert model.model_config.list_params == ["v", "a", "z", "t"]
    assert model.model_config.backend == "jax"
    assert model.choices == (-1, 1)
    assert model.params["a"].bounds == (0.5, 2.0)
    assert np.isfinite(model.initial_point(transformed=False)["a"])


def test_deprecated_model_name_builds_the_current_model(
    data_angle, fixture_path, no_hf_hub_download
):
    """`model="angle_extended"` warns and builds the model `angle`."""
    with pytest.warns(FutureWarning, match="'angle_extended' is deprecated"):
        model = HSSM(
            data=data_angle,
            model="angle_extended",
            loglik=fixture_path / "angle.onnx",
        )

    assert model.model_name == "angle"
    assert model.params["v"].bounds == (-6.0, 6.0)
