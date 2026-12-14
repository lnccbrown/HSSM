"""Tests for HSSM utility helpers."""

import os
import subprocess
import sys
from types import SimpleNamespace

import bambi as bmb
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytest
import xarray as xr
from jax import config
from ssms.basic_simulators.simulator import simulator

import hssm
from hssm.utils import (
    _compute_likelihood_params,
    _compute_log_likelihood,
    _generate_random_indices,
    _make_dist_kwargs_and_coords,
    _random_sample,
    log_likelihood,
    set_floatX,
)

hssm.set_floatX("float32")


@pytest.mark.slow
def test_get_alias_dict():
    """Build aliases for default and regression parameterizations."""
    # Simulate some data:
    v_true, a_true, z_true, t_true = [0.5, 1.5, 0.5, 0.5]
    obs_ddm = simulator([v_true, a_true, z_true, t_true], model="ddm", n_samples=1000)
    obs_ddm = np.column_stack([obs_ddm["rts"][:, 0], obs_ddm["choices"][:, 0]])

    dataset = pd.DataFrame(obs_ddm, columns=["rt", "response"])
    dataset["x"] = dataset["rt"] * 0.1
    dataset["y"] = dataset["rt"] * 0.5
    dataset["group"] = np.random.randint(0, 10, len(dataset))

    alias_default = hssm.HSSM(data=dataset)._aliases
    alias_regression = hssm.HSSM(
        data=dataset,
        include=[
            {
                "name": "v",  # change to name
                "prior": {
                    "Intercept": {"name": "Uniform", "lower": -3.0, "upper": 3.0},
                    "x": {"name": "Uniform", "lower": -0.50, "upper": 0.50},
                    "y": {"name": "Uniform", "lower": -0.50, "upper": 0.50},
                },
                "formula": "v ~ (1|group) + x + y",
                "link": "identity",
            }
        ],
    )._aliases

    alias_regression_a = hssm.HSSM(
        data=dataset,
        include=[
            {
                "name": "a",  # change to name
                "prior": {
                    "Intercept": {
                        "name": "Uniform",
                        "lower": 0.0,
                        "upper": 1.0,
                        "initval": 0.5,
                    },
                    "x": {"name": "Uniform", "lower": -0.5, "upper": 0.5, "initval": 0},
                },
                "formula": "a ~ (1|group) + x",
            }
        ],
    )._aliases

    assert alias_default["c(rt, response)"] == "rt,response"
    assert alias_default["Intercept"] == "v"
    assert alias_default["v"] == "v_mean"
    assert "a" not in alias_default

    assert alias_regression["c(rt, response)"] == "rt,response"
    assert alias_regression["Intercept"] == "v_Intercept"
    assert alias_regression["x"] == "v_x"
    assert alias_regression["1|group"] == "v_1|group"

    assert alias_regression_a["c(rt, response)"] == "rt,response"
    assert alias_regression_a["Intercept"] == "a_Intercept"
    assert alias_regression_a["x"] == "a_x"
    assert alias_regression_a["1|group"] == "a_1|group"


def test_set_floatX(precision_env):
    """Synchronize floating-point precision across computational backends."""
    # Should raise error when wrong value is passed.
    with pytest.raises(ValueError):
        set_floatX("bad_value")

    floatX = pytensor.config.floatX
    try:
        set_floatX("float32")
        assert pytensor.config.floatX == "float32"
        assert not config.read("jax_enable_x64")

        set_floatX("float64")
        assert pytensor.config.floatX == "float64"
        assert config.read("jax_enable_x64")
    finally:
        set_floatX(floatX)


@pytest.fixture
def precision_env():
    """Restore the environment variables set_floatX writes for new processes."""
    names = ("PYTENSOR_FLAGS", "JAX_DEFAULT_MATMUL_PRECISION")
    saved = {name: os.environ.get(name) for name in names}
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def test_set_floatX_float32_disables_tf32(precision_env):
    """float32 means full float32 matmuls (no TF32), unless a precision was chosen."""
    floatX, precision = pytensor.config.floatX, config.jax_default_matmul_precision
    try:
        config.update("jax_default_matmul_precision", None)  # JAX's default
        set_floatX("float32")
        assert config.jax_default_matmul_precision == "highest"

        config.update("jax_default_matmul_precision", "tensorfloat32")
        set_floatX("float32")
        assert config.jax_default_matmul_precision == "tensorfloat32"
    finally:
        set_floatX(floatX)
        config.update("jax_default_matmul_precision", precision)


@pytest.mark.parametrize(
    "model, theta",
    [
        ("ddm", dict(v=0.5, a=1.5, z=0.5, t=0.3)),
        ("angle", dict(v=0.5, a=1.5, z=0.5, t=0.3, theta=0.2)),
        ("lba2", dict(A=0.5, b=1.5, v0=1.0, v1=1.0)),
    ],
)
def test_set_floatX_float32_graphs_are_float32(model, theta):
    """A model built after set_floatX("float32") has a float32 log density.

    HSSM is imported at the default float64, so a constant typed at import time
    would upcast the graph.
    """
    floatX = pytensor.config.floatX
    try:
        set_floatX("float32")
        data = hssm.simulate_data(model=model, theta=theta, size=20, random_state=1)
        for p_outlier in (None, 0.05):  # with and without the default lapse
            model_ = hssm.HSSM(data=data, model=model, p_outlier=p_outlier)
            assert model_.pymc_model.logp().dtype == "float32"
    finally:
        set_floatX(floatX)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_set_floatX_reaches_new_processes(precision_env, dtype):
    """A fresh interpreter (PyMC's chains under spawn/forkserver) gets the precision."""
    os.environ["PYTENSOR_FLAGS"] = "floatX=float64,mode=FAST_RUN"
    os.environ.pop("JAX_DEFAULT_MATMUL_PRECISION", None)
    floatX = pytensor.config.floatX
    try:
        set_floatX(dtype)
        assert "mode=FAST_RUN" in os.environ["PYTENSOR_FLAGS"]  # other flags kept
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                "import jax, pytensor, pytensor.link.jax.dispatch; "
                "print(pytensor.config.floatX, jax.config.read('jax_enable_x64'), "
                "jax.config.jax_default_matmul_precision)",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        expected = [
            dtype,
            str(dtype == "float64"),
            str(config.jax_default_matmul_precision),
        ]
        assert child.stdout.split() == expected
    finally:
        set_floatX(floatX)


@pytest.fixture
def minimal_log_likelihood_datatree(minimal_posterior_datatree):
    """Return a factory for compact log-likelihood DataTrees."""

    def _make(include_log_likelihood=False):
        traces = minimal_posterior_datatree(
            posterior_var="theta",
            posterior_values=np.array([[0.25, 0.75]]),
        )
        if include_log_likelihood:
            traces["log_likelihood"] = xr.Dataset(
                {
                    "rt,response": (
                        ("chain", "draw", "__obs__"),
                        np.full((1, 2, 1), -99.0),
                    )
                },
                coords={"chain": [0], "draw": [0, 1], "__obs__": [0]},
            )
        return traces

    return _make


def _log_likelihood_model(family):
    def predict(dt, kind, data, inplace, include_group_specific, random_seed):
        assert kind == "response_params"
        assert data is None
        assert inplace is True
        assert include_group_specific is True
        assert random_seed is None

    return SimpleNamespace(
        response_term=SimpleNamespace(label="rt,response", name="c(rt, response)"),
        family=family,
        predict=predict,
    )


def _fake_log_likelihood(family, **kwargs):
    """Return deterministic likelihood values for DataTree plumbing tests."""
    assert family is kwargs["model"].family
    assert kwargs["data"] is None
    assert isinstance(kwargs["posterior"], xr.Dataset)
    assert "theta" in kwargs["posterior"]
    assert kwargs["compile_mode"] is None
    return xr.DataArray(
        np.array([[[-1.0], [-2.0]]]),
        dims=("chain", "draw", "__obs__"),
        coords={"chain": [0], "draw": [0, 1], "__obs__": [0]},
    )


def test_compute_log_likelihood_returns_deep_copy(
    minimal_log_likelihood_datatree, monkeypatch
):
    """Non-in-place computation leaves the supplied posterior untouched."""
    model = _log_likelihood_model(family=object())
    traces = minimal_log_likelihood_datatree()
    monkeypatch.setattr("hssm.utils.log_likelihood", _fake_log_likelihood)

    result = _compute_log_likelihood(model, traces, data=None, inplace=False)

    assert result is not traces
    assert isinstance(result, xr.DataTree)
    assert "log_likelihood" in result
    assert "log_likelihood" not in traces
    result["posterior"]["theta"].values[0, 0] = 10.0
    assert traces["posterior"]["theta"].values[0, 0] == 0.25


def test_compute_log_likelihood_rejects_missing_family(
    minimal_log_likelihood_datatree,
):
    """Log-likelihood computation requires a configured model family."""
    model = _log_likelihood_model(family=None)
    traces = minimal_log_likelihood_datatree()

    with pytest.raises(
        ValueError,
        match="Model family is not defined. Cannot compute log-likelihood.",
    ):
        _compute_log_likelihood(model, traces, data=None)


def test_compute_log_likelihood_warns_and_replaces_existing_group(
    caplog, minimal_log_likelihood_datatree, monkeypatch
):
    """Recomputation replaces stale log-likelihood values in-place."""
    model = _log_likelihood_model(family=object())
    traces = minimal_log_likelihood_datatree(include_log_likelihood=True)
    monkeypatch.setattr("hssm.utils.log_likelihood", _fake_log_likelihood)

    result = _compute_log_likelihood(model, traces, data=None, inplace=True)

    assert result is traces
    np.testing.assert_array_equal(
        traces["log_likelihood"]["rt,response"].values,
        np.array([[[-1.0], [-2.0]]]),
    )
    assert "Replacing existing log_likelihood group in dt." in caplog.text


def test_compute_likelihood_params_in_sample_uses_posterior(
    minimal_log_likelihood_datatree,
):
    """In sample, the evaluated parameters land in the posterior group."""
    traces = minimal_log_likelihood_datatree()

    def predict(dt, kind, data, inplace, include_group_specific, random_seed):
        assert kind == "response_params"
        assert data is None
        assert inplace is True
        dt["posterior"] = dt["posterior"].ds.assign(
            v=(("chain", "draw", "__obs__"), np.full((1, 2, 3), 0.5)),
        )

    posterior = _compute_likelihood_params(SimpleNamespace(predict=predict), traces)

    assert isinstance(posterior, xr.Dataset)
    assert posterior["theta"].dims == ("chain", "draw")
    assert posterior["v"].dims == ("chain", "draw", "__obs__")
    assert "v" in traces["posterior"]


def test_compute_likelihood_params_out_of_sample_merges_predictions(
    minimal_log_likelihood_datatree,
):
    """Out of sample, bambi's `predictions` group is folded into the posterior."""
    traces = minimal_log_likelihood_datatree()
    # A stale in-sample evaluation (3 trials) must not survive alongside the
    # out-of-sample one (2 trials).
    traces["posterior"] = traces["posterior"].ds.assign(
        v=(("chain", "draw", "__obs__"), np.full((1, 2, 3), 0.5)),
    )
    new_data = pd.DataFrame({"x": [1.0, 2.0]})

    def predict(dt, kind, data, inplace, include_group_specific, random_seed):
        assert kind == "response_params"
        assert data is new_data
        assert inplace is True
        assert random_seed == 3
        dt["predictions"] = xr.Dataset(
            {"v": (("chain", "draw", "__obs__"), np.full((1, 2, 2), -1.0))},
            coords={"chain": [0], "draw": [0, 1], "__obs__": [0, 1]},
        )
        dt["predictions_constant_data"] = xr.Dataset({"x": ("__obs__", [1.0, 2.0])})

    posterior = _compute_likelihood_params(
        SimpleNamespace(predict=predict), traces, data=new_data, random_seed=3
    )

    assert posterior["theta"].dims == ("chain", "draw")
    assert posterior["v"].shape == (1, 2, 2)
    np.testing.assert_array_equal(posterior["v"].values, -1.0)
    # The intermediate groups do not leak into the returned trace.
    assert "predictions" not in traces
    assert "predictions_constant_data" not in traces


def test_make_dist_kwargs_and_coords_resolves_aliases_and_constants():
    """Likelihood parameters come from the posterior (by alias) or a fixed prior."""
    posterior = xr.Dataset(
        {
            "v_mean": (("chain", "draw", "__obs__"), np.zeros((1, 2, 3))),
            "a": (("chain", "draw"), np.ones((1, 2))),
        },
        coords={"chain": [0], "draw": [0, 1], "__obs__": [0, 1, 2]},
    )
    model = SimpleNamespace(
        parameters={
            "v": SimpleNamespace(label="v_mean"),
            "a": SimpleNamespace(label="a"),
            "z": SimpleNamespace(label="z", prior=0.5),
        }
    )
    family = SimpleNamespace(likelihood=SimpleNamespace(params=["v", "a", "z"]))

    kwargs, coords = _make_dist_kwargs_and_coords(family, model, posterior)

    assert set(kwargs) == {"v", "a", "z"}
    assert kwargs["v"].shape == (1, 2, 3)
    # Scalar draws and constants are broadcast to the trial-wise rank.
    assert kwargs["a"].shape == (1, 2, 1)
    assert kwargs["z"].shape == (1, 1, 1)
    assert kwargs["z"].item() == 0.5
    assert list(coords) == ["chain", "draw", "__obs__"]
    assert len(coords["__obs__"]) == 3


def test_make_dist_kwargs_and_coords_rejects_missing_parameter():
    """A parameter that is neither sampled nor fixed is an internal error."""
    posterior = xr.Dataset(coords={"chain": [0], "draw": [0]})
    model = SimpleNamespace(parameters={"v": SimpleNamespace(label="v")})
    family = SimpleNamespace(likelihood=SimpleNamespace(params=["v"]))

    with pytest.raises(ValueError, match="'v' \\('v'\\) was not found"):
        _make_dist_kwargs_and_coords(family, model, posterior)


@pytest.mark.parametrize(
    "response",
    [
        "constrained(y, lb=-2.0, ub=2.0)",
        "truncated(y, lb=-2.0, ub=2.0)",
        "censored(y, status)",
    ],
)
def test_log_likelihood_refuses_multi_column_bambi_responses(response):
    """HSSM never builds these Bambi responses, so `log_likelihood` refuses them."""
    df = pd.DataFrame({"y": [0.1, -0.4, 0.8], "status": ["none", "left", "right"]})
    model = bmb.Model(f"{response} ~ 1", df, family="gaussian")

    with pytest.raises(NotImplementedError, match="constrained"):
        log_likelihood(model.family, model, xr.Dataset())


def test_log_likelihood_passes_jax_mode_to_pymc_compile(monkeypatch):
    """Post-sampling likelihoods honor the requested JAX compiler."""
    compile_calls = []

    def fake_compile(inputs, outputs, **kwargs):
        """Capture the compiler mode passed to PyMC."""
        compile_calls.append((inputs, outputs, kwargs))
        return lambda **values: np.full(2, -1.0)

    family = SimpleNamespace(
        likelihood=SimpleNamespace(dist=pm.Normal, name="Normal"),
    )
    monkeypatch.setattr(
        "hssm.utils._make_dist_kwargs_and_coords",
        lambda family, model, posterior, **kwargs: (
            {
                "mu": np.zeros((1, 1, 2)),
                "sigma": np.ones((1, 1, 2)),
            },
            {
                "chain": pd.Index([0]),
                "draw": pd.Index([0]),
                "__obs__": pd.Index([0, 1]),
            },
        ),
    )
    model = SimpleNamespace(
        response_term=SimpleNamespace(data=np.array([0.0, 1.0]), is_constrained=False),
        family=family,
    )
    monkeypatch.setattr("hssm.utils.pm.compile", fake_compile)

    result = log_likelihood(
        family,
        model,
        posterior=xr.DataArray(),
        compile_mode="JAX",
    )

    assert result.shape == (1, 1, 2)
    assert len(compile_calls) == 1
    assert compile_calls[0][2]["mode"] == "JAX"


def test_log_likelihood_indexes_draws_by_position(monkeypatch):
    """Chain and draw coordinates need not start at 0 or be contiguous.

    A posterior with burn-in dropped or thinned keeps its original coordinate
    values (here chains 2, 3 and draws 10, 20, 30), so each draw must be read and
    written by position, not by its coordinate value.
    """
    y = np.array([0.5, -1.0])
    mu = np.arange(6.0).reshape(2, 3, 1) * np.ones((1, 1, 2))
    family = SimpleNamespace(
        likelihood=SimpleNamespace(dist=pm.Normal, name="Normal"),
    )
    monkeypatch.setattr(
        "hssm.utils._make_dist_kwargs_and_coords",
        lambda family, model, posterior, **kwargs: (
            {"mu": mu, "sigma": np.ones((1, 1, 2))},
            {
                "chain": pd.Index([2, 3]),
                "draw": pd.Index([10, 20, 30]),
                "__obs__": pd.Index([0, 1]),
            },
        ),
    )
    model = SimpleNamespace(
        response_term=SimpleNamespace(data=y, is_constrained=False),
        family=family,
    )

    result = log_likelihood(family, model, posterior=xr.DataArray())

    expected = -0.5 * np.log(2 * np.pi) - 0.5 * (y - mu) ** 2
    np.testing.assert_allclose(result.values, expected)
    assert result.coords["draw"].values.tolist() == [10, 20, 30]


@pytest.mark.parametrize(
    ["n_samples", "n_draws", "expected"],
    [
        (0, 100, "error"),
        (1, 100, 1),
        (100, 100, 100),
        (101, 100, None),
        (1.0, 100, 100),
        (0.0, 100, "error"),
        (0.5, 100, 50),
        (2.0, 100, "error"),
        (None, 100, None),
        (0.5, 0, "error"),
    ],
)
def test__generate_random_indice(caplog, n_samples, n_draws, expected):
    """Test _generate_random_indices."""
    if expected == "error":
        with pytest.raises(ValueError):
            indices = _generate_random_indices(n_samples, n_draws)
    else:
        indices = _generate_random_indices(n_samples, n_draws)
        if expected is None:
            assert indices is None
        else:
            assert indices.dtype == np.int64
            assert len(indices) == expected
            assert np.all(indices < n_draws)
            assert np.all(indices >= 0)
            if n_samples > n_draws:
                assert "n_samples > n_draws" in caplog.text


def test__generate_random_indices_rng():
    """A seeded rng makes the selection reproducible; None stays legacy."""
    a = _generate_random_indices(10, 100, rng=np.random.default_rng(42))
    b = _generate_random_indices(10, 100, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)
    # the legacy global-RNG path still works and honors the same contract
    c = _generate_random_indices(10, 100)
    assert len(c) == 10 and np.all(c < 100)


def assertions(caplog, obj, n_samples, expected):
    """Assert random-sampling behavior for one xarray object."""
    if expected == "error":
        with pytest.raises(ValueError):
            sampled_obj = _random_sample(obj, n_samples=n_samples)
    else:
        sampled_obj = _random_sample(obj, n_samples=n_samples)
        assert sampled_obj.draw.size == expected
        assert sampled_obj.chain.size == 2
        assert type(sampled_obj) is type(obj)
        if n_samples and n_samples > obj.draw.size:
            assert "n_samples > n_draws" in caplog.text


@pytest.mark.parametrize(
    ["n_samples", "expected"],
    [
        (0, "error"),
        (1, 1),
        (100, 100),
        (201, 200),
        (0.0, "error"),
        (0.5, 100),
        (1.0, 200),
        (2.0, "error"),
        (None, 200),
    ],
)
def test__random_sample(
    caplog,
    cav_dt,
    n_samples,
    expected,
):
    """Subsample posterior groups for supported sample specifications."""
    posterior = cav_dt["posterior"]
    posterior_predictive = cav_dt["posterior_predictive"]

    assertions(caplog, posterior, n_samples, expected)
    assertions(caplog, posterior_predictive, n_samples, expected)


def test_check_data_for_rl():
    """Validate and sort reinforcement-learning trial data."""
    # Valid DataFrame
    data_valid = pd.DataFrame(
        {
            "participant_id": [2, 2, 1, 1],
            "trial_id": [1, 2, 1, 2],
            "value": [10, 20, 30, 40],
        }
    )
    sorted_data, n_participants, n_trials = hssm.utils.check_data_for_rl(data_valid)
    # Check sorting
    assert list(sorted_data["participant_id"]) == [1, 1, 2, 2]
    assert list(sorted_data["trial_id"]) == [1, 2, 1, 2]
    assert n_participants == 2
    assert n_trials == 2

    # Missing participant_id column
    data_missing_participant = pd.DataFrame(
        {
            "trial_id": [1, 2, 1, 2],
            "value": [10, 20, 30, 40],
        }
    )
    with pytest.raises(ValueError, match="participant_id"):
        hssm.utils.check_data_for_rl(data_missing_participant)

    # Missing trial_id column
    data_missing_trial = pd.DataFrame(
        {
            "participant_id": [1, 1, 2, 2],
            "value": [10, 20, 30, 40],
        }
    )
    with pytest.raises(ValueError, match="trial_id"):
        hssm.utils.check_data_for_rl(data_missing_trial)

    # Unequal number of trials per participant
    data_unequal_trials = pd.DataFrame(
        {
            "participant_id": [1, 1, 2],
            "trial_id": [1, 2, 1],
            "value": [10, 20, 30],
        }
    )
    with pytest.raises(ValueError, match="same number of trials"):
        hssm.utils.check_data_for_rl(data_unequal_trials)

    # Custom column names
    data_custom_cols = pd.DataFrame(
        {
            "subj": [1, 1, 2, 2],
            "trial": [1, 2, 1, 2],
            "value": [10, 20, 30, 40],
        }
    )
    sorted_data, n_participants, n_trials = hssm.utils.check_data_for_rl(
        data_custom_cols, participant_id_col="subj", trial_id_col="trial"
    )
    assert list(sorted_data["subj"]) == [1, 1, 2, 2]
    assert list(sorted_data["trial"]) == [1, 2, 1, 2]
    assert n_participants == 2
    assert n_trials == 2


def test_predictive_idata_to_dataframe(data_ddm):
    """Convert prior-predictive draws to a tidy DataFrame."""
    model = hssm.HSSM(data=data_ddm)
    sample_do = model.sample_do(params={"v": 1.0}, draws=10)
    assert isinstance(sample_do, xr.DataTree)
    df = hssm.utils.predictive_dt_to_dataframe(
        sample_do, predictive_group="prior_predictive"
    )
    assert df is not None
    assert df.shape == (10 * data_ddm.shape[0], 5)
    assert set(df.columns) == {"chain", "draw", "rt", "response", "__obs__"}


def test_response_evaluate_new_data():
    """Evaluate the response term on unseen data.

    Regression test for the bambi 0.20 upgrade: `bambi.utils` no longer exports
    `response_evaluate_new_data`, so HSSM carries its own equivalent.
    """
    import bambi as bmb

    from hssm.utils import _response_evaluate_new_data

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"y": rng.normal(size=50), "x": rng.normal(size=50)})
    model = bmb.Model("y ~ x", df)

    new_data = pd.DataFrame({"y": rng.normal(size=7), "x": rng.normal(size=7)})
    evaluated = _response_evaluate_new_data(model, new_data)

    assert np.allclose(np.squeeze(evaluated), new_data["y"].to_numpy())


def test_response_term_label_tracks_alias():
    """The response term's `label` is the alias when set, the name otherwise.

    Regression test for the bambi 0.20 upgrade: this replaces the removed
    `bambi.utils.get_aliased_name` helper.
    """
    import bambi as bmb

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"y": rng.normal(size=50), "x": rng.normal(size=50)})
    model = bmb.Model("y ~ x", df)

    assert model.response_term.label == "y"

    model.set_alias({"y": "aliased_y"})
    assert model.response_term.label == "aliased_y"


def test_predictive_dataframe_ignores_dimensions_of_other_variables():
    """One scalar response per trial must remain one row per trial."""
    group = xr.Dataset(
        {
            "response": (("chain", "draw", "__obs__"), [[[0, 1, 0]]]),
            "unrelated": ("other_dim", [10, 20]),
        }
    )
    dt = xr.DataTree.from_dict({"prior_predictive": group})

    frame = hssm.utils.predictive_dt_to_dataframe(
        dt, predictive_group="prior_predictive", response_str="response"
    )

    assert list(frame.columns) == ["chain", "draw", "__obs__", "response"]
    assert frame["__obs__"].tolist() == [0, 1, 2]
    assert frame["response"].tolist() == [0, 1, 0]
