"""Tests for HSSM posterior-predictive sampling."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import hssm
from tests.trace_fixtures import build_cav_reg_model

hssm.set_floatX("float32")

# Full-posterior cases run on a thinned copy of the cavanagh fixture: predicting
# over every draw dominated this file's runtime, and the assertions only check
# draw counts. 20 draws still gives safe_mode two chunks of 10.
THIN_DRAWS = 20

PARAMETER_NAMES = "fixture,draws,safe_mode,inplace"
PARAMETER_GRID = [
    ("cav_dt", 1, False, False),
    ("cav_dt", 1, True, False),
    # ("cav_dt_thin", None, False, False), # slow test...
    ("cav_dt_thin", None, True, False),
    # ("cav_dt", 50, False, False),
    ("cav_dt", 50, True, False),
    # ("cav_dt_thin", np.arange(THIN_DRAWS), False, False), # very slow to test
    ("cav_dt_thin", np.arange(THIN_DRAWS), True, False),
    ("cav_dt", 1, False, True),
    ("cav_dt", 1, True, True),
    # ("cav_dt_thin", None, False, True), # very slow to test
    ("cav_dt_thin", None, True, True),
    ("cav_dt", 50, False, True),
    ("cav_dt", 50, True, True),
    ("cav_dt", np.arange(50), False, True),
    ("cav_dt_thin", np.arange(THIN_DRAWS), True, True),
    ("cav_dt", [1, 2, 3, 4, 5], False, False),
    ("cav_dt", [1, 2, 3, 4, 5], True, False),
    ("cav_dt", [1, 2, 3, 4, 5], False, True),
    ("cav_dt", [1, 2, 3, 4, 5], True, True),
]


@pytest.fixture
def cav_dt_thin(cav_dt):
    """Return the Cavanagh idata thinned to its first ``THIN_DRAWS`` draws."""
    return cav_dt.isel(
        draw=slice(0, THIN_DRAWS),  # Take only the first THIN_DRAWS draws
        missing_dims="ignore",  # Ignore any dimensions that are missing in the selection
    )


@pytest.mark.slow
@pytest.mark.parametrize(PARAMETER_NAMES, PARAMETER_GRID)
def test_sample_posterior_predictive(
    request, cavanagh_test, fixture, draws, safe_mode, inplace
):
    """Test sample_posterior_predictive method."""
    model = build_cav_reg_model(cavanagh_test)
    cav_dt = request.getfixturevalue(fixture)
    if "posterior_predictive" in cav_dt:
        del cav_dt["posterior_predictive"]
    cav_dt_copy = cav_dt.copy()

    posterior_predictive = model.sample_posterior_predictive(
        dt=cav_dt_copy, draws=draws, safe_mode=safe_mode, inplace=inplace
    )

    if draws is None:
        size = cav_dt.posterior.draw.size
    elif isinstance(draws, int):
        size = draws
    elif isinstance(draws, np.ndarray):
        size = draws.size
    elif isinstance(draws, list):
        size = len(draws)
    else:
        raise ValueError("draws must be int, None, np.ndarray, or list")

    try:
        if inplace:
            assert "posterior_predictive" in cav_dt_copy
            assert cav_dt_copy.posterior_predictive.draw.size == size
        else:
            assert posterior_predictive is not None
            assert "posterior_predictive" not in cav_dt_copy
            assert posterior_predictive.posterior_predictive.draw.size == size
    except AssertionError:
        raise


@pytest.mark.parametrize("safe_mode", [True, False])
def test_sample_posterior_predictive_random_seed(cav_dt, cavanagh_test, safe_mode):
    """The same random_seed gives the same draws; another seed does not."""
    model = hssm.HSSM(
        data=cavanagh_test,
        include=[{"name": "v", "formula": "v ~ theta + (1|participant_id)"}],
    )
    if "posterior_predictive" in cav_dt:
        del cav_dt["posterior_predictive"]

    def simulate(seed):
        # 12 draws make two chunks in safe mode
        result = model.sample_posterior_predictive(
            dt=cav_dt.copy(),
            draws=12,
            safe_mode=safe_mode,
            inplace=False,
            random_seed=seed,
        )
        return result["posterior_predictive"]["rt,response"].values

    np.testing.assert_array_equal(simulate(1), simulate(1))
    assert not np.array_equal(simulate(1), simulate(2))


def test_sample_posterior_predictive_uses_attached_traces_for_response_params(
    data_ddm, minimal_posterior_datatree, monkeypatch
):
    """Response-parameter prediction delegates with attached traces by default."""
    model = hssm.HSSM(data=data_ddm)
    traces = minimal_posterior_datatree()
    expected = traces.copy(deep=True)
    model._inference_obj = traces
    calls = []

    def fake_predict(dt, kind, data, inplace, include_group_specific):
        calls.append((dt, kind, data, inplace, include_group_specific))
        return expected

    monkeypatch.setattr(model.model, "predict", fake_predict)
    # the fake posterior only carries `v`; this test is about delegation
    monkeypatch.setattr(model, "_check_posterior_has_free_rvs", lambda dt: None)

    result = model.sample_posterior_predictive(
        kind="response_params",
        inplace=False,
        include_group_specific=False,
    )

    assert result is expected
    assert len(calls) == 1
    assert calls[0][0] is traces
    assert calls[0][1:] == ("response_params", None, False, False)


def test_sample_posterior_predictive_replaces_existing_group_inplace(
    caplog, data_ddm, minimal_posterior_datatree, monkeypatch
):
    """An explicit in-place prediction removes stale draws before replacement."""
    model = hssm.HSSM(data=data_ddm)
    traces = minimal_posterior_datatree(include_posterior_predictive=True)
    replacement = xr.Dataset(
        {"prediction": (("chain", "draw"), np.array([[1.0, 2.0]]))},
        coords={"chain": [0], "draw": [0, 1]},
    )
    calls = []

    def fake_predict(dt, kind, data, inplace, include_group_specific):
        calls.append((dt, kind, data, inplace, include_group_specific))
        assert "posterior_predictive" not in dt
        dt["posterior_predictive"] = replacement

    monkeypatch.setattr(model.model, "predict", fake_predict)
    # the fake posterior only carries `v`; this test is about delegation
    monkeypatch.setattr(model, "_check_posterior_has_free_rvs", lambda dt: None)

    result = model.sample_posterior_predictive(
        dt=traces,
        kind="response_params",
        inplace=True,
    )

    assert result is None
    assert len(calls) == 1
    assert calls[0][0] is traces
    assert calls[0][1:] == ("response_params", None, True, True)
    np.testing.assert_array_equal(
        traces["posterior_predictive"]["prediction"].values,
        np.array([[1.0, 2.0]]),
    )
    assert "pre-existing posterior_predictive group deleted" in caplog.text


@pytest.fixture(scope="module")
def fitted_ddm_reg(data_ddm_reg):
    """Return a regression DDM together with a short trace it was fitted on."""
    model = hssm.HSSM(data=data_ddm_reg, include=[{"name": "v", "formula": "v ~ x"}])
    dt = model.sample(draws=10, tune=10, chains=1, cores=1, progressbar=False)
    return model, dt


@pytest.fixture
def ddm_reg_dt(fitted_ddm_reg):
    """Return a fresh copy of the fitted trace without a predictive group."""
    _, dt = fitted_ddm_reg
    dt = dt.copy()
    if "posterior_predictive" in dt:
        del dt["posterior_predictive"]
    return dt


N_NEW_OBS = 40


@pytest.mark.slow
@pytest.mark.parametrize("safe_mode", [True, False])
@pytest.mark.parametrize("inplace", [True, False])
def test_out_of_sample_prediction_lands_in_posterior_predictive(
    fitted_ddm_reg, ddm_reg_dt, data_ddm_reg, safe_mode, inplace
):
    """Out-of-sample draws are exposed as ``posterior_predictive``, not ``predictions``.

    bambi 0.20 routes ``Model.predict(data=...)`` to a ``predictions`` group (and
    ``predictions_constant_data``). HSSM keeps its documented contract: the response
    draws live in ``posterior_predictive`` with one ``__obs__`` per row of ``data``.
    """
    model, _ = fitted_ddm_reg
    new_data = data_ddm_reg.iloc[:N_NEW_OBS].reset_index(drop=True)
    posterior_vars = set(ddm_reg_dt["posterior"].to_dataset().data_vars)

    result = model.sample_posterior_predictive(
        dt=ddm_reg_dt, data=new_data, draws=5, safe_mode=safe_mode, inplace=inplace
    )

    if inplace:
        assert result is None
        out = ddm_reg_dt
    else:
        assert result is not None
        assert "posterior_predictive" not in ddm_reg_dt
        out = result

    assert "predictions" not in out
    assert "predictions_constant_data" not in out
    pps = out["posterior_predictive"].to_dataset()
    assert list(pps.data_vars) == ["rt,response"]
    assert pps.sizes["__obs__"] == N_NEW_OBS
    assert pps.sizes["draw"] == 5
    # the posterior is left untouched: no trial-wise variables sized to `data`
    assert set(out["posterior"].to_dataset().data_vars) == posterior_vars
    assert out["posterior"].to_dataset().sizes["draw"] == 10


@pytest.mark.slow
def test_out_of_sample_prediction_replaces_stale_predictions_groups(
    fitted_ddm_reg, ddm_reg_dt, data_ddm_reg
):
    """Left-over bambi ``predictions*`` groups on ``dt`` do not survive a new call."""
    model, _ = fitted_ddm_reg
    new_data = data_ddm_reg.iloc[:N_NEW_OBS].reset_index(drop=True)
    stale = xr.Dataset({"stale": (("chain", "draw"), np.zeros((1, 1)))})
    ddm_reg_dt["predictions"] = stale
    ddm_reg_dt["predictions_constant_data"] = stale

    model.sample_posterior_predictive(
        dt=ddm_reg_dt, data=new_data, draws=2, safe_mode=False, inplace=True
    )

    assert "predictions" not in ddm_reg_dt
    assert "predictions_constant_data" not in ddm_reg_dt
    pps = ddm_reg_dt["posterior_predictive"].to_dataset()
    assert pps.sizes["__obs__"] == N_NEW_OBS


@pytest.mark.slow
def test_in_sample_prediction_matches_out_of_sample_layout(
    fitted_ddm_reg, ddm_reg_dt, data_ddm_reg
):
    """In- and out-of-sample results share the same group and variable layout."""
    model, _ = fitted_ddm_reg
    in_sample = model.sample_posterior_predictive(
        dt=ddm_reg_dt, draws=2, safe_mode=False, inplace=False
    )
    out_of_sample = model.sample_posterior_predictive(
        dt=ddm_reg_dt, data=data_ddm_reg, draws=2, safe_mode=False, inplace=False
    )

    a = in_sample["posterior_predictive"].to_dataset()
    b = out_of_sample["posterior_predictive"].to_dataset()
    assert list(a.data_vars) == list(b.data_vars)
    assert a["rt,response"].dims == b["rt,response"].dims
    assert a.sizes == b.sizes
    # HSSM's response dim is the same in every group (bambi calls it `rt_dim`)
    assert a["rt,response"].dims[-1] == "rt,response_dim"
    assert ddm_reg_dt["observed_data"]["rt,response"].dims[-1] == "rt,response_dim"


@pytest.mark.slow
@pytest.mark.parametrize("safe_mode", [True, False])
def test_in_sample_prediction_ignores_stale_predictions_group(
    fitted_ddm_reg, ddm_reg_dt, safe_mode
):
    """A stale bambi ``predictions`` group without the response is not mistaken for draws.

    A prior out-of-sample ``kind="response_params"`` call leaves a ``predictions``
    group holding only likelihood parameters. A following in-sample
    ``kind="response"`` call writes to ``posterior_predictive`` and must not try to
    read the response from the stale group.
    """
    model, _ = fitted_ddm_reg
    stale = xr.Dataset({"v": (("chain", "draw", "__obs__"), np.zeros((1, 1, 3)))})
    ddm_reg_dt["predictions"] = stale
    ddm_reg_dt["predictions_constant_data"] = stale

    out = model.sample_posterior_predictive(
        dt=ddm_reg_dt, draws=2, safe_mode=safe_mode, inplace=False
    )

    assert "predictions" not in out
    assert "predictions_constant_data" not in out
    pps = out["posterior_predictive"].to_dataset()
    assert list(pps.data_vars) == ["rt,response"]
    assert pps.sizes["draw"] == 2


@pytest.mark.parametrize("data", [None, "cavanagh_test"])
def test_sample_posterior_predictive_rejects_trace_missing_free_rv(
    cav_dt, cavanagh_test, data
):
    """A trace lacking a free RV fails loudly instead of resampling it from its prior.

    Out of sample, ``pm.sample_posterior_predictive`` would otherwise draw the
    missing RV from its prior and pass the result off as posterior predictions.
    """
    model = build_cav_reg_model(cavanagh_test)
    cav_dt["posterior"] = (
        cav_dt["posterior"].to_dataset().drop_vars("v_Intercept_centered")
    )

    with pytest.raises(ValueError, match=r"\['v_Intercept_centered'\]"):
        model.sample_posterior_predictive(
            dt=cav_dt, data=cavanagh_test if data else None, draws=1
        )


def test_free_rv_check_allows_omitted_offsets(cav_dt, cavanagh_test):
    """`omit_offsets=True` traces pass: bambi rebuilds `*_offset` from the term."""
    model = build_cav_reg_model(cavanagh_test)
    cav_dt["posterior"] = (
        cav_dt["posterior"].to_dataset().drop_vars("v_1|participant_id_offset")
    )

    model._check_posterior_has_free_rvs(cav_dt)


@pytest.mark.parametrize("model", ["ddm", "softmax_inv_temperature_2"])
def test_posterior_predictive_with_p_outlier_regression(model):
    """A trial-wise ``p_outlier`` alone still gives one draw per trial.

    A regression on any other parameter hides a missing broadcast (#1416), so
    every other parameter stays intercept-only.
    """
    rng = np.random.default_rng(0)
    if model == "ddm":
        theta = {"v": 0.5, "a": 1.5, "z": 0.5, "t": 0.3}
        data = hssm.simulate_data(model="ddm", theta=theta, size=100, random_state=1)
    else:
        data = pd.DataFrame({"response": rng.choice([-1, 1], size=100)})
    hssm_model = hssm.HSSM(
        data=data.assign(x=rng.normal(size=100)),
        model=model,
        p_outlier={"formula": "p_outlier ~ 1 + x", "link": "logit"},
    )
    hssm_model.sample(draws=10, tune=10, chains=1, cores=1, progressbar=False)

    hssm_model.sample_posterior_predictive(draws=5)

    assert hssm_model.traces["posterior_predictive"].sizes["__obs__"] == 100


# Non-decision time fixed to a vector: 0.2 on even rows, 1.5 on odd rows.
FIXED_T = np.where(np.arange(40) % 2 == 0, 0.2, 1.5)


def _fixed_t_model():
    """Return a DDM whose ``t`` is fixed to ``FIXED_T``, without a lapse."""
    n_obs = FIXED_T.size
    theta = {
        "v": np.full(n_obs, 0.5),
        "a": np.full(n_obs, 1.0),
        "z": np.full(n_obs, 0.5),
        "t": FIXED_T,
    }
    data = hssm.simulate_data(model="ddm", theta=theta, size=1, random_state=0)
    return hssm.HSSM(data=data, model="ddm", t=FIXED_T, p_outlier=None)


@pytest.mark.parametrize("predictive", ["posterior", "prior"])
def test_predictive_simulates_fixed_vector_params(predictive):
    """Predictive draws use each row's value of a fixed-vector parameter (#1453).

    A DDM response time is ``t`` plus a positive decision time, so every
    simulated rt exceeds its own row's ``t``. The simulator used to receive
    Bambi's ``0.0`` placeholder for ``t``, so rows with ``t = 1.5`` were
    simulated with response times below 1.5.
    """
    model = _fixed_t_model()
    if predictive == "posterior":
        model.sample(
            draws=10, tune=10, chains=1, cores=1, random_seed=0, progressbar=False
        )
        # The plotting functions pass the model's own data.
        all_sims = [
            model.sample_posterior_predictive(draws=5, inplace=False, data=data)[
                "posterior_predictive"
            ]["rt,response"].values
            for data in (None, model.data)
        ]
    else:
        dt = model.sample_prior_predictive(draws=5, random_seed=0)
        all_sims = [dt["prior_predictive"]["rt,response"].values]

    for sims in all_sims:
        assert sims.shape[-2:] == (FIXED_T.size, 2)
        assert np.all(sims[..., 0] > FIXED_T)


def test_posterior_predictive_rejects_new_data_with_fixed_vector_params(
    minimal_posterior_datatree,
):
    """New rows have no value of a fixed vector, so simulating them raises."""
    model = _fixed_t_model()

    with pytest.raises(ValueError, match="fixed to a vector"):
        model.sample_posterior_predictive(
            dt=minimal_posterior_datatree(), data=model.data.iloc[:10]
        )


def _fixed_t_posterior():
    """Two posterior draws of the free parameters of ``_fixed_t_model``."""
    values = {"v": [0.4, 0.6], "a": [1.0, 1.2], "z": [0.5, 0.5]}
    posterior = xr.Dataset(
        {
            name: (("chain", "draw"), np.array([draws]))
            for name, draws in values.items()
        },
        coords={"chain": [0], "draw": [0, 1]},
    )
    return xr.DataTree.from_dict({"posterior": posterior})


def test_posterior_predictive_accepts_model_rows_with_fixed_vector_params():
    """The model's rows are accepted whatever the index, dtypes or extra columns."""
    model = _fixed_t_model()
    data = model.data.copy()
    data.index = data.index + 100
    data["response"] = data["response"].astype("float32")
    data["extra"] = 1.0

    dt = model.sample_posterior_predictive(
        dt=_fixed_t_posterior(), data=data, inplace=False
    )
    sims = dt["posterior_predictive"]["rt,response"].values
    assert sims.shape[-2:] == (FIXED_T.size, 2)
    assert np.all(sims[..., 0] > FIXED_T)


def test_posterior_predictive_rejects_reordered_rows_with_fixed_vector_params(
    minimal_posterior_datatree,
):
    """The model's rows in another order would pair rows with other rows' values."""
    model = _fixed_t_model()

    with pytest.raises(ValueError, match="in the order of `model.data`"):
        model.sample_posterior_predictive(
            dt=minimal_posterior_datatree(), data=model.data.iloc[::-1]
        )


def test_predict_rejects_new_data_with_fixed_vector_params():
    """`predict` applies the same check as `sample_posterior_predictive` (#1453).

    In an intercept-only model the other parameters broadcast against any rows,
    so without the check new rows of the same length would be simulated with the
    model's vector, without an error.
    """
    model = _fixed_t_model()
    new_data = model.data.copy()
    new_data["rt"] = new_data["rt"] + 0.5

    # "pps" is the deprecated alias of "response" in Bambi 0.19 and 0.20.
    for kind in ("response", "pps"):
        with pytest.raises(ValueError, match="fixed to a vector"):
            model.predict(idata=_fixed_t_posterior(), kind=kind, data=new_data)

    # The parameters themselves need no fixed-vector value for new rows.
    model.predict(
        idata=_fixed_t_posterior(), kind="response_params", data=new_data, inplace=False
    )


def test_first_differing_column_treats_missing_values_as_equal():
    """Missing values match in numeric and object columns; other values must match."""
    from hssm.base import _first_differing_column

    reference = pd.DataFrame(
        {"rt": [0.5, np.nan, 0.7], "label": ["a", np.nan, None]}, index=[0, 1, 2]
    )
    columns = ["rt", "label"]
    same = reference.copy()
    same.index = [10, 11, 12]
    assert _first_differing_column(same, reference, columns) is None

    for col, value in [("rt", 0.6), ("label", "b")]:
        changed = reference.copy()
        changed.loc[1, col] = value
        assert _first_differing_column(changed, reference, columns) == (col, 1)
    changed = reference.copy()
    changed.loc[0, "label"] = np.nan
    assert _first_differing_column(changed, reference, columns) == ("label", 0)
    # Only the columns asked for are compared.
    assert _first_differing_column(changed, reference, ["rt"]) is None


def _fixed_t_model_with_covariate():
    """Return a DDM with ``t`` fixed to ``FIXED_T`` and ``v ~ 1 + x``.

    Its data also has columns the model does not read: a session, a timestamp
    and a note.
    """
    n_obs = FIXED_T.size
    x = np.linspace(-1.0, 1.0, n_obs)
    theta = {
        "v": 0.5 + 0.5 * x,
        "a": np.full(n_obs, 1.0),
        "z": np.full(n_obs, 0.5),
        "t": FIXED_T,
    }
    data = hssm.simulate_data(model="ddm", theta=theta, size=1, random_state=0)
    data["x"] = x
    data["session"] = 1
    data["timestamp"] = pd.Timestamp("2026-11-23 10:00:00")
    data["note"] = "block 1"
    return hssm.HSSM(
        data=data,
        model="ddm",
        include=[{"name": "v", "formula": "v ~ 1 + x"}],
        t=FIXED_T,
        p_outlier=None,
    )


def _fixed_t_covariate_posterior():
    """Two posterior draws of the free parameters of the model with ``v ~ 1 + x``."""
    values = {
        "v_Intercept": [0.4, 0.6],
        "v_x": [0.4, 0.6],
        "a": [1.0, 1.2],
        "z": [0.5, 0.5],
    }
    posterior = xr.Dataset(
        {
            name: (("chain", "draw"), np.array([draws]))
            for name, draws in values.items()
        },
        coords={"chain": [0], "draw": [0, 1]},
    )
    return xr.DataTree.from_dict({"posterior": posterior})


def test_posterior_predictive_ignores_columns_the_model_does_not_read(tmp_path):
    """The model's rows are accepted when only columns it does not read differ.

    After `to_csv` and `read_csv` the timestamp comes back as a string, and a
    note may have been edited; neither reaches the model, so the rows are its own.
    """
    model = _fixed_t_model_with_covariate()
    path = tmp_path / "data.csv"
    model.data.to_csv(path, index=False)
    data = pd.read_csv(path)
    data["note"] = "checked"
    assert data["timestamp"].dtype != model.data["timestamp"].dtype

    dt = model.sample_posterior_predictive(
        dt=_fixed_t_covariate_posterior(), data=data, inplace=False
    )
    sims = dt["posterior_predictive"]["rt,response"].values
    assert sims.shape[-2:] == (FIXED_T.size, 2)
    assert np.all(sims[..., 0] > FIXED_T)


def test_posterior_predictive_names_a_changed_covariate():
    """A changed covariate on the model's own rows makes them other rows.

    The error names the column and says that a changed value counts as another
    row, instead of suggesting that the rows are new or reordered.
    """
    model = _fixed_t_model_with_covariate()
    data = model.data.copy()
    data.loc[3, "x"] = data.loc[3, "x"] + 0.1

    with pytest.raises(ValueError, match="fixed to a vector") as excinfo:
        model.sample_posterior_predictive(
            dt=_fixed_t_covariate_posterior(), data=data, inplace=False
        )
    message = str(excinfo.value)
    assert "Column 'x'" in message
    assert "row 3" in message
    assert "counts as another row" in message


def test_posterior_predictive_rejects_data_without_model_columns():
    """Rows that share no column the model reads cannot be matched to its rows.

    A constant `session` column says nothing about which rows `data` holds, so
    in an intercept-only model other rows of the same length used to be
    simulated with the model's vector.
    """
    data = _fixed_t_model().data.assign(session=1)
    model = hssm.HSSM(data=data, model="ddm", t=FIXED_T, p_outlier=None)
    new_rows = pd.DataFrame({"session": np.ones(FIXED_T.size, dtype=int)})

    with pytest.raises(ValueError, match="none of the columns the model reads"):
        model.sample_posterior_predictive(
            dt=_fixed_t_posterior(), data=new_rows, inplace=False
        )
