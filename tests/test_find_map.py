"""`find_MAP` starts from HSSM's initial values (#1102)."""

import warnings

import numpy as np
import pymc as pm
import pytensor
import pytest

import hssm


@pytest.fixture(scope="module", autouse=True)
def _float64():
    """Run this module at the default precision and restore the previous one."""
    previous = pytensor.config.floatX
    hssm.set_floatX("float64", update_jax=True)
    try:
        yield
    finally:
        hssm.set_floatX(previous, update_jax=True)


@pytest.fixture(scope="module")
def model():
    """Return a DDM with a random intercept on `v`, on three participants.

    At PyMC's default starting point (`a = 2`, `t = 2`) the log-density of this
    model is finite but its gradient is not, so L-BFGS-B cannot leave it.
    """
    data = hssm.load_data("cavanagh_theta")
    keep = sorted(data.participant_id.unique())[:3]
    return hssm.HSSM(
        data=data[data.participant_id.isin(keep)].reset_index(drop=True),
        model="ddm",
        loglik_kind="analytical",
        include=[{"name": "v", "formula": "v ~ 1 + (1|participant_id)"}],
    )


def test_find_map_moves_away_from_its_start(model):
    """The optimum is neither PyMC's default start nor HSSM's own."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="find_MAP returned its start")
        warnings.filterwarnings("error", message="The optimizer did not converge")
        point = model.find_MAP(progressbar=False)

    assert model.map is point
    for start in (model.initial_point(), model.initvals):
        for name in ("a", "t"):
            assert not np.isclose(point[name], start[name])


def test_find_map_warns_when_the_optimizer_does_not_move(model, monkeypatch):
    """A start the optimizer cannot leave is reported, and still returned."""
    stuck = model.initial_point()
    monkeypatch.setattr(model, "_initvals", stuck)

    with pytest.warns(UserWarning, match="find_MAP returned its starting point"):
        point = model.find_MAP(progressbar=False)

    assert all(np.allclose(point[name], value) for name, value in stuck.items())


def _find_map_before_6_4(start=None, *, model, **kwargs):
    return {"given": start}


def _find_map_since_6_4(*, initvals=None, model, **kwargs):
    return {"given": initvals}


@pytest.mark.parametrize(
    ("name", "find_map"),
    [("start", _find_map_before_6_4), ("initvals", _find_map_since_6_4)],
)
def test_find_map_start_argument(model, monkeypatch, name, find_map):
    """The default start uses the installed PyMC's name; a given one is kept."""
    monkeypatch.setattr(pm, "find_MAP", find_map)
    user_start = {"a": 1.0}

    assert model.find_MAP()["given"] is model.initvals
    assert model.find_MAP(**{name: user_start})["given"] is user_start
    assert model.find_MAP(**{name: None})["given"] is None
