"""`find_MAP` starts from the model's initial values (#1102)."""

import numpy as np
import pytest

import hssm
from hssm import base


@pytest.fixture(scope="module")
def cavanagh_ddm():
    return hssm.HSSM(data=hssm.load_data("cavanagh_theta"), model="ddm")


def test_find_map_leaves_pymc_default_start(cavanagh_ddm):
    """On this data PyMC's default start (`a=2`, `t=2`) has a non-finite gradient.

    Started there, the optimizer returns the start itself.
    """
    estimate = cavanagh_ddm.find_MAP(progressbar=False)

    assert not np.isclose(estimate["a"], 2.0)
    assert estimate["t"] < cavanagh_ddm.data["rt"].min()


def _fake_initvals_api(initvals=None, model=None, **kwargs):
    """Stand in for `pymc.find_MAP` as of PyMC 6.4."""
    return dict(initvals)


def _fake_start_api(start=None, vars=None, method=None, model=None, **kwargs):
    """Stand in for `pymc.find_MAP` before PyMC 6.4."""
    return dict(start)


@pytest.mark.parametrize("fake", [_fake_initvals_api, _fake_start_api])
def test_find_map_passes_model_initvals_under_either_pymc_name(
    cavanagh_ddm, monkeypatch, fake
):
    monkeypatch.setattr(base.pm, "find_MAP", fake)

    with pytest.warns(UserWarning, match="returned its starting point"):
        estimate = cavanagh_ddm.find_MAP()

    assert estimate.keys() == cavanagh_ddm.initvals.keys()
    for name, value in cavanagh_ddm.initvals.items():
        np.testing.assert_array_equal(estimate[name], value)


@pytest.mark.parametrize(
    ("fake", "name"), [(_fake_initvals_api, "initvals"), (_fake_start_api, "start")]
)
def test_find_map_keeps_a_starting_point_the_caller_passed(
    cavanagh_ddm, monkeypatch, fake, name
):
    monkeypatch.setattr(base.pm, "find_MAP", fake)
    own_start = {"a": np.array(1.2)}

    with pytest.warns(UserWarning, match="returned its starting point"):
        estimate = cavanagh_ddm.find_MAP(**{name: own_start})

    assert estimate == own_start
