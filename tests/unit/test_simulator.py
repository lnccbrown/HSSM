import numpy as np
import pandas as pd
import pytest

import hssm
from hssm.likelihoods.blackbox import logp_full_ddm
from hssm.simulator import simulate_data, ssms_model_name

hssm.set_floatX("float32")


def test_simulator():
    theta = [0.5, 1.5, 0.5, 0.5]

    # Should throw error if model is not supported:
    with pytest.raises(ValueError):
        simulate_data("custom", theta=theta, size=10)

    # Should return DataFrame by default
    df = simulate_data("ddm", theta=theta, size=10)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 10

    # Should return array if output_df is False
    arr = simulate_data("ddm", theta=theta, size=10, output_df=False)
    assert isinstance(arr, np.ndarray)

    # Should return same values if random_state is set to the same value
    arr1 = simulate_data("ddm", theta=theta, size=10, random_state=1, output_df=False)
    arr2 = simulate_data("ddm", theta=theta, size=10, random_state=1, output_df=False)
    np.testing.assert_array_equal(arr1, arr2)

    # Should return `size` for each subject
    arr = simulate_data("ddm", theta=[theta, theta], size=10, output_df=False)
    assert arr.shape == (2 * 10, 2)


def test_simulator_registered_model(registered_ssms_model):
    """A model registered in ssm-simulators after import simulates by name (#1467)."""
    name = registered_ssms_model["name"]
    theta = dict(v=0.5, a=1.5, z=0.5, t=0.3)

    df = simulate_data(name, theta=theta, size=10, random_state=1)
    ddm_df = simulate_data("ddm", theta=theta, size=10, random_state=1)

    # The registered model is a copy of the DDM, so it reproduces its draws.
    pd.testing.assert_frame_equal(df, ddm_df)


def test_simulator_unknown_model_lists_registered(registered_ssms_model):
    """The error for an unknown name lists the models ssm-simulators knows."""
    with pytest.raises(ValueError, match=registered_ssms_model["name"]):
        simulate_data("not_a_model", theta=[0.5, 1.5, 0.5, 0.5], size=10)


def test_simulator_full_ddm_reads_sz_and_st_as_its_likelihood():
    """Data simulated from full_ddm have density at the generating parameters.

    The reproduction of #1564, turned around. While `full_ddm` was simulated
    with ssm-simulators' own `full_ddm`, whose support starts at `t - st`, and
    its likelihood read `st` as the full width, 9 % of these trials were at the
    likelihood floor.
    """
    theta = dict(v=3.0, a=0.3, z=0.5, t=0.5, sz=1e-3, sv=0.3, st=0.2)
    data = simulate_data("full_ddm", theta=theta, size=10_000, random_state=1)

    # Response times reach below t - st / 2, where the full-width reading ends.
    assert data["rt"].min() < theta["t"] - theta["st"] / 2
    logp = logp_full_ddm(data[["rt", "response"]].to_numpy(), **theta)
    assert np.all(logp > -66)

    # The simulator is the one full_ddm's config names.
    reference = simulate_data("full_ddm_rv", theta=theta, size=10_000, random_state=1)
    pd.testing.assert_frame_equal(data, reference)


def test_ssms_model_name():
    assert ssms_model_name("full_ddm") == "full_ddm_rv"
    assert ssms_model_name("ddm") == "ddm"
    assert ssms_model_name("not_a_built_in_model") == "not_a_built_in_model"
