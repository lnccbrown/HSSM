"""Integration tests for choice-only (softmax inverse temperature) models.

This file used to run a 9-row sampler grid against each of 4 model shapes (36
tests). Most of that grid re-tested `HSSMBase.sample` machinery that
`test_mcmc.py` already covers: for analytical likelihoods `backend="pytensor"`
and `backend=None` resolve to the identical code path
(`distribution_utils/dist.py:807-816`), and `test_mcmc.py` runs every sampler
against it.

What is *not* covered elsewhere is `analytical` + `backend="jax"`, which wraps
the callable in a JAX logp Op instead of using it directly -- `test_mcmc.py`
always passes `backend=None` for analytical likelihoods. That axis is kept in
full here, along with the choice-only model shapes themselves.

The grid is therefore a covering array over (backend x sampler/step) and
(backend x model shape). Sampler and model shape are deliberately *not* crossed:
the sampler only ever sees a logp graph and a set of free RVs, so whether those
came from a `beta` or a `logit1` regression is invisible to it.
"""

from copy import deepcopy

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

import hssm
from hssm.modelconfig import get_default_model_config

hssm.set_floatX("float32", update_jax=True)


# `beta` (inverse temperature) is bounded to (0, inf); the logits are unbounded.
# The intercept prior must keep every trial's `beta` inside that bound at the
# initial point: with an intercept at 0 the conditional posterior of `beta_x`
# collapses to the single point 0 (any other slope pushes half the trials out
# of bounds), and bambi 0.20's RV order samples the slope before the
# intercept, so the slice sampler hits that degenerate slice first and never
# leaves it (#1318).
_INTERCEPT_BOUNDS = {"beta": (0.5, 3.0)}


def _reg(param):
    """Return a regression spec for `param` on the synthetic `x` column."""
    lower, upper = _INTERCEPT_BOUNDS.get(param, (-3.0, 3.0))
    return dict(
        formula=f"{param} ~ x",
        prior={
            "Intercept": {"name": "Uniform", "lower": lower, "upper": upper},
            "x": {"name": "Normal", "mu": 0, "sigma": 1},
        },
    )


# Model shape -> (model name, extra HSSM kwargs).
MODEL_SHAPES = {
    "default": ("softmax_inv_temperature_2", {}),
    "beta_reg": ("softmax_inv_temperature_2", {"beta": _reg("beta")}),
    "logit_reg": ("softmax_inv_temperature_2", {"logit1": _reg("logit1")}),
    "multiple_reg": (
        "softmax_inv_temperature_3",
        {"beta": _reg("beta"), "logit1": _reg("logit1")},
    ),
}

# Covering array over:
#   B = backend:      jax / pytensor
#   S = (sampler, step): pymc / pymc+slice / numpyro
#   M = model shape:  default / beta_reg / logit_reg / multiple_reg
#
# 8 rows cover every (B, S) pair and every (B, M) pair. All three samplers run
# against the jax-wrapped analytical logp, which is the path unique to this file.
PARAMETER_NAMES = "backend,sampler,step,shape"
COVERING_ARRAY = [
    ("jax", "pymc", None, "default"),
    ("jax", "pymc", "slice", "beta_reg"),
    ("jax", "numpyro", None, "logit_reg"),
    ("jax", "pymc", None, "multiple_reg"),
    ("pytensor", "pymc", None, "default"),
    ("pytensor", "pymc", "slice", "beta_reg"),
    ("pytensor", "numpyro", None, "logit_reg"),
    ("pytensor", "pymc", None, "multiple_reg"),
]


def synthetic_data(model_name):
    """Generate a synthetic choice-only dataset with the model's own choices."""
    n_samples = 100
    rng = np.random.default_rng(seed=42)
    choices = get_default_model_config(model_name)["choices"]
    return pd.DataFrame(
        {
            "response": rng.choice(choices, size=n_samples),
            "x": rng.standard_normal(n_samples),
        }
    )


def sample(model, sampler, step):
    """Sample the model briefly, optionally with a Slice step sampler."""
    if step == "slice":
        return model.sample(
            sampler=sampler,
            cores=1,
            chains=1,
            tune=10,
            draws=10,
            step=pm.Slice(model=model.pymc_model),
            progressbar=False,
        )
    return model.sample(
        sampler=sampler,
        cores=1,
        chains=1,
        tune=10,
        draws=10,
        progressbar=False,
    )


@pytest.mark.slow
@pytest.mark.parametrize(PARAMETER_NAMES, COVERING_ARRAY)
def test_choice_only(backend, sampler, step, shape):
    """Sample each covered (backend, sampler/step, model shape) cell."""
    model_name, params = MODEL_SHAPES[shape]
    model = hssm.HSSM(
        data=synthetic_data(model_name),
        model=model_name,
        loglik_kind="analytical",
        model_config={"backend": backend},
        # HSSM mutates the param dicts it is handed, so hand it a fresh copy.
        **deepcopy(params),
    )

    idata = sample(model, sampler, step)

    assert isinstance(idata, xr.DataTree)
    # The regression slopes must actually move: the slice rows used to sit on
    # a degenerate slice at `beta_x = 0` (#1318), and a trace pinned there
    # would still be a valid DataTree.
    for param in params:
        slope = np.asarray(idata["posterior"][f"{param}_x"])
        assert np.all(np.isfinite(slope))
        assert np.ptp(slope) > 0
