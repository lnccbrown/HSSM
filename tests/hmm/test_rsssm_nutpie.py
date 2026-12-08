"""RSSSM under nutpie, the sampler of the ``hssm[nutpie]`` extra (#957).

Fast tests sample a few draws with ``nuts_sampler="nutpie"`` and check each
draw's log-density, as nutpie recorded it, against PyMC's ``logp`` of the same
model: a sampler that dropped the ``hmm_loglik`` Potential would sample the
prior.  They cover the analytical DDM and a LAN on ``backend="pytensor"`` on
nutpie's default Numba backend, and a LAN on ``backend="jax"`` on nutpie's JAX
backend (``backend="jax"`` in ``sample()``), where the gradient is checked too.
On nutpie's Numba backend the JAX LAN op runs in Numba's object mode, as it does
under PyMC's own NUTS: it works, but slowly (checked by hand; not tested here).

The slow tests fit the tutorial model under nutpie and numpyro and compare the
posteriors within Monte Carlo error.

The LAN networks come from ``tests/fixtures`` rather than the Hugging Face Hub
(#1061). Every test runs in float64, HSSM's default.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re

import arviz as az
import jax
import numpy as np
import nutpie
import pandas as pd
import pytensor
import pytest

import hssm
from hssm import RSSSM

from .conftest import (
    TUTORIAL_P,
    TUTORIAL_PI0,
    TUTORIAL_TRUE_PARAMS,
    compiled_mode,
    simulate_hmm_ddm_data,
)

_logger = logging.getLogger(__name__)

N_DRAWS = 20
N_CHAINS = 2


@pytest.fixture(scope="module", autouse=True)
def _float64():
    """Build and sample this module's models in float64, then restore the state.

    pytest imports every test module before it runs any, and several call
    ``hssm.set_floatX("float32")`` at import, so in a full run the models here
    would otherwise be float32 (as ``tests/addm/conftest.py`` explains). The
    checks compare at float64 precision, and the slow tests' RMSE bounds were
    measured there. Module-scoped, so it is in place before ``tutorial_fits``.
    """
    prev_floatx = pytensor.config.floatX
    prev_x64 = jax.config.jax_enable_x64
    prev_flags = os.environ.get("PYTENSOR_FLAGS")
    hssm.set_floatX("float64", update_jax=True)
    yield
    pytensor.config.floatX = prev_floatx
    jax.config.update("jax_enable_x64", prev_x64)
    if prev_flags is None:
        os.environ.pop("PYTENSOR_FLAGS", None)
    else:
        os.environ["PYTENSOR_FLAGS"] = prev_flags


@pytest.fixture
def local_lan_networks(monkeypatch, fixture_path):
    """Serve the LAN networks from ``tests/fixtures`` instead of the Hub."""

    def _local_copy(*args, filename, **kwargs):
        path = fixture_path / filename
        if not path.is_file():
            raise FileNotFoundError(f"No local copy of {filename!r} in {fixture_path}.")
        return str(path)

    monkeypatch.setattr(
        "hssm.distribution_utils.onnx_utils.model.hf_hub_download", _local_copy
    )


def _sample_with_nutpie(model, **kwargs):
    """Sample a few draws with nutpie, recording each draw's point and gradient."""
    return model.sample(
        draws=N_DRAWS,
        tune=N_DRAWS,
        chains=N_CHAINS,
        nuts_sampler="nutpie",
        random_seed=1,
        progressbar=False,
        # nutpie stores the unconstrained draw (`include_transformed`) and the
        # gradient there (`store_gradient`) in `sample_stats`.
        idata_kwargs={"include_transformed": True},
        nuts={"store_gradient": True},
        **kwargs,
    )


def _assert_draws_valid(model, idata):
    """Check that nutpie ran and that its draws are finite, ordered, in support."""
    assert idata is model.traces
    post = idata.posterior
    assert post.attrs["inference_library"] == "nutpie"
    v = post["v"].values
    assert v.shape == (N_CHAINS, N_DRAWS, 2)
    for name in ("P", "v", "a", "z", "t"):
        assert np.isfinite(post[name].values).all(), name
    assert np.all(v[..., 0] < v[..., 1])  # the ascending anchor on v
    np.testing.assert_allclose(post["P"].values.sum(axis=-1), 1.0, rtol=1e-12)


def _assert_recorded_logp_matches_pymc(model, idata, *, gradient=False):
    """Each draw's logp (and gradient) as nutpie recorded it matches PyMC's.

    nutpie orders the unconstrained vector its own way and labels each entry
    ``<value var>`` or ``<value var>_<index>``; the labels map it back to PyMC's
    ``value_vars``, whose order ``Model.dlogp`` uses.  The logp alone is
    evaluated on the Python VM.  With ``gradient=True`` both are compiled in
    PyTensor's own mode, since on the VM a gradient can be NaN where the
    compiled one is finite.
    """
    pymc_model = model.pymc_model
    stats = idata.sample_stats
    labels = [str(label) for label in stats["unconstrained_parameter"].values]
    shapes = {name: np.shape(val) for name, val in pymc_model.initial_point().items()}

    columns = {}
    for value_var in pymc_model.value_vars:
        pattern = re.compile(rf"{re.escape(value_var.name)}(_\d+(\.\d+)*)?")
        columns[value_var.name] = [
            j for j, label in enumerate(labels) if pattern.fullmatch(label)
        ]
        assert len(columns[value_var.name]) == int(np.prod(shapes[value_var.name]))
    order = [j for cols in columns.values() for j in cols]
    assert sorted(order) == list(range(len(labels)))

    draws = stats["unconstrained_draw"].values.reshape(-1, len(labels))
    recorded = [stats["logp"].values.reshape(-1)]
    outputs = [pymc_model.logp()]
    if gradient:
        recorded.append(stats["gradient"].values.reshape(-1, len(labels))[:, order])
        outputs.append(pymc_model.dlogp())

    with compiled_mode() if gradient else contextlib.nullcontext():
        fn = pymc_model.compile_fn(
            outputs, inputs=pymc_model.value_vars, on_unused_input="ignore"
        )
    reference = [
        fn({name: draw[cols].reshape(shapes[name]) for name, cols in columns.items()})
        for draw in draws
    ]
    for i, got in enumerate(recorded):
        expected = np.stack([np.asarray(ref[i]) for ref in reference])
        assert np.isfinite(got).all()
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-8)


def test_nutpie_analytical(small_single_participant):
    """The analytical DDM samples on nutpie's default (Numba) backend."""
    model = RSSSM(
        data=small_single_participant, model="ddm", K=2, switching_params=["v"]
    )
    idata = _sample_with_nutpie(model)
    _assert_draws_valid(model, idata)
    _assert_recorded_logp_matches_pymc(model, idata)


def test_nutpie_lan_pytensor(small_single_participant, local_lan_networks):
    """A LAN on ``backend="pytensor"`` compiles to PyTensor ops: Numba runs it."""
    model = RSSSM(
        data=small_single_participant,
        model="ddm",
        K=2,
        switching_params=["v"],
        loglik_kind="approx_differentiable",
        backend="pytensor",
    )
    idata = _sample_with_nutpie(model)
    _assert_draws_valid(model, idata)
    _assert_recorded_logp_matches_pymc(model, idata)


def test_nutpie_lan_jax_on_nutpies_jax_backend(
    small_single_participant, local_lan_networks, monkeypatch
):
    """A LAN on ``backend="jax"`` runs under nutpie's JAX backend.

    Its op registers only a JAX implementation, so ``backend="jax"`` in
    ``sample()`` keeps the whole graph, forward scan included, in JAX.  The
    logp and gradient nutpie records there match PyMC's own, which runs the same
    op in Numba's object mode.  They would match on nutpie's Numba backend too,
    so the test also checks which backend PyMC asked nutpie to compile with.

    The same LAN on nutpie's default Numba backend (no ``backend="jax"``) is not
    tested here: its object-mode compile would add about half a minute.
    """
    compile_pymc_model = nutpie.compile_pymc_model
    backends = []

    def _record_backend(*args, **kwargs):
        backends.append(kwargs.get("backend"))
        return compile_pymc_model(*args, **kwargs)

    monkeypatch.setattr(nutpie, "compile_pymc_model", _record_backend)

    model = RSSSM(
        data=small_single_participant,
        model="ddm",
        K=2,
        switching_params=["v"],
        loglik_kind="approx_differentiable",
        backend="jax",
    )
    idata = _sample_with_nutpie(model, backend="jax")
    assert backends == ["jax"]
    _assert_draws_valid(model, idata)
    _assert_recorded_logp_matches_pymc(model, idata, gradient=True)


# ---------------------------------------------------------------------------
# Slow: the tutorial model under nutpie against numpyro
# ---------------------------------------------------------------------------

# The tutorial's model and parameters, shortened for this PR's slow-test
# allowance of 1.5 minutes: 250 trials rather than 500, and 2 chains x (300
# tuning + 300 draws). Most of the time left is nutpie's Numba compile, which
# the size of the fit does not change.
TUTORIAL_FIT_TRIALS = 250
TUTORIAL_FIT_DRAWS = 300
TUTORIAL_SAMPLERS = ("nutpie", "numpyro")
# Each sampler's posterior means and SDs must agree with the other's within
# this many combined Monte Carlo standard errors.
MCSE_TOLERANCE = 4.0
# Recovery on the nutpie fit, by the slow-test rule of the hierarchical release
# plan (design/hssm_hmm.md §11.2, #1557): in each block, at least half the true
# values inside their equal-tailed 90% intervals, and an RMSE below twice what
# the fit gave when the test was written.
TUTORIAL_TRUTH = {
    "v": np.sort([TUTORIAL_TRUE_PARAMS[k]["v"] for k in (0, 1)]),  # ascending
    "a": np.array([TUTORIAL_TRUE_PARAMS[0]["a"]]),
    "z": np.array([TUTORIAL_TRUE_PARAMS[0]["z"]]),
    "t": np.array([TUTORIAL_TRUE_PARAMS[0]["t"]]),
}
RMSE_BOUNDS = {"v": 0.29, "a": 0.048, "z": 0.044, "t": 0.026}


@pytest.fixture(scope="module")
def tutorial_fits():
    """Fit the tutorial model once per sampler, shared by the slow tests."""
    data, _ = simulate_hmm_ddm_data(
        TUTORIAL_FIT_TRIALS, TUTORIAL_TRUE_PARAMS, TUTORIAL_P, TUTORIAL_PI0, seed=42
    )
    df = pd.DataFrame(data, columns=["rt", "response"])
    fits = {}
    for sampler in TUTORIAL_SAMPLERS:
        model = RSSSM(
            data=df,
            model="ddm",
            K=2,
            switching_params=["v"],
            v={"name": "Normal", "mu": 0.0, "sigma": 3.0},
            a={"name": "HalfNormal", "sigma": 2.0},
            z={"name": "Beta", "alpha": 10, "beta": 10},
            t={"name": "HalfNormal", "sigma": 0.5},
        )
        fits[sampler] = model.sample(
            draws=TUTORIAL_FIT_DRAWS,
            tune=TUTORIAL_FIT_DRAWS,
            chains=2,
            nuts_sampler=sampler,
            target_accept=0.9,
            random_seed=42,
            progressbar=False,
        )
    return fits


def _summary(idata):
    return az.summary(
        idata,
        var_names=["v", "a", "z", "t", "P"],
        kind="all",
        ci_prob=0.9,
        ci_kind="eti",
        round_to="none",
    )


@pytest.mark.slow
def test_nutpie_posterior_matches_numpyro(tutorial_fits):
    """Posterior means and SDs agree within Monte Carlo error."""
    for sampler, idata in tutorial_fits.items():
        assert idata.posterior.attrs["inference_library"] == sampler
    nutpie, numpyro = (_summary(tutorial_fits[s]) for s in TUTORIAL_SAMPLERS)
    assert (nutpie["r_hat"] < 1.1).all() and (numpyro["r_hat"] < 1.1).all()

    z_scores = pd.DataFrame(
        {
            stat: (nutpie[stat] - numpyro[stat])
            / np.hypot(nutpie[f"mcse_{stat}"], numpyro[f"mcse_{stat}"])
            for stat in ("mean", "sd")
        }
    )
    _logger.info("nutpie - numpyro, in combined MCSEs:\n%s", z_scores.round(2))
    assert (z_scores.abs() < MCSE_TOLERANCE).all(axis=None), z_scores


@pytest.mark.slow
def test_nutpie_recovers_tutorial_parameters(tutorial_fits):
    """The nutpie fit recovers v, a, z and t, with every R-hat below 1.1.

    P is global, so its recovery is not asserted.
    """
    summary = _summary(tutorial_fits["nutpie"])
    assert (summary["r_hat"] < 1.1).all(), summary["r_hat"]

    for block, truth in TUTORIAL_TRUTH.items():
        names = [i for i in summary.index if i == block or i.startswith(f"{block}[")]
        rows = summary.loc[names]
        assert len(rows) == truth.size
        inside = (rows["eti90_lb"] <= truth) & (truth <= rows["eti90_ub"])
        covered = int(inside.sum())
        rmse = float(np.sqrt(np.mean((rows["mean"].to_numpy() - truth) ** 2)))
        _logger.info(
            "%s: %d/%d inside their 90%% intervals, RMSE %.4f (bound %.3f)",
            block,
            covered,
            truth.size,
            rmse,
            RMSE_BOUNDS[block],
        )
        assert 2 * covered >= truth.size, (block, covered, truth.size)
        assert rmse < RMSE_BOUNDS[block], (block, rmse)
