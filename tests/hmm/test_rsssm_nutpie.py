"""RSSSM under nutpie, the sampler of the ``hssm[nutpie]`` extra (#957).

Three tests sample a few draws with ``nuts_sampler="nutpie"`` and check each
draw's log-density, as nutpie recorded it, against PyMC's ``logp`` of the same
model: a sampler that dropped the ``hmm_loglik`` Potential would sample the
prior.  The fast one covers the analytical DDM on nutpie's default Numba
backend; two slow ones cover a LAN on ``backend="pytensor"`` on the same
backend, and a LAN on ``backend="jax"`` on nutpie's JAX backend
(``backend="jax"`` in ``sample()``), where the gradient is checked too.
On nutpie's Numba backend the JAX LAN op runs in Numba's object mode, as it does
under PyMC's own NUTS: it works, but slowly (checked by hand; not tested here).

The other slow tests fit the tutorial model under nutpie and compare its
posterior with a long numpyro run, committed with its data in ``tests/fixtures``
(``scripts/make_rsssm_nutpie_reference.py`` writes both), within Monte Carlo
error.

The LAN networks come from ``tests/fixtures`` rather than the Hugging Face Hub
(#1061). Every test runs in float64, HSSM's default.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path

import arviz as az
import jax
import numpy as np
import nutpie
import pandas as pd
import pytensor
import pytest

import hssm
from hssm import RSSSM

from .conftest import TUTORIAL_TRUE_PARAMS, compiled_mode, python_vm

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
    measured there. Module-scoped, so it is in place before ``tutorial_fit``.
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

    with compiled_mode() if gradient else python_vm():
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


@pytest.mark.slow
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


@pytest.mark.slow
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
# Slow: the tutorial model under nutpie against a numpyro reference
# ---------------------------------------------------------------------------

FIXTURES = Path(__file__).parent.parent / "fixtures"
# The tutorial's model and parameters on 250 trials (rather than 500) simulated
# with seed 42. The data are committed, so that they and the reference below do
# not move with ssm-simulators or NumPy; scripts/make_rsssm_nutpie_reference.py
# wrote both files.
TUTORIAL_FIT_DATA = FIXTURES / "rsssm_tutorial_250.csv"
# numpyro's posterior of the same model on the same data, 4 chains x (1,000
# tuning + 5,000 draws): the means and SDs of `posterior_summary` and their MCSEs.
NUMPYRO_REFERENCE = FIXTURES / "rsssm_tutorial_250_numpyro_reference.json"
# The nutpie fit, shortened for this PR's slow-test allowance of 1.5 minutes:
# 2 chains x (300 tuning + 300 draws). Most of its time is nutpie's Numba
# compile, which the size of the fit does not change.
TUTORIAL_FIT_DRAWS = 300
# nutpie's posterior means and SDs must agree with the reference's within this
# many combined MCSEs (the reference's are about a fifth of nutpie's). Against
# 400 two-chain, 300-draw slices of the reference, no mean reached 4 MCSEs. The
# MCSE of an SD runs small at 600 draws (v's SD z-scores had an SD of up to 1.3),
# and 1.5% of the slices had an SD z-score of 4 or more, 0.25% of 4.5 or more.
# So the check catches a mean that is off by about 0.2 posterior SD, or an SD off
# by about 20% (35% for the upper v), and passes smaller errors.
MEAN_TOLERANCE = 4.0
SD_TOLERANCE = 4.5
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


def load_tutorial_fit_data() -> pd.DataFrame:
    """Return the committed 250-trial dataset, in float32 as it was simulated."""
    return pd.read_csv(TUTORIAL_FIT_DATA, dtype="float32")


def data_sha256(df: pd.DataFrame) -> str:
    """Return the SHA-256 of the dataset's float32 values."""
    values = np.ascontiguousarray(df[["rt", "response"]].to_numpy(dtype=np.float32))
    return hashlib.sha256(values.tobytes()).hexdigest()


def tutorial_fit_model(df: pd.DataFrame) -> RSSSM:
    """Build the tutorial's RSSSM, with its priors, on ``df``."""
    return RSSSM(
        data=df,
        model="ddm",
        K=2,
        switching_params=["v"],
        v={"name": "Normal", "mu": 0.0, "sigma": 3.0},
        a={"name": "HalfNormal", "sigma": 2.0},
        z={"name": "Beta", "alpha": 10, "beta": 10},
        t={"name": "HalfNormal", "sigma": 0.5},
    )


def posterior_summary(idata) -> pd.DataFrame:
    """Summarise v, a, z, t and P: means, SDs, MCSEs, 90% ETIs, R-hat, ESS."""
    return az.summary(
        idata,
        var_names=["v", "a", "z", "t", "P"],
        kind="all",
        ci_prob=0.9,
        ci_kind="eti",
        round_to="none",
    )


@pytest.fixture(scope="module")
def tutorial_fit():
    """Fit the tutorial model once with nutpie, shared by the slow tests."""
    model = tutorial_fit_model(load_tutorial_fit_data())
    return model.sample(
        draws=TUTORIAL_FIT_DRAWS,
        tune=TUTORIAL_FIT_DRAWS,
        chains=2,
        nuts_sampler="nutpie",
        target_accept=0.9,
        random_seed=42,
        progressbar=False,
    )


@pytest.mark.slow
def test_nutpie_posterior_matches_numpyro(tutorial_fit):
    """Posterior means and SDs agree with numpyro's within Monte Carlo error.

    numpyro's posterior is the committed long run in ``NUMPYRO_REFERENCE``, on
    the same committed data; ``MEAN_TOLERANCE`` and ``SD_TOLERANCE`` say what
    size of error the comparison can catch.
    """
    reference = json.loads(NUMPYRO_REFERENCE.read_text())
    assert reference["data"]["sha256"] == data_sha256(load_tutorial_fit_data())
    assert tutorial_fit.posterior.attrs["inference_library"] == "nutpie"
    nutpie = posterior_summary(tutorial_fit)
    assert (nutpie["r_hat"] < 1.1).all(), nutpie["r_hat"]

    numpyro = pd.DataFrame(reference["summary"]).T
    assert sorted(numpyro.index) == sorted(nutpie.index)
    numpyro = numpyro.loc[nutpie.index]
    z_scores = pd.DataFrame(
        {
            stat: (nutpie[stat] - numpyro[stat])
            / np.hypot(nutpie[f"mcse_{stat}"], numpyro[f"mcse_{stat}"])
            for stat in ("mean", "sd")
        }
    )
    _logger.info("nutpie - numpyro, in combined MCSEs:\n%s", z_scores.round(2))
    assert (z_scores["mean"].abs() < MEAN_TOLERANCE).all(), z_scores
    assert (z_scores["sd"].abs() < SD_TOLERANCE).all(), z_scores


@pytest.mark.slow
def test_nutpie_recovers_tutorial_parameters(tutorial_fit):
    """The nutpie fit recovers v, a, z and t, with every R-hat below 1.1.

    P is global, so its recovery is not asserted. The bounds guard against
    regressions on this one dataset only: the blocks hold one or two values, so
    on other data a correct fit misses them about half the time.
    """
    summary = posterior_summary(tutorial_fit)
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
