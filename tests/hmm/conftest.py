"""Fixtures and helpers for the RSSSM (regime-switching SSM) test suite."""

from __future__ import annotations

import contextlib
import logging

import jax
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
import xarray as xr

import hssm
from hssm.hmm._recovery import convergence_report, recovery_report
from hssm.hmm.specs import NoPooling
from hssm.likelihoods import DDM

# Tutorial ground truth (docs/tutorials/hmm_ddm_regime_switching.ipynb).
TUTORIAL_TRUE_PARAMS = {
    0: {"v": 1.5, "a": 0.8, "z": 0.5, "t": 0.3},  # attentive
    1: {"v": 0.2, "a": 0.8, "z": 0.5, "t": 0.3},  # distracted
}
TUTORIAL_P = np.array([[0.95, 0.05], [0.10, 0.90]])
TUTORIAL_PI0 = np.array([0.8, 0.2])

# Participants in the `panel` fixture.
PANEL_PEOPLE = 3

_log = logging.getLogger(__name__)

# PyTensor's own mode and C++ compiler, read before `_python_vm` overrides them.
_COMPILED_FLAGS = {"mode": pytensor.config.mode, "cxx": pytensor.config.cxx}


@pytest.fixture(autouse=True)
def _python_vm(request):
    """Run the fast tests on PyTensor's Python VM instead of compiling them.

    PyTensor's default mode compiles each function with Numba.  With a cold
    Numba cache (as in CI) that takes seconds for a logp through the forward
    ``scan`` and longer for its gradient, and it is paid again for every graph
    that differs at all, even in one constant; nearly every test here builds
    its own model.  Most tests check values, shapes and errors rather than the
    compiled code, so they run on the Python VM, which evaluates the same graph
    without compiling it: ``mode="FAST_COMPILE"`` selects the VM and ``cxx=""``
    keeps the inner function of the ``scan`` from being compiled to C instead.

    A test of the compiled function itself opts back in with
    :func:`compiled_mode`.  Slow tests keep PyTensor's own mode; a step of one
    that should stay on the Python VM uses :func:`python_vm`.
    """
    if request.node.get_closest_marker("slow"):
        yield
        return
    with python_vm():
        yield


def python_vm():
    """Return a context manager that runs PyTensor on its Python VM.

    The mode :func:`_python_vm` gives the fast tests, for a step of a slow test
    that should not pay for a compile, such as a reference that a compiled
    function is checked against.
    """
    return pytensor.config.change_flags(mode="FAST_COMPILE", cxx="")


def compiled_mode():
    """Return a context manager that restores PyTensor's own compile mode.

    For a test whose subject is the compiled function a sampler runs, such as
    its gradient being finite at the start.  Every distinct graph compiled
    inside costs seconds, so compile one function per failure mode.
    """
    return pytensor.config.change_flags(**_COMPILED_FLAGS)


@pytest.fixture(params=["python_vm", pytest.param("compiled", marks=pytest.mark.slow)])
def also_compiled_when_slow(request):
    """Run a test on the Python VM, and once more compiled in the slow suite.

    For a logp or gradient check that is too expensive to compile on every pull
    request.  The fast copy evaluates it on the Python VM like the other fast
    tests; the copy marked ``slow``, which ``_python_vm`` leaves alone, compiles
    it in PyTensor's own mode.
    """
    return request.param


def simulate_hmm_data(model, n_trials, regime_params, P, pi0, seed=42):
    """Simulate one participant from a regime-switching SSM (tutorial logic)."""
    rng = np.random.default_rng(seed)
    K = len(regime_params)

    regimes = np.empty(n_trials, dtype=int)
    regimes[0] = rng.choice(K, p=pi0)
    for t in range(1, n_trials):
        regimes[t] = rng.choice(K, p=P[regimes[t - 1]])

    data = np.empty((n_trials, 2))
    for k in range(K):
        mask = regimes == k
        n_k = int(mask.sum())
        if n_k == 0:
            continue
        sims = hssm.simulate_data(
            model=model,
            theta=regime_params[k],
            size=n_k,
            random_state=seed + k,
            output_df=False,
        )
        data[mask, 0] = sims[:, 0]
        data[mask, 1] = sims[:, 1]
    return data.astype("float32"), regimes


def simulate_hmm_ddm_data(n_trials, regime_params, P, pi0, seed=42):
    """Simulate one participant from a regime-switching DDM (tutorial logic)."""
    return simulate_hmm_data("ddm", n_trials, regime_params, P, pi0, seed)


def build_tutorial_forward_marginal(data, v, a, z, t, P, K):
    """Compile the tutorial's hand-written forward marginal at a fixed point.

    Returns the scalar marginal log-likelihood (float), the structural
    reference that RSSSM's emission+forward must match within 1e-3 (float32
    data and P on both sides; not a bit-for-bit check).
    """
    data_obs = pt.as_tensor_variable(data.astype("float32"))
    comps = [
        pm.logp(DDM.dist(v=float(v[k]), a=a, z=z, t=t), data_obs) for k in range(K)
    ]
    log_lik = pt.stack(comps, axis=1)
    log_P = pt.log(pt.as_tensor_variable(P.astype("float32")))
    log_pi0 = pt.log(pt.ones(K) / K)
    log_alpha_init = log_pi0 + log_lik[0]

    def step(ll, ap, lp):
        return pt.logsumexp(ap[:, None] + lp, axis=0) + ll

    log_alphas = pytensor.scan(
        fn=step,
        sequences=[log_lik[1:]],
        outputs_info=[log_alpha_init],
        non_sequences=[log_P],
        return_updates=False,
    )
    return float(pt.logsumexp(log_alphas[-1]).eval())


def eval_at_point(model, expr, point):
    """Evaluate a graph expression of an RSSSM's PyMC model at a point.

    Random variables are replaced by their value variables first (otherwise the
    expression would *sample* rather than read the point), and the function is
    compiled against every value variable so a full ``initial_point()`` can be
    passed straight in.
    """
    pymc_model = model.pymc_model
    (graph,) = pymc_model.replace_rvs_by_values([expr])
    fn = pymc_model.compile_fn(
        graph,
        inputs=pymc_model.value_vars,
        on_unused_input="ignore",
    )
    return np.asarray(fn(point))


def point_from_values(model, values):
    """Return a value-variable point from constrained values per free RV.

    Each value is mapped through its RV's transform, so that a point can be
    set in the constrained space (e.g. ``v`` itself for an ordered ``v``, or a
    row-stochastic ``P`` for a Dirichlet one).
    """
    pymc_model = model.pymc_model
    point = {}
    for rv in pymc_model.free_RVs:
        value_var = pymc_model.rvs_to_values[rv]
        transform = pymc_model.rvs_to_transforms.get(rv)
        x = np.asarray(values[rv.name], dtype="float64")
        if transform is not None:
            x = transform.forward(pt.as_tensor(x), *rv.owner.inputs).eval()
        point[value_var.name] = np.asarray(x, dtype="float64")
    return point


def hmm_loglik_at(model, values):
    """Return the ``hmm_loglik`` Potential at constrained values per free RV."""
    pymc_model = model.pymc_model
    (potential,) = pymc_model.potentials
    return float(eval_at_point(model, potential, point_from_values(model, values)))


@pytest.fixture(scope="module")
def tutorial_data():
    """Single-participant K=2 dataset matching the tutorial (500 trials)."""
    data, regimes = simulate_hmm_ddm_data(
        500, TUTORIAL_TRUE_PARAMS, TUTORIAL_P, TUTORIAL_PI0, seed=42
    )
    df = pd.DataFrame(data, columns=["rt", "response"])
    return df, regimes


@pytest.fixture(scope="module")
def small_single_participant():
    """A small single-participant DDM dataset for fast build tests."""
    data = hssm.simulate_data(
        model="ddm",
        theta={"v": 1.0, "a": 0.8, "z": 0.5, "t": 0.3},
        size=60,
        random_state=1,
        output_df=False,
    ).astype("float32")
    return pd.DataFrame(data, columns=["rt", "response"])


def make_panel(n_participants, t_each, seed=0, theta=None):
    """Build a balanced long-format panel of DDM data."""
    theta = theta or {"v": 0.8, "a": 0.9, "z": 0.5, "t": 0.3}
    frames = []
    for p in range(n_participants):
        d = hssm.simulate_data(
            model="ddm",
            theta=theta,
            size=t_each,
            random_state=seed + p,
            output_df=False,
        )
        sub = pd.DataFrame(d, columns=["rt", "response"])
        sub["participant_id"] = p
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def panel():
    """Three participants of DDM data, 25 trials each.

    A module that needs other participant ids defines its own ``panel``.
    """
    return make_panel(PANEL_PEOPLE, 25, seed=3)


@contextlib.contextmanager
def _float64():
    """Set PyTensor's floatX to float64 and turn on JAX's x64, then restore both.

    Unlike ``hssm.set_floatX``, it writes no environment variables, so nothing
    it sets outlives the block.
    """
    prev_floatx, prev_x64 = pytensor.config.floatX, jax.config.jax_enable_x64
    pytensor.config.floatX = "float64"
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        pytensor.config.floatX = prev_floatx
        jax.config.update("jax_enable_x64", prev_x64)


@pytest.fixture
def pin_float64():
    """Run a test in float64, the precision its tolerances assume, then restore.

    Other test modules call ``hssm.set_floatX("float32")`` when they are
    imported, so without this the precision would depend on which modules the
    worker collected.  A module opts in with ``pytestmark =
    pytest.mark.usefixtures("pin_float64")``; a float32 case inside it sets
    float32 itself, with ``pytensor.config.change_flags(floatX="float32")``,
    which restores everything it changes (``hssm.set_floatX`` also writes
    environment variables that outlive the test).
    """
    with _float64():
        yield


@pytest.fixture(scope="module")
def pin_float64_module():
    """Pin float64 as :func:`pin_float64` does, until the module's last test.

    For a module-scoped fixture that fits a model, which pytest sets up before
    any function-scoped fixture, so before :func:`pin_float64`: the fit fixture
    requests this one.
    """
    with _float64():
        yield


def assert_loose_recovery(idata, truth, max_rmse, group_vars, person_vars):
    """Assert the slow tests' loose recovery (design §11.2) on ``max_rmse``'s blocks.

    In each block: at least half the true values inside their equal-tailed 90%
    intervals and a posterior-mean RMSE below the block's bound.  Every R-hat of
    ``group_vars`` and ``person_vars`` must be below 1.1.  Logs the coverage
    counts, RMSEs, divergences and largest R-hats, and returns the recovery and
    convergence reports.
    """
    rec = recovery_report(idata, truth, blocks=tuple(max_rmse))
    counts = {
        name: (f"{b['n_covered']}/{b['n_values']}", round(b["rmse"], 3))
        for name, b in rec.items()
    }
    conv = convergence_report(idata, group_vars, person_vars)
    _log.info(
        "coverage and RMSE %s; divergences %d; max R-hat group %.3f, person %.3f",
        counts,
        conv["divergences"],
        conv["group"]["max_rhat"],
        conv["person"]["max_rhat"],
    )
    for name, bound in max_rmse.items():
        assert rec[name]["n_covered"] >= rec[name]["n_values"] / 2, counts
        assert rec[name]["rmse"] < bound, counts
    for level in ("group", "person"):
        assert conv[level]["max_rhat"] < 1.1, conv[level]["worst"]
    return rec, conv


def fit_like(draws: dict, divergences=0, n_chains=4, n_draws=500):
    """A DataTree with the given posterior draws and a diverging stat.

    Each value of ``draws`` is ``(chain, draw, ...)``.  The first ``divergences``
    draws, counting chain by chain, are marked diverging.
    """
    data_vars = {}
    for name, value in draws.items():
        dims = ("chain", "draw", *(f"{name}_dim_{i}" for i in range(value.ndim - 2)))
        data_vars[name] = (dims, value)
    diverging = np.zeros((n_chains, n_draws), dtype=bool)
    diverging.flat[:divergences] = True
    return xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(data_vars),
            "sample_stats": xr.Dataset({"diverging": (("chain", "draw"), diverging)}),
        }
    )


def draws_around(truth_value, sd, rng, n_chains=4, n_draws=500, shift=0.0):
    """Fake draws ``(n_chains, n_draws, ...)``: the value plus ``shift`` plus noise.

    The noise is normal with SD ``sd``, from one call to ``rng``.
    """
    value = np.asarray(truth_value, dtype=float)
    noise = rng.standard_normal((n_chains, n_draws, *value.shape))
    return value + shift + sd * noise


def random_stochastic(rng, shape):
    """Random row-stochastic arrays of ``shape``, entries bounded away from 0."""
    raw = rng.uniform(0.05, 1.0, size=shape)
    return raw / raw.sum(axis=-1, keepdims=True)


def ragged_panel():
    """Three participants of DDM data, with 30, 20 and 30 trials."""
    panel = make_panel(3, 30)
    # Participant 1 keeps 20 of its 30 trials.
    drop = (panel["participant_id"] == 1) & (
        panel.groupby("participant_id").cumcount() >= 20
    )
    return panel[~drop].reset_index(drop=True)


def hand_built_posterior(model, *, n_chains=2, n_draws=6, per_person_P=False, seed=5):
    """A hand-built posterior for a v-switching DDM, in ``model``'s pooling and K.

    ``P`` is global, ``(chain, draw, K, K)``, or with ``per_person_P`` one per
    participant, ``(chain, draw, N, K, K)``.
    """
    rng = np.random.default_rng(seed)
    K, N = model.K, model.n_participants
    lead = (n_chains, n_draws)
    no_pooling = isinstance(model.model_config.pooling, NoPooling)
    person = (N,) if no_pooling else ()
    dims = ("p",) if no_pooling else ()
    v = np.sort(rng.normal(0.5, 0.8, size=lead + person + (K,)), axis=-1)
    data = {
        "v": (("chain", "draw", *dims, "v_dim"), v),
        "a": (("chain", "draw", *dims), rng.uniform(0.7, 1.1, lead + person)),
        "z": (("chain", "draw", *dims), rng.uniform(0.4, 0.6, lead + person)),
        "t": (("chain", "draw", *dims), rng.uniform(0.05, 0.15, lead + person)),
    }
    if per_person_P:
        P = random_stochastic(rng, lead + (N, K, K))
        data["P"] = (("chain", "draw", "p", "P_dim_0", "P_dim_1"), P)
    else:
        P = random_stochastic(rng, lead + (K, K))
        data["P"] = (("chain", "draw", "P_dim_0", "P_dim_1"), P)
    coords = {"chain": np.arange(n_chains), "draw": np.arange(n_draws)}
    return xr.DataTree.from_dict({"posterior": xr.Dataset(data, coords=coords)})
