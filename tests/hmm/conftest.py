"""Fixtures and helpers for the RSSSM (regime-switching SSM) test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest

import hssm
from hssm.likelihoods import DDM

# Tutorial ground truth (docs/tutorials/hmm_ddm_regime_switching.ipynb).
TUTORIAL_TRUE_PARAMS = {
    0: {"v": 1.5, "a": 0.8, "z": 0.5, "t": 0.3},  # attentive
    1: {"v": 0.2, "a": 0.8, "z": 0.5, "t": 0.3},  # distracted
}
TUTORIAL_P = np.array([[0.95, 0.05], [0.10, 0.90]])
TUTORIAL_PI0 = np.array([0.8, 0.2])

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
