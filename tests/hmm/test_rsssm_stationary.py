"""The stationary starting state: ``initial_distribution="stationary"``.

Each participant's first regime is drawn from the stationary distribution of
their transition matrix, ``pi0 P = pi0`` (one ``pi0`` for a global P).  It is
computed on logs by the GTH algorithm (``hssm.hmm.utils``), which keeps its
precision when the stay probabilities are near 1 and stays finite, with its
gradient, however rare the switches.

Covered here:

- ``log_stationary_distribution`` and ``stationary_distribution``: ``pi P =
  pi`` for K = 2, 3 and 4, batched; the K = 2 closed form; exact values
  (rational arithmetic) at stays near 1, on NumPy and in a graph; logs of
  entries below the smallest float; NaN when regime 0 cannot be reached; the
  gradient against finite differences on PyTensor's Python VM and JAX, in
  float64 and float32, and at logit gaps up to 800 on the Python VM and JAX
  (and Numba, in the slow suite).
- The model: ``pi0`` is a deterministic of P and equals the exact stationary
  distribution, also at stays near 1; the ``hmm_loglik`` Potential equals that
  of a model with the same ``pi0`` fixed; the gradient matches finite
  differences; compiled, the log-density and gradient are finite and ``pi0``
  exact; in float32 the forward pass runs in float64, as with ``"uniform"``,
  and the gradient at rare switches stays finite and close to float64's.
- The default (``"uniform"``) still hands the forward pass 0.6.0's constant
  ``log(1 / K)``, so existing fits keep their numbers.
- ``compute_log_likelihood``, ``infer_regimes`` and ``plot_regime_recovery``
  use each draw's stationary ``pi0``, for a global P (also given as (1, K,
  K)) and a per-participant P, also when a regime is never left; a
  non-finite P raises.
- The option's validation, the config path and ``repr``.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
import xarray as xr
from pytensor.tensor.special import log_softmax
from pytensor.tensor.variable import TensorConstant

from hssm import RSSSM
from hssm.hmm import RSSSMConfig, StationaryInitialDistribution
from hssm.hmm.likelihoods import builder
from hssm.hmm.rsssm import _describe_initial_distribution
from hssm.hmm.specs import (
    DirichletInitialDistribution,
    FixedInitialDistribution,
    UniformInitialDistribution,
    resolve_initial_distribution,
)
from hssm.hmm.utils import log_stationary_distribution, stationary_distribution

from . import reference_v060 as v060
from .conftest import (
    compiled_mode,
    eval_at_point,
    hand_built_posterior,
    make_panel,
    ragged_panel,
    random_stochastic,
)

pytestmark = pytest.mark.usefixtures("pin_float64")

_EPS = np.finfo(np.float64).eps


def _exact_fractions(P: np.ndarray) -> list[Fraction]:
    """The stationary distribution of one (K, K) ``P`` in rational arithmetic.

    Solves ``pi Q = 0``, ``sum(pi) = 1`` exactly, where ``Q`` is ``P - I``
    with its diagonal written as minus the row's off-diagonal entries (the
    entries are exact rationals, so nothing rounds).
    """
    K = P.shape[0]
    p = [[Fraction(float(P[i, j])) for j in range(K)] for i in range(K)]
    for i in range(K):
        p[i][i] = -sum(p[i][j] for j in range(K) if j != i)
    # Rows 0..K-2 of Q^T pi = 0, then sum(pi) = 1; Gauss-Jordan elimination.
    rows = [[p[j][i] for j in range(K)] + [Fraction(0)] for i in range(K - 1)]
    rows.append([Fraction(1)] * K + [Fraction(1)])
    for c in range(K):
        pivot = next(r for r in range(c, K) if rows[r][c] != 0)
        rows[c], rows[pivot] = rows[pivot], rows[c]
        for r in range(K):
            if r != c and rows[r][c] != 0:
                f = rows[r][c] / rows[c][c]
                rows[r] = [x - f * y for x, y in zip(rows[r], rows[c])]
    return [rows[i][K] / rows[i][i] for i in range(K)]


def _exact_stationary(P: np.ndarray) -> np.ndarray:
    return np.array([float(x) for x in _exact_fractions(P)])


def _exact_log_stationary(P: np.ndarray) -> np.ndarray:
    """Exact logs, also of entries below the smallest float."""
    return np.array(
        [math.log(x.numerator) - math.log(x.denominator) for x in _exact_fractions(P)]
    )


def _precision_rtol(P: np.ndarray) -> float:
    """The relative error the log-domain GTH keeps for one (K, K) ``P``.

    Four machine epsilons per unit of ``|log P_min|``, ``P_min`` being the
    smallest off-diagonal entry: the error comes from representing tiny
    probabilities by their logs.  Measured errors stay below one epsilon per
    unit (K = 2 to 8, switch probabilities 1e-15 to 1e-1).
    """
    off = P[~np.eye(P.shape[-1], dtype=bool)]
    return 4 * _EPS * max(1.0, -np.log(off.min()))


def _sticky(rng, K: int, switch: float, shape=()) -> np.ndarray:
    """Random (..., K, K) matrices whose rows switch with total probability ~ switch.

    The switch probability is spread unevenly over the other regimes.  The
    off-diagonal entries carry full relative precision, as the Dirichlet's
    simplex transform gives them, and the diagonal is 1 minus their sum.
    """
    P = np.zeros((*shape, K, K))
    off = ~np.eye(K, dtype=bool)
    total = switch * rng.uniform(0.2, 5.0, size=(*shape, K, 1))
    split = rng.dirichlet(np.full(K - 1, 0.5), size=(*shape, K))
    P[..., off] = (total * split).reshape(*shape, K * (K - 1))
    P[..., ~off] = 1.0 - P[..., off].reshape(*shape, K, K - 1).sum(axis=-1)
    return P


def _birth_death(K: int, up: float, down: float) -> np.ndarray:
    """A chain that moves up with probability ``up`` and down with ``down``.

    Its stationary distribution is proportional to ``(up / down) ** k``.
    """
    P = np.zeros((K, K))
    for k in range(K - 1):
        P[k, k + 1] = up
        P[k + 1, k] = down
    P[np.diag_indices(K)] = 1.0 - P.sum(axis=1)
    return P


def _evaluate(P: np.ndarray, symbolic: bool) -> np.ndarray:
    """``stationary_distribution(P)`` on NumPy, or in a graph on the Python VM."""
    if not symbolic:
        return stationary_distribution(P)
    sym = pt.tensor("P", shape=(None,) * (P.ndim - 2) + P.shape[-2:], dtype="float64")
    return pytensor.function([sym], stationary_distribution(sym))(P)


_MODES = {"vm": None, "numba": "NUMBA", "jax": "JAX"}


def _grad_fn(K: int, weights: np.ndarray, mode: str):
    """``d (weights . log pi) / d logits``, P a row-wise softmax of ``logits``.

    The rows are a softmax as the Dirichlet's simplex transform gives them, so
    ``log P`` is a log-softmax, as in the model.  In ``floatX``.
    """
    floatx = pytensor.config.floatX
    logits = pt.tensor("logits", shape=(K, K), dtype=floatx)
    log_pi = log_stationary_distribution(log_softmax(logits, axis=-1))
    out = pt.dot(weights.astype(floatx), log_pi)
    return pytensor.function([logits], pytensor.grad(out, logits), mode=_MODES[mode])


def _finite_differences(logits0: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Central differences of ``weights . log pi`` in the logits, in float64."""
    K = logits0.shape[0]

    def f(x):
        log_P = x - x.max(axis=-1, keepdims=True)
        log_P = log_P - np.log(np.exp(log_P).sum(axis=-1, keepdims=True))
        return weights @ log_stationary_distribution(log_P)

    h = 1e-6
    fd = np.zeros((K, K))
    for idx in np.ndindex(K, K):
        step = np.zeros((K, K))
        step[idx] = h
        fd[idx] = (f(logits0 + step) - f(logits0 - step)) / (2 * h)
    return fd


# ---------------------------------------------------------------------------
# The stationary distribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("symbolic", [False, True], ids=["numpy", "pytensor"])
@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("batch", [(), (5,)], ids=["(K, K)", "(N, K, K)"])
def test_pi_P_equals_pi(K, batch, symbolic):
    """pi is a distribution and a left fixed point of P, per matrix."""
    P = random_stochastic(np.random.default_rng(K), (*batch, K, K))
    pi = _evaluate(P, symbolic)
    assert pi.shape == (*batch, K)
    assert np.all(np.isfinite(pi)) and np.all(pi > 0)
    np.testing.assert_allclose(pi.sum(axis=-1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(
        np.einsum("...j,...jk->...k", pi, P), pi, rtol=1e-13, atol=1e-15
    )


@pytest.mark.parametrize("symbolic", [False, True], ids=["numpy", "pytensor"])
def test_k2_closed_form(symbolic):
    """At K = 2, pi = (1 - P11, 1 - P00) / (2 - P00 - P11)."""
    P = random_stochastic(np.random.default_rng(0), (20, 2, 2))
    p00, p11 = P[:, 0, 0], P[:, 1, 1]
    formula = np.stack([1 - p11, 1 - p00], axis=-1) / (2 - p00 - p11)[:, None]
    got = _evaluate(P, symbolic)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, formula, rtol=1e-12)


@pytest.mark.parametrize("symbolic", [False, True], ids=["numpy", "pytensor"])
@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("switch", [1e-2, 1e-6, 1e-10, 1e-14])
def test_stays_near_one_keep_full_precision(K, switch, symbolic):
    """Every entry of pi is exact to a few epsilons per unit of |log P_min|.

    Solving (P^T - I) pi = 0 with a row of ones forms 1 - P_kk and loses
    digits as the switches get rarer: on these matrices its relative error is
    up to 5e-7 to 5e-6 at switch probabilities of 1e-10 and 5e-3 to 0.4 at
    1e-14 (K = 2 to 4).  The GTH elimination does not subtract; on logs, its
    error grows only with |log P_min|, to about 1e-14 at 1e-14.
    """
    rng = np.random.default_rng(int(-np.log10(switch)))
    Ps = _sticky(rng, K, switch, shape=(20,))
    got = _evaluate(Ps, symbolic)
    assert np.all(np.isfinite(got))
    for P, pi in zip(Ps, got):
        np.testing.assert_allclose(
            pi, _exact_stationary(P), rtol=_precision_rtol(P), atol=0
        )


@pytest.mark.parametrize("floatx", ["float64", "float32"])
@pytest.mark.parametrize(
    ("K", "down"), [(5, 1e-10), (3, 1e-20)], ids=["K5-down1e-10", "K3-down1e-20"]
)
def test_log_of_entries_below_the_smallest_float(K, down, floatx):
    """log pi is finite and exact where pi_0 is below float32's smallest normal.

    A chain that mostly moves up has pi_k proportional to (up / down) ** k:
    pi_0 is 1.6e-39 at K = 5 and 4e-40 at K = 3, while every entry of P is an
    ordinary float32.  On logs nothing overflows.
    """
    P = _birth_death(K, up=0.5, down=down)
    exact = _exact_log_stationary(P)
    with np.errstate(divide="ignore"):  # log(0) = -inf: moves that never happen
        log_P = np.log(P)
    with pytensor.config.change_flags(floatX=floatx):
        sym = pt.tensor("log_P", shape=(K, K), dtype=floatx)
        fn = pytensor.function([sym], log_stationary_distribution(sym))
        got = fn(log_P.astype(floatx))
    assert np.all(np.isfinite(got))
    # float32 rounds log P itself, by about 6e-8 per unit of |log P|.
    atol = 1e-12 if floatx == "float64" else 1e-4
    np.testing.assert_allclose(got, exact, rtol=0, atol=atol)
    np.testing.assert_allclose(
        log_stationary_distribution(log_P), exact, rtol=0, atol=1e-12
    )


def test_nan_when_regime_0_cannot_be_reached():
    """The elimination needs regime 0 to be reachable from every regime.

    With regime 1 never left, pi = (0, 1) is unique, but the elimination divides
    by regime 1's probability of reaching regime 0, which is 0: the result is
    NaN, as the docstring says.  With the regimes swapped it is exact.  The
    post-hoc path floors exact zeros (see
    ``test_posthoc_with_a_regime_that_is_never_left``).
    """
    with np.errstate(invalid="ignore"):
        pi = stationary_distribution([[0.7, 0.3], [0.0, 1.0]])
    assert np.isnan(pi[1])
    np.testing.assert_array_equal(
        stationary_distribution([[1.0, 0.0], [0.3, 0.7]]), [1.0, 0.0]
    )


@pytest.mark.parametrize("floatx", ["float64", "float32"])
@pytest.mark.parametrize("mode", ["vm", "jax"])
@pytest.mark.parametrize("K", [2, 3])
def test_gradient_matches_finite_differences(K, mode, floatx):
    """d log pi / d P, through the simplex, matches central differences.

    P is a row-wise softmax of logits, as the Dirichlet's transform gives it,
    and the scalar is a weighted sum of log pi.  The reference is float64.
    """
    rng = np.random.default_rng(10 + K)
    logits0 = rng.normal(0.0, 1.5, size=(K, K))
    weights = rng.normal(size=K)
    with pytensor.config.change_flags(floatX=floatx):
        got = _grad_fn(K, weights, mode)(logits0.astype(floatx))
    fd = _finite_differences(logits0, weights)
    assert np.all(np.isfinite(got))
    tol = 1e-6 if floatx == "float64" else 1e-4
    np.testing.assert_allclose(got, fd, rtol=tol, atol=tol)


@pytest.mark.parametrize("floatx", ["float64", "float32"])
@pytest.mark.parametrize(
    "mode", ["vm", pytest.param("numba", marks=pytest.mark.slow), "jax"]
)
def test_gradient_finite_however_rare_the_switches(mode, floatx):
    """At logit gaps up to 800 (switch probabilities down to e^-800, far below
    the smallest float), the gradient is finite and matches finite differences.

    The rows have different gaps, so regime 2's switches are the rarest: there
    a linear-domain elimination lost its gradient, which divided by the square
    of the rate of leaving.  Numba runs the same arithmetic as the Python VM
    and costs 10 to 25 s to compile on a cold cache, so its case is slow.
    """
    K = 3
    rng = np.random.default_rng(3)
    weights = rng.normal(size=K)
    with pytensor.config.change_flags(floatX=floatx):
        fn = _grad_fn(K, weights, mode)
        for gap in (30.0, 60.0, 200.0, 800.0):
            logits0 = np.diag(gap * np.array([0.5, 0.75, 1.0])) + rng.normal(
                0.0, 1.0, size=(K, K)
            )
            logits0 = logits0.astype(floatx)
            got = fn(logits0)
            assert np.all(np.isfinite(got)), (gap, got)
            np.testing.assert_allclose(
                got,
                _finite_differences(logits0.astype(np.float64), weights),
                rtol=1e-4,
                atol=1e-4,
            )


def test_compiles_under_jax():
    """The elimination is plain arithmetic, so PyTensor's JAX backend runs it."""
    P = _sticky(np.random.default_rng(1), 3, 1e-8, shape=(4,))
    sym = pt.tensor("P", shape=(None, 3, 3), dtype="float64")
    fn = pytensor.function([sym], stationary_distribution(sym), mode="JAX")
    got = fn(P)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, stationary_distribution(P), rtol=1e-14)


@pytest.mark.parametrize("shape", [(3,), (2, 3), (3, 3, 2)])
def test_rejects_non_square_input(shape):
    with pytest.raises(ValueError, match=r"must have shape \(\.\.\., K, K\)"):
        stationary_distribution(np.ones(shape))


@pytest.mark.parametrize("shape", [(None, None), (None, 3), (3, None), (5, 2, 3)])
def test_rejects_a_graph_without_both_lengths(shape):
    """Both of the last two lengths must be known and equal.

    A run-time (4, 3) input to a (None, 3) graph would otherwise be sliced into
    the stationary distribution of its first 3 rows, without an error.
    """
    with pytest.raises(ValueError, match="both known when the graph is built"):
        stationary_distribution(pt.tensor("P", shape=shape, dtype="float64"))


# ---------------------------------------------------------------------------
# The option and its validation
# ---------------------------------------------------------------------------


def test_resolves_the_shorthand():
    assert isinstance(
        resolve_initial_distribution("stationary"), StationaryInitialDistribution
    )
    spec = StationaryInitialDistribution()
    assert resolve_initial_distribution(spec) is spec


@pytest.mark.parametrize("value", ["Stationary", "stationary ", "equilibrium", ""])
def test_unknown_string_is_rejected(value):
    """A misspelt option names the valid ones instead of a type error."""
    match = r"Unknown initial_distribution .*'uniform', 'stationary'"
    with pytest.raises(ValueError, match=match):
        resolve_initial_distribution(value)
    with pytest.raises(ValueError, match=match):
        RSSSM(
            data=make_panel(1, 20).drop(columns="participant_id"),
            model="ddm",
            K=2,
            switching_params=["v"],
            initial_distribution=value,
        )


def test_class_instead_of_an_instance_is_rejected():
    match = r"got the class StationaryInitialDistribution; pass an instance"
    with pytest.raises(TypeError, match=match):
        resolve_initial_distribution(StationaryInitialDistribution)


@pytest.mark.parametrize("name", ["stationary", "Uniform"])
def test_prior_dict_naming_a_shorthand_is_rejected(name):
    with pytest.raises(ValueError, match=f"pass the string '{name.lower()}'"):
        resolve_initial_distribution({"name": name})


def test_unsupported_input_lists_the_options():
    match = (
        r"type <class 'float'>; use one of 'uniform', 'stationary' .*"
        r"StationaryInitialDistribution\(\.\.\.\)"
    )
    with pytest.raises(TypeError, match=match):
        resolve_initial_distribution(0.5)


def test_repr_names_the_initial_distribution():
    """``print(model)`` says which starting state the fit assumes."""
    assert "Initial distribution: stationary (pi0 P = pi0)" in repr(_model())
    uniform = UniformInitialDistribution()
    fixed = FixedInitialDistribution([0.8, 0.2])
    dirichlet = DirichletInitialDistribution(alpha=2.0)
    assert _describe_initial_distribution(uniform, 2) == "uniform"
    assert _describe_initial_distribution(fixed, 2) == "fixed [0.8, 0.2]"
    assert _describe_initial_distribution(dirichlet, 2) == "Dirichlet(alpha=[2.0, 2.0])"


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


def _model(K=2, pooling="full", initial_distribution="stationary"):
    return RSSSM(
        data=ragged_panel(),
        model="ddm",
        K=K,
        switching_params=["v"],
        pooling=pooling,
        initial_distribution=initial_distribution,
        participant_col="participant_id",
    )


def _moved_point(model, seed, scale=0.5):
    """The initial point, moved at random.

    The initial P is the symmetric prior mean, whose stationary distribution
    is uniform, so a test there could not tell the options apart.
    """
    rng = np.random.default_rng(seed)
    return {
        name: (value + scale * rng.standard_normal(np.shape(value))).astype(value.dtype)
        for name, value in model.pymc_model.initial_point().items()
    }


def _simplex_values(logits: np.ndarray) -> np.ndarray:
    """The free values of P's simplex transform that give each row ``logits``.

    The transform's row logits are its K - 1 free values followed by minus
    their sum; a softmax ignores a common shift, so subtracting each row's
    mean logit gives the free values for any logits.
    """
    centred = logits - logits.mean(axis=-1, keepdims=True)
    return centred[..., :-1]


def _sticky_point(model):
    """The initial point with stays near 1, unevenly across rows.

    Row k's logits are its gap on the diagonal and 0 to -3 elsewhere; the gaps
    25, 29 and 32 give switch probabilities of 3e-15 to 3e-12 that differ
    from row to row, so that pi0 is not uniform.
    """
    point = model.pymc_model.initial_point()
    K = model.K
    logits = np.tile(np.linspace(0.0, -3.0, K), (K, 1))
    logits[np.diag_indices(K)] = np.array([25.0, 29.0, 32.0])[:K]
    point["P_simplex__"] = _simplex_values(logits).astype(point["P_simplex__"].dtype)
    return point


def _assert_pi0_exact(pi0: np.ndarray, P: np.ndarray) -> None:
    assert np.all(np.isfinite(pi0))
    np.testing.assert_allclose(
        pi0, _exact_stationary(P), rtol=_precision_rtol(P), atol=0
    )


@pytest.mark.parametrize("pooling", ["full", "none"])
@pytest.mark.parametrize("K", [2, 3])
def test_pi0_is_a_deterministic_of_P(K, pooling):
    """pi0 is the exact stationary distribution of P, also at stays near 1;
    no parameter is added."""
    model = _model(K, pooling)
    uniform = _model(K, pooling, initial_distribution="uniform")
    pymc_model = model.pymc_model
    assert [rv.name for rv in pymc_model.free_RVs] == [
        rv.name for rv in uniform.pymc_model.free_RVs
    ]
    assert [d.name for d in pymc_model.deterministics] == ["pi0"]

    for point in (_moved_point(model, seed=K), _sticky_point(model)):
        P = eval_at_point(model, pymc_model["P"], point)
        pi0 = eval_at_point(model, pymc_model["pi0"], point)
        assert pi0.shape == (K,)  # P is global under both poolings
        _assert_pi0_exact(pi0, P)
    assert np.ptp(pi0) > 0.1  # the sticky point's pi0 is far from uniform


@pytest.mark.parametrize("pooling", ["full", "none"])
@pytest.mark.parametrize("K", [2, 3])
def test_hmm_loglik_equals_a_fixed_pi0_at_matched_values(K, pooling):
    """At a point, the Potential is that of a model with this pi0 fixed.

    The two models share their free variables, so one point serves both; a
    uniform pi0 gives a different value there.
    """
    model = _model(K, pooling)
    point = _moved_point(model, seed=K)
    pi0 = eval_at_point(model, model.pymc_model["pi0"], point)
    fixed = _model(K, pooling, initial_distribution=FixedInitialDistribution(pi0))
    uniform = _model(K, pooling, initial_distribution="uniform")

    def loglik(m):
        return float(eval_at_point(m, m.pymc_model["hmm_loglik"], point))

    assert np.isfinite(loglik(model)) and np.isfinite(loglik(fixed))
    np.testing.assert_allclose(loglik(model), loglik(fixed), rtol=1e-12)
    assert abs(loglik(model) - loglik(uniform)) > 1e-3


@pytest.mark.parametrize("K", [2, 3])
def test_dlogp_matches_finite_differences(K):
    """The model's gradient in P's free values matches central differences.

    It runs through the simplex transform, the stationary distribution, the
    log of pi0 and the forward pass.  On PyTensor's Python VM;
    ``compile_dlogp`` applies the rewrites that keep it finite there.
    """
    model = _model(K)
    pymc_model = model.pymc_model
    point = _moved_point(model, seed=20 + K)
    logp = pymc_model.compile_logp()
    dlogp = pymc_model.compile_dlogp(vars=[pymc_model["P"]])
    got = dlogp(point).reshape(point["P_simplex__"].shape)

    h = 1e-6
    fd = np.zeros_like(got)
    for idx in np.ndindex(got.shape):
        up, down = dict(point), dict(point)
        up["P_simplex__"] = point["P_simplex__"].copy()
        down["P_simplex__"] = point["P_simplex__"].copy()
        up["P_simplex__"][idx] += h
        down["P_simplex__"][idx] -= h
        fd[idx] = (logp(up) - logp(down)) / (2 * h)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, fd, rtol=1e-6, atol=1e-6)


def test_logp_gradient_and_pi0_compiled():
    """Compiled in PyTensor's default mode, as PyMC's and nutpie's samplers
    compile it, the log-density and its gradient are finite and ``pi0`` is the
    exact stationary distribution, at a moved point and at stays near 1; all
    three agree with the Python VM's.

    A single compiled case: K = 3 runs every step K = 2 does, and each compiled
    graph costs about a minute on a cold cache.
    """
    model = _model(K=3, pooling="none")
    pymc_model = model.pymc_model
    pi0, P = pymc_model.replace_rvs_by_values([pymc_model["pi0"], pymc_model["P"]])
    outputs = [pymc_model.logp(), pymc_model.dlogp(), pi0, P]
    with compiled_mode():
        compiled = pymc_model.compile_fn(outputs)
    on_vm = pymc_model.compile_fn(outputs)
    for point in (_moved_point(model, seed=3), _sticky_point(model)):
        logp, grad, pi0_value, P_value = compiled(point)
        vm_logp, vm_grad, vm_pi0, _ = on_vm(point)
        # assert_allclose treats NaN == NaN; require finite numbers first.
        assert np.isfinite(logp) and np.isfinite(vm_logp)
        assert np.all(np.isfinite(grad)) and np.all(np.isfinite(vm_grad))
        _assert_pi0_exact(pi0_value, P_value)
        _assert_pi0_exact(vm_pi0, P_value)
        np.testing.assert_allclose(logp, vm_logp, rtol=1e-10)
        np.testing.assert_allclose(grad, vm_grad, rtol=1e-8, atol=1e-8)


def test_float32():
    """Under floatX = float32 the model builds, its forward pass runs in
    float64 as with ``"uniform"``, and its gradient at rare switches is finite
    and close to float64's.

    At ``P_simplex__ = [[30], [-30]]`` regime 1 leaves with probability e^-60
    (1e-26), and the mirror point makes regime 0's switches rare: a
    linear-domain elimination squared that rate in its gradient, which
    underflowed in float32.  Precision is set with ``change_flags``, which
    restores it, unlike ``hssm.set_floatX``.
    """
    reference = {}
    for floatx in ("float64", "float32"):
        with pytensor.config.change_flags(floatX=floatx):
            model = _model(K=2)
            pymc_model = model.pymc_model
            assert pymc_model["pi0"].dtype == floatx
            assert pymc_model["hmm_loglik"].dtype == "float64"
            point = _moved_point(model, seed=0)
            assert np.isfinite(pymc_model.compile_logp()(point))
            dlogp = pymc_model.compile_dlogp(vars=[pymc_model["P"]])
            for sign in (1.0, -1.0):
                point["P_simplex__"] = np.array([[30.0], [-30.0]], dtype=floatx) * sign
                grad = dlogp(point)
                assert np.all(np.isfinite(grad)), (floatx, sign, grad)
                want = reference.setdefault(sign, grad)
                np.testing.assert_allclose(
                    grad, want, rtol=1e-4, atol=1e-4 * np.abs(want).max()
                )


def test_per_participant_P_gives_one_pi0_per_participant():
    """In the graph, an (N, K, K) P gives an (N, K) pi0, the per-participant
    shape the forward pass takes.

    The model's P is global until per-participant transition matrices land, so
    the node is built directly from such a P.
    """
    model = _model(K=3, pooling="none")
    Ps = random_stochastic(np.random.default_rng(9), (3, 3, 3))
    with pm.Model():
        log_pi0 = model._make_log_pi0(
            StationaryInitialDistribution(), 3, pt.log(pt.as_tensor_variable(Ps))
        )
    assert log_pi0.type.shape == (3, 3)
    got = np.exp(log_pi0.eval())
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, stationary_distribution(Ps), rtol=1e-14)


@pytest.mark.parametrize(
    "spec", [StationaryInitialDistribution(), "stationary"], ids=["spec", "string"]
)
def test_config_path_builds_the_same_model(spec):
    """A hand-built RSSSMConfig takes the spec dataclass or the shorthand."""
    data = ragged_panel()
    granular = _model()
    config = RSSSMConfig(
        model_name="rsssm_ddm",
        model="ddm",
        K=2,
        switching_params=["v"],
        initial_distribution=spec,
    )
    from_config = RSSSM(
        data=data, model_config=config, participant_col="participant_id"
    )
    assert isinstance(
        from_config.model_config.initial_distribution, StationaryInitialDistribution
    )
    point = _moved_point(granular, seed=3)
    for name in ("pi0", "hmm_loglik"):
        want = eval_at_point(granular, granular.pymc_model[name], point)
        assert np.all(np.isfinite(want))
        np.testing.assert_array_equal(
            want, eval_at_point(from_config, from_config.pymc_model[name], point)
        )


def test_config_path_rejects_an_unknown_shorthand():
    """``validate`` resolves the shorthand, so a bad one fails with the
    option's own message rather than a type error after the data are padded."""
    config = RSSSMConfig(
        model_name="rsssm_ddm",
        model="ddm",
        K=2,
        switching_params=["v"],
        initial_distribution="equilibrium",
    )
    with pytest.raises(ValueError, match="Unknown initial_distribution"):
        RSSSM(
            data=ragged_panel(), model_config=config, participant_col="participant_id"
        )


# ---------------------------------------------------------------------------
# The default keeps 0.6.0's numbers
# ---------------------------------------------------------------------------

_OMITTED = object()


@pytest.mark.parametrize(
    "initial_distribution",
    [_OMITTED, None, "uniform", UniformInitialDistribution()],
    ids=["omitted", "None", "uniform", "dataclass"],
)
@pytest.mark.parametrize("pooling", ["full", "none"])
def test_default_hands_the_forward_pass_v060_log_pi0(
    monkeypatch, initial_distribution, pooling
):
    """The uniform default still passes 0.6.0's constant log(1 / K), unchanged.

    ``test_rsssm_logp_and_gradient_are_bit_identical_to_v060`` checks that the
    forward pass gives 0.6.0's log-density and gradient bit for bit from the
    same inputs; this checks that the default's ``log_pi0`` input is still
    that constant, with no new variable in the model.
    """
    captured = []
    real = builder.forward_log_marginal

    def spy(log_em, log_P, log_pi0, mask=None):
        captured.append(log_pi0)
        return real(log_em, log_P, log_pi0, mask)

    monkeypatch.setattr(builder, "forward_log_marginal", spy)
    kwargs = {}
    if initial_distribution is not _OMITTED:
        kwargs["initial_distribution"] = initial_distribution
    model = RSSSM(
        data=ragged_panel(),
        model="ddm",
        K=3,
        switching_params=["v"],
        pooling=pooling,
        participant_col="participant_id",
        **kwargs,
    )
    (log_pi0,) = captured
    assert isinstance(log_pi0, TensorConstant)
    assert log_pi0.dtype == "float64"
    np.testing.assert_array_equal(log_pi0.data, np.log(np.full(3, 1.0 / 3)))
    assert "pi0" not in model.pymc_model.named_vars


# ---------------------------------------------------------------------------
# Per-trial log-likelihood, regime recovery and its plot
# ---------------------------------------------------------------------------


def _posterior_at(model, points):
    """A one-chain posterior whose draws are the model's free variables at `points`."""
    pymc_model = model.pymc_model
    rvs = pymc_model.free_RVs
    graphs = pymc_model.replace_rvs_by_values(rvs)
    fn = pymc_model.compile_fn(
        graphs, inputs=pymc_model.value_vars, on_unused_input="ignore"
    )
    draws = [fn(p) for p in points]
    data = {}
    for i, rv in enumerate(rvs):
        values = np.stack([np.asarray(d[i]) for d in draws])[None]
        dims = (
            "chain",
            "draw",
            *(f"{rv.name}_dim_{j}" for j in range(values.ndim - 2)),
        )
        data[rv.name] = (dims, values)
    coords = {"chain": [0], "draw": np.arange(len(points))}
    return xr.DataTree.from_dict({"posterior": xr.Dataset(data, coords=coords)})


@pytest.mark.parametrize("pooling", ["full", "none"])
@pytest.mark.parametrize("K", [2, 3])
def test_log_likelihood_sums_to_the_models_potential(K, pooling):
    """Each draw's per-trial terms add up to the sampler's ``hmm_loglik``.

    The sampler computes pi0 in the graph and the post-hoc path from the
    draw's P, so this checks that the two agree.
    """
    model = _model(K, pooling)
    points = [_moved_point(model, seed=s) for s in range(3)]
    idata = _posterior_at(model, points)
    model.compute_log_likelihood(idata)
    ll = idata["log_likelihood"]["obs"].values  # (1, draws, n_obs)
    assert np.all(np.isfinite(ll))
    for d, point in enumerate(points):
        potential = float(eval_at_point(model, model.pymc_model["hmm_loglik"], point))
        assert np.isfinite(potential)
        np.testing.assert_allclose(ll[0, d].sum(), potential, rtol=1e-12)


def _closed_form_log_pi0(model, posterior, c, d, n):
    """Participant n's log pi0 from the K = 2 closed form, not from GTH."""
    P = np.asarray(posterior["P"].values[c, d], dtype=float)
    P = P[n] if P.ndim == 3 else P
    pi0 = np.array([P[1, 0], P[0, 1]]) / (P[0, 1] + P[1, 0])
    return np.log(pi0 + 1e-300)


@pytest.mark.parametrize(
    "per_person_P", [False, True], ids=["global-P", "per-person-P"]
)
def test_posthoc_uses_each_draws_stationary_pi0(monkeypatch, per_person_P):
    """compute_log_likelihood and infer_regimes start each participant's filter
    from the stationary distribution of that draw's P (theirs, when P is per
    participant).

    The reference is 0.6.0's NumPy loop, one participant at a time, with pi0
    from the K = 2 closed form; the regimes match for a seed.
    """
    model = _model(K=2, pooling="none")
    idata = hand_built_posterior(model, per_person_P=per_person_P)
    monkeypatch.setattr(v060, "_log_pi0_np", _closed_form_log_pi0)

    model.compute_log_likelihood(idata)
    got = idata["log_likelihood"]["obs"].values
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(
        got, v060.log_likelihood_np(model, idata), rtol=1e-12, atol=1e-12
    )
    regimes = model.infer_regimes(idata, n_draws=8, seed=4)["posterior_regimes"]
    want = v060.regimes_np(model, idata, n_draws=8, seed=4)
    np.testing.assert_array_equal(regimes["regimes"].values, want)


def _posthoc(model, idata, n_draws, seed):
    """The per-trial terms and FFBS regimes of ``model`` on ``idata``."""
    model.compute_log_likelihood(idata)
    ll = idata["log_likelihood"]["obs"].values.copy()
    regimes = model.infer_regimes(idata, n_draws=n_draws, seed=seed)
    return ll, regimes["posterior_regimes"]["regimes"].values


def test_posthoc_equals_a_fixed_pi0_model_when_P_is_fixed():
    """With one P in every draw, the results are those of a model with its
    stationary pi0 fixed: the same per-trial terms and the same regimes.

    At K = 3, so it checks the general elimination, not the K = 2 form.
    """
    model = _model(K=3)
    points = [_moved_point(model, seed=s) for s in range(5)]
    for point in points:  # one P, moved away from the symmetric prior mean
        point["P_simplex__"] = points[0]["P_simplex__"]
    idata = _posterior_at(model, points)
    P = idata["posterior"]["P"].values[0, 0]
    fixed = _model(
        K=3, initial_distribution=FixedInitialDistribution(stationary_distribution(P))
    )
    ll, regimes = _posthoc(model, idata, n_draws=5, seed=1)
    fixed_ll, fixed_regimes = _posthoc(fixed, idata, n_draws=5, seed=1)
    assert np.all(np.isfinite(ll))
    # The fixed model takes pi0 back from exp(log pi0): equal up to rounding.
    np.testing.assert_allclose(ll, fixed_ll, rtol=1e-13)
    np.testing.assert_array_equal(regimes, fixed_regimes)


@pytest.mark.parametrize(
    ("P", "pi0"),
    [([[0.7, 0.3], [0.0, 1.0]], [0.0, 1.0]), ([[1.0, 0.0], [0.3, 0.7]], [1.0, 0.0])],
    ids=["regime-1-never-left", "regime-0-never-left"],
)
def test_posthoc_with_a_regime_that_is_never_left(P, pi0):
    """A posterior P with a regime that is never left, as an oracle or a
    what-if P can have, gives the results of a model starting in that regime,
    whichever regime it is.

    The post-hoc filter floors an exact-zero transition at 1e-300, and so does
    the stationary distribution it starts from, which is then finite.
    """
    model = _model(K=2, pooling="none")
    idata = hand_built_posterior(model, n_chains=1, n_draws=3)
    idata["posterior"]["P"] = xr.DataArray(
        np.broadcast_to(np.asarray(P), (1, 3, 2, 2)), dims=("chain", "draw", "i", "j")
    )
    fixed = _model(K=2, pooling="none", initial_distribution=pi0)
    ll, regimes = _posthoc(model, idata, n_draws=3, seed=2)
    fixed_ll, fixed_regimes = _posthoc(fixed, idata, n_draws=3, seed=2)
    assert np.all(np.isfinite(ll))
    np.testing.assert_allclose(ll, fixed_ll, rtol=1e-12)
    np.testing.assert_array_equal(regimes, fixed_regimes)


def test_posthoc_rejects_a_non_finite_P():
    """A draw whose P is not a finite stochastic matrix raises, naming the
    draw, instead of returning NaN terms."""
    model = _model(K=2, pooling="none")
    idata = hand_built_posterior(model, n_chains=1, n_draws=3)
    P = idata["posterior"]["P"].values.copy()
    P[0, 1, 1] = np.nan
    idata["posterior"]["P"] = xr.DataArray(P, dims=("chain", "draw", "i", "j"))
    with pytest.raises(ValueError, match=r"`P` at chain 0, draw 1 is not finite"):
        model.compute_log_likelihood(idata)


def test_posthoc_takes_a_shared_P_as_1KK():
    """A shared posterior P given as (chain, draw, 1, K, K) gives the results
    of the same P as (chain, draw, K, K): pi0 comes from the P that
    ``_log_P_for_draw`` checks, and broadcasts to every participant."""
    model = _model(K=3, pooling="none")
    idata = hand_built_posterior(model, n_chains=1, n_draws=3)
    ll, regimes = _posthoc(model, idata, n_draws=3, seed=2)
    P = idata["posterior"]["P"].values[:, :, None]
    idata["posterior"]["P"] = xr.DataArray(P, dims=("chain", "draw", "q", "i", "j"))
    ll_1KK, regimes_1KK = _posthoc(model, idata, n_draws=3, seed=2)
    assert np.all(np.isfinite(ll))
    np.testing.assert_array_equal(ll_1KK, ll)
    np.testing.assert_array_equal(regimes_1KK, regimes)


def test_plot_regime_recovery_with_stationary_pi0():
    import matplotlib

    matplotlib.use("Agg")

    model = _model(K=2, pooling="none")
    idata = hand_built_posterior(model, per_person_P=True)
    regimes = model.infer_regimes(idata, n_draws=6, seed=0)
    ax = model.plot_regime_recovery(regimes, participant=1)
    assert len(ax.collections) > 0  # the stackplot rendered

    # Without `regimes_idata`, it runs infer_regimes on the model's posterior.
    model._inference_obj = idata
    ax = model.plot_regime_recovery(participant=2, n_draws=4, seed=0)
    assert len(ax.collections) > 0
