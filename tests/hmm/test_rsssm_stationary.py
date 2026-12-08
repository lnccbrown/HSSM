"""The stationary starting state: ``initial_distribution="stationary"``.

Each participant's first regime is drawn from the stationary distribution of
their transition matrix, ``pi0 P = pi0`` (one ``pi0`` for a global P).  The
distribution is computed by the GTH algorithm (``hssm.hmm.utils``), which keeps
full precision when the stay probabilities are near 1.

Covered here:

- ``stationary_distribution``: ``pi P = pi`` for K = 2, 3 and 4, batched; the
  K = 2 closed form; exact values (rational arithmetic) at stays near 1; its
  gradient against finite differences.
- The model: ``pi0`` is a deterministic of P, the ``hmm_loglik`` Potential
  equals that of a model with the same ``pi0`` fixed, and the log-density and
  its gradient are finite compiled, also at stays near 1.
- The default (``"uniform"``) still hands the forward pass 0.6.0's constant
  ``log(1 / K)``, so existing fits keep their numbers.
- ``compute_log_likelihood``, ``infer_regimes`` and ``plot_regime_recovery``
  use each draw's stationary ``pi0``, for a global and a per-participant P.
- An unknown ``initial_distribution`` string raises ``ValueError``.
"""

from __future__ import annotations

from fractions import Fraction

import jax
import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
import xarray as xr
from pytensor.tensor.special import softmax
from pytensor.tensor.variable import TensorConstant

import hssm
from hssm import RSSSM
from hssm.hmm import RSSSMConfig, StationaryInitialDistribution
from hssm.hmm.likelihoods import builder
from hssm.hmm.specs import (
    FixedInitialDistribution,
    UniformInitialDistribution,
    resolve_initial_distribution,
)
from hssm.hmm.utils import stationary_distribution

from . import reference_v060 as v060
from .conftest import compiled_mode, eval_at_point, make_panel
from .test_rsssm_per_person_p import _posterior, _ragged_panel, _random_stochastic


@pytest.fixture(autouse=True)
def _float64():
    """Run each test in float64, the precision its tolerances assume, then restore.

    Other test modules call ``hssm.set_floatX("float32")`` when they are
    imported, so without this the precision would depend on which modules the
    worker collected.  ``test_builds_under_float32`` sets float32 itself.
    """
    prev_floatx, prev_x64 = pytensor.config.floatX, jax.config.jax_enable_x64
    pytensor.config.floatX = "float64"
    jax.config.update("jax_enable_x64", True)
    yield
    pytensor.config.floatX = prev_floatx
    jax.config.update("jax_enable_x64", prev_x64)


def _exact_stationary(P: np.ndarray) -> np.ndarray:
    """The stationary distribution of one (K, K) ``P`` in rational arithmetic.

    Solves ``pi Q = 0``, ``sum(pi) = 1`` exactly, where ``Q`` is ``P - I``
    with its diagonal written as minus the row's off-diagonal entries (the
    entries are exact rationals, so only the final division rounds).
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
    return np.array([float(rows[i][K] / rows[i][i]) for i in range(K)])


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


def _evaluate(P: np.ndarray, symbolic: bool) -> np.ndarray:
    if not symbolic:
        return stationary_distribution(P)
    sym = pt.tensor("P", shape=(None,) * (P.ndim - 2) + P.shape[-2:], dtype="float64")
    return pytensor.function([sym], stationary_distribution(sym))(P)


# ---------------------------------------------------------------------------
# The stationary distribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("symbolic", [False, True], ids=["numpy", "pytensor"])
@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("batch", [(), (5,)], ids=["(K, K)", "(N, K, K)"])
def test_pi_P_equals_pi(K, batch, symbolic):
    """pi is a distribution and a left fixed point of P, per matrix."""
    P = _random_stochastic(np.random.default_rng(K), (*batch, K, K))
    pi = _evaluate(P, symbolic)
    assert pi.shape == (*batch, K)
    assert np.all(pi > 0)
    np.testing.assert_allclose(pi.sum(axis=-1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(
        np.einsum("...j,...jk->...k", pi, P), pi, rtol=1e-13, atol=1e-15
    )


@pytest.mark.parametrize("symbolic", [False, True], ids=["numpy", "pytensor"])
def test_k2_closed_form(symbolic):
    """At K = 2, pi = (1 - P11, 1 - P00) / (2 - P00 - P11) (math §3.4)."""
    P = _random_stochastic(np.random.default_rng(0), (20, 2, 2))
    p00, p11 = P[:, 0, 0], P[:, 1, 1]
    formula = np.stack([1 - p11, 1 - p00], axis=-1) / (2 - p00 - p11)[:, None]
    np.testing.assert_allclose(_evaluate(P, symbolic), formula, rtol=1e-12)


@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("switch", [1e-2, 1e-6, 1e-10, 1e-14])
def test_stays_near_one_keep_full_precision(K, switch):
    """Every entry of pi is exact to a few ulps, however sticky the chain.

    Solving (P^T - I) pi = 0 with a row of ones forms 1 - P_kk and loses
    digits as the switches get rarer: on these matrices its relative error
    is up to 5e-7 to 5e-6 at switch probabilities of 1e-10 and 2e-4 to 1e-3 at
    1e-12 (K = 2 to 4).  The GTH elimination does not subtract.
    """
    rng = np.random.default_rng(int(-np.log10(switch)))
    for P in _sticky(rng, K, switch, shape=(20,)):
        np.testing.assert_allclose(
            stationary_distribution(P), _exact_stationary(P), rtol=1e-14
        )


@pytest.mark.parametrize("K", [2, 3])
def test_gradient_matches_finite_differences(K):
    """d pi / d P, through the simplex, matches central differences.

    P is a row-wise softmax of logits, as the Dirichlet's transform gives it,
    and the scalar is a weighted sum of log pi.
    """
    rng = np.random.default_rng(10 + K)
    logits0 = rng.normal(0.0, 1.5, size=(K, K))
    weights = rng.normal(size=K)

    logits = pt.tensor("logits", shape=(K, K), dtype="float64")
    pi = stationary_distribution(softmax(logits, axis=-1))
    grad = pytensor.function(
        [logits], pytensor.grad(pt.dot(weights, pt.log(pi)), logits)
    )

    def f(x):
        P = np.exp(x - x.max(axis=-1, keepdims=True))
        return weights @ np.log(
            stationary_distribution(P / P.sum(axis=-1, keepdims=True))
        )

    h = 1e-6
    fd = np.zeros((K, K))
    for idx in np.ndindex(K, K):
        step = np.zeros((K, K))
        step[idx] = h
        fd[idx] = (f(logits0 + step) - f(logits0 - step)) / (2 * h)
    got = grad(logits0)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, fd, rtol=1e-6, atol=1e-9)


def test_compiles_under_jax():
    """The elimination is plain arithmetic, so PyTensor's JAX backend runs it."""
    P = _sticky(np.random.default_rng(1), 3, 1e-8, shape=(4,))
    sym = pt.tensor("P", shape=(None, 3, 3), dtype="float64")
    fn = pytensor.function([sym], stationary_distribution(sym), mode="JAX")
    np.testing.assert_allclose(fn(P), stationary_distribution(P), rtol=1e-14)


@pytest.mark.parametrize("shape", [(3,), (2, 3), (3, 3, 2)])
def test_rejects_non_square_input(shape):
    with pytest.raises(ValueError, match=r"must have shape \(\.\.\., K, K\)"):
        stationary_distribution(np.ones(shape))


def test_rejects_unknown_K_in_a_graph():
    with pytest.raises(ValueError, match="K known when the graph is built"):
        stationary_distribution(pt.tensor("P", shape=(None, None), dtype="float64"))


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


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


def _model(K=2, pooling="full", initial_distribution="stationary"):
    return RSSSM(
        data=_ragged_panel(),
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


def _sticky_point(model):
    """The initial point with stay probabilities within ~1e-12 of 1."""
    point = model.pymc_model.initial_point()
    K = model.K
    # The Dirichlet's transform: each row's logits are its K - 1 free values
    # followed by minus their sum.  These give every row the logits
    # 27 * (e_k - 1 / K), so each switch has probability ~exp(-27) = 2e-12.
    point["P_simplex__"] = 27.0 * np.eye(K, K - 1) - 27.0 / K
    return point


@pytest.mark.parametrize("pooling", ["full", "none"])
@pytest.mark.parametrize("K", [2, 3])
def test_pi0_is_a_deterministic_of_P(K, pooling):
    """pi0 is the stationary distribution of P; no parameter is added."""
    model = _model(K, pooling)
    uniform = _model(K, pooling, initial_distribution="uniform")
    pymc_model = model.pymc_model
    assert [rv.name for rv in pymc_model.free_RVs] == [
        rv.name for rv in uniform.pymc_model.free_RVs
    ]
    assert [d.name for d in pymc_model.deterministics] == ["pi0"]

    point = _moved_point(model, seed=K)
    P = eval_at_point(model, pymc_model["P"], point)
    pi0 = eval_at_point(model, pymc_model["pi0"], point)
    assert pi0.shape == (K,)  # P is global under both poolings
    np.testing.assert_allclose(pi0, stationary_distribution(P), rtol=1e-14)
    np.testing.assert_allclose(pi0 @ P, pi0, rtol=1e-13)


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

    assert np.isfinite(loglik(model))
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


@pytest.mark.parametrize(("K", "pooling"), [(2, "full"), (3, "none")])
def test_logp_and_gradient_finite_compiled(K, pooling):
    """Compiled as the PyMC sampler compiles it, the log-density and its
    gradient are finite, at a moved point and at stays within ~1e-12 of 1, and
    agree with the Python VM's."""
    model = _model(K, pooling)
    pymc_model = model.pymc_model
    outputs = [pymc_model.logp(), pymc_model.dlogp()]
    with compiled_mode():
        compiled = pymc_model.compile_fn(outputs)
    on_vm = pymc_model.compile_fn(outputs)
    for point in (_moved_point(model, seed=K), _sticky_point(model)):
        (logp, grad), (vm_logp, vm_grad) = compiled(point), on_vm(point)
        # assert_allclose treats NaN == NaN; require finite numbers first.
        assert np.isfinite(logp) and np.isfinite(vm_logp)
        assert np.all(np.isfinite(grad)) and np.all(np.isfinite(vm_grad))
        np.testing.assert_allclose(logp, vm_logp, rtol=1e-10)
        np.testing.assert_allclose(grad, vm_grad, rtol=1e-8, atol=1e-8)


def test_per_participant_P_gives_one_pi0_per_participant():
    """In the graph, an (N, K, K) P gives an (N, K) pi0, the per-participant
    shape the forward pass takes.

    The model's P is global until per-participant transition matrices land, so
    the node is built directly from such a P.
    """
    model = _model(K=3, pooling="none")
    Ps = _random_stochastic(np.random.default_rng(9), (3, 3, 3))
    with pm.Model():
        log_pi0 = model._make_log_pi0(
            StationaryInitialDistribution(), 3, pt.as_tensor_variable(Ps)
        )
    assert log_pi0.type.shape == (3, 3)
    np.testing.assert_allclose(
        np.exp(log_pi0.eval()), stationary_distribution(Ps), rtol=1e-14
    )


def test_config_path_builds_the_same_model():
    """A hand-built RSSSMConfig takes the spec dataclass."""
    data = _ragged_panel()
    granular = _model()
    config = RSSSMConfig(
        model_name="rsssm_ddm",
        model="ddm",
        K=2,
        switching_params=["v"],
        initial_distribution=StationaryInitialDistribution(),
    )
    from_config = RSSSM(
        data=data, model_config=config, participant_col="participant_id"
    )
    point = _moved_point(granular, seed=3)
    for name in ("pi0", "hmm_loglik"):
        np.testing.assert_array_equal(
            eval_at_point(granular, granular.pymc_model[name], point),
            eval_at_point(from_config, from_config.pymc_model[name], point),
        )


def test_builds_under_float32():
    prev = pytensor.config.floatX
    hssm.set_floatX("float32", update_jax=True)
    try:
        model = _model(K=3)
        pymc_model = model.pymc_model
        assert pymc_model["pi0"].dtype == "float32"
        point = _moved_point(model, seed=0)
        assert np.isfinite(pymc_model.compile_logp()(point))
    finally:
        hssm.set_floatX(prev, update_jax=True)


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
        data=_ragged_panel(),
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
    for d, point in enumerate(points):
        potential = float(eval_at_point(model, model.pymc_model["hmm_loglik"], point))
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
    idata = _posterior(model, per_person_P=per_person_P)
    monkeypatch.setattr(v060, "_log_pi0_np", _closed_form_log_pi0)

    model.compute_log_likelihood(idata)
    np.testing.assert_allclose(
        idata["log_likelihood"]["obs"].values,
        v060.log_likelihood_np(model, idata),
        rtol=1e-12,
        atol=1e-12,
    )
    got = model.infer_regimes(idata, n_draws=8, seed=4)["posterior_regimes"]
    want = v060.regimes_np(model, idata, n_draws=8, seed=4)
    np.testing.assert_array_equal(got["regimes"].values, want)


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
    results = []
    for m in (model, fixed):
        m.compute_log_likelihood(idata)
        ll = idata["log_likelihood"]["obs"].values.copy()
        regimes = m.infer_regimes(idata, n_draws=5, seed=1)["posterior_regimes"]
        results.append((ll, regimes["regimes"].values))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_array_equal(results[0][1], results[1][1])


def test_plot_regime_recovery_with_stationary_pi0():
    import matplotlib

    matplotlib.use("Agg")

    model = _model(K=2, pooling="none")
    idata = _posterior(model, per_person_P=True)
    regimes = model.infer_regimes(idata, n_draws=6, seed=0)
    ax = model.plot_regime_recovery(regimes, participant=1)
    assert len(ax.collections) > 0  # the stackplot rendered

    # Without `regimes_idata`, it runs infer_regimes on the model's posterior.
    model._inference_obj = idata
    ax = model.plot_regime_recovery(participant=2, n_draws=4, seed=0)
    assert len(ax.collections) > 0
