"""Per-participant P in the forward pass, FFBS and per-trial log-likelihood.

The forward recursion takes ``log_P`` as ``(K, K)``/``(1, K, K)`` (one matrix
for everybody) or ``(N, K, K)`` (one per participant), and ``log_pi0`` as
``(K,)`` or ``(N, K)``.  The post-hoc per-trial log-likelihood and FFBS run the
same scan, compiled and batched over participants and posterior draws.

Parity is checked against HSSM 0.6.0's code, vendored in ``reference_v060``:

- a global P gives 0.6.0's log-density and gradient bit for bit, compiled;
- distinct per-participant matrices give what one 0.6.0 run per participant
  gives;
- the batched per-trial log-likelihood and FFBS give 0.6.0's NumPy results
  (the same regimes for a seed), on the Python VM and, in one case, compiled.
"""

from __future__ import annotations

import jax
import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
import xarray as xr

from hssm import RSSSM
from hssm.hmm import ffbs
from hssm.hmm.likelihoods import builder
from hssm.hmm.likelihoods.forward import forward_filter, forward_log_marginal
from hssm.hmm.specs import NoPooling

from . import reference_v060 as v060
from .conftest import compiled_mode, make_panel

K = 2


@pytest.fixture(autouse=True)
def _float64():
    """Run each test in float64, the precision its tolerances assume, then restore.

    Other test modules call ``hssm.set_floatX("float32")`` when they are
    imported, so without this the precision would depend on which modules the
    worker collected.  The float32 parity cases set float32 themselves.
    """
    prev_floatx, prev_x64 = pytensor.config.floatX, jax.config.jax_enable_x64
    pytensor.config.floatX = "float64"
    jax.config.update("jax_enable_x64", True)
    yield
    pytensor.config.floatX = prev_floatx
    jax.config.update("jax_enable_x64", prev_x64)


_PRECISIONS = pytest.mark.parametrize("float_x", ["float64", "float32"])


def _random_stochastic(rng, shape):
    raw = rng.uniform(0.05, 1.0, size=shape)
    return raw / raw.sum(axis=-1, keepdims=True)


def _ragged_mask(N, T):
    """Participant 1 stops after 2/3 of the trials (an unbalanced panel)."""
    mask = np.ones((N, T))
    mask[1, (2 * T) // 3 :] = 0.0
    return mask


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


def test_shared_P_in_every_shape_gives_one_marginal():
    """(K, K), (1, K, K), a tiled (N, K, K), (K,) and a tiled (N, K) agree."""
    rng = np.random.default_rng(0)
    N, T = 3, 12
    log_em = pt.as_tensor_variable(rng.normal(size=(N, T, K)))
    log_P = np.log(_random_stochastic(rng, (K, K)))
    log_pi0 = np.log(_random_stochastic(rng, (K,)))
    mask = pt.as_tensor_variable(_ragged_mask(N, T))

    def marginal(lp, lpi):
        return float(forward_log_marginal(log_em, lp, lpi, mask).eval())

    reference = marginal(log_P, log_pi0)
    variants = [
        (log_P[None], log_pi0),
        (np.tile(log_P, (N, 1, 1)), log_pi0),
        (log_P, np.tile(log_pi0, (N, 1))),
        (np.tile(log_P, (N, 1, 1)), np.tile(log_pi0, (N, 1))),
    ]
    for lp, lpi in variants:
        np.testing.assert_allclose(marginal(lp, lpi), reference, rtol=1e-12)


@pytest.mark.parametrize(
    ("log_P_shape", "log_pi0_shape", "match"),
    [
        ((K,), (K,), "`log_P` must have shape"),
        ((1, 1, K, K), (K,), "`log_P` must have shape"),
        ((2, K, K), (K,), "`log_P` has 2 rows"),
        ((K, K), (1, 1, K), "`log_pi0` must have shape"),
        ((K, K), (2, K), "`log_pi0` has 2 rows"),
    ],
)
def test_forward_rejects_wrong_shapes(log_P_shape, log_pi0_shape, match):
    log_em = pt.as_tensor_variable(np.zeros((3, 5, K)))
    with pytest.raises(ValueError, match=match):
        forward_log_marginal(
            log_em, pt.zeros(log_P_shape), pt.zeros(log_pi0_shape), pt.ones((3, 5))
        )


def test_participant_axis_of_unknown_length_must_have_N_rows():
    """A per-participant input whose length is unknown at build is checked at run.

    Against a one-participant emission, three rows of ``pi0`` (or ``P``) would
    otherwise broadcast into three runs and return their sum.  One row is the
    single participant's own, so a ``(None, K, K)`` P at N = 1 gives the value
    and gradient of the same matrix passed as ``(K, K)``.
    """
    rng = np.random.default_rng(9)
    T = 6
    log_em = pt.as_tensor_variable(rng.normal(size=(1, T, K)))  # static (1, T, K)
    log_P = np.log(_random_stochastic(rng, (K, K)))
    log_pi0 = np.log(_random_stochastic(rng, (K,)))

    some_pi0 = pt.tensor("log_pi0", shape=(None, K))
    some_P = pt.tensor("log_P", shape=(None, K, K))
    by_pi0 = pytensor.function(
        [some_pi0], forward_log_marginal(log_em, log_P, some_pi0)
    )
    marginal = forward_log_marginal(log_em, some_P, log_pi0)
    by_P = pytensor.function([some_P], [marginal, pytensor.grad(marginal, some_P)])
    shared_P = pt.matrix("shared_P")
    shared = forward_log_marginal(log_em, shared_P, log_pi0)
    want_value, want_grad = pytensor.function(
        [shared_P], [shared, pytensor.grad(shared, shared_P)]
    )(log_P)

    np.testing.assert_allclose(by_pi0(log_pi0[None]), want_value, rtol=1e-12)
    value, grad = by_P(log_P[None])
    assert np.isfinite(value) and np.all(np.isfinite(grad))
    np.testing.assert_allclose(value, want_value, rtol=1e-12)
    np.testing.assert_allclose(grad, want_grad[None], rtol=1e-12)
    # The error type depends on the backend (SpecifyShape's assertion here).
    with pytest.raises((AssertionError, ValueError)):
        by_pi0(np.tile(log_pi0, (3, 1)))
    with pytest.raises((AssertionError, ValueError)):
        by_P(np.tile(log_P, (3, 1, 1)))


def test_forward_accepts_a_numpy_emission():
    """A NumPy emission works as a tensor one does, as it did in 0.6.0."""
    rng = np.random.default_rng(10)
    N, T = 3, 8
    em = rng.normal(size=(N, T, K))
    log_P = np.log(_random_stochastic(rng, (K, K)))
    log_pi0 = np.log(_random_stochastic(rng, (K,)))
    mask = _ragged_mask(N, T)
    want = forward_log_marginal(pt.as_tensor_variable(em), log_P, log_pi0, mask)
    got = forward_log_marginal(em, log_P, log_pi0, mask)
    np.testing.assert_array_equal(got.eval(), want.eval())
    log_c, _ = forward_filter(em, log_P, log_pi0, mask)
    assert log_c.eval().shape == (N, T)


# ---------------------------------------------------------------------------
# A global P is bit-identical to 0.6.0 (compiled), value and gradient
# ---------------------------------------------------------------------------


def _value_and_grads(marginal, wrt):
    return [marginal, *pytensor.grad(marginal, wrt)]


def test_global_P_as_1KK_is_bit_identical_to_v060():
    """The forward pass with P as (1, K, K) is 0.6.0's, value and gradient.

    Both are compiled in PyTensor's default mode, the one PyMC's own NUTS runs.
    The gradient is taken with respect to the emission, P and pi0 (through
    their logs, as the model does).  Checked in float32, where a reordered
    gradient sum shows in the last bit; each compiled case costs about a
    minute, and the model-level test below covers the model's (K, K) P in both
    precisions.
    """
    float_x = "float32"
    rng = np.random.default_rng(1)
    N, T = 3, 40
    log_em = pt.tensor("log_em", shape=(N, T, K), dtype=float_x)
    P = pt.tensor("P", shape=(K, K), dtype=float_x)
    pi0 = pt.tensor("pi0", shape=(K,), dtype=float_x)
    mask = pt.tensor("mask", shape=(N, T), dtype=float_x)
    inputs, wrt = [log_em, P, pi0, mask], [log_em, P, pi0]

    new = forward_log_marginal(log_em, pt.log(P)[None], pt.log(pi0), mask)
    old = v060.forward_log_marginal(log_em, pt.log(P), pt.log(pi0), mask)
    with compiled_mode():
        new_fn = pytensor.function(inputs, _value_and_grads(new, wrt))
        old_fn = pytensor.function(inputs, _value_and_grads(old, wrt))

    # Emissions in the realistic SSM range; one participant ends early.
    point = [
        np.asarray(x, dtype=float_x)
        for x in (
            rng.uniform(-18.0, -1.0, size=(N, T, K)),
            _random_stochastic(rng, (K, K)),
            _random_stochastic(rng, (K,)),
            _ragged_mask(N, T),
        )
    ]
    got, want = new_fn(*point), old_fn(*point)
    for g, w in zip(got, want):
        # assert_array_equal treats NaN == NaN; require finite numbers first.
        assert np.all(np.isfinite(g)) and np.all(np.isfinite(w))
        np.testing.assert_array_equal(g, w)


def _parity_models(monkeypatch, **kwargs):
    """The same RSSSM built on today's forward pass and on 0.6.0's."""
    new = RSSSM(**kwargs)
    calls = []

    def v060_forward(log_em, log_P, log_pi0, mask=None):
        calls.append(log_P)
        return v060.forward_log_marginal(log_em, log_P, log_pi0, mask)

    with monkeypatch.context() as m:
        m.setattr(builder, "forward_log_marginal", v060_forward)
        old = RSSSM(**kwargs)
    # The reference really ran 0.6.0's code, on the model's (K, K) global P.
    assert [lp.ndim for lp in calls] == [2]
    return new, old


def _logp_and_dlogp_fn(model):
    pymc_model = model.pymc_model
    return pymc_model.compile_fn([pymc_model.logp(), pymc_model.dlogp()])


def _points(model, seed):
    """The initial point and a seeded perturbation of it."""
    rng = np.random.default_rng(seed)
    ip = model.pymc_model.initial_point()
    moved = {
        name: (value + 0.1 * rng.standard_normal(np.shape(value))).astype(value.dtype)
        for name, value in ip.items()
    }
    return [ip, moved]


def _ragged_panel():
    panel = make_panel(3, 30)
    # Participant 1 keeps 20 of its 30 trials.
    drop = (panel["participant_id"] == 1) & (
        panel.groupby("participant_id").cumcount() >= 20
    )
    return panel[~drop].reset_index(drop=True)


@_PRECISIONS
@pytest.mark.parametrize("pooling", ["full", "none"])
def test_rsssm_logp_and_gradient_are_bit_identical_to_v060(
    monkeypatch, pooling, float_x
):
    """An RSSSM's log-density and its gradient are 0.6.0's, compiled.

    The model passes its global ``(K, K)`` P to the forward pass; the reference
    model runs 0.6.0's forward pass on the same graph.  Checked at the initial
    point and at a perturbed one, on an unbalanced panel, in float64 and in
    float32 (where a reordered gradient sum would show in the last bit).
    """
    with pytensor.config.change_flags(floatX=float_x):
        new, old = _parity_models(
            monkeypatch,
            data=_ragged_panel(),
            model="ddm",
            K=K,
            switching_params=["v"],
            pooling=pooling,
            participant_col="participant_id",
        )
        with compiled_mode():
            new_fn, old_fn = _logp_and_dlogp_fn(new), _logp_and_dlogp_fn(old)
        points = _points(new, seed=2)
    for point in points:
        (new_logp, new_grad), (old_logp, old_grad) = new_fn(point), old_fn(point)
        assert all(np.asarray(v).dtype == float_x for v in point.values())
        assert np.isfinite(new_logp) and np.isfinite(old_logp)
        assert np.all(np.isfinite(new_grad)) and np.all(np.isfinite(old_grad))
        np.testing.assert_array_equal(new_logp, old_logp)
        np.testing.assert_array_equal(new_grad, old_grad)


# ---------------------------------------------------------------------------
# Distinct per-participant P match per-participant runs
# ---------------------------------------------------------------------------


def test_per_person_P_matches_per_person_runs():
    """With (N, K, K) P and (N, K) pi0, each participant gets their own run.

    The joint marginal is the sum of one 0.6.0 run per participant on their own
    P and pi0, and so is its gradient, participant by participant.  The joint
    function is compiled in PyTensor's default mode, as a sampler would run it;
    the per-participant references run on the Python VM, which is cheaper and
    finite for the forward pass alone.  Both sides are checked finite first.
    """
    rng = np.random.default_rng(3)
    N, T = 3, 25
    em = rng.uniform(-6.0, 0.0, size=(N, T, K))
    Ps = _random_stochastic(rng, (N, K, K))
    pi0s = _random_stochastic(rng, (N, K))
    mask = _ragged_mask(N, T)

    log_em = pt.tensor("log_em", shape=(N, T, K), dtype="float64")
    P = pt.tensor("P", shape=(N, K, K), dtype="float64")
    pi0 = pt.tensor("pi0", shape=(N, K), dtype="float64")
    m = pt.tensor("mask", shape=(N, T), dtype="float64")
    joint = forward_log_marginal(log_em, pt.log(P), pt.log(pi0), m)
    with compiled_mode():
        joint_fn = pytensor.function(
            [log_em, P, pi0, m], _value_and_grads(joint, [log_em, P, pi0])
        )
    value, g_em, g_P, g_pi0 = joint_fn(em, Ps, pi0s, mask)

    log_em1 = pt.tensor("log_em1", shape=(1, T, K), dtype="float64")
    P1 = pt.tensor("P1", shape=(K, K), dtype="float64")
    pi01 = pt.tensor("pi01", shape=(K,), dtype="float64")
    m1 = pt.tensor("mask1", shape=(1, T), dtype="float64")
    single = v060.forward_log_marginal(log_em1, pt.log(P1), pt.log(pi01), m1)
    single_fn = pytensor.function(
        [log_em1, P1, pi01, m1], _value_and_grads(single, [log_em1, P1, pi01])
    )
    runs = [single_fn(em[n : n + 1], Ps[n], pi0s[n], mask[n : n + 1]) for n in range(N)]

    # assert_allclose treats NaN == NaN; require finite numbers first.
    for got in (value, g_em, g_P, g_pi0, *(x for r in runs for x in r)):
        assert np.all(np.isfinite(got))
    np.testing.assert_allclose(value, sum(r[0] for r in runs), rtol=1e-12)
    np.testing.assert_allclose(g_em, np.concatenate([r[1] for r in runs]), rtol=1e-12)
    np.testing.assert_allclose(g_P, np.stack([r[2] for r in runs]), rtol=1e-12)
    np.testing.assert_allclose(g_pi0, np.stack([r[3] for r in runs]), rtol=1e-12)


def test_forward_filter_terms_per_person():
    """Per-trial terms with per-person P equal each participant's own run."""
    rng = np.random.default_rng(4)
    N, T = 3, 15
    em = rng.normal(size=(N, T, K))
    log_P = np.log(_random_stochastic(rng, (N, K, K)))
    log_pi0 = np.log(_random_stochastic(rng, (N, K)))
    mask = _ragged_mask(N, T)

    log_c, log_alpha = forward_filter(
        pt.as_tensor_variable(em),
        pt.as_tensor_variable(log_P),
        pt.as_tensor_variable(log_pi0),
        pt.as_tensor_variable(mask),
    )
    log_c, log_alpha = log_c.eval(), log_alpha.eval()
    for n in range(N):
        Tn = int(mask[n].sum())
        alpha = v060.forward_filter_np(em[n, :Tn], log_P[n], log_pi0[n])
        np.testing.assert_allclose(
            log_c[n, :Tn], v060.per_trial_delta_np(alpha), rtol=1e-12, atol=1e-12
        )
        # The filter is normalised; 0.6.0's NumPy one was not.
        normalised = alpha - np.logaddexp.reduce(alpha, axis=1, keepdims=True)
        np.testing.assert_allclose(log_alpha[n, :Tn], normalised, atol=1e-12)
        # Padded trials add nothing.
        np.testing.assert_allclose(log_c[n, Tn:], 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# The batched per-trial log-likelihood and FFBS match 0.6.0's NumPy loops
# ---------------------------------------------------------------------------


def _posterior(model, *, n_chains=2, n_draws=6, per_person_P=False, seed=5):
    """A hand-built posterior for a v-switching DDM in ``model``'s pooling."""
    rng = np.random.default_rng(seed)
    N = model.n_participants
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
        P = _random_stochastic(rng, lead + (N, K, K))
        data["P"] = (("chain", "draw", "p", "P_dim_0", "P_dim_1"), P)
    else:
        P = _random_stochastic(rng, lead + (K, K))
        data["P"] = (("chain", "draw", "P_dim_0", "P_dim_1"), P)
    coords = {"chain": np.arange(n_chains), "draw": np.arange(n_draws)}
    return xr.DataTree.from_dict({"posterior": xr.Dataset(data, coords=coords)})


def _single_participant_model():
    df = make_panel(1, 50).drop(columns="participant_id")
    return RSSSM(data=df, model="ddm", K=K, switching_params=["v"])


def _ragged_no_pooling_model():
    return RSSSM(
        data=_ragged_panel(),
        model="ddm",
        K=K,
        switching_params=["v"],
        pooling="none",
        participant_col="participant_id",
    )


_POSTHOC_CASES = [
    pytest.param(_single_participant_model, False, id="full-pooling"),
    pytest.param(_ragged_no_pooling_model, False, id="no-pooling-ragged"),
    pytest.param(_ragged_no_pooling_model, True, id="per-person-P"),
]


@pytest.mark.parametrize(("make_model", "per_person_P"), _POSTHOC_CASES)
def test_batched_log_likelihood_matches_v060_numpy(make_model, per_person_P):
    """compute_log_likelihood gives 0.6.0's NumPy per-trial terms.

    With a per-participant P the reference runs 0.6.0's loop on each
    participant's own matrix.
    """
    model = make_model()
    idata = _posterior(model, per_person_P=per_person_P)
    model.compute_log_likelihood(idata)
    got = idata["log_likelihood"]["obs"].values
    want = v060.log_likelihood_np(model, idata)
    assert got.shape == want.shape == (2, 6, int(model._mask.sum()))
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("make_model", "per_person_P"), _POSTHOC_CASES)
def test_infer_regimes_draws_v060_regimes_for_a_seed(make_model, per_person_P):
    """infer_regimes draws the regimes 0.6.0's loop drew for the same seed.

    The batched sampler reads the random stream in 0.6.0's order (draw,
    participant, then each participant's trials backwards), and each
    categorical draw inverts the CDF as ``Generator.choice`` does.
    """
    model = make_model()
    idata = _posterior(model, per_person_P=per_person_P)
    got = model.infer_regimes(idata, n_draws=8, seed=11)["posterior_regimes"]
    want = v060.regimes_np(model, idata, n_draws=8, seed=11)
    np.testing.assert_array_equal(got["regimes"].values, want)


def test_compiled_posthoc_matches_v060():
    """The compiled post-hoc path, the one users run, gives 0.6.0's results.

    The other post-hoc parity tests run on the Python VM.  Here the emission
    and the filter are compiled in PyTensor's default mode (Numba), as
    ``compute_log_likelihood`` and ``infer_regimes`` compile them outside the
    tests.  One case, an unbalanced panel with a per-participant P, since each
    compiled graph costs seconds.
    """
    model = _ragged_no_pooling_model()
    idata = _posterior(model, per_person_P=True)
    with compiled_mode():
        model.compute_log_likelihood(idata)
        regimes = model.infer_regimes(idata, n_draws=8, seed=11)["posterior_regimes"]
        want_ll = v060.log_likelihood_np(model, idata)
        want_regimes = v060.regimes_np(model, idata, n_draws=8, seed=11)
    got_ll = idata["log_likelihood"]["obs"].values
    assert np.all(np.isfinite(got_ll))
    np.testing.assert_allclose(got_ll, want_ll, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(regimes["regimes"].values, want_regimes)


def test_chunking_draws_changes_nothing(monkeypatch):
    """Filtering one draw at a time gives the all-at-once results exactly."""
    model = _ragged_no_pooling_model()
    idata = _posterior(model, per_person_P=True)
    model.compute_log_likelihood(idata)
    whole_ll = idata["log_likelihood"]["obs"].values.copy()
    whole_reg = model.infer_regimes(idata, n_draws=7, seed=3)["posterior_regimes"]

    monkeypatch.setattr(ffbs, "_CHUNK_VALUES", 1)  # one draw per chunk
    model.compute_log_likelihood(idata)
    one_reg = model.infer_regimes(idata, n_draws=7, seed=3)["posterior_regimes"]
    np.testing.assert_array_equal(idata["log_likelihood"]["obs"].values, whole_ll)
    np.testing.assert_array_equal(
        one_reg["regimes"].values, whole_reg["regimes"].values
    )


def test_per_person_pi0_in_log_likelihood_and_regimes(monkeypatch):
    """A per-participant (N, K) pi0 reaches each participant's filter.

    No model option gives one yet, so the post-hoc reader is patched; the
    reference loop reads the same values, one participant at a time.
    """
    model = _ragged_no_pooling_model()
    idata = _posterior(model, per_person_P=True)
    pi0 = _random_stochastic(np.random.default_rng(7), (model.n_participants, K))
    monkeypatch.setattr(
        ffbs, "_log_pi0_for_draw", lambda m, posterior, c, d: np.log(pi0)
    )
    model.compute_log_likelihood(idata)
    np.testing.assert_allclose(
        idata["log_likelihood"]["obs"].values,
        v060.log_likelihood_np(model, idata),
        rtol=1e-12,
        atol=1e-12,
    )
    got = model.infer_regimes(idata, n_draws=6, seed=2)["posterior_regimes"]
    want = v060.regimes_np(model, idata, n_draws=6, seed=2)
    np.testing.assert_array_equal(got["regimes"].values, want)


@pytest.mark.filterwarnings("ignore:Skipping .* as JAX tracing would remove it")
def test_posthoc_runs_under_pytensor_jax_mode():
    """With PyTensor's mode set to JAX, the post-hoc functions still compile.

    JAX needs the scan's length to be static, so the filter is compiled for the
    model's padded trial count.
    """
    model = _ragged_no_pooling_model()
    idata = _posterior(model, per_person_P=True, n_draws=3)
    model.compute_log_likelihood(idata)
    on_vm = idata["log_likelihood"]["obs"].values.copy()
    with pytensor.config.change_flags(mode="JAX"):
        model.compute_log_likelihood(idata)
        regimes = model.infer_regimes(idata, n_draws=2, seed=0)
    np.testing.assert_allclose(idata["log_likelihood"]["obs"].values, on_vm, rtol=1e-10)
    assert (regimes["posterior_regimes"]["regimes"].values >= -1).all()


def test_filter_stays_float64_under_jax_mode_without_x64():
    """Under PyTensor's JAX mode with JAX's x64 off, the filter is float64.

    ``hssm.set_floatX("float32")`` turns x64 off, and a JAX-compiled float64
    graph then computes in float32, while 0.6.0's NumPy filter was float64 in
    every mode.  So there the filter is compiled with Numba.
    """
    rng = np.random.default_rng(12)
    B, T = 4, 30
    mask = np.ones((B, T))
    mask[1, 20:] = 0.0
    args = (
        rng.uniform(-18.0, -1.0, size=(B, T, K)),
        np.log(_random_stochastic(rng, (B, K, K))),
        np.log(_random_stochastic(rng, (B, K))),
        mask,
    )
    want = ffbs._compile_filter_fn(K, T, with_alpha=True)(*args)
    jax.config.update("jax_enable_x64", False)  # `_float64` restores it
    with pytensor.config.change_flags(mode="JAX"):
        got = ffbs._compile_filter_fn(K, T, with_alpha=True)(*args)
    for g, w in zip(got, want):
        assert g.dtype == np.float64
        np.testing.assert_allclose(g, w, rtol=1e-12, atol=1e-12)


def test_per_person_P_changes_only_that_participant():
    """Changing one participant's P moves only their per-trial terms."""
    model = _ragged_no_pooling_model()
    idata = _posterior(model, per_person_P=True)
    model.compute_log_likelihood(idata)
    before = idata["log_likelihood"]["obs"].copy()

    P = idata["posterior"]["P"].values.copy()
    P[:, :, 2] = P[:, :, 2, ::-1]  # participant 2's rows, columns swapped
    idata["posterior"]["P"] = xr.DataArray(P, dims=idata["posterior"]["P"].dims)
    model.compute_log_likelihood(idata)
    after = idata["log_likelihood"]["obs"]

    moved = ~np.isclose(after.values, before.values, rtol=0, atol=1e-12).all(
        axis=(0, 1)
    )
    participant = after["participant"].values
    assert moved[participant == 2].any()
    assert not moved[participant != 2].any()


@pytest.mark.parametrize("n_rows", [2, 4])
def test_posthoc_rejects_P_with_the_wrong_participant_count(n_rows):
    """A per-participant P needs one matrix per participant (here 3)."""
    model = _ragged_no_pooling_model()
    idata = _posterior(model)
    P = np.broadcast_to(
        idata["posterior"]["P"].values[:, :, None], (2, 6, n_rows, K, K)
    )
    idata["posterior"]["P"] = xr.DataArray(P, dims=("chain", "draw", "q", "i", "j"))
    match = (
        r"must be \(chain, draw, 2, 2\), \(chain, draw, 1, 2, 2\) or "
        r"\(chain, draw, 3, 2, 2\)"
    )
    with pytest.raises(ValueError, match=match):
        model.infer_regimes(idata, n_draws=2, seed=0)
    with pytest.raises(ValueError, match=match):
        model.compute_log_likelihood(idata)


def test_posthoc_takes_a_shared_P_as_1KK():
    """A posterior P of shape (chain, draw, 1, K, K) is shared by everybody."""
    model = _ragged_no_pooling_model()
    idata = _posterior(model)
    model.compute_log_likelihood(idata)
    want_ll = idata["log_likelihood"]["obs"].values.copy()
    want = model.infer_regimes(idata, n_draws=6, seed=1)["posterior_regimes"]

    P = idata["posterior"]["P"].values[:, :, None]
    idata["posterior"]["P"] = xr.DataArray(P, dims=("chain", "draw", "q", "i", "j"))
    model.compute_log_likelihood(idata)
    got = model.infer_regimes(idata, n_draws=6, seed=1)["posterior_regimes"]
    np.testing.assert_array_equal(idata["log_likelihood"]["obs"].values, want_ll)
    np.testing.assert_array_equal(got["regimes"].values, want["regimes"].values)
    np.testing.assert_allclose(
        want_ll, v060.log_likelihood_np(model, idata), rtol=1e-12, atol=1e-12
    )


def test_padded_trials_stay_unassigned_with_per_person_P():
    model = _ragged_no_pooling_model()
    idata = _posterior(model, per_person_P=True)
    regimes = model.infer_regimes(idata, n_draws=4, seed=0)["posterior_regimes"]
    lengths = model._mask.sum(axis=1).astype(int)
    r = regimes["regimes"].values
    for n, Tn in enumerate(lengths):
        assert np.all(r[:, n, :Tn] >= 0)
        assert np.all(r[:, n, Tn:] == -1)
    freq = regimes["regime_sample_frequency"].values
    assert np.isnan(freq[1, lengths[1] :]).all()


def test_infer_regimes_rejects_a_draw_with_a_nan():
    """A draw whose likelihood is not finite raises, naming it, as 0.6.0 did.

    0.6.0's ``Generator.choice`` refused NaN probabilities.  The batched
    sampler would instead draw regime 0 wherever they are NaN, so the filter's
    terms are checked first.
    """
    model = _ragged_no_pooling_model()
    idata = _posterior(model)
    P = idata["posterior"]["P"].values.copy()
    P[1, 2, 0, 1] = np.nan
    idata["posterior"]["P"] = xr.DataArray(P, dims=idata["posterior"]["P"].dims)
    match = r"\(chain 1, draw 2\): participant 0's likelihood is not finite at trial 1 "
    with pytest.raises(ValueError, match=match):
        model.infer_regimes(idata, n_draws=12, seed=0)


def test_builder_passes_per_person_P_through():
    """The L3 builder accepts a per-participant (N, K, K) log P as is."""
    panel = make_panel(2, 20)
    model = RSSSM(
        data=panel,
        model="ddm",
        K=K,
        switching_params=["v"],
        pooling="none",
        participant_col="participant_id",
    )
    rng = np.random.default_rng(6)
    Ps = _random_stochastic(rng, (2, K, K))
    data_padded, mask = model._data_padded, model._mask
    make = builder.make_hmm_logp_op(
        dist_class=model._emission_dist,
        data_padded=data_padded,
        mask=mask,
        K=K,
        n_participants=2,
        n_trials=model.n_trials,
        regime_params={"v"},
        pooling="none",
    )
    values = {
        "v": pt.as_tensor_variable(np.array([[-1.0, 1.0], [-0.5, 0.5]])),
        "a": pt.as_tensor_variable(np.array([0.9, 1.0])),
        "z": pt.as_tensor_variable(np.array([0.5, 0.5])),
        "t": pt.as_tensor_variable(np.array([0.1, 0.1])),
    }
    with pm.Model():
        joint = float(make(values, pt.log(Ps), pt.log(pt.ones(K) / K)).eval())
    with pm.Model():
        per = [
            float(
                builder.make_hmm_logp_op(
                    dist_class=model._emission_dist,
                    data_padded=data_padded[n : n + 1],
                    mask=mask[n : n + 1],
                    K=K,
                    n_participants=1,
                    n_trials=model.n_trials,
                    regime_params={"v"},
                    pooling="none",
                    potential_name=f"p{n}",
                )(
                    {k: v[n : n + 1] for k, v in values.items()},
                    pt.log(Ps[n]),
                    pt.log(pt.ones(K) / K),
                ).eval()
            )
            for n in range(2)
        ]
    np.testing.assert_allclose(joint, sum(per), rtol=1e-12)
