"""Fast tests for post-hoc FFBS regime recovery and per-trial logp (Phase 4).

The expensive end-to-end recovery (sample -> infer_regimes -> accuracy) lives in
``test_rsssm_sampling.py``.  Here we validate the FFBS machinery deterministically:

- the batched forward filter / backward sampler against *exact* forward-backward
  smoothing and against the pytensor forward marginal, and
- the ``infer_regimes`` / ``compute_log_likelihood`` plumbing on a hand-built
  posterior (no sampling), including the ``arviz.loo`` hand-off.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pytensor.tensor as pt
import xarray as xr
from scipy.special import logsumexp, softmax

from hssm import RSSSM
from hssm.hmm import ffbs
from hssm.hmm.likelihoods.forward import forward_log_marginal

from .conftest import simulate_hmm_ddm_data


# ---------------------------------------------------------------------------
# FFBS primitives vs. exact references
# ---------------------------------------------------------------------------


def _filter(log_lik, log_P, log_pi0):
    """Run the compiled batched filter on one ``(T, K)`` sequence.

    Returns its ``(T,)`` per-trial terms and ``(T, K)`` normalised log-forward
    variables.
    """
    T, K = log_lik.shape
    fn = ffbs._compile_filter_fn(K, T, with_alpha=True)
    log_c, log_alpha = fn(log_lik[None], log_P[None], log_pi0[None], np.ones((1, T)))
    return log_c[0], log_alpha[0]


def _random_hmm(rng, K, T):
    log_lik = rng.normal(size=(T, K))
    praw = rng.uniform(0.1, 1.0, size=(K, K))
    P = praw / praw.sum(1, keepdims=True)
    pi0raw = rng.uniform(0.1, 1.0, size=K)
    pi0 = pi0raw / pi0raw.sum()
    return log_lik, np.log(P), np.log(pi0)


def test_ffbs_converges_to_exact_smoothing():
    """FFBS sample frequencies match the exact forward-backward smoothing.

    The backward sampler draws joint sequences, so both the per-trial marginal
    frequencies and the frequencies of consecutive pairs must converge to the
    smoothing posteriors ``p(s_t=k | y, theta)`` and ``p(s_t=j, s_{t+1}=k | y,
    theta)``, computed exactly via forward-backward.  The pairs catch a sampler
    with the right marginals but the wrong conditional, such as one drawing
    each trial independently.
    """
    rng = np.random.default_rng(0)
    K, T = 3, 6
    log_lik, log_P, log_pi0 = _random_hmm(rng, K, T)

    _, log_alpha = _filter(log_lik, log_P, log_pi0)
    # Exact backward messages: log_beta[t,k] = log p(y_{t+1:T} | s_t=k).
    log_beta = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        for k in range(K):
            log_beta[t, k] = logsumexp(log_P[k] + log_lik[t + 1] + log_beta[t + 1])
    gamma = softmax(log_alpha + log_beta, axis=1)  # exact smoothing marginals

    n_samples = 20000
    seqs = ffbs._backward_sample(
        np.broadcast_to(log_alpha, (n_samples, T, K)),
        np.broadcast_to(log_P, (n_samples, K, K)),
        np.full(n_samples, T),
        rng.random((n_samples, T)),
    )
    freq = (seqs[:, :, None] == np.arange(K)).mean(axis=0)

    assert np.max(np.abs(freq - gamma)) < 0.02

    # Exact pairwise smoothing: xi[t, j, k] ∝ alpha_t(j) P[j, k] lik_{t+1}(k)
    # beta_{t+1}(k).
    log_xi = (
        log_alpha[:-1, :, None] + log_P[None] + (log_lik[1:] + log_beta[1:])[:, None, :]
    )
    xi = np.exp(log_xi - logsumexp(log_xi, axis=(1, 2), keepdims=True))
    pair_freq = np.zeros((T - 1, K, K))
    for t in range(T - 1):
        np.add.at(pair_freq[t], (seqs[:, t], seqs[:, t + 1]), 1.0 / n_samples)
    assert np.max(np.abs(pair_freq - xi)) < 0.03
    # The check discriminates: here the pairs are far from independent.
    independent = gamma[:-1, :, None] * gamma[1:, None, :]
    assert np.max(np.abs(xi - independent)) > 0.06


def _brute_force_smoothing(log_lik, log_P, log_pi0):
    """Exact ``p(s_t=k | y)`` by enumerating all ``K**T`` regime paths.

    Fully independent of the filter in ``ffbs`` — it shares no code with the
    filter under test, so it pins the filter itself rather than validating it
    against its own output.
    """
    from itertools import product

    T, K = log_lik.shape
    paths = list(product(range(K), repeat=T))
    joint = np.empty(len(paths))
    for i, s in enumerate(paths):
        lp = log_pi0[s[0]] + log_lik[0, s[0]]
        for t in range(1, T):
            lp += log_P[s[t - 1], s[t]] + log_lik[t, s[t]]
        joint[i] = lp
    log_norm = logsumexp(joint)
    gamma = np.zeros((T, K))
    for i, s in enumerate(paths):
        w = np.exp(joint[i] - log_norm)
        for t in range(T):
            gamma[t, s[t]] += w
    return gamma


def test_forward_filter_smoothing_matches_brute_force():
    """The filter's smoothing marginals match brute-force enumeration.

    Guards against a bug in the filter that would otherwise also corrupt
    the reference in ``test_ffbs_converges_to_exact_smoothing`` (which derives its
    ``gamma`` from the same filter).  Here ``gamma`` from ``alpha * beta`` is
    checked against an independent ``K**T`` path enumeration.
    """
    rng = np.random.default_rng(7)
    K, T = 3, 5
    log_lik, log_P, log_pi0 = _random_hmm(rng, K, T)

    _, log_alpha = _filter(log_lik, log_P, log_pi0)
    log_beta = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        for k in range(K):
            log_beta[t, k] = logsumexp(log_P[k] + log_lik[t + 1] + log_beta[t + 1])
    gamma_filter = softmax(log_alpha + log_beta, axis=1)

    gamma_brute = _brute_force_smoothing(log_lik, log_P, log_pi0)
    assert np.max(np.abs(gamma_filter - gamma_brute)) < 1e-10


def test_filter_terms_sum_to_pytensor_marginal():
    """The filter's per-trial terms sum to the pytensor (scaled) forward marginal."""
    rng = np.random.default_rng(1)
    K, T = 3, 50
    log_lik, log_P, log_pi0 = _random_hmm(rng, K, T)

    log_c, _ = _filter(log_lik, log_P, log_pi0)
    filter_marginal = float(log_c.sum())

    pt_marginal = float(
        forward_log_marginal(
            pt.as_tensor_variable(log_lik[None]),
            pt.as_tensor_variable(log_P),
            pt.as_tensor_variable(log_pi0),
            pt.ones((1, T)),
        ).eval()
    )
    assert abs(filter_marginal - pt_marginal) < 1e-6


def _brute_force_log_marginal(log_lik, log_P, log_pi0):
    """Exact ``log p(y_{1:T})`` by enumerating all ``K**T`` regime paths.

    Shares no code with the filter or the per-trial split under test.
    """
    from itertools import product

    T, K = log_lik.shape
    joint = []
    for s in product(range(K), repeat=T):
        lp = log_pi0[s[0]] + log_lik[0, s[0]]
        for t in range(1, T):
            lp += log_P[s[t - 1], s[t]] + log_lik[t, s[t]]
        joint.append(lp)
    return logsumexp(np.asarray(joint))


def test_per_trial_delta_matches_brute_force_and_sums_to_marginal():
    """The production per-trial split (the filter's step normalisers) is exact.

    Each ``delta_t`` must equal the one-step-ahead contribution
    ``log p(y_{1:t}) - log p(y_{1:t-1})`` with the prefix marginals enumerated
    brute-force, and the deltas must telescope to the full marginal.
    """
    rng = np.random.default_rng(2)
    K, T = 2, 7
    log_lik, log_P, log_pi0 = _random_hmm(rng, K, T)

    delta, _ = _filter(log_lik, log_P, log_pi0)

    logZ_ref = np.array(
        [_brute_force_log_marginal(log_lik[: t + 1], log_P, log_pi0) for t in range(T)]
    )
    np.testing.assert_allclose(delta, np.diff(logZ_ref, prepend=0.0), atol=1e-10)
    assert abs(delta.sum() - logZ_ref[-1]) < 1e-10


# ---------------------------------------------------------------------------
# infer_regimes / compute_log_likelihood plumbing (hand-built posterior)
# ---------------------------------------------------------------------------


def _fake_posterior(v, a, z, t, P, n_draws=3, jitter=0.0):
    """A 1-chain ``DataTree`` posterior for a K=2, switching=['v'] DDM.

    ``jitter`` spreads ``v`` deterministically across draws.  Draws are
    otherwise identical, which makes the per-draw log-likelihood constant —
    arviz's PSIS tail estimator rejects that ("All tail values are the same"),
    so the ``arviz.loo`` tests need a non-degenerate spread.
    """
    v, P = np.asarray(v, float), np.asarray(P, float)
    K = v.shape[0]
    v_draws = np.tile(v, (1, n_draws, 1))
    if jitter:
        v_draws = v_draws + np.linspace(-jitter, jitter, n_draws)[None, :, None]
    ds = xr.Dataset(
        {
            "v": (("chain", "draw", "v_dim"), v_draws),
            "a": (("chain", "draw"), np.full((1, n_draws), a)),
            "z": (("chain", "draw"), np.full((1, n_draws), z)),
            "t": (("chain", "draw"), np.full((1, n_draws), t)),
            "P": (("chain", "draw", "P0", "P1"), np.tile(P, (1, n_draws, 1, 1))),
        },
        coords={
            "chain": [0],
            "draw": np.arange(n_draws),
            "v_dim": np.arange(K),
        },
    )
    return xr.DataTree.from_dict({"posterior": ds})


def _fitted_model():
    data, regimes = simulate_hmm_ddm_data(
        60,
        {
            0: {"v": 0.2, "a": 0.8, "z": 0.5, "t": 0.3},
            1: {"v": 1.5, "a": 0.8, "z": 0.5, "t": 0.3},
        },
        np.array([[0.9, 0.1], [0.1, 0.9]]),
        np.array([0.8, 0.2]),
        seed=7,
    )
    df = pd.DataFrame(data, columns=["rt", "response"])
    model = RSSSM(data=df, model="ddm", K=2, switching_params=["v"])
    return model, regimes


def test_compute_log_likelihood_sums_to_model_marginal():
    """Per-trial delta_t (summed) equals the model's scalar forward marginal."""
    model, _ = _fitted_model()
    idata = _fake_posterior([0.2, 1.5], 0.8, 0.5, 0.3, [[0.9, 0.1], [0.1, 0.9]])

    model.compute_log_likelihood(idata)
    ll = idata.log_likelihood["obs"].values  # (chain, draw, __obs__)

    # Independent reference: the model's own forward marginal at the same params.
    emission_fn, order = ffbs._compile_emission_fn(model)
    params = [ffbs._draw_param_value(model, nm, idata.posterior, 0, 0) for nm in order]
    log_em = np.asarray(emission_fn(*params))  # (N, T, K)
    log_P = np.log(np.array([[0.9, 0.1], [0.1, 0.9]]))
    log_pi0 = np.log(np.ones(2) / 2)
    ref = float(
        forward_log_marginal(
            pt.as_tensor_variable(log_em),
            pt.as_tensor_variable(log_P),
            pt.as_tensor_variable(log_pi0),
            pt.ones(log_em.shape[:2]),
        ).eval()
    )
    assert abs(float(ll[0, 0].sum()) - ref) < 1e-4


def test_compute_log_likelihood_enables_loo():
    """The attached log_likelihood group is consumable by arviz.loo."""
    model, _ = _fitted_model()
    # >= 25 draws (arviz's PSIS tail needs >= 5 tail draws) and a non-degenerate
    # spread across them.
    idata = _fake_posterior(
        [0.2, 1.5], 0.8, 0.5, 0.3, [[0.9, 0.1], [0.1, 0.9]], n_draws=40, jitter=0.05
    )
    model.compute_log_likelihood(idata)
    assert "log_likelihood" in idata
    loo = az.loo(idata)
    assert np.isfinite(loo.elpd)


def test_infer_regimes_shapes_and_frequencies():
    """infer_regimes returns the documented group/shapes; frequencies are valid."""
    model, regimes = _fitted_model()
    idata = _fake_posterior(
        [0.2, 1.5], 0.8, 0.5, 0.3, [[0.9, 0.1], [0.1, 0.9]], n_draws=5
    )

    out = model.infer_regimes(idata, n_draws=5, seed=0)
    pr = out.posterior_regimes
    assert pr["regimes"].sizes == {"draw": 5, "participant": 1, "trial": 60}
    assert pr["regime_sample_frequency"].sizes == {
        "participant": 1,
        "trial": 60,
        "regime": 2,
    }
    freq = pr["regime_sample_frequency"].values[0]  # (T, K)
    assert np.allclose(freq.sum(axis=1), 1.0)
    assert freq.min() >= 0.0 and freq.max() <= 1.0
    # At well-separated true drifts the marginal MAP should track ground truth.
    map_regime = freq.argmax(axis=1)
    assert (map_regime == regimes).mean() > 0.75


def test_infer_regimes_uses_estimable_pi0(monkeypatch):
    """When pi0 is estimable, FFBS reads it from the posterior (not uniform)."""
    data, _ = simulate_hmm_ddm_data(
        40,
        {
            0: {"v": 0.2, "a": 0.8, "z": 0.5, "t": 0.3},
            1: {"v": 1.5, "a": 0.8, "z": 0.5, "t": 0.3},
        },
        np.array([[0.9, 0.1], [0.1, 0.9]]),
        np.array([0.8, 0.2]),
        seed=1,
    )
    df = pd.DataFrame(data, columns=["rt", "response"])
    model = RSSSM(
        data=df,
        model="ddm",
        K=2,
        switching_params=["v"],
        initial_distribution={"name": "Dirichlet", "alpha": [1.0, 1.0]},
    )
    # Build a posterior that also carries an estimable pi0.
    idata = _fake_posterior(
        [0.2, 1.5], 0.8, 0.5, 0.3, [[0.9, 0.1], [0.1, 0.9]], n_draws=2
    )
    # Assign an explicit DataArray: a `(dims, data)` tuple is silently stored as
    # a 0-d object on a DataTree node (unlike on a plain Dataset).
    idata.posterior["pi0"] = xr.DataArray(
        np.tile([0.7, 0.3], (1, 2, 1)),
        dims=("chain", "draw", "pi0_dim"),
    )

    captured = {}
    real = ffbs._log_pi0_for_draw

    def spy(m, posterior, c, d):
        out = real(m, posterior, c, d)
        captured["log_pi0"] = out
        return out

    monkeypatch.setattr(ffbs, "_log_pi0_for_draw", spy)
    model.infer_regimes(idata, n_draws=2, seed=0)
    assert np.allclose(np.exp(captured["log_pi0"]), [0.7, 0.3], atol=1e-6)


def _unbalanced_model():
    """Two participants with ragged lengths (50 and 30 real trials)."""
    a, b = [], []
    for pid, n in [(0, 50), (1, 30)]:
        data, _ = simulate_hmm_ddm_data(
            n,
            {
                0: {"v": 0.2, "a": 0.8, "z": 0.5, "t": 0.3},
                1: {"v": 1.5, "a": 0.8, "z": 0.5, "t": 0.3},
            },
            np.array([[0.9, 0.1], [0.1, 0.9]]),
            np.array([0.8, 0.2]),
            seed=pid,
        )
        sub = pd.DataFrame(data, columns=["rt", "response"])
        sub["pid"] = pid
        a.append(sub)
    df = pd.concat(a, ignore_index=True)
    return RSSSM(
        data=df, model="ddm", K=2, switching_params=["v"], participant_col="pid"
    )


def test_log_likelihood_unbalanced_excludes_padding():
    """loo counts only real trials on unbalanced panels (no padded fakes).

    Padded trials would otherwise enter as logp-0 ("perfectly predicted")
    observations and inflate ``n_data_points`` / bias elpd.
    """
    model = _unbalanced_model()
    # >= 25 draws (arviz's PSIS tail needs >= 5 tail draws) and a non-degenerate
    # spread across them.
    idata = _fake_posterior(
        [0.2, 1.5], 0.8, 0.5, 0.3, [[0.9, 0.1], [0.1, 0.9]], n_draws=40, jitter=0.05
    )
    model.compute_log_likelihood(idata)
    ll = idata.log_likelihood["obs"]
    # Flat over the 50 + 30 = 80 real trials only (not the 50*2 padded grid).
    assert ll.sizes["__obs__"] == 80
    loo = az.loo(idata)
    assert int(loo.n_data_points) == 80
    assert np.isfinite(loo.elpd)


def test_compute_log_likelihood_is_idempotent():
    """Re-running compute_log_likelihood overwrites rather than raising."""
    model, _ = _fitted_model()
    idata = _fake_posterior([0.2, 1.5], 0.8, 0.5, 0.3, [[0.9, 0.1], [0.1, 0.9]])
    model.compute_log_likelihood(idata)
    first = idata.log_likelihood["obs"].values.copy()
    model.compute_log_likelihood(idata)  # must not raise
    np.testing.assert_allclose(idata.log_likelihood["obs"].values, first)


def test_ffbs_and_log_likelihood_under_no_pooling():
    """FFBS + per-trial logp work with per-participant (N,K)/(N,) parameters."""
    from .conftest import make_panel

    panel = make_panel(2, 40)
    model = RSSSM(
        data=panel,
        model="ddm",
        K=2,
        switching_params=["v"],
        pooling="none",
        participant_col="participant_id",
    )
    n = model.n_participants
    ds = xr.Dataset(
        {
            "v": (
                ("chain", "draw", "p", "k"),
                np.tile([-1.0, 1.0], (1, 4, n, 1)),
            ),
            "a": (("chain", "draw", "p"), np.full((1, 4, n), 0.8)),
            "z": (("chain", "draw", "p"), np.full((1, 4, n), 0.5)),
            "t": (("chain", "draw", "p"), np.full((1, 4, n), 0.3)),
            "P": (
                ("chain", "draw", "i", "j"),
                np.tile([[0.9, 0.1], [0.1, 0.9]], (1, 4, 1, 1)),
            ),
        },
        coords={"chain": [0], "draw": np.arange(4)},
    )
    idata = xr.DataTree.from_dict({"posterior": ds})
    reg = model.infer_regimes(idata, n_draws=4, seed=0)
    assert reg.posterior_regimes["regimes"].sizes["participant"] == n
    model.compute_log_likelihood(idata)
    assert np.isfinite(idata.log_likelihood["obs"].values).all()


def test_plot_regime_recovery_returns_axes():
    """plot_regime_recovery draws a stacked-area plot and returns the Axes."""
    import matplotlib

    matplotlib.use("Agg")

    model, regimes = _fitted_model()
    idata = _fake_posterior(
        [0.2, 1.5], 0.8, 0.5, 0.3, [[0.9, 0.1], [0.1, 0.9]], n_draws=5
    )
    reg = model.infer_regimes(idata, n_draws=5, seed=0)
    ax = model.plot_regime_recovery(reg, true_regimes=regimes)
    assert ax is not None
    assert len(ax.collections) > 0  # the stackplot rendered


def test_plot_regime_recovery_draws_in_the_theme():
    """Regimes take evenly spaced wave colors; the true sequence is ink."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    from hssm.plotting import theme

    plt.close("all")
    model, regimes = _fitted_model()
    idata = _fake_posterior(
        [0.2, 1.5], 0.8, 0.5, 0.3, [[0.9, 0.1], [0.1, 0.9]], n_draws=5
    )
    reg = model.infer_regimes(idata, n_draws=5, seed=0)

    ax = model.plot_regime_recovery(reg, true_regimes=regimes)

    areas = [to_hex(c.get_facecolor()[0]) for c in ax.collections]
    assert areas == theme.wave_colors(model.K)
    (truth,) = ax.get_lines()
    assert to_hex(truth.get_color()) == theme.INK
    assert to_hex(ax.figure.get_facecolor()) == theme.PAPER
    assert ax.xaxis.label.get_fontfamily() != ["sans-serif"]
    plt.close("all")


def test_plot_regime_recovery_into_a_callers_ax_keeps_the_callers_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    plt.close("all")
    model, regimes = _fitted_model()
    idata = _fake_posterior(
        [0.2, 1.5], 0.8, 0.5, 0.3, [[0.9, 0.1], [0.1, 0.9]], n_draws=5
    )
    reg = model.infer_regimes(idata, n_draws=5, seed=0)
    with matplotlib.rc_context({"text.color": "#ffffff", "axes.labelcolor": "#ffffff"}):
        _, ax = plt.subplots()
        model.plot_regime_recovery(reg, 0, regimes, ax)

    assert to_hex(ax.xaxis.label.get_color()) == "#ffffff"
    assert {to_hex(t.get_color()) for t in ax.get_legend().get_texts()} == {"#ffffff"}
    plt.close("all")


def test_lan_backend_ffbs_and_log_likelihood():
    """FFBS + per-trial logp run on a LAN-only emission (`angle`, jax backend).

    The post-hoc path recompiles the LAN emission to a NumPy callable; this
    exercises the §5.5 claim that FFBS works uniformly across emission backends.
    """
    from .conftest import simulate_hmm_data

    true = {
        0: {"v": -1.0, "a": 1.2, "z": 0.5, "t": 0.3, "theta": 0.2},
        1: {"v": 1.0, "a": 1.2, "z": 0.5, "t": 0.3, "theta": 0.2},
    }
    P = np.array([[0.9, 0.1], [0.1, 0.9]])
    data, regimes = simulate_hmm_data(
        "angle", 100, true, P, np.array([0.5, 0.5]), seed=3
    )
    df = pd.DataFrame(data, columns=["rt", "response"])
    model = RSSSM(
        data=df,
        model="angle",
        K=2,
        switching_params=["v"],
        loglik_kind="approx_differentiable",
        backend="jax",
    )
    idata = xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                {
                    "v": (("chain", "draw", "k"), [[[-1.0, 1.0]]]),
                    "a": (("chain", "draw"), [[1.2]]),
                    "z": (("chain", "draw"), [[0.5]]),
                    "t": (("chain", "draw"), [[0.3]]),
                    "theta": (("chain", "draw"), [[0.2]]),
                    "P": (("chain", "draw", "i", "j"), [[[[0.9, 0.1], [0.1, 0.9]]]]),
                },
                coords={"chain": [0], "draw": [0]},
            )
        }
    )
    reg = model.infer_regimes(idata, n_draws=1, seed=0)
    freq = reg.posterior_regimes["regime_sample_frequency"].values[0]
    assert np.allclose(freq.sum(axis=1), 1.0)
    model.compute_log_likelihood(idata)
    assert np.isfinite(idata.log_likelihood["obs"].values).all()
