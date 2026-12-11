"""HSSM 0.6.0's forward pass and post-hoc NumPy filter, vendored as references.

The parity tests (``test_rsssm_per_person_p.py``) compare the current code with
these. Each function is copied from the ``v0.6.0`` tag (``1e44cd0``) without
change to its arithmetic; only names, docstrings and the RNG plumbing of the
draw loops are adapted:

- :func:`forward_log_marginal` from ``src/hssm/hmm/likelihoods/forward.py``;
- :func:`forward_filter_np`, :func:`per_trial_delta_np` and
  :func:`backward_sample_np` from ``src/hssm/hmm/ffbs.py``
  (``_forward_filter``, ``_per_trial_delta``, ``_backward_sample``);
- :func:`log_likelihood_np` and :func:`regimes_np`, the draw loops of
  ``compute_log_likelihood`` and ``infer_regimes`` there.  They take the global
  ``P`` of the posterior, as 0.6.0 did, or a per-participant ``P`` of shape
  ``(..., N, K, K)`` (or ``(..., 1, K, K)``), which runs each participant's own
  matrix through the same loop.

Only the forward pass, the NumPy filter and sampler, and the draw loops are
frozen.  The loops read the emission and each draw's parameters and ``pi0``
through today's ``ffbs._compile_emission_fn``, ``ffbs._draw_param_value`` and
``ffbs._log_pi0_for_draw``, so both sides of a parity test share them: the
tests compare the filter and the sampler, not the emission, and a test that
patches ``ffbs._log_pi0_for_draw`` reaches the reference too.

Do not edit the arithmetic here: these define what "today's numbers" are.
"""

from __future__ import annotations

import numpy as np
import pytensor
import pytensor.tensor as pt
from scipy.special import logsumexp, softmax

from hssm.hmm import ffbs

# ---------------------------------------------------------------------------
# src/hssm/hmm/likelihoods/forward.py at v0.6.0
# ---------------------------------------------------------------------------


def forward_log_marginal(
    log_emission_lik: pt.TensorVariable,
    log_P: pt.TensorVariable,
    log_pi0: pt.TensorVariable,
    mask: pt.TensorVariable | None = None,
) -> pt.TensorVariable:
    """0.6.0's joint marginal: ``(N, T, K)`` emission, ``(K, K)`` P, ``(K,)`` pi0."""
    if mask is not None:
        log_emission_lik = pt.switch(mask[:, :, None] > 0.5, log_emission_lik, 0.0)

    log_alpha_0 = log_pi0[None, :] + log_emission_lik[:, 0, :]  # (N, K)
    log_c_0 = pt.logsumexp(log_alpha_0, axis=1)  # (N,)
    log_alpha_init = log_alpha_0 - log_c_0[:, None]  # (N, K), normalised

    def forward_step(log_emission_t, log_alpha_prev, log_P_):
        trans = pt.logsumexp(log_alpha_prev[:, :, None] + log_P_[None, :, :], axis=1)
        log_alpha_t = trans + log_emission_t  # (N, K), un-normalised
        log_c_t = pt.logsumexp(log_alpha_t, axis=1)  # (N,) step log-normaliser
        return log_alpha_t - log_c_t[:, None], log_c_t

    emission_seq = log_emission_lik[:, 1:, :].dimshuffle(1, 0, 2)  # (T-1, N, K)

    _, log_c_seq = pytensor.scan(
        fn=forward_step,
        sequences=[emission_seq],
        outputs_info=[log_alpha_init, None],
        non_sequences=[log_P],
        return_updates=False,
    )

    log_marginal_per_participant = log_c_0 + pt.sum(log_c_seq, axis=0)  # (N,)
    return pt.sum(log_marginal_per_participant)


# ---------------------------------------------------------------------------
# src/hssm/hmm/ffbs.py at v0.6.0: the NumPy primitives
# ---------------------------------------------------------------------------


def forward_filter_np(
    log_lik: np.ndarray, log_P: np.ndarray, log_pi0: np.ndarray
) -> np.ndarray:
    """Un-normalised ``log_alpha[t, k]`` for one participant's ``(T, K)`` trials."""
    T, K = log_lik.shape
    log_alpha = np.empty((T, K))
    log_alpha[0] = log_pi0 + log_lik[0]
    for t in range(1, T):
        log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_P, axis=0) + log_lik[t]
    return log_alpha


def per_trial_delta_np(log_alpha: np.ndarray) -> np.ndarray:
    """``delta_t = logZ_t - logZ_{t-1}`` from the un-normalised ``log_alpha``."""
    logZ = logsumexp(log_alpha, axis=1)  # (T,)
    delta = np.empty_like(logZ)
    delta[0] = logZ[0]
    delta[1:] = logZ[1:] - logZ[:-1]
    return delta


def backward_sample_np(
    log_alpha: np.ndarray, log_P: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Draw one regime sequence by backward sampling from ``log_alpha``."""
    T, K = log_alpha.shape
    s = np.empty(T, dtype=int)
    s[T - 1] = rng.choice(K, p=softmax(log_alpha[T - 1]))
    for t in range(T - 2, -1, -1):
        s[t] = rng.choice(K, p=softmax(log_alpha[t] + log_P[:, s[t + 1]]))
    return s


# ---------------------------------------------------------------------------
# The draw loops of compute_log_likelihood / infer_regimes at v0.6.0
# ---------------------------------------------------------------------------


def _log_P_np(posterior, c: int, d: int, n: int) -> np.ndarray:
    """0.6.0's ``log(P + 1e-300)``; participant ``n``'s matrix when P is per person."""
    P = np.asarray(posterior["P"].values[c, d], dtype=float)
    if P.ndim == 3:
        P = P[0] if P.shape[0] == 1 else P[n]
    return np.log(P + 1e-300)


def _log_pi0_np(model, posterior, c: int, d: int, n: int) -> np.ndarray:
    log_pi0 = ffbs._log_pi0_for_draw(model, posterior, c, d)
    return log_pi0[n] if log_pi0.ndim == 2 else log_pi0


def log_likelihood_np(model, idata) -> np.ndarray:
    """0.6.0's ``(chain, draw, n_real_trials)`` per-trial log-likelihood."""
    posterior = idata["posterior"].dataset
    N = model.n_participants
    n_chains, n_post = posterior.sizes["chain"], posterior.sizes["draw"]
    lengths = model._mask.sum(axis=1).astype(int)
    emission_fn, param_order = ffbs._compile_emission_fn(model)

    ll = np.zeros((n_chains, n_post, int(lengths.sum())))
    for c in range(n_chains):
        for d in range(n_post):
            params = [
                ffbs._draw_param_value(model, nm, posterior, c, d) for nm in param_order
            ]
            log_em = np.asarray(emission_fn(*params))  # (N, T, K)
            offset = 0
            for n in range(N):
                Tn = int(lengths[n])
                log_alpha = forward_filter_np(
                    log_em[n, :Tn],
                    _log_P_np(posterior, c, d, n),
                    _log_pi0_np(model, posterior, c, d, n),
                )
                ll[c, d, offset : offset + Tn] = per_trial_delta_np(log_alpha)
                offset += Tn
    return ll


def regimes_np(model, idata, n_draws: int, seed: int | None) -> np.ndarray:
    """0.6.0's ``(n_draws, N, T)`` FFBS regime draws (``-1`` at padded trials)."""
    posterior = idata["posterior"].dataset
    N, T = model.n_participants, model.n_trials
    lengths = model._mask.sum(axis=1).astype(int)
    rng = np.random.default_rng(seed)

    emission_fn, param_order = ffbs._compile_emission_fn(model)
    n_chains, n_post = posterior.sizes["chain"], posterior.sizes["draw"]
    total = n_chains * n_post
    flat = rng.choice(total, size=min(n_draws, total), replace=False)
    draw_pairs = [divmod(int(i), n_post) for i in flat]

    regimes = np.full((len(draw_pairs), N, T), -1, dtype=int)
    for di, (c, d) in enumerate(draw_pairs):
        params = [
            ffbs._draw_param_value(model, nm, posterior, c, d) for nm in param_order
        ]
        log_em = np.asarray(emission_fn(*params))  # (N, T, K)
        for n in range(N):
            Tn = lengths[n]
            log_P = _log_P_np(posterior, c, d, n)
            log_alpha = forward_filter_np(
                log_em[n, :Tn], log_P, _log_pi0_np(model, posterior, c, d, n)
            )
            regimes[di, n, :Tn] = backward_sample_np(log_alpha, log_P, rng)
    return regimes
