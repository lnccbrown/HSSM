"""Layer 1: the batched forward recursion (``pytensor.scan``).

Marginalises the discrete regime sequence analytically so that only continuous
parameters remain for NUTS.  A *single* scan over the trial axis advances all
``N`` participants in lockstep (design doc §3.5); under numpyro it JIT-compiles
to ``jax.lax.scan``.  Unbalanced panels are handled by zeroing the emission at
padded steps via the mask, which leaves the running marginal exact.

The transition matrix and the initial distribution are either shared by all
participants or given per participant (``log_P`` of shape ``(N, K, K)``,
``log_pi0`` of shape ``(N, K)``).  A shared matrix, ``(K, K)`` or
``(1, K, K)``, is broadcast across participants inside the step, which then
builds the graph it built before per-participant matrices existed: a model with
one global P computes exactly the same numbers, in any precision.

The recursion is the **scaled** (normalised) forward algorithm: the running
log-forward vector ``log_alpha`` is renormalised to ``logsumexp = 0`` at every
trial, and the per-step log-normalisers are accumulated to recover the marginal.
This is mathematically identical to the textbook un-normalised recursion (the
marginal value matches to machine precision) and keeps ``log_alpha`` O(1), so
the gradient stays finite for arbitrarily long sequences whatever the backend
does.  The per-step log-normalisers are the one-step-ahead predictive densities
``log p(y_t | y_{1:t-1})``; :func:`forward_filter` returns them, with the
filtered regime probabilities, for the post-hoc per-trial log-likelihood and
regime recovery (``hssm.hmm.ffbs``).

The un-normalised ``log_alpha`` drifts ~linearly with the sequence length.
Before PyMC 6.3.0 that made the reverse-mode gradient through the scan NaN for
long panels (seen here for ``T >= ~400``) although the forward *value* stayed
finite: the logsumexp stabilisation was not applied inside the scan before
differentiation (pymc-devs/pymc-extras#720).  pymc-devs/pymc#8382 (PyMC 6.3.0)
fixed that, and pymc-devs/pytensor#2313 (PyTensor 3.3.0) made the logsumexp
gradient stable by construction, so on the PyMC versions HSSM supports the
un-normalised recursion is stable as well (same value and gradient to 1e-10 at
``T = 4000``, on the PyTensor and the JAX path).  The scaled form is kept
because it does not rely on those rewrites.
"""

from __future__ import annotations

import pytensor
import pytensor.tensor as pt


def _match_leading_axis(
    name: str, value: pt.TensorVariable, n_rows: int | None
) -> pt.TensorVariable:
    """Check a participant axis against the emission's ``N`` participants.

    A length known when the graph is built must be 1 (shared) or ``N``.  An
    unknown length is pinned to ``N`` when ``N`` is known, so a wrong row count
    raises when the function runs instead of broadcasting: against a
    one-participant emission, ``N`` rows would otherwise silently give ``N``
    runs.  Inputs whose length is known are returned unchanged.
    """
    rows = value.type.shape[0]
    if n_rows is None:
        return value
    if rows is None:
        return pt.specify_shape(value, (n_rows,) + (None,) * (value.ndim - 1))
    if rows not in (1, n_rows):
        raise ValueError(
            f"`{name}` has {rows} rows on its participant axis, but the emission "
            f"has {n_rows} participants; pass one row per participant, or one "
            "row for all."
        )
    return value


def _scan_log_P(log_P, n_rows: int | None) -> pt.TensorVariable:
    """Return ``log_P`` as the scan takes it: ``(K, K)`` shared, ``(N, K, K)`` not.

    A shared matrix, given as ``(K, K)`` or ``(1, K, K)``, reaches the scan as
    ``(K, K)``; the step gives it its participant axis.  That is the graph the
    shared case always had, so its value and gradient stay bit for bit the same.
    Passing ``(1, K, K)`` itself into the scan computes the same quantities but
    can reorder a float32 gradient sum, which changes its last bit.
    """
    log_P = pt.as_tensor_variable(log_P)
    if log_P.ndim == 2:
        return log_P
    if log_P.ndim == 3:
        log_P = _match_leading_axis("log_P", log_P, n_rows)
        return log_P[0] if log_P.type.shape[0] == 1 else log_P
    raise ValueError(
        "`log_P` must have shape (K, K), (1, K, K) or (N, K, K); got "
        f"{log_P.ndim} dimensions."
    )


def _as_batched_log_pi0(log_pi0, n_rows: int | None) -> pt.TensorVariable:
    """Return ``log_pi0`` as ``(1, K)`` (shared) or ``(N, K)`` (per person)."""
    log_pi0 = pt.as_tensor_variable(log_pi0)
    if log_pi0.ndim == 1:
        return log_pi0[None, :]
    if log_pi0.ndim == 2:
        return _match_leading_axis("log_pi0", log_pi0, n_rows)
    raise ValueError(
        f"`log_pi0` must have shape (K,) or (N, K); got {log_pi0.ndim} dimensions."
    )


def _scaled_forward(
    log_emission_lik: pt.TensorVariable,
    log_P: pt.TensorVariable,
    log_pi0: pt.TensorVariable,
    mask: pt.TensorVariable | None,
) -> tuple[pt.TensorVariable, pt.TensorVariable, pt.TensorVariable, pt.TensorVariable]:
    """Run the scaled forward recursion and return its pieces.

    Returns ``(log_c_0, log_alpha_0, log_c_seq, log_alpha_seq)``: the first
    trial's log-normaliser ``(N,)`` and normalised log-forward vector
    ``(N, K)``, then the same for trials ``1..T-1``, stacked trial-first as
    ``(T-1, N)`` and ``(T-1, N, K)``.
    """
    log_emission_lik = pt.as_tensor_variable(log_emission_lik)
    n_rows = log_emission_lik.type.shape[0]
    log_P = _scan_log_P(log_P, n_rows)  # (K, K) shared, or (N, K, K)
    log_pi0 = _as_batched_log_pi0(log_pi0, n_rows)  # (1 or N, K)

    if mask is not None:
        # Zero the emission at padded steps; the transition still advances, and
        # because rows of P sum to 1 the marginal is left unchanged.  Under the
        # scaled recursion a padded step contributes a log-normaliser of exactly
        # 0 (emission == 1 for every regime keeps the normalised alpha's mass at
        # 1), so the marginal stops accumulating after the last real trial.
        # This holds per participant, since each participant's P is stochastic.
        log_emission_lik = pt.switch(mask[:, :, None] > 0.5, log_emission_lik, 0.0)

    # Initialise with pi0 * first emission, then split off its log-normaliser so
    # the recurrent state enters the scan already normalised (logsumexp == 0).
    log_alpha_0 = log_pi0 + log_emission_lik[:, 0, :]  # (N, K)
    log_c_0 = pt.logsumexp(log_alpha_0, axis=1)  # (N,)
    log_alpha_init = log_alpha_0 - log_c_0[:, None]  # (N, K), normalised

    def forward_step(log_emission_t, log_alpha_prev, log_P_):
        # log_alpha_prev[:, :, None] : (N, K_prev, 1)   (normalised: logsumexp 0)
        # log_P_                     : (K_prev, K_next) when shared, given its
        #                              participant axis here as (1, K, K) and
        #                              broadcast; (N, K_prev, K_next) when per
        #                              participant
        # logsumexp over the previous-regime axis (axis=1) marginalises j.
        if log_P_.ndim == 2:
            log_P_ = log_P_[None, :, :]
        trans = pt.logsumexp(log_alpha_prev[:, :, None] + log_P_, axis=1)
        log_alpha_t = trans + log_emission_t  # (N, K), un-normalised
        log_c_t = pt.logsumexp(log_alpha_t, axis=1)  # (N,) step log-normaliser
        return log_alpha_t - log_c_t[:, None], log_c_t

    # scan iterates over the leading axis -> move trial axis to the front.
    emission_seq = log_emission_lik[:, 1:, :].dimshuffle(1, 0, 2)  # (T-1, N, K)

    # (A regime-switching model requires T >= 2; a single-trial panel is
    # degenerate and unsupported.)  ``log_alpha`` is recurrent (carries its init);
    # ``log_c`` is collected each step (outputs_info ``None``).
    log_alpha_seq, log_c_seq = pytensor.scan(
        fn=forward_step,
        sequences=[emission_seq],
        outputs_info=[log_alpha_init, None],
        non_sequences=[log_P],
        return_updates=False,
    )
    return log_c_0, log_alpha_init, log_c_seq, log_alpha_seq


def forward_log_marginal(
    log_emission_lik: pt.TensorVariable,
    log_P: pt.TensorVariable,
    log_pi0: pt.TensorVariable,
    mask: pt.TensorVariable | None = None,
) -> pt.TensorVariable:
    """Joint marginal log-likelihood across participants.

    Parameters
    ----------
    log_emission_lik
        ``(N, T, K)`` per-participant, per-trial, per-regime emission logp.
    log_P
        Log transition matrix, ``log_P[..., j, k] = log P(k | j)``: ``(K, K)``
        or ``(1, K, K)`` for one matrix shared by all participants, or
        ``(N, K, K)`` for one per participant.  A leading axis of length 1
        must be known when the graph is built (as ``log_P[None]`` gives); one
        whose length is unknown then must have ``N`` rows, which is checked
        when the function runs.
    log_pi0
        Log initial-state distribution: ``(K,)`` or ``(1, K)`` shared by all
        participants, or ``(N, K)`` per participant.  As for ``log_P``, a
        leading axis of length 1 must be known when the graph is built, and
        one whose length is unknown must have ``N`` rows.
    mask
        Optional ``(N, T)`` mask, 1.0 for real trials and 0.0 for padded
        (unbalanced panels).  When ``None`` every trial is treated as real.

    Returns
    -------
    pt.TensorVariable
        Scalar ``sum_n log p(y_{n,1..T_n} | theta_n, P_n, pi0_n)``.
    """
    log_c_0, _, log_c_seq, _ = _scaled_forward(log_emission_lik, log_P, log_pi0, mask)

    # Per-participant marginal log Z_n = log_c_0[n] + sum_t log_c_t[n].
    # log_c_seq: (T-1, N).  Sum the step normalisers, add the initial one, then
    # sum across participants.
    log_marginal_per_participant = log_c_0 + pt.sum(log_c_seq, axis=0)  # (N,)
    return pt.sum(log_marginal_per_participant)


def forward_filter(
    log_emission_lik: pt.TensorVariable,
    log_P: pt.TensorVariable,
    log_pi0: pt.TensorVariable,
    mask: pt.TensorVariable | None = None,
) -> tuple[pt.TensorVariable, pt.TensorVariable]:
    """Per-trial terms and filtered regime probabilities of the forward pass.

    The scan of :func:`forward_log_marginal`, with every step's outputs kept.
    Arguments and shapes are as there.

    Returns
    -------
    log_c
        ``(N, T)`` step log-normalisers, ``log_c[n, t] = log p(y_{n,t} |
        y_{n,1..t-1})``: the one-step-ahead predictive density of each trial.
        A participant's terms over their real trials sum to their marginal;
        at a padded trial the term is 0 up to rounding.
    log_alpha
        ``(N, T, K)`` normalised log-forward variables: at a real trial the
        filtered ``log p(s_{n,t} = k | y_{n,1..t})``; at a padded trial
        ``t >= T_n`` the forecast ``log p(s_{n,t} = k | y_{n,1..T_n})`` from
        the participant's last real trial.
    """
    log_c_0, log_alpha_0, log_c_seq, log_alpha_seq = _scaled_forward(
        log_emission_lik, log_P, log_pi0, mask
    )
    log_c = pt.concatenate([log_c_0[:, None], log_c_seq.T], axis=1)
    log_alpha = pt.concatenate(
        [log_alpha_0[:, None, :], log_alpha_seq.dimshuffle(1, 0, 2)], axis=1
    )
    return log_c, log_alpha
