"""Post-hoc regime recovery (FFBS) and per-trial log-likelihood (design §5.5/§5.6).

NUTS samples only the continuous parameters; the discrete regimes ``s_{n,t}`` are
marginalised out by the forward algorithm at sampling time (§3.3).  This module
reconstructs them *after* sampling:

- ``infer_regimes`` runs Forward-Filter Backward-Sample (FFBS) for a set of
  posterior draws, drawing one plausible regime sequence per participant per
  draw — a posterior over regime trajectories.
- ``compute_log_likelihood`` reconstructs the per-trial one-step-ahead
  contributions ``log p(y_t | y_{1:t-1}, theta)`` so ``arviz.loo`` works despite
  the sampler graph contributing only the scalar marginal (§3.4).

Both consume the *same* emission and the *same* forward recursion as sampling
time, here in float64 with ``P`` and ``pi0`` floored at 1e-300 (see
``_log_pi0_for_draw``).  ``build_log_emission`` is recompiled to a NumPy callable via
``pytensor.function``, which works uniformly across the analytical, LAN-pytensor,
and LAN-jax backends (each is an ordinary pytensor graph node).  The forward
pass is :func:`~hssm.hmm.likelihoods.forward.forward_filter`, the sampler's scan
with its per-step outputs kept, compiled once and run on many posterior draws at
a time: draws and participants share its batch axis, each row with its own
transition matrix (one shared ``P`` per draw, or one per participant).  The
per-trial terms are the scan's step log-normalisers; the backward sampling is
vectorised over draws and participants.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import jax
import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.compile.mode import get_default_mode, get_mode
from pytensor.link.jax.linker import JAXLinker
from scipy.special import softmax

from .likelihoods.builder import build_log_emission, person_param_set
from .likelihoods.forward import forward_filter
from .rsssm import _is_fixed_scalar
from .specs import (
    DirichletInitialDistribution,
    NoPooling,
    StationaryInitialDistribution,
)
from .utils import log_stationary_distribution

if TYPE_CHECKING:
    from collections.abc import Iterator

    from xarray import DataTree

    from .rsssm import RSSSM

_logger = logging.getLogger("hssm")

# Posterior draws are filtered in chunks whose emission array, ``(draws, N, T,
# K)`` float64, holds at most this many values (32 MB).  The filter's working
# memory is proportional to the chunk: a few times the emission array (its
# masked copy, the scan's outputs and their stacking), plus the outputs kept.
_CHUNK_VALUES = 1 << 22


# ----------------------------------------------------------------------------
# Emission callable (shared by FFBS and per-trial logp)
# ----------------------------------------------------------------------------


def _compile_emission_fn(model: RSSSM):
    """Compile the ``(N, T, K)`` log-emission to a NumPy callable.

    Returns ``(fn, param_order)`` where ``fn(*param_arrays)`` yields the
    ``(N, T, K)`` per-trial, per-regime emission log-density and ``param_order``
    is the list of SSM parameter names in the order ``fn`` expects them.
    """
    K, N, T = model.K, model.n_participants, model.n_trials
    pooling_mode = model._pooling_mode
    person = person_param_set(
        pooling_mode, model.list_params or [], model._person_params
    )

    inputs: list[pt.TensorVariable] = []
    param_values: dict[str, pt.TensorVariable] = {}
    for name in model.list_params or []:
        is_regime = name in model._regime_params
        # One axis per participant and one per regime, as the parameter has.
        ndim = int(name in person) + int(is_regime)
        sym = pt.tensor(name, shape=(None,) * ndim)
        inputs.append(sym)
        param_values[name] = sym

    log_emission = build_log_emission(
        dist_class=model._emission_dist,
        param_values=param_values,
        data_flat_np=model._data_padded.reshape(N * T, model._data_padded.shape[-1]),
        K=K,
        n_participants=N,
        n_trials=T,
        regime_params=model._regime_params,
        pooling=pooling_mode,
        broadcast_params=model._broadcast_params,
        person_params=model._person_params,
    )
    # `allow_input_downcast` (PyMC's own convention for compiled model
    # functions): the posterior values fed in are float64, while the graph is
    # built in `floatX` — under `hssm.set_floatX("float32")` a strict function
    # would refuse them outright.
    fn = pytensor.function(
        inputs,
        log_emission,
        on_unused_input="ignore",
        allow_input_downcast=True,
    )
    return fn, list(model.list_params or [])


def _draw_param_value(model: RSSSM, name: str, posterior, chain: int, draw: int):
    """Return the value of SSM parameter ``name`` for one posterior draw.

    Inferred parameters are read from the posterior; fixed scalars / fixed-per-
    regime vectors are taken from the config and broadcast to the shape the
    compiled emission expects under the active pooling mode.  A pooled
    parameter is inferred, and read from its per-participant deterministic.
    """
    cfg = model.model_config
    is_no_pooling = isinstance(cfg.pooling, NoPooling)
    is_regime = name in model._regime_params
    spec = cfg.param_specs.get(name)
    K, N = model.K, model.n_participants

    # Fixed value supplied directly (scalar or length-K list).
    is_fixed_scalar = _is_fixed_scalar(spec)
    is_fixed_vector = isinstance(spec, (list, tuple, np.ndarray))
    if is_fixed_scalar or is_fixed_vector:
        val = np.asarray(spec, dtype=float)
        if not is_no_pooling:
            return val  # full pooling: scalar or (K,)
        # no pooling: broadcast across participants.
        return np.broadcast_to(val, (N, K) if is_regime else (N,)).astype(float)

    # Inferred: read from the posterior (shape already matches the pooling mode).
    return np.asarray(posterior[name].values[chain, draw], dtype=float)


def _log_pi0_for_draw(model: RSSSM, posterior, chain: int, draw: int) -> np.ndarray:
    """Log initial-state distribution for one draw: ``(K,)`` or ``(N, K)``.

    Uses the posterior ``pi0`` when it is estimable, the stationary
    distribution of the draw's ``P`` under ``initial_distribution=
    "stationary"`` (one per participant when ``P`` is per participant), and
    otherwise the fixed config vector — FFBS must use the same ``pi0`` the
    model was fit with (a hardcoded uniform would be inconsistent with an
    estimable or fixed-non-uniform pi0).
    """
    K = model.K
    init = model.model_config.initial_distribution
    if isinstance(init, StationaryInitialDistribution):
        # Recomputed from P, on logs as the sampler did, rather than read from
        # the `pi0` deterministic, which a posterior built or subset by hand
        # may lack.  `_log_P_for_draw` checks P's shape and floors an exact-zero
        # transition at 1e-300, as the filter takes it, so a chain with a
        # regime that is never left still has a finite stationary distribution.
        log_pi0 = log_stationary_distribution(
            _log_P_for_draw(model, posterior, chain, draw)
        )
        if not np.all(np.isfinite(log_pi0)):
            raise ValueError(
                f"The stationary distribution of `P` at chain {chain}, draw "
                f"{draw} is not finite: {np.exp(log_pi0)}.  `P` must hold "
                "finite, non-negative rows that sum to 1."
            )
        return log_pi0
    if isinstance(init, DirichletInitialDistribution):
        pi0 = np.asarray(posterior["pi0"].values[chain, draw], dtype=float)
    else:
        pi0 = np.asarray(init.pi0_value(K), dtype=float)
    # The 1e-300 floor keeps a fixed pi0 with an exact-zero entry finite in this
    # post-hoc path; the sampling-time graph uses bare log() (an impossible
    # initial regime is genuinely -inf there).  The difference is immaterial: a
    # zeroed pi0 entry contributes negligibly to the forward filter either way.
    return np.log(pi0 + 1e-300)


def _log_P_for_draw(model: RSSSM, posterior, chain: int, draw: int) -> np.ndarray:
    """Log transition matrix for one draw.

    ``(K, K)`` or ``(1, K, K)`` when shared by all participants, ``(N, K, K)``
    when per participant; the caller broadcasts a shared one.  The 1e-300 floor
    keeps an exact-zero transition finite, as for ``pi0``.
    """
    K, N = model.K, model.n_participants
    P = np.asarray(posterior["P"].values[chain, draw], dtype=float)
    if P.shape not in ((K, K), (1, K, K), (N, K, K)):
        raise ValueError(
            f"The posterior's `P` must be (chain, draw, {K}, {K}), "
            f"(chain, draw, 1, {K}, {K}) or (chain, draw, {N}, {K}, {K}) for "
            f"K = {K} regimes and N = {N} participants; got "
            f"(chain, draw, {', '.join(map(str, P.shape))})."
        )
    return np.log(P + 1e-300)


# ----------------------------------------------------------------------------
# The batched forward filter and backward sampler
# ----------------------------------------------------------------------------


def _compile_filter_fn(K: int, T: int, with_alpha: bool):
    """Compile the forward filter over a batch of independent sequences.

    The returned ``fn(log_em, log_P, log_pi0, mask)`` takes ``(B, T, K)``
    emissions, ``(B, K, K)`` log transition matrices, ``(B, K)`` log initial
    distributions and a ``(B, T)`` mask, one row per sequence (here, per draw
    and participant), and returns the ``(B, T)`` step log-normalisers, and with
    ``with_alpha`` also the ``(B, T, K)`` normalised log-forward variables.
    ``B`` may change from call to call; ``T`` is fixed, which also lets the
    function compile under PyTensor's JAX mode.

    The filter runs in float64 whatever the configured mode.  Under PyTensor's
    JAX mode with JAX's x64 off (as ``hssm.set_floatX("float32")`` sets), a
    JAX-compiled float64 graph silently computes in float32, so there the
    function is compiled with Numba instead.
    """
    log_em = pt.tensor("log_em", shape=(None, T, K), dtype="float64")
    log_P = pt.tensor("log_P", shape=(None, K, K), dtype="float64")
    log_pi0 = pt.tensor("log_pi0", shape=(None, K), dtype="float64")
    mask = pt.tensor("mask", shape=(None, T), dtype="float64")
    log_c, log_alpha = forward_filter(log_em, log_P, log_pi0, mask)
    outputs = [log_c, log_alpha] if with_alpha else [log_c]
    mode = get_default_mode()
    if isinstance(mode.linker, JAXLinker) and not jax.config.jax_enable_x64:
        mode = get_mode("NUMBA")
    return pytensor.function([log_em, log_P, log_pi0, mask], outputs, mode=mode)


def _chunks(
    draw_pairs: list[tuple[int, int]], model: RSSSM
) -> Iterator[list[tuple[int, int]]]:
    """Split ``draw_pairs`` into consecutive chunks of at most ``_CHUNK_VALUES``."""
    per_draw = model.n_participants * model.n_trials * model.K
    size = max(1, _CHUNK_VALUES // per_draw)
    for start in range(0, len(draw_pairs), size):
        yield draw_pairs[start : start + size]


def _filter_draws(
    model: RSSSM,
    posterior,
    draw_pairs: list[tuple[int, int]],
    emission_fn,
    param_order: list[str],
    filter_fn,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Run the compiled filter on a chunk of draws, all participants at once.

    Returns the filter's outputs reshaped to ``(D, N, T)`` (and ``(D, N, T,
    K)``), and the ``(D, N, K, K)`` log transition matrices used.
    """
    K, N, T = model.K, model.n_participants, model.n_trials
    D = len(draw_pairs)
    log_em = np.empty((D, N, T, K))
    log_P = np.empty((D, N, K, K))
    log_pi0 = np.empty((D, N, K))
    for i, (c, d) in enumerate(draw_pairs):
        params = [_draw_param_value(model, nm, posterior, c, d) for nm in param_order]
        log_em[i] = emission_fn(*params)
        # A shared P (or pi0) is repeated for every participant: the batch axis
        # carries draws and participants together, one row per sequence.
        log_P[i] = _log_P_for_draw(model, posterior, c, d)
        log_pi0[i] = _log_pi0_for_draw(model, posterior, c, d)
    mask = np.broadcast_to(model._mask.astype(float), (D, N, T))

    outputs = filter_fn(
        log_em.reshape(D * N, T, K),
        log_P.reshape(D * N, K, K),
        log_pi0.reshape(D * N, K),
        mask.reshape(D * N, T),
    )
    shapes = [(D, N, T), (D, N, T, K)]
    return [np.asarray(o).reshape(s) for o, s in zip(outputs, shapes)], log_P


def _backward_sample(
    log_alpha: np.ndarray,
    log_P: np.ndarray,
    lengths: np.ndarray,
    uniforms: np.ndarray,
) -> np.ndarray:
    """Draw regime sequences from ``p(s_{1:T} | y_{1:T}, theta)``, batched.

    ``log_alpha`` is ``(B, T, K)`` filtered log-probabilities, ``log_P`` the
    ``(B, K, K)`` log transition matrices, ``lengths`` the ``(B,)`` real trial
    counts and ``uniforms`` ``(B, T)`` draws from U(0, 1), one per trial.
    Sequence ``b`` starts from its last real trial and works backwards:

        s_{T_b - 1} ~ Cat(alpha_{T_b - 1}),
        p(s_t = k | s_{t+1}, y) ∝ alpha_t(k) P[k, s_{t+1}].

    Each categorical draw inverts the CDF at that trial's uniform, as
    ``numpy.random.Generator.choice`` does.  Returns ``(B, T)`` regime indices,
    ``-1`` at padded trials.
    """
    B, T, K = log_alpha.shape
    rows = np.arange(B)
    s = np.full((B, T), -1, dtype=int)
    for t in range(T - 1, -1, -1):
        active = lengths > t
        if not active.any():
            continue
        logits = log_alpha[:, t, :]
        if t + 1 < T:
            # Condition on the next regime where trial t + 1 is real; a
            # sequence whose last real trial is t starts here instead.
            has_next = lengths > t + 1
            nxt = np.where(has_next, s[:, t + 1], 0)
            logits = np.where(has_next[:, None], logits + log_P[rows, :, nxt], logits)
        cdf = np.cumsum(softmax(logits, axis=1), axis=1)
        cdf /= cdf[:, -1:]
        # The number of CDF values at or below u (searchsorted, side="right").
        draw = (cdf <= uniforms[:, t, None]).sum(axis=1)
        s[active, t] = draw[active]
    return s


def _participant_lengths(model: RSSSM) -> np.ndarray:
    """Return the number of real (non-padded) trials per participant."""
    return model._mask.sum(axis=1).astype(int)


def _select_draws(
    posterior, n_draws: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    """Pick ``n_draws`` ``(chain, draw)`` index pairs without replacement."""
    n_chains, n_post = posterior.sizes["chain"], posterior.sizes["draw"]
    total = n_chains * n_post
    k = min(n_draws, total)
    flat = rng.choice(total, size=k, replace=False)
    return [divmod(int(i), n_post) for i in flat]


def _check_finite_terms(
    log_c: np.ndarray, real: np.ndarray, draw_pairs: list[tuple[int, int]]
) -> None:
    """Raise if a draw's filter breaks down at a real trial.

    ``log_c`` is the filter's ``(D, N, T)`` step log-normalisers for the draws
    ``draw_pairs`` and ``real`` the ``(N, T)`` real-trial mask.  A non-finite
    term (a NaN or infinite parameter value, a ``P`` with a negative or NaN
    entry, an emission of -inf in every regime) leaves no regime probabilities
    to sample from at that trial and every later one; 0.6.0's sampler raised
    there too.
    """
    bad = ~np.isfinite(log_c) & real[None]
    if bad.any():
        i, n, t = np.argwhere(bad)[0]
        chain, draw = draw_pairs[i]
        raise ValueError(
            f"Cannot draw regimes for posterior draw (chain {chain}, draw "
            f"{draw}): participant {n}'s likelihood is not finite at trial {t} "
            f"({log_c[i, n, t]}).  Check that draw's parameter values (a NaN or "
            "infinite value, or a `P` whose rows are not probabilities)."
        )


def _uniforms_for_draws(
    rng: np.random.Generator, n_draws: int, lengths: np.ndarray, n_trials: int
) -> np.ndarray:
    """``(n_draws, N, T)`` uniforms for the backward sampler, in a fixed order.

    The stream is consumed draw by draw, participant by participant, and from
    each participant's last real trial backwards: the order in which 0.6.0's
    loop drew them, so a seed almost surely gives the regimes it gave.  (The
    two filters' regime probabilities agree to rounding, about 1e-14, so a
    draw differs only if its uniform falls between them.)  Padded trials get
    0.
    """
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    trials = np.arange(n_trials)
    real = trials[None, :] < lengths[:, None]  # (N, T)
    # Column of the stream that participant n's trial t reads.
    column = np.where(real, offsets[:, None] + lengths[:, None] - 1 - trials, 0)
    stream = rng.random((n_draws, int(lengths.sum())))
    return np.where(real[None], stream[:, column], 0.0)


# ----------------------------------------------------------------------------
# Public entry points (called by RSSSM methods)
# ----------------------------------------------------------------------------


def infer_regimes(
    model: RSSSM, idata: DataTree, n_draws: int, seed: int | None
) -> DataTree:
    """FFBS posterior over regime sequences (design §5.5)."""
    import xarray as xr

    # `.dataset` unwraps the DataTree node to a plain Dataset view, so variable
    # lookups return DataArrays (a DataTree's `.values` is the mapping method).
    posterior = idata["posterior"].dataset
    K, N, T = model.K, model.n_participants, model.n_trials
    lengths = _participant_lengths(model)
    real = model._mask > 0.5  # (N, T)
    rng = np.random.default_rng(seed)

    emission_fn, param_order = _compile_emission_fn(model)
    filter_fn = _compile_filter_fn(K, T, with_alpha=True)
    draw_pairs = _select_draws(posterior, n_draws, rng)
    n_eff = len(draw_pairs)

    regimes = np.full((n_eff, N, T), -1, dtype=int)
    start = 0
    for chunk in _chunks(draw_pairs, model):
        D = len(chunk)
        (log_c, log_alpha), log_P = _filter_draws(
            model, posterior, chunk, emission_fn, param_order, filter_fn
        )
        _check_finite_terms(log_c, real, chunk)
        uniforms = _uniforms_for_draws(rng, D, lengths, T)
        s = _backward_sample(
            log_alpha.reshape(D * N, T, K),
            log_P.reshape(D * N, K, K),
            np.tile(lengths, D),
            uniforms.reshape(D * N, T),
        )
        regimes[start : start + D] = s.reshape(D, N, T)
        start += D

    # Monte-Carlo marginal p(s_{n,t}=k | y, theta), NaN at padded trials.
    freq = np.full((N, T, K), np.nan)
    for n in range(N):
        Tn = lengths[n]
        seq = regimes[:, n, :Tn]  # (n_eff, Tn)
        onehot = (seq[:, :, None] == np.arange(K)[None, None, :]).mean(axis=0)
        freq[n, :Tn, :] = onehot

    ds = xr.Dataset(
        {
            "regimes": (("draw", "participant", "trial"), regimes),
            "regime_sample_frequency": (("participant", "trial", "regime"), freq),
        },
        coords={
            "draw": np.arange(n_eff),
            "participant": np.arange(N),
            "trial": np.arange(T),
            "regime": np.arange(K),
        },
    )
    return xr.DataTree.from_dict({"posterior_regimes": ds})


def compute_log_likelihood(model: RSSSM, idata: DataTree) -> DataTree:
    """Attach the post-hoc per-trial log-likelihood group (design §5.6).

    For every posterior draw, the forward filter's step log-normaliser of trial
    ``t`` is the one-step-ahead per-trial contribution ``log p(y_t | y_{1:t-1},
    theta)``, the same quantity as ``logZ_t - logZ_{t-1}`` for the running
    log-evidence ``logZ_t``.  By construction the per-participant sum equals
    that participant's marginal, and the grand total equals the scalar marginal
    the sampler used, up to rounding (the terms are computed in float64, so in
    a float32 model they differ from the sampler's value in its last digits),
    so ``arviz.loo`` can consume the result.

    The ``log_likelihood`` group is laid out over the **real** trials only as a
    single ``__obs__`` axis (participant-major, matching the input row order),
    shape ``(chain, draw, n_real_trials)``.  Padded trials of unbalanced panels
    are *excluded* — folding them in (as logp 0) would make ``arviz.loo`` count
    spurious, perfectly-predicted observations and bias the result.  The group
    is overwritten if it already exists (idempotent re-runs).

    Caveat (interpretation).  The per-trial contributions are *one-step-ahead*
    predictive terms ``p(y_t | y_{1:t-1}, theta)``, so within a participant they
    are serially dependent through the latent regime chain (the trials are not
    exchangeable).  ``arviz.loo`` treats each ``__obs__`` as an independent
    observation, so the resulting estimate is an *approximate*
    leave-one-out (closer in spirit to leave-future-out); treat it as a relative
    model-comparison score rather than an exact LOO.  The factorisation itself is
    exact: the per-participant sum of contributions equals that participant's
    marginal.

    The filter runs for **every** posterior draw, compiled and batched over
    draws and participants; the emission is evaluated once per draw.
    """
    import xarray as xr

    # `.dataset` unwraps the DataTree node to a plain Dataset view, so variable
    # lookups return DataArrays (a DataTree's `.values` is the mapping method).
    posterior = idata["posterior"].dataset
    N = model.n_participants
    n_chains, n_post = posterior.sizes["chain"], posterior.sizes["draw"]
    lengths = _participant_lengths(model)
    n_obs = int(lengths.sum())
    real = model._mask > 0.5  # (N, T); real trials first in each row

    _logger.info(
        "Reconstructing per-trial log-likelihood over %d draws (%d chains x %d) "
        "for %d participants.",
        n_chains * n_post,
        n_chains,
        n_post,
        N,
    )
    emission_fn, param_order = _compile_emission_fn(model)
    filter_fn = _compile_filter_fn(model.K, model.n_trials, with_alpha=False)

    ll = np.zeros((n_chains, n_post, n_obs))
    all_pairs = [(c, d) for c in range(n_chains) for d in range(n_post)]
    for chunk in _chunks(all_pairs, model):
        (log_c,), _ = _filter_draws(
            model, posterior, chunk, emission_fn, param_order, filter_fn
        )
        chains, draws = np.asarray(chunk).T
        # Boolean indexing over (N, T) keeps participant-major, trial order.
        ll[chains, draws] = log_c[:, real]

    # Provenance: map each obs back to its (participant, trial) for traceability.
    obs_participant = np.concatenate(
        [np.full(int(lengths[n]), n) for n in range(N)]
    ).astype(int)
    obs_trial = np.concatenate([np.arange(int(lengths[n])) for n in range(N)])

    ds = xr.Dataset(
        {"obs": (("chain", "draw", "__obs__"), ll)},
        coords={
            "chain": posterior.coords["chain"].values,
            "draw": posterior.coords["draw"].values,
            "__obs__": np.arange(n_obs),
            "participant": ("__obs__", obs_participant),
            "trial": ("__obs__", obs_trial),
        },
    )
    if "log_likelihood" in idata:
        del idata["log_likelihood"]
    idata["log_likelihood"] = ds
    return idata
