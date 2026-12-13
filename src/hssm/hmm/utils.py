"""Utilities for regime-switching SSMs: priors, panels and Markov chains.

Unlike RLSSM (which requires a *balanced* panel), :class:`RSSSM` supports
unbalanced panels by end-padding every participant to ``T_max`` and carrying an
emission mask that zeroes the padded steps inside the forward recursion (design
doc §3.5).  The padded marginal is **exact**: a padded step contributes 0 to
the emission term while the transition still advances, and because each row of
``P`` sums to 1 the running marginal is unchanged.

:func:`log_stationary_distribution` gives the starting state of
``initial_distribution="stationary"``.  :func:`make_prior_rv` builds a random
variable from a prior dict or ``bmb.Prior``; every RSSSM node is built with it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import bambi as bmb
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pytensor.graph.basic import Variable
from scipy.special import logsumexp as _np_logsumexp

if TYPE_CHECKING:
    import pandas as pd


def is_fixed_scalar(spec: Any) -> bool:
    """Return whether ``spec`` is a scalar *fixed* value for a parameter.

    ``np.number`` is included so numpy scalars (e.g. ``np.float32(0.8)``, which
    unlike ``np.float64`` is not a ``float`` subclass) fix the parameter rather
    than silently falling through to an inferred RV.  Booleans are excluded even
    though ``bool`` subclasses ``int``.
    """
    return isinstance(spec, (int, float, np.number)) and not isinstance(
        spec, (bool, np.bool_)
    )


def is_fixed_vector(spec: Any) -> bool:
    """Return whether ``spec`` is a fixed per-regime vector (list, tuple or 1-D array).

    A scalar (shared) and a 0-D ndarray are *not* per-regime: the one predicate
    keeps the ``p_outlier`` check, the length-K check and the degeneracy check
    agreeing on what counts as per-regime.
    """
    return isinstance(spec, (list, tuple)) or (
        isinstance(spec, np.ndarray) and spec.ndim == 1
    )


def split_prior(prior: dict[str, Any] | bmb.Prior) -> tuple[str | None, dict[str, Any]]:
    """Return a prior's distribution name and a copy of its arguments.

    ``prior`` is an HSSM-style dict, ``{"name": "Normal", "mu": 0.0, ...}``, or
    a ``bmb.Prior``.  The name is ``None`` when a dict has none.
    """
    if isinstance(prior, bmb.Prior):
        return prior.name, dict(prior.args)
    args = dict(prior)
    return args.pop("name", None), args


def check_prior_supported(name: str, prior: Any) -> None:
    """Raise if ``prior`` is a ``bmb.Prior`` with bounds or a custom ``dist``.

    Such a prior keeps its distribution in ``dist`` and leaves ``args`` empty,
    so building it from its name alone would silently use that distribution's
    defaults.
    """
    if isinstance(prior, bmb.Prior) and prior.dist is not None:
        raise NotImplementedError(
            f"The prior for {name!r} has bounds or a custom `dist`, which "
            "RSSSM does not support yet. Use a distribution that carries its "
            'own bounds, for example {"name": "TruncatedNormal", "mu": ..., '
            '"sigma": ..., "lower": ..., "upper": ...}.'
        )


def make_prior_rv(
    name: str,
    prior: dict[str, Any] | bmb.Prior,
    *,
    shape: Any = None,
    transform: Any = None,
    initval: Any = None,
) -> pt.TensorVariable:
    """Create the PyMC random variable ``name`` from a prior dict or ``bmb.Prior``.

    ``shape``, ``transform`` and ``initval`` are passed on when given.  An array
    ``initval`` is cast to ``pytensor.config.floatX``: a float64 array cannot be
    stored in the float32 random variables that ``hssm.set_floatX("float32")``
    creates.  Must be called inside a PyMC model context.
    """
    check_prior_supported(name, prior)
    dist_name, args = split_prior(prior)
    if dist_name is None:
        raise ValueError(f"The prior for {name!r} names no distribution: {prior!r}.")
    extra: dict[str, Any] = {}
    if shape is not None:
        extra["shape"] = shape
    if transform is not None:
        extra["transform"] = transform
    if initval is not None:
        extra["initval"] = (
            pm.pytensorf.floatX(np.asarray(initval)) if np.ndim(initval) else initval
        )
    return getattr(pm, dist_name)(name, **args, **extra)


def log_stationary_distribution(log_P: Any) -> Any:
    """Return the log stationary distribution of each transition matrix.

    ``pi`` solves ``pi P = pi`` with ``sum(pi) = 1``: the long-run share of
    trials spent in each regime.  This takes ``log P`` and returns ``log pi``,
    the form the forward pass uses; :func:`stationary_distribution` takes
    ``P`` and returns ``pi``.

    Parameters
    ----------
    log_P
        Logs of row-stochastic transition matrices, of shape ``(..., K, K)``,
        ``P[..., j, k] = P(k | j)``, as a NumPy array or a PyTensor tensor;
        leading axes (e.g. participants) are batched over.  For a tensor, the
        lengths of the last two axes must be known when the graph is built.
        The diagonal is not read.

    Returns
    -------
    np.ndarray or pt.TensorVariable
        ``log pi`` of shape ``(..., K)``, of the same kind as ``log_P`` (a
        NumPy array is computed in float64); ``-inf`` where ``pi`` is 0.

    Notes
    -----
    Computed by the Grassmann-Taksar-Heyman (GTH) algorithm (Grassmann,
    Taksar and Heyman, 1985, Operations Research 33(5)), on logs: Gaussian
    elimination that folds the regimes ``K - 1, ..., 1`` one at a time into
    the regimes below them, then recovers each regime's share by back
    substitution.  It only adds and multiplies non-negative numbers and
    divides by sums of them, which on logs are ``logsumexp``, ``logaddexp``,
    sums and differences.  Hence:

    - **Precision.**  Nothing cancels.  The relative error of ``pi`` is a
      small multiple of ``|log P_min|`` machine epsilons, ``P_min`` being the
      smallest off-diagonal entry: about ``1e-14`` in float64 at switch
      probabilities of ``1e-14``.  This is relative to the off-diagonal
      entries as given; if they are computed as 1 minus a stay probability,
      they carry its rounding error, and so does ``pi``.  Solving ``(P^T - I)
      pi = 0`` with one equation replaced by ``sum(pi) = 1`` instead forms
      ``1 - P_kk`` and loses about ``-log10(1 - P_kk)`` digits: at stay
      probabilities of ``1 - 1e-12`` its relative error is of order ``1e-4``.
    - **Range.**  Ratios of probabilities are differences of logs, so they
      neither overflow nor underflow: ``log pi`` is finite wherever ``log P``
      is, also where ``pi`` itself is below the smallest float.
    - **Gradient.**  The derivatives of ``logsumexp`` and ``logaddexp`` are
      weights between 0 and 1, so the gradient stays finite wherever ``log
      P`` is, however rare the switches.  In an RSSSM, ``log P`` is the log
      of the Dirichlet's simplex transform, which PyTensor rewrites into a
      log-softmax of the free values: finite even where ``P`` underflows.
    - **Backends.**  Every step is an elementwise operation, a slice or a
      reduction; the tests run it on PyTensor's Python VM, Numba and JAX.

    The diagonal of ``P`` is never read: a row's stay probability is 1 minus
    its switch probabilities.  The elimination divides by each regime's
    probability of moving, eventually, to a lower-numbered regime, so regime
    0 must be reachable from every regime, as it is whenever the off-diagonal
    entries are positive (e.g. under the Dirichlet transition prior).
    Otherwise the result is NaN, even when ``pi`` is unique, which only takes
    a single closed class (say, a regime other than 0 that is never left).

    At ``K = 2``, ``pi = (P_10, P_01) / (P_01 + P_10)``, i.e. ``(1 - P_11,
    1 - P_00) / (2 - P_00 - P_11)``.
    """
    # The same steps run on PyTensor tensors or NumPy arrays.
    logsumexp: Any
    logaddexp: Any
    where: Any
    stack: Any
    zeros_like: Any
    symbolic = isinstance(log_P, Variable)
    if symbolic:
        log_P = pt.as_tensor_variable(log_P)
        shape = log_P.type.shape  # static; None where unknown
        logsumexp, logaddexp = pt.logsumexp, pt.logaddexp
        where, stack, zeros_like = pt.where, pt.stack, pt.zeros_like
    else:
        log_P = np.asarray(log_P, dtype=float)
        shape = log_P.shape
        logsumexp, logaddexp = _np_logsumexp, np.logaddexp
        where, stack, zeros_like = np.where, np.stack, np.zeros_like
    if len(shape) < 2 or shape[-1] is None or shape[-2] != shape[-1]:
        # A static length of None does not equal K: the check stays, since a
        # graph cannot slice an (n, K) input with n != K into the right result.
        known = ", both known when the graph is built" if symbolic else ""
        raise ValueError(
            "Transition matrices must have shape (..., K, K): the last two axes "
            f"of equal length{known}; got shape {shape}."
        )
    K = int(shape[-1])

    # A placeholder on the diagonal, which is never read, so that a stay
    # probability of exactly 0 cannot put -inf into the elimination.
    L = where(np.eye(K, dtype=bool), zeros_like(log_P), log_P)

    # Elimination.  On entering step n, `L` is the log of the chain watched
    # only while it is in regimes 0..n (the regimes above n are folded in):
    # exp(L[i, j]) is the rate of moving i -> j, directly or through them.
    # Folding n in turns each move i -> n into a move to the regime j < n that
    # n leaves for next, which n picks with probability exp(L[n, j]) / leave.
    # `log_ratios[n][..., i]` is log(exp(L[i, n]) / leave).
    log_ratios: dict[int, Any] = {}
    for n in range(K - 1, 0, -1):
        log_leave = logsumexp(L[..., n, :n], axis=-1)
        log_ratios[n] = L[..., :n, n] - log_leave[..., None]
        L = logaddexp(L[..., :n, :n], log_ratios[n][..., :, None] + L[..., n, None, :n])

    # Back substitution of pi_n / pi_0 = sum_{i < n} (pi_i / pi_0) ratios[n][i],
    # on logs, from log(pi_0 / pi_0) = 0; then normalise.
    log_w = [zeros_like(log_P[..., 0, 0])]
    for n in range(1, K):
        log_w.append(logsumexp(stack(log_w, axis=-1) + log_ratios[n], axis=-1))
    log_w_all = stack(log_w, axis=-1)
    return log_w_all - logsumexp(log_w_all, axis=-1, keepdims=True)


def stationary_distribution(P: Any) -> Any:
    """Return the stationary distribution of each transition matrix in ``P``.

    ``pi`` solves ``pi P = pi`` with ``sum(pi) = 1``: the long-run share of
    trials spent in each regime.  It is the exponential of
    :func:`log_stationary_distribution` of ``log P``; see there for the
    algorithm, its precision and when it returns NaN.

    Parameters
    ----------
    P
        Row-stochastic transition matrices of shape ``(..., K, K)``,
        ``P[..., j, k] = P(k | j)``, as a NumPy array or a PyTensor tensor;
        leading axes (e.g. participants) are batched over.

    Returns
    -------
    np.ndarray or pt.TensorVariable
        ``pi`` of shape ``(..., K)``, of the same kind as ``P`` (a NumPy
        array is computed in float64).
    """
    if isinstance(P, Variable):
        return pt.exp(log_stationary_distribution(pt.log(P)))
    with np.errstate(divide="ignore"):  # log(0) = -inf: a move that never happens
        log_P = np.log(np.asarray(P, dtype=float))
    return np.exp(log_stationary_distribution(log_P))


def pad_and_align_to_T_max(
    data: pd.DataFrame,
    participant_col: str,
    data_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Group rows by participant, end-pad to ``T_max``, and build the mask.

    Rows must be grouped by participant and ordered by trial within each
    participant (the standard long-format / RLSSM row-order convention).  Each
    participant ``n`` with ``T_n < T_max`` is padded to ``T_max`` by
    duplicating its last real ``data_cols`` row (kept in-support so the masked
    emission never evaluates an out-of-support placeholder).

    Parameters
    ----------
    data
        Long-format trial data.
    participant_col
        Column identifying participants.
    data_cols
        The emission columns to extract (e.g. ``["rt", "response"]``).

    Returns
    -------
    data_padded
        ``(N, T_max, len(data_cols))`` float array.
    mask
        ``(N, T_max)`` float array, 1.0 for real trials and 0.0 for padded.
    n_participants
        Number of participants ``N``.
    n_trials
        ``T_max`` (the padded trial count).

    Raises
    ------
    ValueError
        If ``participant_col`` is missing, contains NaNs, or participant rows
        are not contiguous.

    Notes
    -----
    Only the grouping of rows by participant is checked. The order of trials
    within each participant cannot be checked here because no trial column is
    inspected. The forward recursion takes trial order from row order, so each
    participant's rows must already be in trial order.
    """
    if participant_col not in data.columns:
        raise ValueError(
            f"Column '{participant_col}' not found in data. Provide the correct "
            "participant column via `participant_col`."
        )
    missing_cols = [c for c in data_cols if c not in data.columns]
    if missing_cols:
        raise ValueError(f"Data is missing required column(s): {missing_cols}.")

    n_null = data[participant_col].isna().sum()
    if n_null > 0:
        raise ValueError(
            f"Column '{participant_col}' contains {n_null} NaN value(s). All rows "
            "must have a valid participant identifier."
        )

    # Participant rows must be contiguous; the forward recursion reshapes by
    # row position, so interleaved rows would mix subjects.
    pid = data[participant_col]
    # fillna: with a nullable dtype (Int64, string) the first comparison, against
    # the shifted-in missing value, is NA and would not count as a run.
    n_runs = int((pid != pid.shift()).fillna(True).sum())
    n_unique = int(pid.nunique())
    if n_runs != n_unique:
        raise ValueError(
            "Data rows must be contiguous per participant. The RSSSM forward "
            "recursion reads each participant's trial sequence from row order. "
            "Please sort the data by participant and, within participant, by "
            "trial order before passing it to RSSSM, e.g. "
            f"data.sort_values([{participant_col!r}, 'trial_id']) "
            "with your trial-order column in place of 'trial_id', or, if the "
            "rows are already in trial order within each participant, "
            f"data.sort_values({participant_col!r}, kind='stable'). The default "
            "single-column sort is not stable and can scramble the order of "
            "trials within participants."
        )

    # Preserve first-appearance order of participants.
    order = pid.drop_duplicates().tolist()
    values = data[data_cols].to_numpy(dtype=float)

    groups = []
    start = 0
    counts = pid.groupby(pid, sort=False).size()
    for p in order:
        t_n = int(counts[p])
        groups.append(values[start : start + t_n])
        start += t_n

    n_participants = len(groups)
    t_max = max(g.shape[0] for g in groups)
    n_cols = len(data_cols)

    # A regime-switching model needs at least one transition to identify the
    # Markov structure: the forward recursion scans over trials 1..T_max-1, so a
    # panel in which *every* participant has a single trial (T_max == 1) is
    # degenerate (the scan would iterate an empty sequence).  Single-trial
    # participants are fine as long as some participant has >= 2 trials.
    if t_max < 2:
        raise ValueError(
            "RSSSM needs at least 2 trials for at least one participant "
            f"(got T_max={t_max}); a single-trial-only panel cannot identify a "
            "Markov chain."
        )

    data_padded = np.empty((n_participants, t_max, n_cols), dtype=float)
    mask = np.zeros((n_participants, t_max), dtype=float)
    for i, g in enumerate(groups):
        t_n = g.shape[0]
        data_padded[i, :t_n] = g
        mask[i, :t_n] = 1.0
        if t_n < t_max:
            # Duplicate the last real trial into the padded tail (in-support).
            data_padded[i, t_n:] = g[-1]

    return data_padded, mask, n_participants, t_max
