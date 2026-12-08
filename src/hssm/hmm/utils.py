"""Utilities for regime-switching SSMs: panel preprocessing and Markov chains.

Unlike RLSSM (which requires a *balanced* panel), :class:`RSSSM` supports
unbalanced panels by end-padding every participant to ``T_max`` and carrying an
emission mask that zeroes the padded steps inside the forward recursion (design
doc §3.5).  The padded marginal is **exact**: a padded step contributes 0 to
the emission term while the transition still advances, and because each row of
``P`` sums to 1 the running marginal is unchanged.

:func:`stationary_distribution` gives the starting state of
``initial_distribution="stationary"``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytensor.tensor as pt
from pytensor.graph.basic import Variable

if TYPE_CHECKING:
    import pandas as pd


def stationary_distribution(P: Any) -> Any:
    """Return the stationary distribution of each transition matrix in ``P``.

    ``pi`` solves ``pi P = pi`` with ``sum(pi) = 1``: the long-run share of
    trials spent in each regime.

    Parameters
    ----------
    P
        Row-stochastic transition matrices of shape ``(..., K, K)``,
        ``P[..., j, k] = P(k | j)``, as a NumPy array or a PyTensor tensor;
        leading axes (e.g. participants) are batched over.  For a tensor,
        ``K`` must be known when the graph is built.  The chain must be
        irreducible (every regime reachable from every other) for ``pi`` to be
        unique; positive off-diagonal entries ensure it, as under the
        Dirichlet transition prior.

    Returns
    -------
    np.ndarray or pt.TensorVariable
        ``pi`` of shape ``(..., K)``, of the same kind as ``P`` (a NumPy
        array is computed in float64).

    Notes
    -----
    Computed by the Grassmann-Taksar-Heyman (GTH) algorithm (Grassmann,
    Taksar and Heyman, 1985, Operations Research 33(5)): Gaussian
    elimination that folds the regimes ``K - 1, ..., 1`` one at a time into
    the regimes below them, then recovers each regime's share by back
    substitution.  It adds, multiplies and divides non-negative numbers only,
    so nothing cancels and every entry of ``pi`` keeps close to full relative
    precision however close the stay probabilities are to 1.  Solving
    ``(P^T - I) pi = 0`` with one equation replaced by ``sum(pi) = 1`` instead
    forms ``1 - P_kk`` and loses about ``-log10(1 - P_kk)`` digits: at stay
    probabilities of ``1 - 1e-12`` its relative error is of order ``1e-4``.

    The diagonal of ``P`` is never read, since a row's stay probability is 1
    minus its switch probabilities.  Every step is a slice, a sum, a product
    or a quotient, so the result is differentiable and compiles on every
    PyTensor backend (C, Numba, JAX).  At ``K = 2`` it is ``pi = (P_10,
    P_01) / (P_01 + P_10)``, i.e. ``(1 - P_11, 1 - P_00) / (2 - P_00 - P_11)``.
    """
    symbolic = isinstance(P, Variable)
    if symbolic:
        P = pt.as_tensor_variable(P)
        shape = P.type.shape  # static; None where unknown
    else:
        P = np.asarray(P, dtype=float)
        shape = P.shape
    if len(shape) < 2 or shape[-1] is None or shape[-2] != shape[-1]:
        raise ValueError(
            "`P` must have shape (..., K, K), with K known when the graph is "
            f"built; got shape {shape}."
        )
    K = int(shape[-1])

    # Elimination.  On entering step n, `A` is the chain watched only while it
    # is in regimes 0..n (the regimes above n are folded in): A[i, j] is the
    # rate of moving i -> j, directly or through them.  Folding n in turns
    # each move i -> n into a move to the regime j < n that n leaves for
    # next, which n picks with probability A[n, j] / leave.
    # `ratios[n][..., i]` is A[i, n] / leave.
    A = P
    ratios: dict[int, Any] = {}
    for n in range(K - 1, 0, -1):
        leave = A[..., n, :n].sum(axis=-1)
        ratios[n] = A[..., :n, n] / leave[..., None]
        A = A[..., :n, :n] + ratios[n][..., :, None] * A[..., n, None, :n]

    # Back substitution of pi_n / pi_0 = sum_{i < n} (pi_i / pi_0) ratios[n][i].
    weights = [pt.ones_like(P[..., 0, 0]) if symbolic else np.ones(P.shape[:-2])]
    for n in range(1, K):
        w_n = ratios[n][..., 0]  # pi_0 / pi_0 = 1
        for i in range(1, n):
            w_n = w_n + weights[i] * ratios[n][..., i]
        weights.append(w_n)
    w = pt.stack(weights, axis=-1) if symbolic else np.stack(weights, axis=-1)
    return w / w.sum(axis=-1, keepdims=True)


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
