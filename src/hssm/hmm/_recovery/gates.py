"""Gate numbers of the RSSSM recovery runs (design §11.3).

Each seed of a target-size run is judged on:

- **Run:** no divergences.
- **Group level:** R-hat <= 1.02, and bulk and tail ESS >= 400, over every
  element of the nodes the caller names as group level (population means and
  spreads, and every parameter the model keeps global; under no pooling, the
  global transition matrix ``P``, and ``pi0`` when it is estimated).
- **Person level:** bulk and tail ESS >= 400 for every value, maximum R-hat <=
  1.05, and at most 5% of the values above 1.02, over every element of the
  nodes named as person level.
- **Label flips:** none, judged against the simulated regime path. For each
  person and chain, FFBS gives each trial's posterior probability of regime 1;
  thresholded at 0.5, its balanced accuracy (the mean of the two regimes' hit
  rates) against the simulated path must not fall below 0.4. A person who
  never visits one regime has no balanced accuracy (NaN) and is not judged;
  people with fewer than 10 trials in a regime are listed, since one hit rate
  from a handful of trials is noisy against the 0.4 margin.

Every node the caller names must be in the posterior; a NaN R-hat or ESS fails
its gate. A gate that applies but was not evaluated (the label flips without
regime paths) leaves the seed's verdict undecided (``pass`` is ``None``); the
gates of a level with no nodes (the person level under full pooling) do not
apply.

Recovery is judged over the seeds (:func:`pooled_recovery_gate`): in each block
the model fits per person, the equal-tailed 90% intervals must cover at least
the 1st percentile of Binomial(n, 0.90) of the n values counted over the seeds
(100 of 120, 48 of 60), and, against a baseline fit on the same data, the
geometric mean over the seeds of the RMSE ratio must be at most 1.10. Blocks the
model keeps global are reported (posterior mean and 90% interval against the
truth), not gated.

R-hat is ArviZ's rank-normalised split R-hat and bulk ESS its bulk ESS. Tail
ESS is the smaller of the ESS of the 11% and the 89% quantiles
(``GATE_THRESHOLDS["tail_ess_prob"]`` = 0.89): ArviZ 1.x's default, with which
the gates were calibrated (math check 10b and the spike), passed explicitly so
that ArviZ's global ``rcParams["stats.ci_prob"]`` cannot change it. (Stan and
ArviZ 0.x use the 5% and 95% quantiles.)

Thresholds are looked up in :data:`GATE_THRESHOLDS` when a function is called,
so the values a report shows are the values it applied.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, get_args

import numpy as np

from ..hierarchy import POOLABLE_SUPPORT, population_node_names
from ..specs import GapDistribution, LogisticNormalTransitions

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import xarray as xr

    from .simulator import RecoveryTruth

#: Thresholds of the gates (design §11.3, as recalibrated), and the settings
#: they are computed with.
GATE_THRESHOLDS: dict[str, float] = {
    "divergences_max": 0,
    "group_rhat_max": 1.02,
    "group_ess_min": 400,
    "person_ess_min": 400,
    "person_rhat_max": 1.05,
    "person_rhat_high": 1.02,
    "person_rhat_high_frac_max": 0.05,
    "tail_ess_prob": 0.89,
    "regime_prob_threshold": 0.5,
    "flip_balanced_accuracy_min": 0.4,
    "min_trials_per_regime": 1,
    "few_trials_per_regime": 10,
    "interval_prob": 0.90,
    "coverage_quantile": 0.01,
    "rmse_ratio_max": 1.10,
}

#: Blocks of person-level values compared with the truth.
RECOVERY_BLOCKS: tuple[str, ...] = ("v", "a", "z", "t", "p_stay")

#: The ESS gates: a seed that fails only these is rerun with 2,000 draws.
_ESS_GATES = frozenset({"group_ess", "person_ess"})


def _th(name: str, value: Any = None) -> Any:
    """Return ``value``, or the current ``GATE_THRESHOLDS[name]`` if it is None."""
    return GATE_THRESHOLDS[name] if value is None else value


def _posterior(idata: Any) -> xr.Dataset:
    """Return the posterior group of ``idata`` as an ``xarray.Dataset``."""
    post = idata["posterior"]
    return post.to_dataset() if hasattr(post, "to_dataset") else post


def _block_draws(posterior: xr.Dataset, name: str) -> np.ndarray:
    """Return the draws of a block, shape ``(chain, draw, ...)``.

    ``"p_stay"`` falls back to the diagonal of ``P`` when the posterior has no
    ``p_stay`` node: one global P under full or no pooling, ``(..., K, K)``, or
    one P per person, ``(..., N, K, K)``.
    """
    if name in posterior:
        return np.asarray(posterior[name].values, dtype=float)
    if name == "p_stay" and "P" in posterior:
        P = np.asarray(posterior["P"].values, dtype=float)
        return np.diagonal(P, axis1=-2, axis2=-1).copy()
    raise KeyError(f"The posterior has no {name!r} node.")


def person_draws(
    posterior: xr.Dataset,
    name: str,
    truth_shape: Sequence[int],
    per_person: bool | None = None,
) -> np.ndarray:
    """Return a block's draws per person, shape ``(chain, draw, *truth_shape)``.

    Parameters
    ----------
    posterior
        The posterior draws.
    name
        The block (``"p_stay"`` falls back to the diagonal of ``P``).
    truth_shape
        Shape of the true values, ``(N,)`` or ``(N, K)``.
    per_person
        Whether the model fits the node per person (``True``) or keeps it
        global (``False``). ``None`` reads it from the shape, and raises when
        the shape fits both (e.g. ``(2,)`` against a truth ``(2, 2)``: one
        value per person, or one value per regime shared by everybody).

    Notes
    -----
    A per-person node has the truth's shape, or ``(N,)`` against a truth
    ``(N, K)`` when the model fits it the same in every regime (broadcast
    over the regimes). A global node (full pooling, or one P for everybody)
    has no person axis, ``(K,)`` or ``()``, and is broadcast to every person,
    so that its recovery is judged against each person's true value.
    """
    x = _block_draws(posterior, name)
    shape = tuple(truth_shape)
    lead, rest = x.shape[:2], x.shape[2:]
    as_person = as_global = None
    if rest == shape:
        as_person = x
    elif len(shape) == 2 and rest == shape[:1]:
        as_person = np.broadcast_to(x[..., None], lead + shape)
    if rest == shape[1:]:
        as_global = np.broadcast_to(x[:, :, None], lead + shape)
    elif rest == ():
        as_global = np.broadcast_to(x.reshape(lead + (1,) * len(shape)), lead + shape)
    if per_person is None:
        if as_person is not None and as_global is not None:
            raise ValueError(
                f"The posterior node {name!r} has shape {rest} per draw, which "
                f"fits both one value per person and one value shared by "
                f"everybody (truth {shape}); say which with per_person."
            )
        if as_person is None and as_global is None:
            raise ValueError(
                f"The posterior node {name!r} has shape {rest} per draw, which "
                f"matches neither the truth {shape} (or {shape[:1]}, one value "
                f"per person) nor one value shared by every person "
                f"({shape[1:]} or ())."
            )
        per_person = as_person is not None
    out = as_person if per_person else as_global
    if out is None:
        kind = "one value per person" if per_person else "one shared value"
        raise ValueError(
            f"The posterior node {name!r} has shape {rest} per draw, which is "
            f"not {kind} for the truth {shape}."
        )
    return out


def _diagnostic_rows(posterior: xr.Dataset, names: Iterable[str]) -> list[dict]:
    """Return one row of bulk ESS, tail ESS and R-hat per element of ``names``.

    Raises ``KeyError`` when a named node is not in the posterior: a gate on a
    misspelt or missing node would otherwise pass without judging anything.
    """
    import arviz as az

    names = list(names)
    missing = [nm for nm in names if nm not in posterior]
    if missing:
        raise KeyError(
            f"The posterior has no node(s) {missing} to judge; it has "
            f"{sorted(map(str, posterior.data_vars))}."
        )
    if not names:
        return []
    sub = posterior[names]
    rhat = az.rhat(sub)
    ess_bulk = az.ess(sub, method="bulk")
    ess_tail = az.ess(sub, method="tail", prob=_th("tail_ess_prob"))
    rows = []
    for nm in names:
        r = np.atleast_1d(np.asarray(rhat[nm].values, dtype=float))
        eb = np.atleast_1d(np.asarray(ess_bulk[nm].values, dtype=float))
        et = np.atleast_1d(np.asarray(ess_tail[nm].values, dtype=float))
        shape = np.asarray(rhat[nm].values).shape
        for flat, idx in enumerate(np.ndindex(*shape)):
            label = nm + (f"[{', '.join(str(i) for i in idx)}]" if idx else "")
            rows.append(
                {
                    "param": label,
                    "ess_bulk": float(eb.ravel()[flat]),
                    "ess_tail": float(et.ravel()[flat]),
                    "r_hat": float(r.ravel()[flat]),
                }
            )
    return rows


def _summarise(rows: list[dict], n_worst: int = 3) -> dict[str, Any] | None:
    """Return the extremes of a set of diagnostic rows.

    NaN propagates: a NaN R-hat makes ``max_rhat`` NaN and counts as above
    1.02, and a NaN ESS makes ``min_ess`` NaN, so that each fails its gate.
    """
    if not rows:
        return None
    r_hat = np.array([r["r_hat"] for r in rows])
    ess_bulk = np.array([r["ess_bulk"] for r in rows])
    ess_tail = np.array([r["ess_tail"] for r in rows])

    def badness(r: dict) -> float:
        values = (r["ess_bulk"], r["ess_tail"])
        return -np.inf if np.isnan(values).any() else min(values)

    return {
        "n_values": len(rows),
        "max_rhat": float(np.max(r_hat)),
        "min_ess_bulk": float(np.min(ess_bulk)),
        "min_ess_tail": float(np.min(ess_tail)),
        "min_ess": float(np.min(np.concatenate([ess_bulk, ess_tail]))),
        "n_nan": int(np.isnan(r_hat).sum() + np.isnan(ess_bulk).sum())
        + int(np.isnan(ess_tail).sum()),
        "frac_rhat_above_1.02": float(np.mean(~(r_hat <= _th("person_rhat_high")))),
        "worst": sorted(rows, key=badness)[:n_worst],
    }


def _convergence(
    idata: Any, group_rows: list[dict], person_rows: list[dict]
) -> dict[str, Any]:
    """Return divergences and the summaries of the given diagnostic rows."""
    post = _posterior(idata)
    stats = idata["sample_stats"]
    stats = stats.to_dataset() if hasattr(stats, "to_dataset") else stats
    out: dict[str, Any] = {
        "divergences": int(np.asarray(stats["diverging"].values).sum()),
        "n_chains": int(post.sizes["chain"]),
        "n_draws": int(post.sizes["draw"]),
    }
    for key in ("tree_depth", "n_steps"):
        if key in stats:
            out[f"mean_{key}"] = float(np.asarray(stats[key].values).mean())
    out["group"] = _summarise(group_rows)
    out["person"] = _summarise(person_rows)
    return out


def convergence_report(
    idata: Any,
    group_vars: Sequence[str],
    person_vars: Sequence[str],
) -> dict[str, Any]:
    """Return divergences and the group- and person-level ESS and R-hat.

    Parameters
    ----------
    idata
        The fit (``DataTree`` or ``InferenceData``) with ``posterior`` and
        ``sample_stats`` groups.
    group_vars
        Posterior nodes judged at group level; every one must exist.
    person_vars
        Posterior nodes judged at person level; every one must exist.
    """
    post = _posterior(idata)
    return _convergence(
        idata, _diagnostic_rows(post, group_vars), _diagnostic_rows(post, person_vars)
    )


#: Population nodes of partial pooling, under every gap distribution, and of a
#: transition matrix per person; :func:`judged_nodes` judges those the fitted
#: model has. The names come from the model code, so a new node is judged.
POPULATION_NODES: tuple[str, ...] = (
    *dict.fromkeys(
        name
        for gap in get_args(GapDistribution)
        for name in population_node_names(tuple(POOLABLE_SUPPORT), ["v", "a"], gap)
    ),
    *LogisticNormalTransitions.NODES,
)


def judged_nodes(
    pooling: str, posterior: Any, pooled: Sequence[str] | None = None
) -> tuple[list[str], list[str]]:
    """Return the group- and person-level nodes judged under ``pooling``.

    ``pooling`` is ``"none"``, ``"full"`` or ``"partial"``, ``posterior`` the
    fit's posterior group and ``pooled`` the parameters partial pooling pools.
    Under no pooling the nodes shared by everybody are the transition matrix
    ``P`` and, when it is estimated, the initial distribution ``pi0``; under
    full pooling every node is shared. Under partial pooling the pooled
    parameters are judged per person, and the population nodes and the
    parameters kept global as group-level nodes. A transition matrix per
    person (``LogisticNormalTransitions``) is judged per person under every
    pooling, with its population nodes at the group level, and so is a
    ``pi0`` per person (the stationary start of each person's ``P``); a
    single ``pi0`` is judged at the group level. Only nodes in ``posterior``
    are judged: a fixed parameter has no node.
    """
    # A transition matrix per person is (chain, draw, N, K, K); a pi0 per
    # person is (chain, draw, N, K).
    person_P = "P" in posterior and posterior["P"].ndim == 5
    person_pi0 = "pi0" in posterior and posterior["pi0"].ndim == 4
    shared = [] if person_P else ["P"]
    if "pi0" in posterior and not person_pi0:
        shared.append("pi0")
    person_shared = (["P"] if person_P else []) + (["pi0"] if person_pi0 else [])
    params = [p for p in ("v", "a", "z", "t") if p in posterior]
    population = [n for n in POPULATION_NODES if n in posterior]
    if pooling == "none":
        return population + shared, params + person_shared
    if pooling == "partial":
        pooled = list(pooled or [])
        kept_global = [p for p in params if p not in pooled]
        person = [p for p in params if p in pooled] + person_shared
        return population + kept_global + shared, person
    return population + params + shared, person_shared


def _shift(draws: np.ndarray) -> np.ndarray:
    """Return ``x(n, 1) - x(n, 0)`` from draws ``(chain, draw, N, 2)``.

    Draws ``(chain, draw, 2)`` of one value shared by everybody count as one
    person.
    """
    draws = np.asarray(draws, dtype=float)
    if draws.ndim == 3:
        draws = draws[:, :, None, :]
    if draws.ndim != 4 or draws.shape[-1] != 2:
        raise ValueError(
            f"Draws must have shape (chain, draw, N, 2), got {draws.shape}."
        )
    return draws[..., 1] - draws[..., 0]  # (chain, draw, N)


def chain_shift_intervals(
    draws: np.ndarray, prob: float | None = None
) -> dict[str, Any]:
    """Return each chain's mean and ``prob`` interval of ``x(n, 1) - x(n, 0)``.

    Parameters
    ----------
    draws
        Draws, shape ``(chain, draw, N, 2)`` (or ``(chain, draw, 2)``).
    prob
        Probability of the equal-tailed intervals (default 0.90).

    Returns
    -------
    dict
        ``mean``, ``lo`` and ``hi``, each a ``(chain, N)`` nested list.
    """
    prob = float(_th("interval_prob", prob))
    shift = _shift(draws)
    tail = (1.0 - prob) / 2.0
    return {
        "prob": prob,
        "mean": shift.mean(axis=1).tolist(),
        "lo": np.quantile(shift, tail, axis=1).tolist(),
        "hi": np.quantile(shift, 1.0 - tail, axis=1).tolist(),
    }


def shift_flips_between_chains(
    a_draws: np.ndarray, prob: float | None = None
) -> list[int]:
    """Return the people whose chains disagree on the sign of a's shift.

    Parameters
    ----------
    a_draws
        Draws of a, shape ``(chain, draw, N, 2)``, or ``(chain, draw, 2)`` for
        one a shared by everybody (reported as person 0).
    prob
        Probability of each chain's equal-tailed interval (default 0.90).

    Returns
    -------
    list[int]
        People for which at least one chain's interval for ``a(n, 1) - a(n,
        0)`` lies above zero and another chain's lies below zero.
    """
    prob = float(_th("interval_prob", prob))
    shift = _shift(a_draws)
    tail = (1.0 - prob) / 2.0
    lo = np.quantile(shift, tail, axis=1)  # (chain, N)
    hi = np.quantile(shift, 1.0 - tail, axis=1)
    above = (lo > 0).any(axis=0)
    below = (hi < 0).any(axis=0)
    return [int(n) for n in np.flatnonzero(above & below)]


def flips_against_truth(
    draws: np.ndarray, true_shift: np.ndarray, prob: float | None = None
) -> dict[str, Any]:
    """Compare the posterior sign of ``x(n, 1) - x(n, 0)`` with the truth.

    Parameters
    ----------
    draws
        Draws, shape ``(chain, draw, N, 2)`` (or ``(chain, draw, 2)``).
    true_shift
        The true ``x(n, 1) - x(n, 0)``, shape ``(N,)``.
    prob
        Probability of the equal-tailed interval, over all chains (default
        0.90).

    Returns
    -------
    dict
        ``flipped``: people whose interval excludes zero on the side opposite
        to the true sign; ``prob_sign_as_truth``: per person, the posterior
        probability that the shift has the true sign.
    """
    prob = float(_th("interval_prob", prob))
    shift = _shift(draws)
    flat = shift.reshape(-1, shift.shape[-1])  # (S, N)
    true_sign = np.sign(np.broadcast_to(np.asarray(true_shift, float), flat.shape[1:]))
    tail = (1.0 - prob) / 2.0
    lo, hi = np.quantile(flat, [tail, 1.0 - tail], axis=0)
    flipped = ((true_sign > 0) & (hi < 0)) | ((true_sign < 0) & (lo > 0))
    return {
        "prob": prob,
        "flipped": [int(n) for n in np.flatnonzero(flipped)],
        "prob_sign_as_truth": (np.sign(flat) == true_sign).mean(axis=0).tolist(),
    }


def _flat_per_person(
    post: xr.Dataset,
    truth: RecoveryTruth,
    name: str,
    per_person: Mapping[str, bool] | None,
) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Return a block's truth, its draws ``(S, *truth.shape)`` and its level.

    ``None`` when the block's node is not in the posterior (a fixed
    parameter).
    """
    true = _truth_block(truth, name)
    level = None if per_person is None else per_person.get(name)
    try:
        x = person_draws(post, name, true.shape, per_person=level)
    except KeyError:
        return None
    if level is None:
        rest = _block_draws(post, name).shape[2:]
        level = bool(rest == true.shape or (true.ndim == 2 and rest == true.shape[:1]))
    return true, x.reshape((-1,) + true.shape), level


def posterior_summary(
    idata: Any,
    truth: RecoveryTruth,
    blocks: Sequence[str] = RECOVERY_BLOCKS,
    probs: Sequence[float] = (0.005, 0.05, 0.5, 0.95, 0.995),
    per_person: Mapping[str, bool] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return per-person posterior means and quantiles next to the truth.

    Enough to recompute coverage at 90% or 99% and RMSE without the
    posterior. Each entry is a nested list shaped like the truth (a global
    node is broadcast to every person, as in :func:`person_draws`, whose
    ``per_person`` the mapping gives per block).
    """
    post = _posterior(idata)
    out: dict[str, dict[str, Any]] = {}
    for name in blocks:
        got = _flat_per_person(post, truth, name, per_person)
        if got is None:
            continue
        true, flat, level = got
        qs = np.quantile(flat, probs, axis=0)
        out[name] = {
            "truth": true.tolist(),
            "mean": flat.mean(axis=0).tolist(),
            "per_person": level,
        }
        for p, q in zip(probs, qs):
            out[name][f"q{p:g}"] = q.tolist()
    return out


def balanced_accuracy(
    p_regime1: np.ndarray,
    true_regimes: np.ndarray,
    threshold: float | None = None,
    min_trials: int | None = None,
) -> np.ndarray:
    """Return each person's balanced accuracy of a recovered regime path.

    Parameters
    ----------
    p_regime1
        Posterior probability of regime 1 per person and trial, shape ``(...,
        N, T)`` (e.g. one row per chain). Must be finite.
    true_regimes
        The simulated regimes (0 or 1), shape ``(N, T)``.
    threshold
        A trial is called regime 1 when its probability exceeds this (default
        0.5).
    min_trials
        Fewest simulated trials in each regime for a person to be judged
        (default ``GATE_THRESHOLDS["min_trials_per_regime"]``, 1).

    Returns
    -------
    np.ndarray
        Shape ``(..., N)``: the mean of the two regimes' hit rates, or NaN for
        a person with fewer than ``min_trials`` trials in either regime (a
        person who never visits one regime has no balanced accuracy).
    """
    threshold = float(_th("regime_prob_threshold", threshold))
    min_trials = int(_th("min_trials_per_regime", min_trials))
    p = np.asarray(p_regime1, dtype=float)
    true = np.asarray(true_regimes).astype(bool)
    if p.shape[p.ndim - true.ndim :] != true.shape:
        raise ValueError(
            f"p_regime1 must end in the regimes' shape {true.shape}, got {p.shape}."
        )
    if not np.all(np.isfinite(p)):
        raise ValueError("p_regime1 must be finite (NaN marks a padded trial).")
    called = p > threshold
    n1 = true.sum(axis=-1)
    n0 = true.shape[-1] - n1
    hit1 = (called & true).sum(axis=-1) / np.maximum(n1, 1)
    hit0 = (~called & ~true).sum(axis=-1) / np.maximum(n0, 1)
    both = (hit0 + hit1) / 2.0
    return np.where(np.minimum(n0, n1) < max(min_trials, 1), np.nan, both)


def regime_path_flips(
    accuracy: np.ndarray, threshold: float | None = None
) -> dict[str, Any]:
    """Return the people flipped in some chain (balanced accuracy below 0.4).

    Parameters
    ----------
    accuracy
        Balanced accuracy per chain and person, shape ``(chain, N)``; NaN for a
        person who is not judged.
    threshold
        A person is flipped in a chain when their accuracy is below this
        (default 0.4).
    """
    threshold = float(_th("flip_balanced_accuracy_min", threshold))
    accuracy = np.asarray(accuracy, dtype=float)
    if accuracy.ndim != 2:
        raise ValueError(f"accuracy must be (chain, N), got {accuracy.shape}.")
    below = accuracy < threshold
    return {
        "flipped": [int(n) for n in np.flatnonzero(below.any(axis=0))],
        "per_chain": [[int(n) for n in np.flatnonzero(row)] for row in below],
        "not_judged": [int(n) for n in np.flatnonzero(np.isnan(accuracy).all(axis=0))],
    }


def coverage_threshold(
    n: int,
    prob: float | None = None,
    quantile: float | None = None,
) -> int:
    """Return the fewest covered values a calibrated block of ``n`` may show.

    The ``quantile`` (1st) percentile of Binomial(n, ``prob``): 100 of 120,
    48 of 60, 170 of 200 and 82 of 100 (math check 13).
    """
    from scipy.stats import binom

    prob = float(_th("interval_prob", prob))
    quantile = _th("coverage_quantile", quantile)
    return int(binom.ppf(quantile, n, prob))


def _rmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((estimate - truth) ** 2)))


def _truth_block(truth: RecoveryTruth, name: str) -> np.ndarray:
    return np.asarray(getattr(truth, name), dtype=float)


def recovery_report(
    idata: Any,
    truth: RecoveryTruth,
    blocks: Sequence[str] = RECOVERY_BLOCKS,
    prob: float | None = None,
    per_person: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Return each block's RMSE of posterior means and its interval coverage.

    Coverage is of equal-tailed ``prob`` (default 0.90) intervals, reported as
    a count next to the fraction (one value moves a block of 40 by 2.5
    points), and also of 99% intervals (``n_covered_99``). Blocks whose node
    is missing from the posterior (a parameter that was fixed) are skipped.
    ``per_person`` says per block whether the model fits it per person (see
    :func:`person_draws`); a global block also gets ``global_summary``, its
    posterior mean and interval next to the truth's mean and spread over the
    people, which is how §11.3 reports blocks kept global.

    Under ``"v"`` it also reports the drift gap ``v(n, 1) - v(n, 0)`` of the
    small-gap people: its RMSE, its coverage and the posterior means.
    """
    prob = float(_th("interval_prob", prob))
    post = _posterior(idata)
    tail = (1.0 - prob) / 2.0
    out: dict[str, Any] = {}
    for name in blocks:
        got = _flat_per_person(post, truth, name, per_person)
        if got is None:
            continue
        true, flat, level = got
        mean = flat.mean(axis=0)
        lo, hi, lo99, hi99 = np.quantile(flat, [tail, 1.0 - tail, 0.005, 0.995], axis=0)
        covered = (true >= lo) & (true <= hi)
        rec: dict[str, Any] = {
            "per_person": level,
            "rmse": _rmse(mean, true),
            "n_covered": int(covered.sum()),
            "n_values": int(covered.size),
            "coverage": float(covered.mean()),
            "uncovered": [list(map(int, i)) for i in np.argwhere(~covered)],
            "n_covered_99": int(((true >= lo99) & (true <= hi99)).sum()),
        }
        if true.ndim == 2:
            rec["rmse_per_regime"] = [
                _rmse(mean[:, k], true[:, k]) for k in range(true.shape[1])
            ]
        if not level:
            rec["global_summary"] = {
                "prob": prob,
                "mean": mean[0].tolist(),
                "lo": lo[0].tolist(),
                "hi": hi[0].tolist(),
                "truth_mean": true.mean(axis=0).tolist(),
                "truth_sd": true.std(axis=0).tolist(),
            }
        if name == "v" and truth.small_gap_people:
            small = list(truth.small_gap_people)
            gap = flat[..., 1] - flat[..., 0]  # (S, N)
            gap_lo, gap_hi = np.quantile(gap[:, small], [tail, 1.0 - tail], axis=0)
            gap_true = truth.v_gap[small]
            gap_mean = gap[:, small].mean(axis=0)
            rec["small_gap_people"] = {
                "people": small,
                "gap_rmse": _rmse(gap_mean, gap_true),
                "gap_n_covered": int(
                    ((gap_true >= gap_lo) & (gap_true <= gap_hi)).sum()
                ),
                "gap_posterior_mean": gap_mean.tolist(),
            }
        out[name] = rec
    return out


def _gate(value: Any, threshold: Any, passed: bool | None) -> dict[str, Any]:
    return {"value": value, "threshold": threshold, "pass": passed}


def judge_gates(
    conv: Mapping[str, Any], paths: Mapping[str, Any] | None
) -> dict[str, dict[str, Any]]:
    """Return the per-seed gates from a convergence summary and regime paths.

    ``conv`` is :func:`convergence_report`'s output and ``paths`` the
    ``regime_paths`` of :func:`gate_report` (``None`` when the regime paths
    were not given). A level without nodes (``conv[level]`` is ``None``) gives
    gates that do not apply (``pass`` is ``None``); so does the flip gate
    without regime paths, which leaves the seed undecided.
    """
    gates: dict[str, dict[str, Any]] = {}
    max_div = _th("divergences_max")
    gates["divergences"] = _gate(
        conv["divergences"], max_div, conv["divergences"] <= max_div
    )
    group = conv["group"]
    rhat_max, ess_min = _th("group_rhat_max"), _th("group_ess_min")
    gates["group_rhat"] = _gate(
        group and group["max_rhat"],
        rhat_max,
        None if group is None else bool(group["max_rhat"] <= rhat_max),
    )
    gates["group_ess"] = _gate(
        group and [group["min_ess_bulk"], group["min_ess_tail"]],
        ess_min,
        None if group is None else bool(group["min_ess"] >= ess_min),
    )
    person = conv["person"]
    ess_min = _th("person_ess_min")
    rhat_max, high_frac = _th("person_rhat_max"), _th("person_rhat_high_frac_max")
    gates["person_ess"] = _gate(
        person and [person["min_ess_bulk"], person["min_ess_tail"]],
        ess_min,
        None if person is None else bool(person["min_ess"] >= ess_min),
    )
    gates["person_rhat"] = _gate(
        person and person["max_rhat"],
        rhat_max,
        None if person is None else bool(person["max_rhat"] <= rhat_max),
    )
    gates["person_rhat_above_1.02"] = _gate(
        person and person["frac_rhat_above_1.02"],
        high_frac,
        None if person is None else bool(person["frac_rhat_above_1.02"] <= high_frac),
    )
    gates["label_flips"] = _gate(
        None if paths is None else list(paths["flipped"]),
        _th("flip_balanced_accuracy_min"),
        None if paths is None else len(paths["flipped"]) == 0,
    )
    return gates


def _not_applicable(conv: Mapping[str, Any]) -> list[str]:
    """Return the gates of the levels without nodes."""
    out = []
    if conv["group"] is None:
        out += ["group_rhat", "group_ess"]
    if conv["person"] is None:
        out += ["person_ess", "person_rhat", "person_rhat_above_1.02"]
    return out


def seed_verdict(
    gates: Mapping[str, Mapping[str, Any]], not_applicable: Iterable[str] = ()
) -> bool | None:
    """Return a seed's verdict: ``False`` if a gate fails, else ``True``.

    ``None`` when no gate fails but one that applies was not evaluated (the
    label flips without regime paths).
    """
    na = set(not_applicable)
    results = [g["pass"] for name, g in gates.items() if name not in na]
    if any(r is False for r in results):
        return False
    if any(r is None for r in results):
        return None
    return True


def _only_ess_failed(
    gates: Mapping[str, Mapping[str, Any]], not_applicable: Iterable[str] = ()
) -> bool:
    """Whether a seed fails only on ESS, so that it is rerun with 2,000 draws.

    Every other gate that applies must have been evaluated and passed (no
    divergences, R-hat within its gate, no flips).
    """
    na = set(not_applicable)
    failed = {name for name, g in gates.items() if g["pass"] is False}
    unjudged = {name for name, g in gates.items() if g["pass"] is None} - na
    return bool(failed) and failed <= _ESS_GATES and not unjudged


def gate_report(
    idata: Any,
    truth: RecoveryTruth,
    *,
    group_vars: Sequence[str],
    person_vars: Sequence[str],
    regime_probs: np.ndarray | None = None,
    recovery_blocks: Sequence[str] = RECOVERY_BLOCKS,
) -> dict[str, Any]:
    """Compute the per-seed gate numbers of design §11.3 for one fit.

    Parameters
    ----------
    idata
        The fit.
    truth
        The truth of the simulated data the model was fitted to.
    group_vars, person_vars
        Posterior nodes judged at group and at person level; each must be in
        the posterior, and at least one level must have nodes. Under no
        pooling the shared nodes are the transition matrix ``P`` (and ``pi0``
        when it is estimated); give them as ``group_vars``. A recovery block
        named in ``group_vars`` is read as one value shared by everybody, one
        in ``person_vars`` as one value per person.
    regime_probs
        Each chain's FFBS posterior probability of regime 1 per person and
        trial, shape ``(chain, N, T)``; the label-flip gate needs it, and the
        seed's verdict is undecided (``None``) without it.
    recovery_blocks
        Blocks whose coverage and RMSE are reported. Recovery is judged over
        the seeds, by :func:`pooled_recovery_gate`.

    Returns
    -------
    dict
        ``convergence``, ``recovery``, ``regime_paths`` (per-chain balanced
        accuracy, each person's simulated trials per regime, the people
        flipped, those not judged and those with few trials in a regime),
        ``gates`` (each with its value, threshold and pass; ``None`` when it
        does not apply or was not evaluated), ``gates_not_applicable``,
        ``pass`` (:func:`seed_verdict`) and ``only_ess_failed``. For
        recomputing other gate definitions without the posterior, it also
        holds ``diagnostics`` (bulk and tail ESS and R-hat of every element
        of the judged nodes), ``shifts`` (for v and a: each chain's interval
        of ``x(n, 1) - x(n, 0)``, flips between chains, and the posterior sign
        against the truth) and ``posterior_summary`` (per-person means and
        quantiles next to the truth).
    """
    group_vars, person_vars = list(group_vars), list(person_vars)
    if not group_vars and not person_vars:
        raise ValueError("Name at least one group- or person-level node to judge.")
    prob = _th("interval_prob")
    post = _posterior(idata)
    group_rows = _diagnostic_rows(post, group_vars)
    person_rows = _diagnostic_rows(post, person_vars)
    conv = _convergence(idata, group_rows, person_rows)

    per_person = dict.fromkeys(person_vars, True)
    per_person.update(dict.fromkeys(group_vars, False))
    if "p_stay" not in per_person and "P" in per_person:
        per_person["p_stay"] = per_person["P"]
    rec = recovery_report(
        idata, truth, blocks=recovery_blocks, prob=prob, per_person=per_person
    )
    shifts: dict[str, Any] = {}
    for name in ("v", "a"):
        if name in post:
            true = getattr(truth, name)
            draws = person_draws(post, name, true.shape, per_person.get(name))
            shifts[name] = {
                "chain_intervals": chain_shift_intervals(draws, prob),
                "flips_between_chains": shift_flips_between_chains(draws, prob),
                "against_truth": flips_against_truth(
                    draws, true[:, 1] - true[:, 0], prob
                ),
            }
    paths: dict[str, Any] | None = None
    if regime_probs is not None:
        probs = np.asarray(regime_probs, dtype=float)
        expected = (conv["n_chains"], *truth.regimes.shape)
        if probs.shape != expected:
            raise ValueError(
                f"regime_probs must have shape (chain, N, T) = {expected}, got "
                f"{probs.shape}."
            )
        accuracy = balanced_accuracy(probs, truth.regimes)
        n1 = truth.regimes.sum(axis=1)
        n_per_regime = np.stack([truth.n_trials - n1, n1], axis=1)
        few = np.flatnonzero(n_per_regime.min(axis=1) < _th("few_trials_per_regime"))
        paths = {
            "balanced_accuracy": accuracy.tolist(),
            **regime_path_flips(accuracy),
            "n_trials_per_regime": n_per_regime.tolist(),
            "few_trials": [int(n) for n in few],
        }

    gates = judge_gates(conv, paths)
    not_applicable = _not_applicable(conv)
    return {
        "convergence": conv,
        "recovery": rec,
        "regime_paths": paths,
        "gates": gates,
        "gates_not_applicable": not_applicable,
        "pass": seed_verdict(gates, not_applicable),
        "only_ess_failed": _only_ess_failed(gates, not_applicable),
        "thresholds": dict(GATE_THRESHOLDS),
        "group_vars": group_vars,
        "person_vars": person_vars,
        "diagnostics": {"group": group_rows, "person": person_rows},
        "shifts": shifts,
        "posterior_summary": posterior_summary(
            idata, truth, blocks=recovery_blocks, per_person=per_person
        ),
    }


def pooled_recovery_gate(
    reports: Sequence[Mapping[str, Any]],
    blocks: Sequence[str] = ("v", "a", "z", "t"),
    baselines: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Judge recovery over seeds (design §11.3).

    Parameters
    ----------
    reports
        :func:`gate_report` outputs, one per seed (at least one).
    blocks
        The blocks the model fits per person; each must be in every report.
        Others are reported, not gated. Empty when the model fits no block
        per person (full pooling): recovery is then not gated (``pass`` is
        ``None``).
    baselines
        :func:`gate_report` outputs of the baseline (no pooling) on the same
        data and seeds, one per report and in the same order (the caller pairs
        them by seed); when given, each gated block's geometric mean over the
        seeds of the RMSE ratio must be at most 1.10.

    Returns
    -------
    dict
        Per block: covered and total counts over the seeds, the threshold, the
        RMSE per seed and, with baselines, the geometric-mean ratio; ``pass``
        over the gated blocks (``None`` when no block is gated).
    """
    if not reports:
        raise ValueError("pooled_recovery_gate needs at least one report.")
    if baselines is not None and len(baselines) != len(reports):
        raise ValueError(
            f"{len(baselines)} baselines for {len(reports)} reports; give one "
            f"baseline per report, on the same data and seed."
        )
    out: dict[str, Any] = {"blocks": {}, "n_seeds": len(reports)}
    passes = []
    names = list(dict.fromkeys([*blocks, *RECOVERY_BLOCKS]))
    for name in names:
        present = [name in r["recovery"] for r in reports]
        gated = name in blocks
        if not any(present) and not gated:
            continue
        if not all(present):
            raise ValueError(
                f"Block {name!r} is missing from {present.count(False)} of "
                f"{len(reports)} reports."
            )
        recs = [r["recovery"][name] for r in reports]
        n_cov = sum(b["n_covered"] for b in recs)
        n_val = sum(b["n_values"] for b in recs)
        entry: dict[str, Any] = {
            "gated": gated,
            "n_covered": n_cov,
            "n_values": n_val,
            "per_seed": [f"{b['n_covered']}/{b['n_values']}" for b in recs],
            "rmse_per_seed": [b["rmse"] for b in recs],
            "rmse_mean": float(np.mean([b["rmse"] for b in recs])),
        }
        if all("global_summary" in b for b in recs):
            entry["global_summary_per_seed"] = [b["global_summary"] for b in recs]
        if gated:
            entry["threshold"] = coverage_threshold(n_val)
            entry["coverage_pass"] = n_cov >= entry["threshold"]
            passes.append(entry["coverage_pass"])
        if baselines is not None:
            ratios = [
                r["recovery"][name]["rmse"] / b["recovery"][name]["rmse"]
                for r, b in zip(reports, baselines, strict=True)
            ]
            entry["rmse_ratio_geomean"] = float(np.exp(np.mean(np.log(ratios))))
            if gated:
                entry["rmse_pass"] = entry["rmse_ratio_geomean"] <= _th(
                    "rmse_ratio_max"
                )
                passes.append(entry["rmse_pass"])
        out["blocks"][name] = entry
    out["gated_blocks"] = list(blocks)
    out["pass"] = all(passes) if passes else None
    return out
