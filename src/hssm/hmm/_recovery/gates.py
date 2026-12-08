"""Gate numbers of the RSSSM recovery runs (design §11.3).

A target-size run is judged on:

- **Run:** no divergences.
- **Group level:** R-hat <= 1.02, and bulk and tail ESS >= 400, over every
  element of the nodes the caller names as group level (population means and
  spreads; under no pooling, the global transition matrix ``P``).
- **Person level:** minimum ESS (bulk and tail) >= 400, maximum R-hat <= 1.05,
  and at most 5% of the values above 1.02, over every element of the nodes
  named as person level.
- **Label flips in a:** none. A person counts as flipped only when at least two
  chains have 90% intervals for ``a(n, 1) - a(n, 0)`` that exclude zero on
  opposite sides.
- **Recovery:** equal-tailed 90% intervals cover the truth at least 85% of the
  time in each judged block, and, when a baseline is given, each block's RMSE
  of posterior means is no worse than the baseline's. A block judged by RMSE
  only (P(stay) under a model with one global P) has no coverage gate.

R-hat is ArviZ's rank-normalised split R-hat, ESS its bulk and tail ESS.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import xarray as xr

    from .simulator import RecoveryTruth

#: Thresholds of the gates (design §11.3, as recalibrated).
GATE_THRESHOLDS: dict[str, float] = {
    "divergences_max": 0,
    "group_rhat_max": 1.02,
    "group_ess_min": 400,
    "person_ess_min": 400,
    "person_rhat_max": 1.05,
    "person_rhat_high": 1.02,
    "person_rhat_high_frac_max": 0.05,
    "coverage_min": 0.85,
    "interval_prob": 0.90,
}

#: Blocks of person-level values compared with the truth.
RECOVERY_BLOCKS: tuple[str, ...] = ("v", "a", "z", "t", "p_stay")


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
    posterior: xr.Dataset, name: str, truth_shape: Sequence[int]
) -> np.ndarray:
    """Return a block's draws per person, shape ``(chain, draw, *truth_shape)``.

    A global node (full pooling, or one P for everybody) has no person axis; it
    is broadcast to every person, so that its recovery is judged against each
    person's true value.
    """
    x = _block_draws(posterior, name)
    shape = tuple(truth_shape)
    rest = x.shape[2:]
    if rest == shape:
        return x
    if rest == shape[1:]:
        return np.broadcast_to(x[:, :, None], x.shape[:2] + shape)
    raise ValueError(
        f"The posterior node {name!r} has shape {rest} per draw, which matches "
        f"neither the truth {shape} nor one value shared by every person "
        f"{shape[1:]}."
    )


def _diagnostic_rows(posterior: xr.Dataset, names: Iterable[str]) -> list[dict]:
    """Return one row of bulk ESS, tail ESS and R-hat per element of ``names``."""
    import arviz as az

    names = [nm for nm in names if nm in posterior]
    if not names:
        return []
    sub = posterior[names]
    rhat = az.rhat(sub)
    ess_bulk = az.ess(sub, method="bulk")
    ess_tail = az.ess(sub, method="tail")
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
    """Return the extremes of a set of diagnostic rows."""
    if not rows:
        return None
    r_hat = np.array([r["r_hat"] for r in rows])
    ess_bulk = np.array([r["ess_bulk"] for r in rows])
    ess_tail = np.array([r["ess_tail"] for r in rows])
    worst = sorted(rows, key=lambda r: min(r["ess_bulk"], r["ess_tail"]))[:n_worst]
    return {
        "n_values": len(rows),
        "max_rhat": float(np.max(r_hat)),
        "min_ess_bulk": float(np.min(ess_bulk)),
        "min_ess_tail": float(np.min(ess_tail)),
        "min_ess": float(min(np.min(ess_bulk), np.min(ess_tail))),
        "frac_rhat_above_1.02": float(
            np.mean(r_hat > GATE_THRESHOLDS["person_rhat_high"])
        ),
        "worst": worst,
    }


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
        Posterior nodes judged at group level; those missing are skipped.
    person_vars
        Posterior nodes judged at person level; those missing are skipped.
    """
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
    out["group"] = _summarise(_diagnostic_rows(post, group_vars))
    out["person"] = _summarise(_diagnostic_rows(post, person_vars))
    return out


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


def chain_shift_intervals(draws: np.ndarray, prob: float = 0.90) -> dict[str, Any]:
    """Return each chain's mean and ``prob`` interval of ``x(n, 1) - x(n, 0)``.

    Parameters
    ----------
    draws
        Draws, shape ``(chain, draw, N, 2)`` (or ``(chain, draw, 2)``).
    prob
        Probability of the equal-tailed intervals.

    Returns
    -------
    dict
        ``mean``, ``lo`` and ``hi``, each a ``(chain, N)`` nested list.
    """
    shift = _shift(draws)
    tail = (1.0 - prob) / 2.0
    return {
        "prob": prob,
        "mean": shift.mean(axis=1).tolist(),
        "lo": np.quantile(shift, tail, axis=1).tolist(),
        "hi": np.quantile(shift, 1.0 - tail, axis=1).tolist(),
    }


def label_flips(a_draws: np.ndarray, prob: float = 0.90) -> list[int]:
    """Return the people whose chains disagree on the sign of a's shift.

    Parameters
    ----------
    a_draws
        Draws of a, shape ``(chain, draw, N, 2)``, or ``(chain, draw, 2)`` for
        one a shared by everybody (reported as person 0).
    prob
        Probability of each chain's equal-tailed interval.

    Returns
    -------
    list[int]
        People for which at least one chain's interval for ``a(n, 1) - a(n,
        0)`` lies above zero and another chain's lies below zero.
    """
    shift = _shift(a_draws)
    tail = (1.0 - prob) / 2.0
    lo = np.quantile(shift, tail, axis=1)  # (chain, N)
    hi = np.quantile(shift, 1.0 - tail, axis=1)
    above = (lo > 0).any(axis=0)
    below = (hi < 0).any(axis=0)
    return [int(n) for n in np.flatnonzero(above & below)]


def flips_against_truth(
    draws: np.ndarray, true_shift: np.ndarray, prob: float = 0.90
) -> dict[str, Any]:
    """Compare the posterior sign of ``x(n, 1) - x(n, 0)`` with the truth.

    Parameters
    ----------
    draws
        Draws, shape ``(chain, draw, N, 2)`` (or ``(chain, draw, 2)``).
    true_shift
        The true ``x(n, 1) - x(n, 0)``, shape ``(N,)``.
    prob
        Probability of the equal-tailed interval, over all chains.

    Returns
    -------
    dict
        ``flipped``: people whose interval excludes zero on the side opposite
        to the true sign; ``prob_sign_as_truth``: per person, the posterior
        probability that the shift has the true sign.
    """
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


def posterior_summary(
    idata: Any,
    truth: RecoveryTruth,
    blocks: Sequence[str] = RECOVERY_BLOCKS,
    probs: Sequence[float] = (0.005, 0.05, 0.5, 0.95, 0.995),
) -> dict[str, dict[str, Any]]:
    """Return per-person posterior means and quantiles next to the truth.

    Enough to recompute coverage at 90% or 99% and RMSE without the
    posterior. Each entry is a nested list shaped like the truth (a global
    node is broadcast to every person, as in :func:`person_draws`).
    """
    post = _posterior(idata)
    out: dict[str, dict[str, Any]] = {}
    for name in blocks:
        true = _truth_block(truth, name)
        try:
            x = person_draws(post, name, true.shape)
        except KeyError:
            continue
        flat = x.reshape((-1,) + true.shape)
        qs = np.quantile(flat, probs, axis=0)
        out[name] = {"truth": true.tolist(), "mean": flat.mean(axis=0).tolist()}
        for p, q in zip(probs, qs):
            out[name][f"q{p:g}"] = q.tolist()
    return out


def _rmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((estimate - truth) ** 2)))


def _truth_block(truth: RecoveryTruth, name: str) -> np.ndarray:
    return np.asarray(getattr(truth, name), dtype=float)


def recovery_report(
    idata: Any,
    truth: RecoveryTruth,
    blocks: Sequence[str] = RECOVERY_BLOCKS,
    prob: float = GATE_THRESHOLDS["interval_prob"],
) -> dict[str, Any]:
    """Return each block's RMSE of posterior means and its interval coverage.

    Coverage is of equal-tailed ``prob`` intervals, reported as a count next to
    the fraction (one value moves a block of 40 by 2.5 points), and also of
    99% intervals (``n_covered_99``). Blocks whose node is missing from the
    posterior (a parameter that was fixed) are skipped.

    Under ``"v"`` it also reports the drift gap ``v(n, 1) - v(n, 0)`` of the
    small-gap people: its RMSE, its coverage and the posterior means.
    """
    post = _posterior(idata)
    tail = (1.0 - prob) / 2.0
    out: dict[str, Any] = {}
    for name in blocks:
        true = _truth_block(truth, name)
        try:
            x = person_draws(post, name, true.shape)
        except KeyError:
            continue
        flat = x.reshape((-1,) + true.shape)
        mean = flat.mean(axis=0)
        lo, hi, lo99, hi99 = np.quantile(flat, [tail, 1.0 - tail, 0.005, 0.995], axis=0)
        covered = (true >= lo) & (true <= hi)
        rec: dict[str, Any] = {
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


def gate_report(
    idata: Any,
    truth: RecoveryTruth,
    *,
    group_vars: Sequence[str],
    person_vars: Sequence[str],
    coverage_blocks: Sequence[str] = ("v", "a", "z", "t"),
    rmse_only_blocks: Sequence[str] = ("p_stay",),
    baseline_rmse: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute every gate number of design §11.3 for one fit.

    Parameters
    ----------
    idata
        The fit.
    truth
        The truth of the simulated data the model was fitted to.
    group_vars, person_vars
        Posterior nodes judged at group and at person level. Under no pooling
        the only shared node is the transition matrix ``P``; give it as
        ``group_vars``.
    coverage_blocks
        Blocks with a coverage gate.
    rmse_only_blocks
        Blocks reported but judged by RMSE only: P(stay) under a model with one
        global P, which cannot cover per-person stay probabilities.
    baseline_rmse
        RMSE per block of the baseline fit (no pooling on the same data); when
        given, each block's RMSE must be no worse.

    Returns
    -------
    dict
        ``convergence``, ``label_flips_a``, ``recovery``, ``gates`` (each with
        its value, threshold and pass, ``None`` when it does not apply) and
        ``pass`` (all applicable gates pass). For recomputing other gate
        definitions without the posterior, it also holds ``diagnostics`` (bulk
        and tail ESS and R-hat of every element of the judged nodes),
        ``shifts`` (for v and a: each chain's interval of ``x(n, 1) - x(n,
        0)``, and the posterior sign against the truth) and
        ``posterior_summary`` (per-person means and quantiles next to the
        truth).
    """
    th = GATE_THRESHOLDS
    prob = th["interval_prob"]
    conv = convergence_report(idata, group_vars, person_vars)
    post = _posterior(idata)
    flips = label_flips(person_draws(post, "a", truth.a.shape)) if "a" in post else []
    blocks = list(dict.fromkeys([*coverage_blocks, *rmse_only_blocks]))
    rec = recovery_report(idata, truth, blocks=blocks, prob=prob)
    shifts: dict[str, Any] = {}
    for name in ("v", "a"):
        if name in post:
            draws = person_draws(post, name, getattr(truth, name).shape)
            true = getattr(truth, name)
            shifts[name] = {
                "chain_intervals": chain_shift_intervals(draws, prob),
                "flips_between_chains": label_flips(draws, prob),
                "against_truth": flips_against_truth(
                    draws, true[:, 1] - true[:, 0], prob
                ),
            }

    gates: dict[str, dict[str, Any]] = {}
    gates["divergences"] = _gate(
        conv["divergences"],
        th["divergences_max"],
        conv["divergences"] <= th["divergences_max"],
    )
    group = conv["group"]
    gates["group_rhat"] = _gate(
        group and group["max_rhat"],
        th["group_rhat_max"],
        None if group is None else group["max_rhat"] <= th["group_rhat_max"],
    )
    gates["group_ess"] = _gate(
        group and [group["min_ess_bulk"], group["min_ess_tail"]],
        th["group_ess_min"],
        None if group is None else group["min_ess"] >= th["group_ess_min"],
    )
    person = conv["person"]
    gates["person_ess"] = _gate(
        person and person["min_ess"],
        th["person_ess_min"],
        None if person is None else person["min_ess"] >= th["person_ess_min"],
    )
    gates["person_rhat"] = _gate(
        person and person["max_rhat"],
        th["person_rhat_max"],
        None if person is None else person["max_rhat"] <= th["person_rhat_max"],
    )
    gates["person_rhat_above_1.02"] = _gate(
        person and person["frac_rhat_above_1.02"],
        th["person_rhat_high_frac_max"],
        None
        if person is None
        else person["frac_rhat_above_1.02"] <= th["person_rhat_high_frac_max"],
    )
    gates["label_flips_a"] = _gate(flips, [], len(flips) == 0)
    for name in coverage_blocks:
        if name in rec:
            gates[f"coverage_{name}"] = _gate(
                f"{rec[name]['n_covered']}/{rec[name]['n_values']}",
                th["coverage_min"],
                rec[name]["coverage"] >= th["coverage_min"],
            )
    if baseline_rmse is not None:
        for name in blocks:
            if name in rec and name in baseline_rmse:
                gates[f"rmse_{name}"] = _gate(
                    rec[name]["rmse"],
                    float(baseline_rmse[name]),
                    rec[name]["rmse"] <= float(baseline_rmse[name]),
                )
    applicable = [g["pass"] for g in gates.values() if g["pass"] is not None]
    return {
        "convergence": conv,
        "label_flips_a": flips,
        "recovery": rec,
        "gates": gates,
        "pass": bool(all(applicable)),
        "thresholds": dict(th),
        "group_vars": list(group_vars),
        "person_vars": list(person_vars),
        "coverage_blocks": list(coverage_blocks),
        "rmse_only_blocks": list(rmse_only_blocks),
        "diagnostics": {
            "group": _diagnostic_rows(post, group_vars),
            "person": _diagnostic_rows(post, person_vars),
        },
        "shifts": shifts,
        "posterior_summary": posterior_summary(idata, truth, blocks=blocks),
    }
