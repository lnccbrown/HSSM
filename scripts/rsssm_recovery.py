"""Target-size recovery runs for RSSSM with v and a switching (#957).

Simulates the recovery population of ``hssm.hmm._recovery`` (20 people, 300
trials, 2 regimes by default), fits ``hssm.RSSSM`` with ``v`` and ``a`` switching,
computes the per-seed gate numbers of ``design/hssm_hmm.md`` §11.3 and writes
one JSON report per seed. Each report also holds ``infer_regimes`` run on each
chain (the regime paths the label-flip gate judges) and one call of
``compute_log_likelihood`` (on a thinned posterior, with ``arviz.loo``).

The no-pooling baseline (today's ``pooling="none"`` and default sampler, on the
default population; Gate 1)::

    uv run python scripts/rsssm_recovery.py --pooling none --seeds 1 2 3 \
        --save-posterior

Full pooling is judged only on a population where everyone is the same::

    uv run python scripts/rsssm_recovery.py --pooling full --population identical

Judge a set of reports (recovery over the seeds) and print the tables as
Markdown, optionally against baseline reports on the same data and seeds::

    uv run python scripts/rsssm_recovery.py --summarize rsssm_recovery/*.json

Rebuild the reports of saved fits (``--save-posterior``) without refitting::

    uv run python scripts/rsssm_recovery.py --recompute rsssm_recovery/*.json

Not part of the CI suite: a target-size fit takes about 15-30 min on 4 CPUs.
The pytest slow tests fit the same population at a small size
(``tests/hmm/test_rsssm_recovery.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# numpyro runs chains in parallel only with one JAX device per chain, and JAX
# fixes its number of CPU devices when it starts, which importing hssm does.
# Ask for enough devices first, so that the chains run in parallel (the default,
# one device, runs them one after the other).
_N_DEVICES = max(os.cpu_count() or 1, 4)
os.environ["XLA_FLAGS"] = " ".join(
    [
        *(
            f
            for f in os.environ.get("XLA_FLAGS", "").split()
            if not f.startswith("--xla_force_host_platform_device_count")
        ),
        f"--xla_force_host_platform_device_count={_N_DEVICES}",
    ]
)

import numpy as np

from hssm.hmm._recovery import (
    GATE_THRESHOLDS,
    TARGET_SAMPLING,
    TARGET_SIZE,
    RecoveryPopulation,
    gate_report,
    pooled_recovery_gate,
    simulate_rsssm_population,
)

SWITCHING_PARAMS = ["v", "a"]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Cannot serialise {type(obj)!r}.")


def _versions() -> dict[str, str]:
    import arviz
    import jax
    import numpyro
    import pymc
    import pytensor
    import ssms

    import hssm

    out = {
        m.__name__: m.__version__
        for m in (hssm, pymc, pytensor, numpyro, jax, arviz, ssms, np)
    }
    out["python"] = platform.python_version()
    try:
        out["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return out


def _nodes(pooling: str) -> tuple[list[str], list[str]]:
    """Return the group- and person-level nodes judged under ``pooling``.

    Under no pooling the only node shared by everybody is the transition
    matrix ``P``; under full pooling every node is shared.
    """
    if pooling == "none":
        return ["P"], ["v", "a", "z", "t"]
    return ["v", "a", "z", "t", "P"], []


def _chain_regime_probs(model, idata, n_draws: int, seed: int) -> np.ndarray:
    """Run ``infer_regimes`` on each chain; return P(regime 1), ``(C, N, T)``."""
    import xarray as xr

    post = idata["posterior"].to_dataset()
    probs = []
    for c in range(post.sizes["chain"]):
        one = xr.DataTree.from_dict({"posterior": post.isel(chain=[c])})
        reg = model.infer_regimes(one, n_draws=n_draws, seed=seed * 100 + c)
        freq = reg["posterior_regimes"]["regime_sample_frequency"].values
        probs.append(np.asarray(freq)[..., 1])
    return np.stack(probs)


def _regime_recovery(probs: np.ndarray, truth, seconds: float) -> dict[str, Any]:
    """Summarise the regime paths, all chains together."""
    p1 = probs.mean(axis=0)  # (N, T)
    accuracy = ((p1 > 0.5) == truth.regimes.astype(bool)).mean(axis=1)
    p_true = np.where(truth.regimes == 1, p1, 1.0 - p1)
    return {
        "seconds": round(seconds, 1),
        "map_accuracy_mean": float(accuracy.mean()),
        "map_accuracy_min": float(accuracy.min()),
        "map_accuracy_per_person": accuracy.round(4).tolist(),
        "mean_prob_of_true_regime": float(p_true.mean()),
    }


def _loglik_and_loo(model, idata, n_draws: int) -> dict[str, Any]:
    """Run ``compute_log_likelihood`` once, on a thinned posterior, then LOO.

    The per-trial log-likelihood loops over draws in NumPy, so it runs on
    about ``n_draws`` draws spread evenly over the chains.
    """
    import arviz as az
    import xarray as xr

    post = idata["posterior"].to_dataset()
    total = post.sizes["chain"] * post.sizes["draw"]
    step = max(1, total // max(n_draws, 1))
    thin = xr.DataTree.from_dict({"posterior": post.isel(draw=slice(None, None, step))})
    t0 = time.time()
    model.compute_log_likelihood(thin)
    seconds = time.time() - t0
    ll = np.asarray(thin["log_likelihood"]["obs"].values)
    out: dict[str, Any] = {
        "n_draws": int(ll.shape[0] * ll.shape[1]),
        "seconds": round(seconds, 1),
        "n_obs": int(ll.shape[-1]),
        "finite": bool(np.isfinite(ll).all()),
    }
    try:
        loo = az.loo(thin, pointwise=True)
        k = np.asarray(loo.pareto_k)
        out.update(
            elpd_loo=float(loo.elpd),
            se=float(loo.se),
            p_loo=float(loo.p),
            n_pareto_k_above_0_7=int((k > 0.7).sum()),
        )
    except Exception as exc:  # report, do not lose the fit
        out["loo_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _t_against_fastest_rt(idata, data, n_participants: int) -> dict[str, float]:
    """How close each person's t comes to their fastest RT (t's soft floor)."""
    post = idata["posterior"].to_dataset()
    t = np.asarray(post["t"].values, dtype=float)
    t = t.reshape(-1, *t.shape[2:])
    if t.ndim == 1:
        t = np.repeat(t[:, None], n_participants, axis=1)
    fastest = data.groupby("participant_id", sort=False)["rt"].min().to_numpy()
    return {
        "max_t_draw_minus_fastest_rt": float((t - fastest[None, :]).max()),
        "frac_draws_with_t_above_some_fastest_rt": float(
            (t > fastest[None, :]).any(axis=1).mean()
        ),
    }


def _population(args: argparse.Namespace) -> RecoveryPopulation:
    """Return the simulated population the arguments ask for."""
    common = {"stay_logit_sd": args.stay_logit_sd, "p_outlier": args.p_outlier}
    if getattr(args, "n_small_gap", None) is not None:
        common["n_small_gap"] = args.n_small_gap
    if args.population == "identical":
        return RecoveryPopulation.identical(p_outlier=args.p_outlier)
    if args.population == "mixed-sign":
        return RecoveryPopulation.mixed_sign(**common)
    return RecoveryPopulation(**common)  # "default" ("target" in older reports)


def _judge(model, idata, truth, args, seed) -> tuple[dict, dict, list]:
    """Return the gate report, the regime recovery and the regime paths."""
    t0 = time.time()
    probs = _chain_regime_probs(model, idata, args.regime_draws, seed)
    regime = _regime_recovery(probs, truth, time.time() - t0)
    group_vars, person_vars = _nodes(args.pooling)
    report = gate_report(
        idata,
        truth,
        group_vars=group_vars,
        person_vars=person_vars,
        regime_probs=probs,
    )
    return report, regime, probs.round(3).tolist()


def _model(data, pooling):
    from hssm import RSSSM

    return RSSSM(
        data=data, model="ddm", K=2, switching_params=SWITCHING_PARAMS, pooling=pooling
    )


def recompute(paths: list[Path]) -> None:
    """Rebuild the gate reports of saved fits without refitting.

    Each report's posterior must have been saved next to it
    (``--save-posterior``, ``<tag>.nc``); the data are simulated again from
    the report's settings, which gives the same data. The fit's own numbers
    (timings, per-trial log-likelihood) are kept.
    """
    import xarray as xr

    for path in paths:
        out = json.loads(path.read_text())
        args = argparse.Namespace(**out["settings"])
        args.regime_draws = getattr(args, "regime_draws", 200)
        data, truth = simulate_rsssm_population(
            out["seed"], args.n_participants, args.n_trials, _population(args)
        )
        idata = xr.open_datatree(path.parent / f"{out['tag']}.nc")
        model = _model(data, args.pooling)
        report, regime, probs = _judge(model, idata, truth, args, out["seed"])
        out.update(report=report, regime_recovery=regime, regime_probs=probs)
        out["report_recomputed_with"] = _versions()
        path.write_text(json.dumps(out, indent=1, default=_json_default) + "\n")
        print(f"[{out['tag']}] recomputed {path}", flush=True)


def run_seed(args: argparse.Namespace, seed: int) -> Path:
    """Simulate, fit, judge and report one seed; return the report's path."""
    data, truth = simulate_rsssm_population(
        seed, args.n_participants, args.n_trials, _population(args)
    )
    tag = f"{args.pooling}_{args.population}_seed{seed}{args.suffix}"
    print(f"[{tag}] N={args.n_participants} T={args.n_trials}", flush=True)

    t0 = time.time()
    model = _model(data, args.pooling)
    seconds_build = time.time() - t0
    t0 = time.time()
    idata = model.sample(
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        random_seed=args.sampler_seed_offset + seed,
        progressbar=False,
    )
    minutes_sample = (time.time() - t0) / 60
    print(f"[{tag}] sampled in {minutes_sample:.1f} min (with compile)", flush=True)
    if args.save_posterior:
        idata.to_netcdf(str(args.out / f"{tag}.nc"))

    report, regime, probs = _judge(model, idata, truth, args, seed)
    rt = data["rt"].to_numpy().reshape(truth.regimes.shape)
    out: dict[str, Any] = {
        "tag": tag,
        "seed": seed,
        "settings": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "model": {
            "model": "ddm",
            "K": 2,
            "switching_params": SWITCHING_PARAMS,
            "pooling": args.pooling,
            "nuts_sampler": "numpyro (RSSSM.sample default)",
            "priors": "RSSSM defaults",
        },
        "versions": _versions(),
        "seconds_build": round(seconds_build, 1),
        "minutes_sample_with_compile": round(minutes_sample, 2),
        "truth": {k: v for k, v in truth.to_dict().items() if k != "regimes"},
        "data": {
            "n_trials_faster_than_t": int((rt < truth.t[:, None]).sum()),
            "regime_occupancy": [float((truth.regimes == k).mean()) for k in (0, 1)],
        },
        "report": report,
        "t_vs_fastest_rt": _t_against_fastest_rt(idata, data, args.n_participants),
        "regime_recovery": regime,
        "regime_probs": probs,
        "log_likelihood": _loglik_and_loo(model, idata, args.loglik_draws),
    }
    path = args.out / f"rsssm_recovery_{tag}.json"
    path.write_text(json.dumps(out, indent=1, default=_json_default) + "\n")
    g = report["gates"]
    print(
        f"[{tag}] pass={report['pass']} "
        + " ".join(f"{k}={v['value']}({v['pass']})" for k, v in g.items()),
        flush=True,
    )
    print(f"[{tag}] wrote {path}", flush=True)
    return path


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _people(people: list[int]) -> str:
    return ", ".join(map(str, people)) or "none"


def summarize(paths: list[Path], baseline_paths: list[Path] | None = None) -> str:
    """Return Gate 1's verdict and tables for a set of reports (one per seed).

    The run, group, person and flip gates must pass on every seed; recovery
    is judged over the seeds (:func:`pooled_recovery_gate`).
    """
    reps = [json.loads(p.read_text()) for p in sorted(paths)]
    bases = (
        [json.loads(p.read_text())["report"] for p in sorted(baseline_paths)]
        if baseline_paths
        else None
    )
    pooled = pooled_recovery_gate(
        [r["report"] for r in reps], blocks=("v", "a", "z", "t"), baselines=bases
    )
    seeds_pass = all(r["report"]["pass"] for r in reps)
    lines = [
        f"Gate: {'pass' if seeds_pass and pooled['pass'] else 'FAIL'} "
        f"(per-seed gates {'pass' if seeds_pass else 'fail'} on "
        f"{sum(r['report']['pass'] for r in reps)} of {len(reps)} seeds; recovery "
        f"over the seeds {'passes' if pooled['pass'] else 'fails'})",
        "",
        _row(
            [
                "seed",
                "sampling (min)",
                "divergences",
                "group R-hat max",
                "group ESS min, bulk / tail",
                "person ESS min, bulk / tail",
                "person R-hat max",
                "person values > 1.02",
                "flips (balanced accuracy < 0.4)",
                "per-seed gates",
            ]
        ),
        "| --- " * 10 + "|",
    ]
    for r in reps:
        rep = r["report"]
        conv, gates = rep["convergence"], rep["gates"]
        grp, per = conv["group"] or {}, conv["person"] or {}
        failed = [k for k, v in gates.items() if v["pass"] is False]
        paths_ = rep.get("regime_paths") or {}
        lines.append(
            _row(
                [
                    str(r["seed"]),
                    _fmt(r["minutes_sample_with_compile"], 1),
                    str(conv["divergences"]),
                    _fmt(grp.get("max_rhat")),
                    f"{_fmt(grp.get('min_ess_bulk'), 0)} / "
                    f"{_fmt(grp.get('min_ess_tail'), 0)}",
                    f"{_fmt(per.get('min_ess_bulk'), 0)} / "
                    f"{_fmt(per.get('min_ess_tail'), 0)}",
                    _fmt(per.get("max_rhat")),
                    f"{100 * per['frac_rhat_above_1.02']:.1f}%" if per else "–",
                    _people(paths_.get("flipped", [])) if paths_ else "–",
                    "pass" if rep["pass"] else "fail: " + ", ".join(failed),
                ]
            )
        )

    lines += [
        "",
        _row(
            [
                "block",
                *(f"seed {r['seed']}" for r in reps),
                "over the seeds",
                "threshold",
                "coverage",
                *(f"RMSE seed {r['seed']}" for r in reps),
                "RMSE mean",
                *(["RMSE ratio, geometric mean"] if bases else []),
            ]
        ),
        "| --- " * (2 * len(reps) + 5 + (1 if bases else 0)) + "|",
    ]
    for name, b in pooled["blocks"].items():
        lines.append(
            _row(
                [
                    name if b["gated"] else f"{name} (not gated)",
                    *b["per_seed"],
                    f"{b['n_covered']}/{b['n_values']} "
                    f"({100 * b['n_covered'] / b['n_values']:.1f}%)",
                    str(b.get("threshold", "–")),
                    (
                        ("pass" if b["coverage_pass"] else "fail")
                        if b["gated"]
                        else "reported"
                    ),
                    *(_fmt(x) for x in b["rmse_per_seed"]),
                    _fmt(b["rmse_mean"]),
                    *([_fmt(b.get("rmse_ratio_geomean"))] if bases else []),
                ]
            )
        )

    lines += [
        "",
        _row(
            [
                "seed",
                "regime path: flipped (chain: people)",
                "a: chains disagree",
                "a: sign against the truth",
                "v: chains disagree",
                "v: sign against the truth",
                "small-gap people",
            ]
        ),
        "| --- " * 7 + "|",
    ]
    for r in reps:
        rep = r["report"]
        paths_ = rep.get("regime_paths") or {}
        per_chain = paths_.get("per_chain", [])
        by_chain = "; ".join(f"{c}: {_people(p)}" for c, p in enumerate(per_chain) if p)
        cells = [str(r["seed"]), by_chain or "none"]
        for name in ("a", "v"):
            sh = rep.get("shifts", {}).get(name)
            cells += (
                [
                    _people(sh["flips_between_chains"]),
                    _people(sh["against_truth"]["flipped"]),
                ]
                if sh
                else ["–", "–"]
            )
        cells.append(_people(r["truth"]["small_gap_people"]))
        lines.append(_row(cells))
    lines += ["", f"Thresholds: {json.dumps(GATE_THRESHOLDS)}"]
    return "\n".join(lines)


def balanced_accuracy_table(paths: list[Path]) -> str:
    """Return every person's per-chain balanced accuracy, one row per person."""
    reps = [json.loads(p.read_text()) for p in sorted(paths)]
    n_chains = len(reps[0]["report"]["regime_paths"]["balanced_accuracy"])
    header = ["person"]
    for r in reps:
        header += [f"seed {r['seed']} c{c}" for c in range(n_chains)]
    lines = [_row(header), "| --- " * len(header) + "|"]
    n_people = len(reps[0]["report"]["regime_paths"]["balanced_accuracy"][0])
    for n in range(n_people):
        cells = [str(n)]
        for r in reps:
            small = n in r["truth"]["small_gap_people"]
            for acc in r["report"]["regime_paths"]["balanced_accuracy"]:
                x = f"{acc[n]:.2f}" + ("*" if small else "")
                cells.append(f"**{x}**" if acc[n] < 0.4 else x)
        lines.append(_row(cells))
    lines += ["", "\\* small-gap person; bold: below 0.4 (flipped in that chain)."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments, then run the seeds or summarise reports."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--pooling", choices=["none", "full"], default="none")
    ap.add_argument(
        "--population",
        choices=["default", "identical", "mixed-sign"],
        default="default",
        help="'identical': everyone the same (all spreads 0), for full pooling; "
        "'mixed-sign': a's shift d ~ N(0.15, 0.3).",
    )
    ap.add_argument("--stay-logit-sd", type=float, default=0.5)
    ap.add_argument("--n-small-gap", type=int, default=None)
    ap.add_argument("--p-outlier", type=float, default=0.0)
    ap.add_argument("--n-participants", type=int, default=TARGET_SIZE["n_participants"])
    ap.add_argument("--n-trials", type=int, default=TARGET_SIZE["n_trials"])
    ap.add_argument("--chains", type=int, default=TARGET_SAMPLING["chains"])
    ap.add_argument("--draws", type=int, default=TARGET_SAMPLING["draws"])
    ap.add_argument("--tune", type=int, default=TARGET_SAMPLING["tune"])
    ap.add_argument("--sampler-seed-offset", type=int, default=1000)
    ap.add_argument(
        "--regime-draws",
        type=int,
        default=200,
        help="Posterior draws per chain for the regime paths (infer_regimes).",
    )
    ap.add_argument("--loglik-draws", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("rsssm_recovery"))
    ap.add_argument("--suffix", default="")
    ap.add_argument("--save-posterior", action="store_true")
    ap.add_argument(
        "--summarize",
        type=Path,
        nargs="+",
        default=None,
        help="Judge these JSON reports (one per seed), print the tables and exit.",
    )
    ap.add_argument(
        "--baseline",
        type=Path,
        nargs="+",
        default=None,
        help="With --summarize: the baseline's reports on the same data and "
        "seeds, for the RMSE-ratio gate.",
    )
    ap.add_argument(
        "--balanced-accuracy",
        action="store_true",
        help="With --summarize: also print every person's per-chain balanced "
        "accuracy of the regime path.",
    )
    ap.add_argument(
        "--recompute",
        type=Path,
        nargs="+",
        default=None,
        help="Rebuild these JSON reports from their saved posteriors (no refit) "
        "and exit.",
    )
    args = ap.parse_args(argv)

    if args.recompute:
        recompute(args.recompute)
        return
    if args.summarize:
        print(summarize(args.summarize, args.baseline))
        if args.balanced_accuracy:
            print()
            print(balanced_accuracy_table(args.summarize))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    paths = [run_seed(args, seed) for seed in args.seeds]
    print(summarize(paths))


if __name__ == "__main__":
    sys.exit(main())
