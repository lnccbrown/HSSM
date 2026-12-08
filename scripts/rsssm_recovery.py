"""Target-size recovery runs for RSSSM with v and a switching (#957).

Simulates the recovery population of ``hssm.hmm._recovery`` (20 people, 300
trials, 2 regimes by default), fits ``hssm.RSSSM`` with ``v`` and ``a`` switching,
computes the gate numbers of ``design/hssm_hmm.md`` §11.3 and writes one JSON
report per seed. Each report also holds one call of ``infer_regimes`` (regime
recovery against the true regimes) and one of ``compute_log_likelihood`` (on a
thinned posterior, with ``arviz.loo``).

The no-pooling baseline (today's ``pooling="none"`` and default sampler)::

    uv run python scripts/rsssm_recovery.py --pooling none --seeds 1 2 3

Full pooling is judged only on a population where everyone is the same::

    uv run python scripts/rsssm_recovery.py --pooling full --population identical

Print the gate table of a set of reports as Markdown::

    uv run python scripts/rsssm_recovery.py --summarize rsssm_recovery/*.json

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


def _regime_recovery(model, truth, n_draws: int, seed: int) -> dict[str, Any]:
    """Run ``infer_regimes`` once and score it against the true regimes."""
    t0 = time.time()
    reg = model.infer_regimes(n_draws=n_draws, seed=seed)
    seconds = time.time() - t0
    freq = np.asarray(reg["posterior_regimes"]["regime_sample_frequency"].values)
    true = truth.regimes  # (N, T); a balanced panel, so no padded trials
    accuracy = (freq.argmax(axis=-1) == true).mean(axis=1)
    p_true = np.take_along_axis(freq, true[..., None], axis=-1)[..., 0]
    return {
        "n_draws": n_draws,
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


def run_seed(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    """Simulate, fit, judge and report one seed."""
    from hssm import RSSSM

    if args.population == "identical":
        population = RecoveryPopulation.identical(p_outlier=args.p_outlier)
    else:
        population = RecoveryPopulation(
            stay_logit_sd=args.stay_logit_sd,
            negative_shift_fraction=args.negative_shift_fraction,
            p_outlier=args.p_outlier,
        )
    data, truth = simulate_rsssm_population(
        seed, args.n_participants, args.n_trials, population
    )
    tag = f"{args.pooling}_{args.population}_seed{seed}{args.suffix}"
    print(f"[{tag}] N={args.n_participants} T={args.n_trials}", flush=True)

    t0 = time.time()
    model = RSSSM(
        data=data,
        model="ddm",
        K=2,
        switching_params=SWITCHING_PARAMS,
        pooling=args.pooling,
    )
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

    group_vars, person_vars = _nodes(args.pooling)
    global_p_truth = population.stay_logit_sd == 0
    baseline = None
    if args.baseline is not None:
        base = json.loads(Path(str(args.baseline).format(seed=seed)).read_text())
        baseline = {k: v["rmse"] for k, v in base["report"]["recovery"].items()}
    report = gate_report(
        idata,
        truth,
        group_vars=group_vars,
        person_vars=person_vars,
        coverage_blocks=["v", "a", "z", "t"] + (["p_stay"] if global_p_truth else []),
        rmse_only_blocks=[] if global_p_truth else ["p_stay"],
        baseline_rmse=baseline,
    )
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
        "truth": {k: v for k, v in truth.to_dict().items() if k not in ("regimes",)},
        "data": {
            "n_trials_faster_than_t": int(
                (
                    data["rt"].to_numpy().reshape(truth.regimes.shape)
                    < truth.t[:, None]
                ).sum()
            ),
            "regime_occupancy": [
                float((truth.regimes == k).mean()) for k in range(model.K)
            ],
        },
        "report": report,
        "t_vs_fastest_rt": _t_against_fastest_rt(idata, data, args.n_participants),
    }
    out["regime_recovery"] = _regime_recovery(model, truth, args.regime_draws, seed)
    out["log_likelihood"] = _loglik_and_loo(model, idata, args.loglik_draws)

    path = args.out / f"rsssm_recovery_{tag}.json"
    path.write_text(json.dumps(out, indent=1, default=_json_default) + "\n")
    g = report["gates"]
    print(
        f"[{tag}] pass={report['pass']} "
        + " ".join(f"{k}={v['value']}({v['pass']})" for k, v in g.items()),
        flush=True,
    )
    print(f"[{tag}] wrote {path}", flush=True)
    return out


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def summarize(paths: list[Path]) -> str:
    """Return the gate table and the recovery table of a set of reports."""
    reps = [json.loads(p.read_text()) for p in sorted(paths)]
    th = GATE_THRESHOLDS
    lines = [
        "| seed | sampling (min) | divergences | group R-hat max | group ESS min, "
        "bulk / tail | person ESS min | person R-hat max | person values > 1.02 "
        "| people flipping a | coverage v | coverage a | coverage z | coverage t "
        "| gates |",
        "| --- " * 14 + "|",
    ]
    for r in reps:
        rep = r["report"]
        conv, rec, gates = rep["convergence"], rep["recovery"], rep["gates"]
        grp, per = conv["group"] or {}, conv["person"] or {}
        failed = [k for k, v in gates.items() if v["pass"] is False]

        def cov(name: str, rec: dict = rec) -> str:
            if name not in rec:
                return "–"
            b = rec[name]
            return f"{b['n_covered']}/{b['n_values']} ({100 * b['coverage']:.1f}%)"

        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["seed"]),
                    _fmt(r["minutes_sample_with_compile"], 1),
                    str(conv["divergences"]),
                    _fmt(grp.get("max_rhat")),
                    f"{_fmt(grp.get('min_ess_bulk'), 0)} / "
                    f"{_fmt(grp.get('min_ess_tail'), 0)}",
                    _fmt(per.get("min_ess"), 0),
                    _fmt(per.get("max_rhat")),
                    (f"{100 * per['frac_rhat_above_1.02']:.1f}%" if per else "–"),
                    ", ".join(map(str, rep["label_flips_a"])) or "none",
                    cov("v"),
                    cov("a"),
                    cov("z"),
                    cov("t"),
                    "pass" if rep["pass"] else "fail: " + ", ".join(failed),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "| seed | RMSE v | RMSE a | RMSE z | RMSE t | RMSE P(stay) | v gap RMSE, "
        "small-gap people | regime MAP accuracy | elpd_loo (thinned) |",
        "| --- " * 9 + "|",
    ]
    for r in reps:
        rec = r["report"]["recovery"]
        small = rec.get("v", {}).get("small_gap_people")
        ll = r.get("log_likelihood", {})
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["seed"]),
                    *(
                        _fmt(rec[b]["rmse"]) if b in rec else "–"
                        for b in ("v", "a", "z", "t", "p_stay")
                    ),
                    _fmt(small["gap_rmse"]) if small else "–",
                    _fmt(r.get("regime_recovery", {}).get("map_accuracy_mean")),
                    _fmt(ll.get("elpd_loo"), 1),
                ]
            )
            + " |"
        )
    lines += [
        "",
        f"Thresholds: {json.dumps(th)}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments, then run the seeds or summarise reports."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--pooling", choices=["none", "full"], default="none")
    ap.add_argument(
        "--population",
        choices=["target", "identical"],
        default="target",
        help="'identical': everyone the same (all spreads 0), for full pooling.",
    )
    ap.add_argument("--stay-logit-sd", type=float, default=0.5)
    ap.add_argument("--negative-shift-fraction", type=float, default=0.0)
    ap.add_argument("--p-outlier", type=float, default=0.0)
    ap.add_argument("--n-participants", type=int, default=TARGET_SIZE["n_participants"])
    ap.add_argument("--n-trials", type=int, default=TARGET_SIZE["n_trials"])
    ap.add_argument("--chains", type=int, default=TARGET_SAMPLING["chains"])
    ap.add_argument("--draws", type=int, default=TARGET_SAMPLING["draws"])
    ap.add_argument("--tune", type=int, default=TARGET_SAMPLING["tune"])
    ap.add_argument("--sampler-seed-offset", type=int, default=1000)
    ap.add_argument("--regime-draws", type=int, default=200)
    ap.add_argument("--loglik-draws", type=int, default=100)
    ap.add_argument(
        "--baseline",
        default=None,
        help="Report of the baseline fit, with {seed} for the seed; adds the "
        "RMSE gates (each block no worse than the baseline).",
    )
    ap.add_argument("--out", type=Path, default=Path("rsssm_recovery"))
    ap.add_argument("--suffix", default="")
    ap.add_argument("--save-posterior", action="store_true")
    ap.add_argument(
        "--summarize",
        type=Path,
        nargs="+",
        default=None,
        help="Print the gate table of these JSON reports and exit.",
    )
    args = ap.parse_args(argv)

    if args.summarize:
        print(summarize(args.summarize))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    paths = []
    for seed in args.seeds:
        run_seed(args, seed)
        paths.append(
            args.out / f"rsssm_recovery_{args.pooling}_{args.population}"
            f"_seed{seed}{args.suffix}.json"
        )
    print(summarize(paths))


if __name__ == "__main__":
    sys.exit(main())
