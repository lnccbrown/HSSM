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

Full pooling is judged only on a population where everyone is the same; its
blocks are all global, so they are reported, not gated::

    uv run python scripts/rsssm_recovery.py --pooling full --population identical

Judge a set of reports (one per seed; recovery over the seeds) and print the
tables as Markdown, optionally against baseline reports on the same data and
seeds (paired by seed)::

    uv run python scripts/rsssm_recovery.py --summarize rsssm_recovery/*.json

Rebuild the reports of saved fits (``--save-posterior``) without refitting,
into another directory; the data are simulated again and must hash to the
fitted data::

    uv run python scripts/rsssm_recovery.py --recompute rsssm_recovery/*.json \
        --out rsssm_recovery_recomputed

A report's file name holds the settings that differ from the defaults, and a
run refuses to overwrite an existing report or posterior unless given
``--overwrite``. The report is written right after sampling (``"status":
"sampled"``) and completed after the post-processing, so an error there keeps
the fit.

JAX's CPU device count is set to ``--chains`` before JAX starts (unless
``XLA_FLAGS`` already sets one), so that numpyro runs the chains in parallel;
the report records the device count and numpyro's chain method, which change
the draws for a given seed.

Not part of the CI suite: on 4 CPUs a target-size fit of the release model (v,
a, z and t pooled, a transition matrix per person) takes about 45-50 min
(Part 7 of ``docs/tutorials/rsssm_sampling_diagnostics.ipynb``).
The pytest slow tests fit the same population at a small size
(``tests/hmm/test_rsssm_recovery.py``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

SWITCHING_PARAMS = ["v", "a"]
#: The parameters ``--pooled`` can name under ``--pooling partial``.
POOLABLE = ["v", "a", "z", "t"]
#: The population blocks ``--zero-spread`` can set to 0, and their fields.
SPREAD_FIELDS = {"b": "sd_log_a", "d": "sd_shift", "z": "sd_logit_z", "t": "sd_log_t"}

#: Settings that set the simulated data, and their defaults.
DATA_SETTINGS: dict[str, Any] = {
    "population": "default",
    "n_participants": 20,
    "n_trials": 300,
    "stay_logit_sd": None,
    "n_small_gap": None,
    "p_outlier": 0.0,
    "zero_spread": None,
    "no_a_shift": False,
}
#: Settings that set the fit, and their defaults.
FIT_SETTINGS: dict[str, Any] = {
    "pooling": "none",
    "pooled": None,
    "gap": "truncated",
    "switching": SWITCHING_PARAMS,
    "transitions": "dirichlet",
    "nuts_sampler": None,
    "chains": 4,
    "draws": 1000,
    "tune": 1000,
    "sampler_seed_offset": 1000,
}
#: How each non-default setting shows in a report's tag.
_TAG_KEYS = {
    "n_participants": "N",
    "n_trials": "T",
    "stay_logit_sd": "stay",
    "n_small_gap": "small",
    "p_outlier": "lapse",
    "chains": "c",
    "draws": "d",
    "tune": "tune",
    "sampler_seed_offset": "off",
}
_DEFAULT_STAY_LOGIT_SD = 0.5
_DATA_COLUMNS = ["participant_id", "trial", "rt", "response"]


def _set_host_devices(argv: list[str]) -> None:
    """Give JAX one CPU device per chain, before JAX starts.

    numpyro runs chains in parallel only with one JAX device per chain, and
    JAX fixes its number of CPU devices when it starts, which importing hssm
    does. A device count already in ``XLA_FLAGS`` is kept.
    """
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_force_host_platform_device_count" in flags:
        return
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--chains", type=int, default=FIT_SETTINGS["chains"])
    known, _ = pre.parse_known_args(argv)
    count = f"--xla_force_host_platform_device_count={max(known.chains, 1)}"
    os.environ["XLA_FLAGS"] = f"{flags} {count}".strip()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Cannot serialise {type(obj)!r}.")


def _write_json(path: Path, out: dict[str, Any]) -> None:
    path.write_text(json.dumps(out, indent=1, default=_json_default) + "\n")


def _versions() -> dict[str, str]:
    import arviz
    import arviz_base
    import arviz_stats
    import jax
    import numpyro
    import pymc
    import pytensor
    import ssms

    import hssm

    modules = (hssm, pymc, pytensor, numpyro, jax, arviz, arviz_stats, arviz_base)
    out = {m.__name__: m.__version__ for m in (*modules, ssms, np)}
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


def _sampler_info(chains: int, model, requested: str | None = None):
    """Return the sampler and what decides its draws besides the seed."""
    import jax

    devices = jax.local_device_count()
    parallel = chains > 1 and devices >= chains
    name = model._resolve_nuts_sampler(requested)
    shown = name
    if requested is None:
        shown += " (RSSSM.sample default)"
    info: dict[str, Any] = {"nuts_sampler": shown}
    if name == "numpyro":
        info["jax_local_device_count"] = devices
        info["chain_method"] = "parallel" if parallel else "sequential"
    info["jax_enable_x64"] = bool(jax.config.jax_enable_x64)
    return info


def data_hash(data) -> str:
    """Return the SHA-256 of the simulated data's columns, as float64."""
    values = np.ascontiguousarray(data[_DATA_COLUMNS].to_numpy(dtype=float))
    return hashlib.sha256(values.tobytes()).hexdigest()


#: Population nodes of partial pooling and of a transition matrix per person
#: (those of the fitted model are judged).
_POPULATION_NODES = [
    f"{name}_{part}"
    for name in ("v", "v_gap", "a", "a_shift", "z", "t", "switch_logit")
    for part in ("mu", "sigma")
]


def _nodes(pooling: str, posterior, pooled=None) -> tuple[list[str], list[str]]:
    """Return the group- and person-level nodes judged under ``pooling``.

    Under no pooling the nodes shared by everybody are the transition matrix
    ``P`` and, when it is estimated, the initial distribution ``pi0``; under
    full pooling every node is shared. Under partial pooling the pooled
    parameters are judged per person, and the population nodes and the
    parameters kept global as group-level nodes. A transition matrix per
    person (``--transitions logistic-normal``) is judged per person under
    every pooling, with its population nodes at the group level, and so is
    a ``pi0`` per person (the stationary start of each person's ``P``); a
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
    population = [n for n in _POPULATION_NODES if n in posterior]
    if pooling == "none":
        return population + shared, params + person_shared
    if pooling == "partial":
        pooled = list(pooled or [])
        kept_global = [p for p in params if p not in pooled]
        person = [p for p in params if p in pooled] + person_shared
        return population + kept_global + shared, person
    return population + params + shared, person_shared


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

    The per-trial log-likelihood is compiled and batched over draws and
    participants; it runs on about ``n_draws`` draws, every ``thin_step``-th
    draw of each chain.
    ArviZ judges Pareto k against ``good_k = min(1 - 1/log10(S), 0.7)`` for
    S draws (0.5 at S = 100), which the report keeps with its warning flag.
    """
    import arviz as az
    import xarray as xr

    post = idata["posterior"].to_dataset()
    total = post.sizes["chain"] * post.sizes["draw"]
    step = max(1, total // max(n_draws, 1))
    thin = xr.DataTree.from_dict({"posterior": post.isel(draw=slice(None, None, step))})
    out: dict[str, Any] = {
        "thinned": step > 1,
        "thin_step": step,
        "n_draws_total": total,
    }
    t0 = time.time()
    try:
        model.compute_log_likelihood(thin)
    except Exception as exc:  # report, do not lose the fit
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    ll = np.asarray(thin["log_likelihood"]["obs"].values)
    out.update(
        n_draws=int(ll.shape[0] * ll.shape[1]),
        seconds=round(time.time() - t0, 1),
        n_obs=int(ll.shape[-1]),
        finite=bool(np.isfinite(ll).all()),
    )
    try:
        loo = az.loo(thin, pointwise=True)
        k = np.asarray(loo.pareto_k)
        out.update(
            elpd_loo=float(loo.elpd),
            se=float(loo.se),
            p_loo=float(loo.p),
            good_k=float(loo.good_k),
            warning=bool(loo.warning),
            n_pareto_k_above_good_k=int((k > loo.good_k).sum()),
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


def _population(args: argparse.Namespace):
    """Return the simulated population the arguments ask for.

    ``identical`` has every spread at 0 and no small-gap people, so it rejects
    ``--stay-logit-sd`` and ``--n-small-gap``.
    """
    from hssm.hmm._recovery import RecoveryPopulation

    stay_sd = getattr(args, "stay_logit_sd", None)
    n_small = getattr(args, "n_small_gap", None)
    if args.population == "identical":
        if getattr(args, "zero_spread", None) or getattr(args, "no_a_shift", False):
            raise ValueError(
                "--population identical already has every spread and a's shift "
                "at 0; drop --zero-spread and --no-a-shift."
            )
        if stay_sd is not None or n_small is not None:
            raise ValueError(
                "--population identical sets every spread to 0 and has no "
                "small-gap people; drop --stay-logit-sd and --n-small-gap."
            )
        return RecoveryPopulation.identical(p_outlier=args.p_outlier)
    common: dict[str, Any] = {
        "stay_logit_sd": _DEFAULT_STAY_LOGIT_SD if stay_sd is None else stay_sd,
        "p_outlier": args.p_outlier,
    }
    if n_small is not None:
        common["n_small_gap"] = n_small
    for block in getattr(args, "zero_spread", None) or []:
        common[SPREAD_FIELDS[block]] = 0.0
    if getattr(args, "no_a_shift", False):
        if args.population == "mixed-sign":
            raise ValueError("--no-a-shift contradicts --population mixed-sign.")
        common["mu_shift"] = 0.0
        common["sd_shift"] = 0.0
    if args.population == "mixed-sign":
        return RecoveryPopulation.mixed_sign(**common)
    if args.population != "default":
        raise ValueError(f"Unknown population {args.population!r}.")
    return RecoveryPopulation(**common)


def _tag(args: argparse.Namespace, seed: int) -> str:
    """Return a report's name: pooling, population, the non-default settings."""
    pooling = args.pooling
    if pooling == "partial":
        pooling += "-" + "".join(args.pooled)
        if args.gap != FIT_SETTINGS["gap"]:
            pooling += f"-{args.gap}"
    parts = [pooling, args.population]
    if getattr(args, "zero_spread", None):
        parts.append("zero" + "".join(sorted(args.zero_spread)))
    if getattr(args, "no_a_shift", False):
        parts.append("noshift")
    switching = _switching(args)
    if switching != SWITCHING_PARAMS:
        parts.append("sw" + "".join(switching))
    if getattr(args, "transitions", "dirichlet") != FIT_SETTINGS["transitions"]:
        parts.append("lnP")
    if getattr(args, "nuts_sampler", None):
        parts.append(args.nuts_sampler)
    defaults = {**DATA_SETTINGS, **FIT_SETTINGS}
    defaults["stay_logit_sd"] = _DEFAULT_STAY_LOGIT_SD
    for key, short in _TAG_KEYS.items():
        value = getattr(args, key)
        if value is not None and value != defaults[key]:
            shown = f"{value:g}" if isinstance(value, float) else str(value)
            parts.append(f"{short}{shown}")
    return "_".join(parts) + f"_seed{seed}{args.suffix}"


def _judge(model, idata, truth, args, seed) -> tuple[dict, dict, list]:
    """Return the gate report, the regime recovery and the regime paths."""
    from hssm.hmm._recovery import gate_report

    t0 = time.time()
    probs = _chain_regime_probs(model, idata, args.regime_draws, seed)
    regime = _regime_recovery(probs, truth, time.time() - t0)
    group_vars, person_vars = _nodes(
        args.pooling, idata["posterior"].to_dataset(), getattr(args, "pooled", None)
    )
    report = gate_report(
        idata,
        truth,
        group_vars=group_vars,
        person_vars=person_vars,
        regime_probs=probs,
    )
    return report, regime, probs.round(3).tolist()


def _pooling(args: argparse.Namespace) -> Any:
    """Return the ``pooling`` argument of RSSSM for the run's settings."""
    if args.pooling != "partial":
        return args.pooling
    from hssm.hmm import PartialPooling

    return PartialPooling(
        params=tuple(args.pooled), gap=getattr(args, "gap", None) or "truncated"
    )


def _switching(args: argparse.Namespace) -> list[str]:
    return list(getattr(args, "switching", None) or SWITCHING_PARAMS)


def _model(data, args: argparse.Namespace):
    """Return the fitted model; lapses get RSSSM's fixed ``p_outlier`` mixture."""
    from hssm import RSSSM
    from hssm.hmm import LogisticNormalTransitions

    extra: dict[str, Any] = {}
    if args.p_outlier > 0:
        extra["p_outlier"] = [args.p_outlier] * 2  # fixed, the same in both regimes
    if getattr(args, "transitions", "dirichlet") == "logistic-normal":
        extra["transition_prior"] = LogisticNormalTransitions()
    return RSSSM(
        data=data,
        model="ddm",
        K=2,
        switching_params=_switching(args),
        pooling=_pooling(args),
        **extra,
    )


def _model_info(args: argparse.Namespace) -> dict[str, Any]:
    info = {
        "model": "ddm",
        "K": 2,
        "switching_params": _switching(args),
        "pooling": args.pooling,
        "p_outlier": [args.p_outlier] * 2 if args.p_outlier > 0 else None,
        "transitions": getattr(args, "transitions", "dirichlet"),
        "priors": "RSSSM defaults",
    }
    if args.pooling == "partial":
        info["pooled"] = list(args.pooled)
        info["gap"] = args.gap
    return info


def recompute(paths: list[Path], out_dir: Path) -> list[Path]:
    """Rebuild the gate reports of saved fits without refitting.

    Each report's posterior must have been saved next to it
    (``--save-posterior``, ``<tag>.nc``). The data are simulated again from
    the population stored in the report and must hash to the fitted data
    (``data_sha256``); otherwise, or for a report without a hash, it raises.
    The rebuilt report goes to ``out_dir`` under the same name, which must not
    be the source file. The fit's own numbers (timings, per-trial
    log-likelihood) are kept.
    """
    import xarray as xr

    from hssm.hmm._recovery import RecoveryPopulation, simulate_rsssm_population

    written = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = out_dir / path.name
        if target.resolve() == path.resolve():
            raise ValueError(f"--recompute would overwrite {path}; give another --out.")
        out = json.loads(path.read_text())
        if "data_sha256" not in out:
            raise ValueError(
                f"{path} has no data hash, so its data cannot be checked; refit it."
            )
        truth_in = out["truth"]
        pop_values = dict(truth_in["population"])
        pop_values["stay_logit_mean"] = tuple(pop_values["stay_logit_mean"])
        try:
            population = RecoveryPopulation(**pop_values)
        except TypeError as exc:
            raise ValueError(
                f"{path} was simulated with population settings this simulator "
                f"does not know ({exc}); refit it."
            ) from exc
        data, truth = simulate_rsssm_population(
            out["seed"], truth_in["n_participants"], truth_in["n_trials"], population
        )
        if data_hash(data) != out["data_sha256"]:
            raise ValueError(
                f"The data simulated again for {path} differ from the fitted data "
                f"(ssm-simulators {out['versions'].get('ssms')} then, "
                f"{_versions()['ssms']} now); refit it."
            )
        args = argparse.Namespace(**out["settings"])
        args.regime_draws = getattr(args, "regime_draws", 200)
        idata = xr.open_datatree(path.parent / f"{out['tag']}.nc")
        model = _model(data, args)
        report, regime, probs = _judge(model, idata, truth, args, out["seed"])
        out.update(report=report, regime_recovery=regime, regime_probs=probs)
        out["status"] = "recomputed"
        out["report_recomputed_with"] = _versions()
        out["recomputed_from"] = str(path)
        _write_json(target, out)
        written.append(target)
        print(f"[{out['tag']}] recomputed {path} into {target}", flush=True)
    return written


def run_seed(args: argparse.Namespace, seed: int) -> Path:
    """Simulate, fit, judge and report one seed; return the report's path."""
    from hssm.hmm._recovery import simulate_rsssm_population

    data, truth = simulate_rsssm_population(
        seed, args.n_participants, args.n_trials, _population(args)
    )
    tag = _tag(args, seed)
    path = args.out / f"rsssm_recovery_{tag}.json"
    nc_path = args.out / f"{tag}.nc"
    existing = [p for p in (path, nc_path) if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"{', '.join(map(str, existing))} already exist(s); pass --overwrite, "
            f"--suffix or another --out."
        )
    print(f"[{tag}] N={args.n_participants} T={args.n_trials}", flush=True)

    t0 = time.time()
    model = _model(data, args)
    seconds_build = time.time() - t0
    t0 = time.time()
    sampler_kwargs: dict[str, Any] = {}
    if getattr(args, "nuts_sampler", None):
        sampler_kwargs["nuts_sampler"] = args.nuts_sampler
    idata = model.sample(
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        random_seed=args.sampler_seed_offset + seed,
        progressbar=False,
        **sampler_kwargs,
    )
    minutes_sample = (time.time() - t0) / 60
    print(f"[{tag}] sampled in {minutes_sample:.1f} min (with compile)", flush=True)
    if args.save_posterior:
        idata.to_netcdf(str(nc_path))

    rt = data["rt"].to_numpy().reshape(truth.regimes.shape)
    out: dict[str, Any] = {
        "status": "sampled",
        "tag": tag,
        "seed": seed,
        "settings": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "model": _model_info(args),
        "sampler": _sampler_info(
            args.chains, model, getattr(args, "nuts_sampler", None)
        ),
        "versions": _versions(),
        "data_sha256": data_hash(data),
        "seconds_build": round(seconds_build, 1),
        "minutes_sample_with_compile": round(minutes_sample, 2),
        "truth": {k: v for k, v in truth.to_dict().items() if k != "regimes"},
        "data": {
            "n_trials_faster_than_t": int((rt < truth.t[:, None]).sum()),
            "regime_occupancy": [float((truth.regimes == k).mean()) for k in (0, 1)],
            "max_rt": float(rt.max()),
        },
    }
    _write_json(path, out)  # keep the fit's record if post-processing fails

    report, regime, probs = _judge(model, idata, truth, args, seed)
    out.update(
        status="complete",
        report=report,
        t_vs_fastest_rt=_t_against_fastest_rt(idata, data, args.n_participants),
        regime_recovery=regime,
        regime_probs=probs,
        log_likelihood=_loglik_and_loo(model, idata, args.loglik_draws),
    )
    _write_json(path, out)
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
        return "–" if math.isnan(x) else f"{x:.{nd}f}"
    return str(x)


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _people(people: list[int]) -> str:
    return ", ".join(map(str, people)) or "none"


def _load_reports(paths: list[Path], what: str) -> dict[int, dict[str, Any]]:
    """Return complete reports keyed by seed; raise on a repeated seed."""
    reps: dict[int, tuple[Path, dict[str, Any]]] = {}
    for path in paths:
        r = json.loads(path.read_text())
        if "report" not in r:
            raise ValueError(
                f"{path} has no gate report (status {r.get('status')!r}); finish "
                f"it with --recompute."
            )
        seed = int(r["seed"])
        if seed in reps:
            raise ValueError(
                f"Seed {seed} appears twice among the {what}: {reps[seed][0]} and "
                f"{path}. Give one report per seed (a 2,000-draw rerun or the "
                f"original run, not both)."
            )
        reps[seed] = (path, r)
    if not reps:
        raise ValueError(f"No {what} given.")
    return {seed: reps[seed][1] for seed in sorted(reps)}


def _same_data(rep: dict[str, Any], base: dict[str, Any]) -> bool:
    """Whether a report and a baseline were fitted to the same data."""
    if "data_sha256" in rep and "data_sha256" in base:
        return rep["data_sha256"] == base["data_sha256"]
    return rep["truth"] == base["truth"]


def _gated_blocks(person_vars: list[str]) -> tuple[str, ...]:
    """Return the recovery blocks the model fits per person."""
    from hssm.hmm._recovery.gates import RECOVERY_BLOCKS

    nodes = set(person_vars) | ({"p_stay"} if "P" in person_vars else set())
    return tuple(b for b in RECOVERY_BLOCKS if b in nodes)


def summarize(paths: list[Path], baseline_paths: list[Path] | None = None) -> str:
    """Return Gate 1's verdict and tables for a set of reports (one per seed).

    The run, group, person and flip gates must pass on every seed; recovery
    is judged over the seeds (:func:`pooled_recovery_gate`) on the blocks the
    model fits per person (each report's ``person_vars``); blocks kept global
    are reported. Baselines are paired with the reports by seed and must have
    been fitted to the same data.
    """
    from hssm.hmm._recovery import GATE_THRESHOLDS, pooled_recovery_gate

    flip_min = GATE_THRESHOLDS["flip_balanced_accuracy_min"]
    few = GATE_THRESHOLDS["few_trials_per_regime"]
    interval = 100 * GATE_THRESHOLDS["interval_prob"]
    by_seed = _load_reports(paths, "reports")
    reps = list(by_seed.values())
    person_vars = reps[0]["report"]["person_vars"]
    for r in reps[1:]:
        if r["report"]["person_vars"] != person_vars:
            raise ValueError(
                "The reports judge different person-level nodes (seeds "
                f"{reps[0]['seed']} and {r['seed']}); summarise one model at a time."
            )
    bases = None
    if baseline_paths:
        base_by_seed = _load_reports(baseline_paths, "baselines")
        if set(base_by_seed) != set(by_seed):
            raise ValueError(
                f"The baselines' seeds {sorted(base_by_seed)} differ from the "
                f"reports' seeds {sorted(by_seed)}."
            )
        for seed, r in by_seed.items():
            if not _same_data(r, base_by_seed[seed]):
                raise ValueError(f"Seed {seed}'s baseline was fitted to other data.")
        bases = [base_by_seed[seed]["report"] for seed in by_seed]
    pooled = pooled_recovery_gate(
        [r["report"] for r in reps],
        blocks=_gated_blocks(person_vars),
        baselines=bases,
    )
    verdicts = [r["report"]["pass"] for r in reps]
    n_pass = sum(v is True for v in verdicts)
    n_undecided = sum(v is None for v in verdicts)
    if any(v is False for v in verdicts) or pooled["pass"] is False:
        verdict = "FAIL"
    elif n_undecided:
        verdict = "undecided"
    else:
        verdict = "pass"
    recovery = {True: "passes", False: "fails", None: "is not gated"}[pooled["pass"]]
    lines = [
        f"Gate: {verdict} (per-seed gates pass on {n_pass} of {len(reps)} seeds"
        + (f", {n_undecided} undecided" if n_undecided else "")
        + f"; recovery over the seeds {recovery})",
        "",
        _row(
            [
                "seed",
                "sampling incl. compile (min)",
                "divergences",
                "group R-hat max",
                "group ESS min, bulk / tail",
                "person ESS min, bulk / tail",
                "person R-hat max",
                # The report's key names 1.02 (gates.py), so the label does too.
                "person values > 1.02",
                f"flips (balanced accuracy < {flip_min:g})",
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
        n_high = (
            f"{100 * per['frac_rhat_above_1.02']:.1f}% "
            f"({round(per['frac_rhat_above_1.02'] * per['n_values'])} of "
            f"{per['n_values']})"
            if per
            else "–"
        )
        status = {True: "pass", None: "undecided"}.get(rep["pass"], "fail")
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
                    n_high,
                    _people(paths_.get("flipped", [])) if paths_ else "–",
                    status + (": " + ", ".join(failed) if failed else ""),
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

    global_rows = [
        (name, b)
        for name, b in pooled["blocks"].items()
        if "global_summary_per_seed" in b
    ]
    if global_rows:
        lines += [
            "",
            f"Blocks kept global: posterior mean [{interval:g}% interval] per regime, "
            "against the truth's mean (SD over people).",
            "",
            _row(["block", *(f"seed {r['seed']}" for r in reps)]),
            "| --- " * (1 + len(reps)) + "|",
        ]
        for name, b in global_rows:
            cells = []
            for g in b["global_summary_per_seed"]:
                parts = [
                    f"{m:.3f} [{lo:.3f}, {hi:.3f}] vs {tm:.3f} ({ts:.3f})"
                    for m, lo, hi, tm, ts in zip(
                        *(np.atleast_1d(g[k]) for k in ("mean", "lo", "hi")),
                        np.atleast_1d(g["truth_mean"]),
                        np.atleast_1d(g["truth_sd"]),
                    )
                ]
                cells.append("; ".join(parts))
            lines.append(_row([name, *cells]))

    lines += [
        "",
        _row(
            [
                "seed",
                "regime path flipped (chain: people)",
                "not judged (a regime never visited)",
                f"fewer than {few:g} trials in a regime",
                "a: chains disagree",
                "a: sign against the truth",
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
        cells = [
            str(r["seed"]),
            (by_chain or "none") if paths_ else "–",
            _people(paths_.get("not_judged", [])) if paths_ else "–",
            _people(paths_.get("few_trials", [])) if paths_ else "–",
        ]
        sh = rep.get("shifts", {}).get("a")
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
    """Return every person's per-chain balanced accuracy, one row per person.

    Reports without regime paths are left out, with a note.
    """
    from hssm.hmm._recovery import GATE_THRESHOLDS

    flip_min = GATE_THRESHOLDS["flip_balanced_accuracy_min"]
    few = GATE_THRESHOLDS["few_trials_per_regime"]
    by_seed = _load_reports(paths, "reports")
    reps = [r for r in by_seed.values() if r["report"].get("regime_paths")]
    skipped = [r["seed"] for r in by_seed.values() if r not in reps]
    note = f"Seeds without regime paths, left out: {_people(skipped)}." * bool(skipped)
    if not reps:
        return note
    n_chains = len(reps[0]["report"]["regime_paths"]["balanced_accuracy"])
    header = ["person"]
    for r in reps:
        header += [f"seed {r['seed']} c{c}" for c in range(n_chains)]
    lines = [_row(header), "| --- " * len(header) + "|"]
    n_people = len(reps[0]["report"]["regime_paths"]["balanced_accuracy"][0])
    for n in range(n_people):
        cells = [str(n)]
        for r in reps:
            paths_ = r["report"]["regime_paths"]
            mark = "*" if n in r["truth"]["small_gap_people"] else ""
            mark += "†" if n in paths_.get("few_trials", []) else ""
            for acc in paths_["balanced_accuracy"]:
                if acc[n] is None or math.isnan(acc[n]):
                    cells.append("–" + mark)
                    continue
                x = f"{acc[n]:.2f}" + mark
                cells.append(f"**{x}**" if acc[n] < flip_min else x)
        lines.append(_row(cells))
    lines += [
        "",
        f"\\* small-gap person; † fewer than {few:g} simulated trials in a regime; "
        f"–: not judged (a regime never visited); bold: below {flip_min:g} (flipped "
        "in that chain).",
    ]
    if note:
        lines += ["", note]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, then run the seeds, recompute or summarise reports."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--pooling", choices=["none", "full", "partial"], default="none")
    ap.add_argument(
        "--pooled",
        nargs="+",
        choices=POOLABLE,
        default=None,
        help="With --pooling partial: the pooled parameters (PartialPooling.params).",
    )
    ap.add_argument(
        "--gap",
        choices=["truncated", "lognormal", "halfnormal", "softplus"],
        default=FIT_SETTINGS["gap"],
        help="With --pooling partial: the distribution of v's gaps and a's shift.",
    )
    ap.add_argument(
        "--switching",
        nargs="+",
        choices=POOLABLE,
        default=SWITCHING_PARAMS,
        help="The switching parameters (default v a).",
    )
    ap.add_argument(
        "--transitions",
        choices=["dirichlet", "logistic-normal"],
        default=FIT_SETTINGS["transitions"],
        help="The transition matrix: one global matrix with sticky Dirichlet "
        "rows (default), or one per person, logistic-normal across people.",
    )
    ap.add_argument(
        "--nuts-sampler",
        choices=["numpyro", "nutpie", "pymc", "blackjax"],
        default=None,
        help="The NUTS implementation (default: RSSSM.sample's own).",
    )
    ap.add_argument(
        "--zero-spread",
        nargs="+",
        choices=list(SPREAD_FIELDS),
        default=None,
        help="Population blocks whose spread between people is 0: b (log a's "
        "baseline), d (a's shift), z, t.",
    )
    ap.add_argument(
        "--no-a-shift",
        action="store_true",
        help="a the same in both regimes (a's shift mean and spread 0).",
    )
    ap.add_argument(
        "--population",
        choices=["default", "identical", "mixed-sign"],
        default=DATA_SETTINGS["population"],
        help="'identical': everyone the same (all spreads 0), for full pooling; "
        "'mixed-sign': a's shift d ~ N(0.15, 0.3).",
    )
    ap.add_argument(
        "--stay-logit-sd",
        type=float,
        default=None,
        help=f"Spread of the stay logits (default {_DEFAULT_STAY_LOGIT_SD}; 0 for "
        "one global P). Not with --population identical.",
    )
    ap.add_argument(
        "--n-small-gap",
        type=int,
        default=None,
        help="Number of small-gap people (default 20%% of N). Not with "
        "--population identical.",
    )
    ap.add_argument(
        "--p-outlier",
        type=float,
        default=DATA_SETTINGS["p_outlier"],
        help="Lapse probability of the simulated trials; the fit then uses "
        "RSSSM's fixed p_outlier mixture at the same value in both regimes.",
    )
    ap.add_argument(
        "--n-participants", type=int, default=DATA_SETTINGS["n_participants"]
    )
    ap.add_argument("--n-trials", type=int, default=DATA_SETTINGS["n_trials"])
    ap.add_argument("--chains", type=int, default=FIT_SETTINGS["chains"])
    ap.add_argument("--draws", type=int, default=FIT_SETTINGS["draws"])
    ap.add_argument("--tune", type=int, default=FIT_SETTINGS["tune"])
    ap.add_argument(
        "--sampler-seed-offset", type=int, default=FIT_SETTINGS["sampler_seed_offset"]
    )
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
        "--overwrite",
        action="store_true",
        help="Replace an existing report and posterior of the same name.",
    )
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
        "into --out, which must differ from their directory, and exit.",
    )
    args = ap.parse_args(argv)
    if args.baseline and not args.summarize:
        ap.error("--baseline needs --summarize.")
    if (args.pooling == "partial") != bool(args.pooled):
        ap.error("--pooling partial and --pooled go together.")

    if args.recompute:
        recompute(args.recompute, args.out)
        return 0
    if args.summarize:
        print(summarize(args.summarize, args.baseline))
        if args.balanced_accuracy:
            print()
            print(balanced_accuracy_table(args.summarize))
        return 0
    _population(args)  # reject incompatible options before any fit
    args.out.mkdir(parents=True, exist_ok=True)
    paths, failed = [], []
    for seed in args.seeds:
        try:
            paths.append(run_seed(args, seed))
        except Exception:
            traceback.print_exc()
            failed.append(seed)
            print(f"seed {seed} failed; going on with the other seeds", flush=True)
    if paths:
        try:
            print(summarize(paths))
        except ValueError as exc:
            print(f"Not summarised: {exc}")
    if failed:
        print(f"Failed seeds: {_people(failed)}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    _set_host_devices(sys.argv[1:])
    sys.exit(main())
