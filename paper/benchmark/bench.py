"""Time HSSM fits and likelihood evaluations; one JSON record per measurement.

Models (the paper's printed specifications):
  ddm             Listings 3-4: hssm.HSSM(data, model="ddm"), analytical likelihood
  angle           Listing 5: angle LAN, a ~ 1 + C(stim), v ~ 1 + C(stim) + (1|participant_id)
  rlssm           Listings 6-7: RW learner + angle LAN

Data: without --n-trials, the printed data (cavanagh_theta; rlssm: 60 x 50 simulated).
With --n-trials N, data simulated from fixed generating values (posterior means of
the printed fits): ddm/angle split N over 14 participants x 3 stim levels; rlssm uses
N/50 participants x 50 trials. Above 50000 trials the 50000-trial set is tiled.

  python bench.py --model angle --sampler numpyro --n-trials 10000 --repeat 0
  python bench.py --mode logp --model angle --n-trials 100 1000 10000 50000

logp mode times one evaluation of the log density and its gradient at one parameter
vector (the model's initial point): no chains, no sampler.

Any machine, CPU or GPU, after `pip install hssm` (or `hssm[cuda12]`). Hardware and
package versions are read from the machine into every record.
"""

# ruff: noqa: D102, D103, D401, E501, I001  (the script as it was run for the paper)
import argparse
import json
import logging
import os
import platform
import re
import resource
import shutil
import socket
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

PACKAGES = [
    "hssm",
    "pymc",
    "pytensor",
    "bambi",
    "arviz",
    "numpy",
    "jax",
    "jaxlib",
    "numpyro",
    "ssm-simulators",
    "onnx",
    "jax-cuda12-plugin",
    "jax-cuda13-plugin",
]
LAN_MODELS = ("angle", "rlssm")
MAX_SIMULATED = 50_000
# Posterior means of the printed fits (laptop, 2026-11-06; 4 x 500 draws).
GEN_DDM = {"v": 0.390, "a": 1.064, "z": 0.497, "t": 0.348}
GEN_ANGLE = {
    "a_Intercept": 1.415,
    "a_stim": {"LL": 0.0, "WL": -0.050, "WW": -0.113},
    "v_Intercept": 0.234,
    "v_stim": {"LL": 0.0, "WL": 0.403, "WW": -0.029},
    "v_participant": [
        -0.292,
        0.239,
        0.263,
        -0.269,
        1.114,
        0.213,
        0.165,
        -0.361,
        0.008,
        -0.180,
        0.025,
        0.004,
        0.270,
        -0.220,
    ],
    "z": 0.482,
    "t": 0.274,
    "theta": 0.246,
}
GEN_RLSSM = {
    "rl_alpha": 0.1,
    "scaler": 2.5,
    "a": 1.5,
    "z": 0.5,
    "t": 0.4,
    "theta": 0.35,
}
RL_CONDITIONS = {"AB": 0.9, "CD": 0.75, "EF": 0.6}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", choices=("fit", "logp"), default="fit")
    p.add_argument("--model", required=True, choices=("ddm", "angle", "rlssm"))
    p.add_argument(
        "--n-trials",
        type=int,
        nargs="+",
        help="simulated data with N trials (fit: one N; logp: several)",
    )
    p.add_argument("--sampler", choices=("pymc", "numpyro"), default="numpyro")
    p.add_argument("--repeat", type=int, default=0, help="seed = 1000 + repeat")
    p.add_argument("--chains", type=int, default=4, help="fit mode only")
    p.add_argument("--tune", type=int, default=1000)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument(
        "--float",
        dest="floatx",
        choices=("float64", "float32"),
        help="default: float32 for the LAN models, float64 for ddm",
    )
    p.add_argument(
        "--chain-method",
        choices=("parallel", "vectorized", "sequential"),
        help="numpyro only; default: parallel on CPU, vectorized on GPU",
    )
    p.add_argument(
        "--budget",
        type=float,
        default=15.0,
        help="logp mode: seconds of timed calls per point (3 to 50 calls)",
    )
    p.add_argument("--data-dir", default="data")
    p.add_argument("--label", default="", help="free-text machine label for the table")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    if args.floatx is None:
        args.floatx = "float32" if args.model in LAN_MODELS else "float64"
    if args.mode == "fit" and args.n_trials and len(args.n_trials) > 1:
        p.error("fit mode takes one --n-trials value")
    return args


# ---------------------------------------------------------------- data


def simulate(name, n):
    import numpy as np
    import pandas as pd
    from ssms.basic_simulators.simulator import simulator

    if name == "rlssm":
        import ssms.rl

        preset = ssms.rl.preset.get("2AB_RW_Angle")
        n_part = max(n // 50, 1)
        blocks, first_id = [], 0
        for k, (condition, p) in enumerate(RL_CONDITIONS.items()):
            count = len(
                range(k, n_part, len(RL_CONDITIONS))
            )  # round-robin over conditions
            if count == 0:
                continue
            preset.task_environment = ssms.rl.env.Bandit.bernoulli([p, 1 - p], [-1, 1])
            block = ssms.rl.Simulator(preset).simulate(
                GEN_RLSSM, n_trials=50, n_participants=count, random_state=n + k
            )
            block["participant_id"] += first_id
            first_id += count
            blocks.append(block.assign(condition=condition))
        return pd.concat(blocks, ignore_index=True)
    i = np.arange(n)
    if name == "ddm":
        theta = {k: np.full(n, v) for k, v in GEN_DDM.items()}
        cols = {}
    else:  # angle design: trial i -> participant i % 14, stim level (i // 14) % 3
        g = GEN_ANGLE
        pid = i % len(g["v_participant"])
        stim = np.array(list(g["v_stim"]))[(i // len(g["v_participant"])) % 3]
        theta = {
            "v": g["v_Intercept"]
            + np.vectorize(g["v_stim"].get)(stim)
            + np.take(g["v_participant"], pid),
            "a": g["a_Intercept"] + np.vectorize(g["a_stim"].get)(stim),
            "z": np.full(n, g["z"]),
            "t": np.full(n, g["t"]),
            "theta": np.full(n, g["theta"]),
        }
        cols = {"participant_id": pid, "stim": stim}
    out = simulator(
        theta, model="ddm" if name == "ddm" else "angle", n_samples=1, random_state=n
    )
    return pd.DataFrame(
        {**cols, "rt": out["rts"].ravel(), "response": out["choices"].ravel()}
    )


def load_data(name, n, data_dir):
    """Printed data when n is None; otherwise the cached simulated set of n trials."""
    import pandas as pd

    import hssm

    if n is None:
        return (
            hssm.load_data("cavanagh_theta")
            if name != "rlssm"
            else simulate_printed_rlssm()
        )
    base = "rlssm" if name == "rlssm" else ("ddm" if name == "ddm" else "angle")
    n_sim = min(n, MAX_SIMULATED)
    path = Path(data_dir) / f"{base}_N{n_sim}.csv"
    if path.exists():
        data = pd.read_csv(path)
    else:
        data = simulate(base, n_sim)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(
            f".{os.getpid()}.tmp"
        )  # concurrent jobs: write, then rename
        data.to_csv(tmp, index=False)
        tmp.rename(path)
    if n <= n_sim:
        return data
    copies = -(-n // n_sim)
    if base != "rlssm":
        return pd.concat([data] * copies, ignore_index=True).iloc[:n]
    step = (
        int(data["participant_id"].max()) + 1
    )  # tile whole participants (keeps RL sequences intact)
    tiled = pd.concat(
        [
            data.assign(participant_id=data["participant_id"] + k * step)
            for k in range(copies)
        ],
        ignore_index=True,
    )
    return tiled[tiled["participant_id"] < n // 50]


def simulate_printed_rlssm():
    import pandas as pd
    import ssms.rl

    preset = ssms.rl.preset.get("2AB_RW_Angle")
    blocks = []
    for k, (condition, p) in enumerate(RL_CONDITIONS.items()):
        preset.task_environment = ssms.rl.env.Bandit.bernoulli([p, 1 - p], [-1, 1])
        block = ssms.rl.Simulator(preset).simulate(
            GEN_RLSSM, n_trials=50, n_participants=20, random_state=k
        )
        block["participant_id"] += 20 * k
        blocks.append(block.assign(condition=condition))
    return pd.concat(blocks, ignore_index=True)


def build(name, hssm, data):
    if name == "ddm":
        return hssm.HSSM(data=data, model="ddm")
    if name == "angle":
        return hssm.HSSM(
            data=data,
            model="angle",
            noncentered=False,
            include=[
                hssm.Param(name="a", formula="a ~ 1 + C(stim)"),
                hssm.Param(name="v", formula="v ~ 1 + C(stim) + (1|participant_id)"),
            ],
        )
    import ssms.rl
    from hssm.rl import RLSSM, RLSSMConfig

    ssms_model = ssms.rl.preset.get("2AB_RW_Angle")
    ssms_model.decision_process = "angle"
    return RLSSM(
        data=data, model_config=RLSSMConfig.from_ssms_model(ssms_model), p_outlier=None
    )


# ---------------------------------------------------------------- environment


class JaxCompileLog(logging.Handler):
    """Sum JAX's own tracing, lowering and XLA-compile timings."""

    pattern = re.compile(
        r"^Finished (tracing|jaxpr to MLIR|XLA compilation).* in ([0-9.eE+-]+) sec"
    )

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.events = []

    def emit(self, record):
        m = self.pattern.match(record.getMessage())
        if m:
            self.events.append((record.created, m.group(1), float(m.group(2))))


def run(cmd):
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, check=False
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware(jax):
    hw = {
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cpus_usable": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        "jax_backend": jax.default_backend(),
        "jax_devices": [d.device_kind for d in jax.devices()],
        # Scheduler context, if any (read-only; the runner itself is scheduler-agnostic).
        "env": {
            k: v
            for k, v in os.environ.items()
            if k
            in (
                "SLURM_JOB_ID",
                "SLURM_ARRAY_JOB_ID",
                "SLURM_ARRAY_TASK_ID",
                "SLURM_JOB_PARTITION",
                "SLURM_CPUS_PER_TASK",
                "SLURM_MEM_PER_NODE",
                "SLURM_JOB_NODELIST",
                "CUDA_VISIBLE_DEVICES",
                "XLA_FLAGS",
                "JAX_DEFAULT_MATMUL_PRECISION",
                "PYTENSOR_FLAGS",
                "PYTENSORRC",
            )
        },
    }
    if sys.platform == "darwin":
        hw["cpu_model"] = run(["sysctl", "-n", "machdep.cpu.brand_string"])
        hw["ram_gb"] = round(int(run(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30, 1)
    else:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        hw["cpu_model"] = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.splitlines()
                if line.startswith("model name")
            ),
            "",
        )
        mem = Path("/proc/meminfo").read_text().split()
        hw["ram_gb"] = round(int(mem[mem.index("MemTotal:") + 1]) / 2**20, 1)
    if shutil.which("nvidia-smi"):
        hw["gpu"] = run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ).splitlines()
        m = re.search(r"CUDA Version:\s*([0-9.]+)", run(["nvidia-smi"]))
        hw["cuda_driver_max"] = m.group(1) if m else None
    return hw


def versions():
    out = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def peak_rss_gb():
    scale = 2**30 if sys.platform == "darwin" else 2**20  # bytes vs KiB
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 2)


def write(record, args, stem):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = (
        out
        / f"{stem}{'_' + args.label if args.label else ''}_{int(time.time() * 1000)}.json"
    )
    path.write_text(json.dumps(record, indent=1, default=str))
    print(path, flush=True)


# ---------------------------------------------------------------- fit mode


def fit(args, hssm, jax, az, compile_log, base):
    n = args.n_trials[0] if args.n_trials else None
    t0 = time.perf_counter()
    model = build(args.model, hssm, load_data(args.model, n, args.data_dir))
    t_build = time.perf_counter() - t0

    kwargs = {
        "chains": args.chains,
        "tune": args.tune,
        "draws": args.draws,
        "random_seed": 1000 + args.repeat,
        "progressbar": False,
        "idata_kwargs": {"log_likelihood": False},
    }
    on_gpu = jax.default_backend() == "gpu"
    if args.sampler == "numpyro":
        chain_method = args.chain_method or ("vectorized" if on_gpu else "parallel")
        kwargs["nuts"] = {"chain_method": chain_method}
    else:
        chain_method = "processes"
        # One process per chain. forkserver, because forking a process that has
        # loaded JAX can deadlock (and does hang on arm64 macOS).
        kwargs |= {"cores": args.chains, "mp_ctx": "forkserver"}

    n_before = len(compile_log.events)
    t1_wall = time.time()
    t1 = time.perf_counter()
    idata = model.sample(sampler=args.sampler, **kwargs)
    wall = time.perf_counter() - t1
    compile_events = compile_log.events[n_before:]

    summary = az.summary(idata)
    stats = idata["sample_stats"]
    gpu_peak = (
        (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")
        if on_gpu
        else None
    )
    record = base | {
        "sampler": args.sampler,
        "chain_method": chain_method,
        "repeat": args.repeat,
        "seed": 1000 + args.repeat,
        "tune": args.tune,
        "draws": args.draws,
        "n_trials_requested": n,
        "n_obs": int(model.data.shape[0]),
        "n_params": len(summary),
        "timing_s": {
            "import": base.pop("t_import"),
            "build": round(t_build, 2),
            "sample_wall": round(wall, 2),
            # PyMC's own loop timer: excludes PyTensor compilation for PyMC NUTS;
            # includes the JAX jit for numpyro (subtract jax_compile below).
            "sampler_attr": idata["posterior"].attrs.get("sampling_time"),
            "jax_compile": round(sum(e[2] for e in compile_events), 2),
            "jax_compile_events": [
                (round(c - t1_wall, 2), kind, round(s, 3))
                for c, kind, s in compile_events
                if s > 0.05
            ],
        },
        "ess_bulk_min": float(summary["ess_bulk"].min()),
        "ess_bulk_median": float(summary["ess_bulk"].median()),
        "ess_tail_min": float(summary["ess_tail"].min()),
        "r_hat_max": float(summary["r_hat"].max()),
        "divergences": int(stats["diverging"].sum()),
        # Leapfrog steps per draw (post-warmup): explains ESS/s differences between samplers.
        "mean_n_steps": float(stats["n_steps"].mean()) if "n_steps" in stats else None,
        "peak_rss_gb": peak_rss_gb(),  # main process only (PyMC workers are not counted)
        "gpu_peak_bytes": gpu_peak,
        "networks": hssm.tracking.recorded_networks(),
    }
    print(
        json.dumps(
            {
                k: record[k]
                for k in (
                    "model",
                    "sampler",
                    "device",
                    "n_obs",
                    "timing_s",
                    "ess_bulk_min",
                    "r_hat_max",
                    "divergences",
                )
            },
            default=str,
        ),
        flush=True,
    )
    write(
        record,
        args,
        f"fit_{args.model}_{args.sampler}_{record['device']}_{args.floatx}"
        f"_N{n or 'printed'}_r{args.repeat}",
    )


# ---------------------------------------------------------------- logp mode


def timed(f, budget, max_calls=50, min_calls=3):
    """First call (compile + run), then the median of repeated calls."""
    t0 = time.perf_counter()
    f()
    first = time.perf_counter() - t0
    times = []
    while len(times) < max_calls and (len(times) < min_calls or sum(times) < budget):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return {
        "first_call_s": round(first, 4),
        "median_s": statistics.median(times),
        "min_s": min(times),
        "n_calls": len(times),
    }


def logp_point(args, hssm, jax, base, n):
    """Log density + gradient at one parameter vector: the work of one leapfrog step."""
    import numpy as np
    from pymc.blocking import DictToArrayBijection
    from pymc.sampling.jax import get_jaxified_logp

    t0 = time.perf_counter()
    model = build(args.model, hssm, load_data(args.model, n, args.data_dir))
    t_build = time.perf_counter() - t0
    pm_model = model.pymc_model
    point = pm_model.initial_point()
    names = [v.name for v in pm_model.value_vars]
    dtype = np.float32 if args.floatx == "float32" else np.float64
    xs = [jax.device_put(np.asarray(point[k], dtype=dtype)) for k in names]
    logp_fn = get_jaxified_logp(pm_model)  # +logp (negative_logp=False would negate it)

    def f(*x):
        return logp_fn(list(x))

    jlogp = jax.jit(f)
    jgrad = jax.jit(jax.value_and_grad(f, argnums=tuple(range(len(xs)))))
    res = {  # first_call_s includes the jit compile
        "jax_logp": timed(lambda: jax.block_until_ready(jlogp(*xs)), args.budget),
        "jax_logp_grad": timed(lambda: jax.block_until_ready(jgrad(*xs)), args.budget),
    }
    value = float(jlogp(*xs))
    if jax.default_backend() == "cpu":
        import pytensor

        # What PyMC's NUTS calls once per leapfrog step: logp and gradient together.
        logp_pt = pm_model.compile_logp()
        logp_grad_pt = pm_model.logp_dlogp_function(ravel_inputs=True)
        logp_grad_pt.set_extra_values({})
        q = DictToArrayBijection.map(
            {v.name: point[v.name] for v in pm_model.continuous_value_vars}
        )
        res["pytensor_logp"] = timed(lambda: logp_pt(point), args.budget)
        res["pytensor_logp_grad"] = timed(lambda: logp_grad_pt(q), args.budget)
        res["pytensor_mode"] = str(pytensor.config.mode)
        value_pt = float(logp_grad_pt(q)[0])
    record = base | {
        "n_trials_requested": n,
        "n_obs": int(model.data.shape[0]),
        "points": 1,  # one parameter vector per call (no chain axis)
        "n_free": int(sum(np.size(point[k]) for k in names)),
        "logp_at_initial_point": value,
        "build_s": round(t_build, 2),
        "loglik_kind": model.loglik_kind,
        "loglik_backend": getattr(model.model_config, "backend", None),
        "timings": res,
        "networks": hssm.tracking.recorded_networks(),
    }
    if jax.default_backend() == "cpu":
        record["logp_at_initial_point_pytensor"] = value_pt
    record.pop("t_import", None)
    print(
        json.dumps(
            {
                "model": args.model,
                "n": n,
                "float": args.floatx,
                **{k: v["median_s"] for k, v in res.items() if isinstance(v, dict)},
            }
        ),
        flush=True,
    )
    write(
        record,
        args,
        f"logp1_{args.model}_{record['device']}_{args.floatx}_N{n or 'printed'}",
    )


# ---------------------------------------------------------------- main


def main():
    args = parse_args()
    # Must precede the first jax import: lets numpyro run CPU chains in parallel.
    # Left out for sequential chains, so an as-printed call sees one device, as a user's
    # would, and in logp mode, which has no chains.
    if args.mode == "fit" and args.chain_method != "sequential":
        os.environ.setdefault(
            "XLA_FLAGS", f"--xla_force_host_platform_device_count={args.chains}"
        )
    # Precision is set with hssm.set_floatX alone, as a user would. From HSSM 0.6.0 it
    # keeps float32 matmuls at full precision on NVIDIA GPUs and reaches PyMC's worker
    # processes.

    t_start = time.perf_counter()
    import arviz as az
    import jax

    import hssm

    t_import = round(time.perf_counter() - t_start, 2)
    hssm.set_floatX(args.floatx)
    compile_log = JaxCompileLog()
    jax_logger = logging.getLogger("jax")
    jax_logger.setLevel(logging.DEBUG)
    jax_logger.addHandler(compile_log)

    base = {
        "mode": args.mode,
        "model": args.model,
        "device": "gpu" if jax.default_backend() == "gpu" else "cpu",
        "floatx": args.floatx,
        "chains": args.chains if args.mode == "fit" else None,
        "label": args.label,
        "matmul_precision": jax.config.jax_default_matmul_precision,  # None: TF32 on GPUs
        "t_import": t_import,
        "hardware": hardware(jax),
        "versions": versions(),
        "argv": sys.argv,
    }
    if args.mode == "fit":
        fit(args, hssm, jax, az, compile_log, base)
    else:
        for n in args.n_trials or [None]:  # None: the printed data
            logp_point(args, hssm, jax, dict(base), n)


if __name__ == "__main__":
    main()
