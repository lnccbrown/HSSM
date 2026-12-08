"""Fit one spike variant on one seed with nutpie and write its report.

Usage (from the HSSM checkout):

    uv run --with 'nutpie>=0.16.10,<1' python spike/hierarchical_rsssm/fit.py \
        --seed 1 [--variant target|nopool|indep_a|global_d|global_P] [--lapse] \
        [--draws 1000 --tune 1000 --chains 4] [--backend numba|jax]

Writes results/<tag>_seed<seed>.json (timings, gate numbers, recovery) and keeps
the posterior as results/<tag>_seed<seed>.nc locally (not committed).
"""

from __future__ import annotations

import argparse
import time

import common as C
import diagnostics as D
import numpy as np

VARIANTS = {
    "target": dict(pooling="partial", a_form="shift_pooled", P_form="person"),
    "nopool": dict(pooling="none", a_form="shift_pooled", P_form="global"),
    "indep_a": dict(pooling="partial", a_form="independent", P_form="person"),
    "global_d": dict(pooling="partial", a_form="shift_global", P_form="person"),
    "global_P": dict(pooling="partial", a_form="shift_pooled", P_form="global"),
    "pos_d": dict(pooling="partial", a_form="shift_positive", P_form="person"),
}


def main() -> None:
    """Simulate, fit, diagnose, save."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", default="target", choices=sorted(VARIANTS))
    ap.add_argument("--lapse", action="store_true")
    ap.add_argument("--p-outlier", type=float, default=0.05)
    ap.add_argument("--priors", default="hddm_mm")
    ap.add_argument("--N", type=int, default=C.N_DEFAULT)
    ap.add_argument("--T", type=int, default=C.T_DEFAULT)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--backend", default="numba", choices=["numba", "jax"])
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    import nutpie

    var = C.Variant(**VARIANTS[args.variant], lapse=args.lapse, priors=args.priors)
    pop = C.Population(p_outlier=args.p_outlier if args.lapse else 0.0)
    rt, resp, truth = C.simulate(args.seed, N=args.N, T=args.T, pop=pop)
    tag = f"{var.tag()}_seed{args.seed}{args.suffix}"
    C.RESULTS.mkdir(exist_ok=True)
    print(
        f"[{tag}] N={args.N} T={args.T} lapses={int(np.sum(truth['lapses']))}",
        flush=True,
    )

    model = C.build_model(rt, resp, var)
    init, jitter = C.initial_points(model, args.N)
    t0 = time.time()
    kw = {}
    if args.backend == "jax":
        kw = dict(backend="jax", gradient_backend="jax")
    compiled = nutpie.compile_pymc_model(
        model, initial_points=init, jitter_rvs=jitter, **kw
    )
    t_compile = time.time() - t0
    print(f"[{tag}] compiled in {t_compile:.0f}s", flush=True)
    t1 = time.time()
    idata = nutpie.sample(
        compiled,
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        cores=args.chains,
        seed=1000 + args.seed,
        progress_bar=False,
    )
    t_sample = time.time() - t1
    print(f"[{tag}] sampled in {t_sample / 60:.1f} min", flush=True)
    try:
        idata.to_netcdf(str(C.RESULTS / f"{tag}.nc"))
    except Exception as exc:  # noqa: BLE001 - throwaway
        print(f"[{tag}] could not save posterior: {exc}")

    report = {
        "tag": tag,
        "variant": args.variant,
        "settings": vars(args),
        "model": var.__dict__,
        "seconds_compile": round(t_compile, 1),
        "minutes_sample": round(t_sample / 60, 2),
        "truth_summary": {
            "small_gap_people": truth["small_gap_people"],
            "n_lapses": int(np.sum(truth["lapses"])),
            "n_trials_faster_than_t": int((rt < np.asarray(truth["t"])[:, None]).sum()),
        },
    }
    report["gates"] = D.gate_report(idata, truth, var)
    report["recovery"] = D.recovery_report(idata, truth)
    report["group_recovery"] = D.group_recovery(idata, truth, var)
    # Fitted t against each person's fastest RT: how close the soft floor sits.
    post = D._posterior(idata)
    t_post = np.asarray(post["t"]).reshape(-1, args.N)
    report["t_vs_min_rt"] = {
        "max_t_draw_minus_min_rt": float((t_post.max(axis=0) - rt.min(axis=1)).max()),
        "frac_draws_with_some_rt_below_t": float(
            (t_post > rt.min(axis=1)[None, :]).any(axis=1).mean()
        ),
    }
    C.save_json(report, C.RESULTS / f"{tag}.json")
    C.save_json(
        truth, C.RESULTS / f"truth_seed{args.seed}{'_lapse' if args.lapse else ''}.json"
    )
    g = report["gates"]
    print(
        f"[{tag}] div={g['divergences']} group max rhat={g['group']['max_rhat']:.3f} "
        f"min ess bulk={g['group']['min_ess_bulk']:.0f} person min ess="
        f"{g['person']['min_ess']:.0f} max rhat={g['person']['max_rhat']:.3f} "
        f"flips={g['label_flips_a']}",
        flush=True,
    )
    print({k: round(v["rmse"], 4) for k, v in report["recovery"].items()}, flush=True)


if __name__ == "__main__":
    main()
