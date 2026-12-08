"""Gate numbers and recovery for the spike's fits (see the plan's Steps)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from common import Variant

GROUP_VARS = [
    "mu_v0", "sd_v0", "mu_g", "sd_g", "mu_b", "sd_b", "mu_d", "sd_d",
    "mu_ld", "sd_ld", "d_global",
    "mu_a", "sd_a", "mu_z", "sd_z", "mu_t", "sd_t", "m_stay", "tau", "P", "p_outlier",
]  # fmt: skip
PERSON_VARS = ["v", "a", "z", "t", "p_stay"]


def _posterior(idata):
    post = idata["posterior"] if "posterior" in idata.children else idata.posterior
    return post.to_dataset() if hasattr(post, "to_dataset") else post


def _diag_table(post, names):
    import arviz as az

    rows = []
    for nm in names:
        if nm not in post:
            continue
        s = az.summary(post[[nm]], kind="diagnostics")
        s = s.reset_index().rename(columns={"index": "param"})
        s["block"] = nm
        rows.append(s)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def gate_report(idata, truth, var: Variant) -> dict:
    """Compute the plan's gate numbers for one fit."""
    post = _posterior(idata)
    stats = idata["sample_stats"].to_dataset()
    div = int(np.asarray(stats["diverging"]).sum())
    depth = np.asarray(stats["depth"]) if "depth" in stats else None
    steps = np.asarray(stats["n_steps"]) if "n_steps" in stats else None

    g = _diag_table(post, GROUP_VARS)
    p = _diag_table(post, PERSON_VARS)
    # p_stay is a constant broadcast under a global P: judged at group level.
    if var.P_form == "global" or var.pooling == "none":
        p = p[p["block"] != "p_stay"]
    p_ess = p[["ess_bulk", "ess_tail"]].min(axis=1)

    out: dict[str, Any] = {
        "divergences": div,
        "mean_tree_depth": float(depth.mean()) if depth is not None else None,
        "mean_leapfrog_steps": float(steps.mean()) if steps is not None else None,
        "group": {
            "max_rhat": float(g["r_hat"].max()) if len(g) else None,
            "min_ess_bulk": float(g["ess_bulk"].min()) if len(g) else None,
            "min_ess_tail": float(g["ess_tail"].min()) if len(g) else None,
            "worst": g.sort_values("ess_bulk")
            .head(3)[["param", "ess_bulk", "ess_tail", "r_hat"]]
            .to_dict("records")
            if len(g)
            else [],
        },
        "person": {
            "min_ess": float(p_ess.min()),
            "max_rhat": float(p["r_hat"].max()),
            "frac_rhat_gt_1.02": float((p["r_hat"] > 1.02).mean()),
            "n_values": int(len(p)),
        },
    }
    out["label_flips_a"] = label_flips(post)
    gp = out["group"]
    pp = out["person"]
    out["pass"] = {
        "no_divergences": div == 0,
        "group_rhat<=1.01": bool(gp["max_rhat"] is not None and gp["max_rhat"] <= 1.01),
        "group_ess>=1000": bool(
            gp["min_ess_bulk"] is not None
            and gp["min_ess_bulk"] >= 1000
            and gp["min_ess_tail"] >= 1000
        ),
        "person_ess>=400": pp["min_ess"] >= 400,
        "person_rhat<=1.05": pp["max_rhat"] <= 1.05,
        "person_frac_rhat>1.02<=5%": pp["frac_rhat_gt_1.02"] <= 0.05,
        "no_label_flips_a": len(out["label_flips_a"]) == 0,
    }
    return out


def label_flips(post) -> list[int]:
    """People whose chains are confident about opposite signs of a1 - a0."""
    da = np.asarray(post["a"].sel(regime=1) - post["a"].sel(regime=0))  # (C, D, N)
    lo = np.quantile(da, 0.05, axis=1)
    hi = np.quantile(da, 0.95, axis=1)  # (C, N)
    pos = (lo > 0).sum(axis=0)
    neg = (hi < 0).sum(axis=0)
    return [int(n) for n in np.where((pos >= 1) & (neg >= 1))[0]]


def recovery_report(idata, truth) -> dict:
    """Per-block RMSE of posterior means and 90% coverage against the truth."""
    post = _posterior(idata)
    out: dict[str, Any] = {}
    tv = {
        "v": np.asarray(truth["v"]),
        "a": np.asarray(truth["a"]),
        "z": np.asarray(truth["z"]),
        "t": np.asarray(truth["t"]),
        "p_stay": np.asarray(truth["p_stay"]),
    }
    for nm, true in tv.items():
        x = np.asarray(post[nm])  # (C, D, ...)
        x = x.reshape((-1,) + x.shape[2:])
        mean = x.mean(axis=0)
        lo, hi = np.quantile(x, [0.05, 0.95], axis=0)
        cov = (true >= lo) & (true <= hi)
        rec: dict[str, Any] = {
            "rmse": float(np.sqrt(np.mean((mean - true) ** 2))),
            "coverage90": float(cov.mean()),
        }
        if true.ndim == 2:
            for k in range(true.shape[1]):
                rec[f"rmse_regime{k}"] = float(
                    np.sqrt(np.mean((mean[:, k] - true[:, k]) ** 2))
                )
        if nm == "v":
            small = truth["small_gap_people"]
            gap_t = true[:, 1] - true[:, 0]
            gap_m = (x[..., 1] - x[..., 0]).mean(axis=0)
            rec["gap_rmse_small_gap_people"] = float(
                np.sqrt(np.mean((gap_m[small] - gap_t[small]) ** 2))
            )
            rec["gap_post_mean_small_gap_people"] = [float(g) for g in gap_m[small]]
        out[nm] = rec
    return out


def group_recovery(idata, truth, var: Variant) -> dict:
    """Check each true population value against the 90% interval of its node."""
    post = _posterior(idata)
    pop = truth["population"]
    pairs = {
        "mu_v0": pop["mu_v0"], "sd_v0": pop["sd_v0"], "mu_g": pop["mu_g"],
        "sd_g": pop["sd_g"], "mu_b": pop["mu_b"], "sd_b": pop["sd_b"],
        "mu_d": pop["mu_d"], "sd_d": pop["sd_d"], "d_global": pop["mu_d"],
        "mu_z": pop["mu_z"], "sd_z": pop["sd_z"], "mu_t": pop["mu_t"],
        "sd_t": pop["sd_t"], "m_stay": pop["stay_mean"], "tau": pop["stay_sd"],
        "p_outlier": pop["p_outlier"],
    }  # fmt: skip
    out: dict[str, Any] = {}
    for nm, true in pairs.items():
        if nm not in post:
            continue
        x = np.asarray(post[nm])
        x = x.reshape((-1,) + x.shape[2:])
        lo, hi = np.quantile(x, [0.05, 0.95], axis=0)
        out[nm] = {
            "true": true,
            "mean": np.round(x.mean(axis=0), 4).tolist(),
            "q05": np.round(lo, 4).tolist(),
            "q95": np.round(hi, 4).tolist(),
            "covered": bool(
                np.all((np.asarray(true) >= lo) & (np.asarray(true) <= hi))
            ),
        }
    return out
