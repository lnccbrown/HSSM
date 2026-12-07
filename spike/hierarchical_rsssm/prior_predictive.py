"""Prior predictive check for the spike's candidate default priors.

For each prior set in common.PRIORS: draw S population draws, then N people per
draw, a regime path from each person's P(n), and T DDM trials each with ssms.
Report what the priors imply for data: RT quantiles, slow and fast trials, the
share of upper responses, v gaps, a ratios across regimes and dwell times.
Also the transition prior's implied stay probabilities for several spreads tau.

    uv run python spike/hierarchical_rsssm/prior_predictive.py
"""

from __future__ import annotations

import common as C
import numpy as np
from scipy.special import expit
from ssms.basic_simulators.simulator import simulator

S, N, T = 150, 5, 100


def draw(prior: dict, rng):
    """One population draw -> per-person parameters."""

    def nrm(spec, size=None):
        return rng.normal(spec[0], spec[1], size)

    mu_v0, sd_v0 = nrm(prior["mu_v0"]), C._spread_draw(prior["sd_v0"], rng)
    mu_g, sd_g = nrm(prior["mu_g"]), C._spread_draw(prior["sd_g"], rng)
    v0 = mu_v0 + sd_v0 * rng.standard_normal(N)
    gap = np.exp(mu_g + sd_g * rng.standard_normal(N))
    mu_b, sd_b = nrm(prior["mu_a"]), C._spread_draw(prior["sd_a"], rng)
    mu_d, sd_d = nrm(prior["mu_d"]), C._spread_draw(prior["sd_d"], rng)
    b = mu_b + sd_b * rng.standard_normal(N)
    d = mu_d + sd_d * rng.standard_normal(N)
    a = np.exp(np.stack([b - d / 2, b + d / 2], 1))
    z = expit(
        nrm(prior["mu_z"]) + C._spread_draw(prior["sd_z"], rng) * rng.standard_normal(N)
    )
    t = np.exp(
        nrm(prior["mu_t"]) + C._spread_draw(prior["sd_t"], rng) * rng.standard_normal(N)
    )
    m = nrm(prior["stay"], 2)
    tau = np.abs(rng.normal(0, prior["tau"], 2))
    p_stay = expit(m[None, :] + tau[None, :] * rng.standard_normal((N, 2)))
    return np.stack([v0, v0 + gap], 1), gap, a, z, t, p_stay


def summarise(name: str, prior: dict, seed: int = 0) -> dict:
    """Simulate from one prior set and summarise."""
    rng = np.random.default_rng(seed)
    rts, chs, gaps, aratio, stays, tt = [], [], [], [], [], []
    for _ in range(S):
        v, gap, a, z, t, p_stay = draw(prior, rng)
        for n in range(N):
            s = np.empty(T, int)
            s[0] = rng.integers(2)
            for i in range(1, T):
                stay = p_stay[n, s[i - 1]]
                s[i] = s[i - 1] if rng.random() < stay else 1 - s[i - 1]
            # Keep a inside ssms' simulator range; extreme draws count as "slow".
            theta = np.column_stack(
                [
                    np.clip(v[n, s], -10, 10),
                    np.clip(a[n, s], 0.05, 10),
                    np.full(T, z[n]),
                    np.full(T, t[n]),
                ]
            )
            out = simulator(
                theta=theta,
                model="ddm",
                n_samples=1,
                max_t=20,
                random_state=int(rng.integers(2**31 - 1)),
            )
            rts.append(np.asarray(out["rts"]).reshape(-1))
            chs.append(np.asarray(out["choices"]).reshape(-1))
        gaps.append(gap)
        aratio.append(a[:, 1] / a[:, 0])
        stays.append(p_stay.ravel())
        tt.append(t)
    rt = np.concatenate(rts)
    ch = np.concatenate(chs)
    rt_ok = rt[rt > 0]
    gap_a, ar_a, stay_a, t_a = (np.concatenate(x) for x in (gaps, aratio, stays, tt))
    q = np.quantile(rt_ok, [0.05, 0.25, 0.5, 0.75, 0.95])
    res = {
        "prior": name,
        "rt_quantiles_05_25_50_75_95": np.round(q, 3).tolist(),
        "frac_rt_gt_5s": float((rt_ok > 5).mean()),
        "frac_rt_gt_10s": float((rt_ok > 10).mean()),
        "frac_rt_lt_0.15s": float((rt_ok < 0.15).mean()),
        "frac_upper": float((ch > 0).mean()),
        "t_quantiles_05_50_95": np.round(
            np.quantile(t_a, [0.05, 0.5, 0.95]), 3
        ).tolist(),
        "v_gap_quantiles_05_50_95": np.round(
            np.quantile(gap_a, [0.05, 0.5, 0.95]), 3
        ).tolist(),
        "frac_v_gap_lt_0.3": float((gap_a < 0.3).mean()),
        "a_ratio_quantiles_05_50_95": np.round(
            np.quantile(ar_a, [0.05, 0.5, 0.95]), 3
        ).tolist(),
        "stay_quantiles_05_50_95": np.round(
            np.quantile(stay_a, [0.05, 0.5, 0.95]), 3
        ).tolist(),
        "mean_stay": float(stay_a.mean()),
    }
    return res


def stay_prior_table(eta: float = C.ETA_STICKY, sd_m: float = 1.0) -> list[dict]:
    """Implied person-level P(stay) for several logit spreads tau (K = 2)."""
    rng = np.random.default_rng(1)
    rows = []
    for tau_scale in (0.25, 0.5, 1.0):
        m = rng.normal(eta, sd_m, 200_000)
        tau = np.abs(rng.normal(0, tau_scale, 200_000))
        p = expit(m + tau * rng.standard_normal(200_000))
        rows.append(
            {
                "tau_prior": f"HalfNormal({tau_scale})",
                "mean_stay": round(float(p.mean()), 3),
                "median_stay": round(float(np.median(p)), 3),
                "q05_q95": np.round(np.quantile(p, [0.05, 0.95]), 3).tolist(),
                "mean_dwell_at_median": round(float(1 / (1 - np.median(p))), 1),
            }
        )
    # Fixed m = eta, the plan's statement: mean stay 0.909 at tau 0, 0.877 at tau 1.
    for tau_fixed in (0.0, 0.5, 1.0):
        pf = expit(eta + tau_fixed * rng.standard_normal(400_000))
        rows.append(
            {"fixed_m_eta_tau": tau_fixed, "mean_stay": round(float(pf.mean()), 3)}
        )
    return rows


if __name__ == "__main__":
    sets = [summarise(nm, pr) for nm, pr in C.PRIORS.items()]
    stay_rows = stay_prior_table()
    for r in [*sets, *stay_rows]:
        print(r)
    out = {"settings": {"S": S, "N": N, "T": T}, "sets": sets, "stay_prior": stay_rows}
    C.save_json(out, C.RESULTS / "prior_predictive.json")
