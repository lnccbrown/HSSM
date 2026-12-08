"""Throwaway spike: hierarchical RSSSM with v and a switching (issue #957).

Not part of the package and never imported by it. Shared pieces of the spike:

- ``simulate``: a seeded target population (N people, T trials, K = 2 regimes)
  with per-person v (ordered through a log-gap), a (baseline plus shift), z, t
  and a per-person transition matrix P(n); optionally HSSM-style lapses.
- ``build_model``: the target model and its variants as a ``pm.Model``. The
  emission is HSSM's own analytical DDM (``logp_ddm``, with its soft floor at
  ``rt < t``) and the likelihood is HSSM's scaled forward recursion, extended to
  a per-person ``log_P`` of shape (N, K, K).
- ``save_json``; the gate numbers and recovery live in ``diagnostics.py``.

Regime 0 is the low-drift regime and regime 1 the high-drift one, for every
person, by construction.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from scipy.special import expit

from hssm.likelihoods.analytical import logp_ddm

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
N_DEFAULT, T_DEFAULT, K = 20, 300, 2
LAPSE_UPPER = 20.0  # HSSM's default lapse: rt ~ Uniform(0, 20), log l(rt) only
ETA_STICKY = float(np.log(20.0 / 2.0))  # stay logit matching 0.6.0's sticky prior


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
@dataclass
class Population:
    """True population values. Link scales: v identity, a log, z logit, t log."""

    mu_v0: float = 0.5
    sd_v0: float = 0.3
    mu_g: float = float(np.log(1.5))  # log of the median v gap
    sd_g: float = 0.3
    small_gap: float = 0.3  # gap given to the small-gap people
    n_small_gap: int = 4
    mu_b: float = float(np.log(1.4))  # baseline log a
    sd_b: float = 0.15
    mu_d: float = 0.3  # shift of log a, regime 1 minus regime 0
    sd_d: float = 0.15
    mu_z: float = 0.1
    sd_z: float = 0.2
    mu_t: float = float(np.log(0.3))
    sd_t: float = 0.2
    stay_mean: tuple[float, float] = (2.2, 2.9)  # logit P(stay) per regime
    stay_sd: tuple[float, float] = (0.5, 0.5)
    p_outlier: float = 0.0
    extra: dict = field(default_factory=dict)


def simulate(seed: int, N: int = N_DEFAULT, T: int = T_DEFAULT, pop=None):
    """Draw one data set; return (rt, response, truth dict)."""
    from ssms.basic_simulators.simulator import simulator

    pop = pop or Population()
    rng = np.random.default_rng(seed)
    v0 = pop.mu_v0 + pop.sd_v0 * rng.standard_normal(N)
    gap = np.exp(pop.mu_g + pop.sd_g * rng.standard_normal(N))
    small = rng.choice(N, size=pop.n_small_gap, replace=False)
    gap[small] = pop.small_gap
    v = np.stack([v0, v0 + gap], axis=1)
    b = pop.mu_b + pop.sd_b * rng.standard_normal(N)
    d = pop.mu_d + pop.sd_d * rng.standard_normal(N)
    a = np.exp(np.stack([b - d / 2, b + d / 2], axis=1))
    z = expit(pop.mu_z + pop.sd_z * rng.standard_normal(N))
    t = np.exp(pop.mu_t + pop.sd_t * rng.standard_normal(N))
    stay = np.asarray(pop.stay_mean) + np.asarray(pop.stay_sd) * rng.standard_normal(
        (N, K)
    )
    p_stay = expit(stay)

    rt = np.empty((N, T))
    resp = np.empty((N, T))
    states = np.empty((N, T), dtype=int)
    lapse_mask = np.zeros((N, T), dtype=bool)
    for n in range(N):
        P = np.array(
            [[p_stay[n, 0], 1 - p_stay[n, 0]], [1 - p_stay[n, 1], p_stay[n, 1]]]
        )
        s = np.empty(T, dtype=int)
        s[0] = rng.integers(K)
        for i in range(1, T):
            s[i] = rng.choice(K, p=P[s[i - 1]])
        states[n] = s
        theta = np.column_stack([v[n, s], a[n, s], np.full(T, z[n]), np.full(T, t[n])])
        out = simulator(
            theta=theta,
            model="ddm",
            n_samples=1,
            random_state=int(rng.integers(2**31 - 1)),
        )
        rt[n] = np.asarray(out["rts"]).reshape(-1)
        resp[n] = np.asarray(out["choices"]).reshape(-1)
        if pop.p_outlier > 0:
            lap = rng.random(T) < pop.p_outlier
            rt[n, lap] = rng.uniform(0.0, LAPSE_UPPER, lap.sum())
            resp[n, lap] = rng.choice([-1.0, 1.0], lap.sum())
            lapse_mask[n] = lap

    truth = {
        "population": asdict(pop),
        "small_gap_people": sorted(int(i) for i in small),
        "v": v.tolist(),
        "a": a.tolist(),
        "b": b.tolist(),
        "d": d.tolist(),
        "z": z.tolist(),
        "t": t.tolist(),
        "p_stay": p_stay.tolist(),
        "states": states.tolist(),
        "lapses": lapse_mask.tolist(),
        "min_rt": rt.min(axis=1).tolist(),
    }
    return rt, resp, truth


# --------------------------------------------------------------------------- #
# Priors (the spike's candidates; see prior_predictive.py)
# --------------------------------------------------------------------------- #
# HDDM's group priors (hssm/prior.py HDDM_MU / HDDM_SIGMA) moment-matched onto
# HSSM's link scales: Gamma(mean 1.5, sd 0.75) for a -> lognormal (0.294, 0.472);
# Beta(10, 10) for z -> logit-normal (0, 0.458); Gamma(0.2, 0.2) for t ->
# lognormal (-1.956, 0.833). Spreads: HDDM's natural-scale spreads divided by the
# link's slope at the mean, as HalfNormal scales on the link scale.
PRIORS: dict[str, dict[str, Any]] = {
    "hddm_mm": {
        "mu_v0": (0.0, 2.0),
        "sd_v0": 0.4,
        "mu_g": (0.0, 1.0),
        "sd_g": 0.4,
        "mu_a": (0.294, 0.472),
        "sd_a": 0.3,
        "mu_d": (0.0, 0.5),
        "sd_d": 0.3,
        "mu_z": (0.0, 0.458),
        "sd_z": 0.5,
        "mu_t": (-1.956, 0.833),
        "sd_t": 0.5,
        "stay": (ETA_STICKY, 1.0),
        "tau": 0.5,
    },
    # HSSM's link-scale defaults for a group intercept under log / logit links
    # (hssm/prior.py: Normal(0, 0.25) mean, Weibull(1.5, 0.3) spread), for a and
    # z only; v, t and P as above.
    "hssm_link": {
        "mu_v0": (0.0, 2.0),
        "sd_v0": 0.4,
        "mu_g": (0.0, 1.0),
        "sd_g": 0.4,
        "mu_a": (0.0, 0.25),
        "sd_a": ("weibull", 1.5, 0.3),
        "mu_d": (0.0, 0.5),
        "sd_d": 0.3,
        "mu_z": (0.0, 0.25),
        "sd_z": ("weibull", 1.5, 0.3),
        "mu_t": (-1.956, 0.833),
        "sd_t": 0.5,
        "stay": (ETA_STICKY, 1.0),
        "tau": 0.5,
    },
}


def _spread(name, spec):
    if isinstance(spec, tuple) and spec[0] == "weibull":
        return pm.Weibull(name, alpha=spec[1], beta=spec[2])
    return pm.HalfNormal(name, sigma=spec)


def _spread_draw(spec, rng, size=None):
    if isinstance(spec, tuple) and spec[0] == "weibull":
        return spec[2] * rng.weibull(spec[1], size)
    return np.abs(rng.normal(0, spec, size))


# --------------------------------------------------------------------------- #
# Likelihood pieces
# --------------------------------------------------------------------------- #
def forward_per_person(log_e, log_P, log_pi0):
    """Scaled forward recursion as in hssm/hmm/likelihoods/forward.py.

    ``log_e`` (N, T, K); ``log_P`` (N, K, K) or (1, K, K); ``log_pi0`` (K,).
    Returns the (N,) per-person log marginals.
    """
    la0 = log_pi0[None, :] + log_e[:, 0, :]
    c0 = pt.logsumexp(la0, axis=1)
    init = la0 - c0[:, None]

    def step(le_t, la_prev, lP):
        trans = pt.logsumexp(la_prev[:, :, None] + lP, axis=1)
        la = trans + le_t
        c = pt.logsumexp(la, axis=1)
        return la - c[:, None], c

    seq = log_e[:, 1:, :].dimshuffle(1, 0, 2)
    _, cs = pytensor.scan(
        fn=step,
        sequences=[seq],
        outputs_info=[init, None],
        non_sequences=[log_P],
        return_updates=False,
    )
    return c0 + pt.sum(cs, axis=0)


@dataclass
class Variant:
    """Model variant. ``pooling`` 'partial' or 'none' (0.6.0-style no pooling)."""

    pooling: str = "partial"
    # a_form: 'shift_pooled' | 'shift_global' | 'shift_positive' | 'independent'
    a_form: str = "shift_pooled"
    P_form: str = "person"  # 'person' (logistic-normal) | 'global' (sticky Dirichlet)
    lapse: bool = False
    priors: str = "hddm_mm"

    def tag(self) -> str:
        """Short name used in result file names."""
        if self.pooling == "none":
            base = "nopool"
        else:
            base = f"{self.a_form}-P{self.P_form}"
        return base + ("-lapse" if self.lapse else "")


def build_model(rt, resp, var: Variant):
    """Build the pm.Model for one variant on (N, T) arrays of rt and response."""
    N, T = rt.shape
    pr = PRIORS[var.priors]
    data_flat = np.stack([rt.ravel(), resp.ravel()], axis=1).astype("float64")

    def rep(x):  # (N,) per person -> (N*T,) per row, participant-major
        return pt.repeat(x, T)

    coords = {"person": np.arange(N), "regime": np.arange(K)}
    with pm.Model(coords=coords) as model:
        if var.pooling == "partial":
            # ---- v: each person ordered by construction (log-gap) ----
            mu_v0 = pm.Normal("mu_v0", *pr["mu_v0"])
            sd_v0 = _spread("sd_v0", pr["sd_v0"])
            mu_g = pm.Normal("mu_g", *pr["mu_g"])
            sd_g = _spread("sd_g", pr["sd_g"])
            e_v0 = pm.Normal("e_v0", 0, 1, dims="person")
            e_g = pm.Normal("e_g", 0, 1, dims="person")
            v0 = mu_v0 + sd_v0 * e_v0
            v1 = v0 + pt.exp(mu_g + sd_g * e_g)
            # ---- a ----
            if var.a_form in ("shift_pooled", "shift_global", "shift_positive"):
                mu_b = pm.Normal("mu_b", *pr["mu_a"])
                sd_b = _spread("sd_b", pr["sd_a"])
                e_b = pm.Normal("e_b", 0, 1, dims="person")
                b = mu_b + sd_b * e_b
                if var.a_form == "shift_pooled":
                    mu_d = pm.Normal("mu_d", *pr["mu_d"])
                    sd_d = _spread("sd_d", pr["sd_d"])
                    e_d = pm.Normal("e_d", 0, 1, dims="person")
                    d = mu_d + sd_d * e_d
                elif var.a_form == "shift_positive":
                    # Same-sign shifts: log-normal magnitudes, pooled. A swapped
                    # labelling would need d < 0, which this prior rules out.
                    mu_ld = pm.Normal("mu_ld", -1.5, 1.0)
                    sd_ld = _spread("sd_ld", 0.5)
                    e_d = pm.Normal("e_d", 0, 1, dims="person")
                    d = pt.exp(mu_ld + sd_ld * e_d)
                else:
                    d = pm.Normal("d_global", *pr["mu_d"])
                log_a = pt.stack([b - d / 2, b + d / 2], axis=1)
            elif var.a_form == "independent":
                mu_a = pm.Normal("mu_a", *pr["mu_a"], dims="regime")
                sd_a = pm.HalfNormal("sd_a", 0.3, dims="regime")
                e_a = pm.Normal("e_a", 0, 1, dims=("person", "regime"))
                log_a = mu_a[None, :] + sd_a[None, :] * e_a
            else:
                raise ValueError(var.a_form)
            # ---- z, t ----
            mu_z = pm.Normal("mu_z", *pr["mu_z"])
            sd_z = _spread("sd_z", pr["sd_z"])
            e_z = pm.Normal("e_z", 0, 1, dims="person")
            logit_z = mu_z + sd_z * e_z
            mu_t = pm.Normal("mu_t", *pr["mu_t"])
            sd_t = _spread("sd_t", pr["sd_t"])
            e_t = pm.Normal("e_t", 0, 1, dims="person")
            log_t = mu_t + sd_t * e_t
        elif var.pooling == "none":
            # 0.6.0's no pooling: each person gets the same fixed prior, v
            # ordered per person, P global. Priors = the partial model's
            # population-mean priors widened by its spread priors' scale.
            v0 = pm.Normal("v0_np", *pr["mu_v0"], dims="person")
            lg = pm.Normal("loggap_np", *pr["mu_g"], dims="person")
            v1 = v0 + pt.exp(lg)
            log_a = pm.Normal("log_a_np", pr["mu_a"][0], 0.6, dims=("person", "regime"))
            logit_z = pm.Normal("logit_z_np", pr["mu_z"][0], 0.6, dims="person")
            log_t = pm.Normal("log_t_np", *pr["mu_t"], dims="person")
        else:
            raise ValueError(var.pooling)

        v = pm.Deterministic("v", pt.stack([v0, v1], axis=1), dims=("person", "regime"))
        a = pm.Deterministic("a", pt.exp(log_a), dims=("person", "regime"))
        z = pm.Deterministic("z", pt.sigmoid(logit_z), dims="person")
        t = pm.Deterministic("t", pt.exp(log_t), dims="person")

        # ---- transitions ----
        if var.P_form == "person" and var.pooling == "partial":
            m_stay = pm.Normal("m_stay", *pr["stay"], dims="regime")
            tau = pm.HalfNormal("tau", pr["tau"], dims="regime")
            e_P = pm.Normal("e_P", 0, 1, dims=("person", "regime"))
            s = m_stay[None, :] + tau[None, :] * e_P  # (N, K) logit P(stay)
            pm.Deterministic("p_stay", pt.sigmoid(s), dims=("person", "regime"))
            ls, lw = -pt.softplus(-s), -pt.softplus(s)  # log sigmoid(+-s)
            log_P = pt.stack(
                [
                    pt.stack([ls[:, 0], lw[:, 0]], axis=1),
                    pt.stack([lw[:, 1], ls[:, 1]], axis=1),
                ],
                axis=1,
            )  # (N, K, K), rows sum to 1
        else:
            alpha = np.full((K, K), 2.0) + np.eye(K) * 18.0  # 0.6.0 StickyDirichlet
            P = pm.Dirichlet("P", a=alpha, shape=(K, K))
            pm.Deterministic(
                "p_stay",
                pt.broadcast_to(pt.diagonal(P)[None, :], (N, K)),
                dims=("person", "regime"),
            )
            log_P = pt.log(P)[None, :, :]
        log_pi0 = pt.as_tensor_variable(np.log(np.full(K, 1.0 / K)))

        # ---- emission (HSSM's analytical DDM, soft floor at rt < t) ----
        comps = []
        if var.lapse:
            p_out = pm.Beta("p_outlier", 1.0, 15.0)
        for k in range(K):
            lp = logp_ddm(data_flat, rep(v[:, k]), rep(a[:, k]), rep(z), rep(t))
            if var.lapse:
                lp = pt.logaddexp(
                    pt.log1p(-p_out) + lp, pt.log(p_out) - np.log(LAPSE_UPPER)
                )
            comps.append(lp)
        log_e = pt.stack(comps, axis=1).reshape((N, T, K))
        ll_n = forward_per_person(log_e, log_P, log_pi0)
        pm.Potential("hmm_loglik", pt.sum(ll_n))
    return model


def initial_points(model, N: int):
    """Small starting spreads (the prototype's lesson) and t starting at 0.025."""
    init: dict[str, Any] = {}
    names = {rv.name for rv in model.free_RVs}
    for nm in ("sd_v0", "sd_g", "sd_b", "sd_d", "sd_ld", "sd_z", "sd_t"):
        if nm in names:
            init[nm] = 0.1
    if "sd_a" in names:
        init["sd_a"] = np.full(K, 0.1)
    if "tau" in names:
        init["tau"] = np.full(K, 0.1)
    if "mu_t" in names:
        init["mu_t"] = float(np.log(0.025))
    if "log_t_np" in names:
        init["log_t_np"] = np.full(N, np.log(0.025))
    if "p_outlier" in names:
        init["p_outlier"] = 0.05
    jitter = {
        rv
        for rv in model.free_RVs
        if rv.name.startswith("e_")
        or rv.name in ("mu_v0", "mu_g", "v0_np", "loggap_np")
    }
    return init, jitter


def save_json(obj, path: Path) -> None:
    """Write JSON with numpy values converted."""

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=1, default=conv) + "\n")
