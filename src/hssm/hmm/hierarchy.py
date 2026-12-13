"""Partial pooling: population nodes and per-participant parameter values.

Under :class:`~hssm.hmm.specs.PartialPooling` each pooled SSM parameter gets
one value per participant, drawn from a population distribution fitted in the
same model.  Every block is non-centred: a participant's value is a function of
the population nodes and a standard-normal offset (math doc §3.2).

- ``v`` (the ordering anchor) is ordered per participant by construction:
  ``v(n, 0) = v_mu + v_sigma * eps`` and each later regime adds a positive gap
  (subtracts it, for a descending order) drawn from the gap's own population.
  The default, ``gap="truncated"``, draws the gaps from ``N(v_gap_mu,
  v_gap_sigma)`` truncated at zero, through its quantile function: each
  offset maps one-to-one onto a positive gap, and a participant's regimes may
  coincide in the limit of a very negative offset (math doc §3.2 and §9).
- ``a`` the same in every regime: ``log a(n) = a_mu + a_sigma * eps``.
- ``a`` switching (K = 2): a baseline ``b(n)`` as above plus a centred shift,
  ``log a(n, k) = b(n) + c_k * s * d(n)`` with ``c = (-1/2, +1/2)`` and the
  direction ``s``.  Under ``gap="truncated"`` the shift ``d(n) = a_shift_mu +
  a_shift_sigma * eps`` is signed; under the positive gap distributions it is
  a positive magnitude from that distribution.
- ``z`` and ``t``, the same in every regime: ``logit z(n) = z_mu + z_sigma *
  eps`` and ``log t(n) = t_mu + t_sigma * eps``.

The per-participant values are exposed as ``pm.Deterministic`` nodes named
after the parameter (``v``, ``a``, ``z``, ``t``), so the posterior holds them
under the same names as under no pooling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import bambi as bmb
import numpy as np
import pymc as pm
import pytensor.tensor as pt

if TYPE_CHECKING:
    from .specs import GapDistribution, LogisticNormalTransitions, PartialPooling

#: Parameters that can be pooled, with their link's support.  A pooled
#: parameter's bounds must be exactly this support: the link maps the real
#: line onto it, so narrower bounds (e.g. a LAN's training range) would be
#: silently exceeded.
POOLABLE_SUPPORT: dict[str, tuple[float, float]] = {
    "v": (-np.inf, np.inf),
    "a": (0.0, np.inf),
    "z": (0.0, 1.0),
    "t": (0.0, np.inf),
}

#: Starting value of every spread between participants (the prototype's
#: lesson against a degenerate mode with a runaway spread; math doc §6).
INIT_SPREAD = 0.1

#: Starting value of each participant's ``t``, as under no pooling (HSSM's
#: ``INITVAL_SETTINGS``): below every response time, so no trial starts at the
#: log-density floor.
INIT_T = 0.025

_HALF_NORMAL_MEAN = float(np.sqrt(2.0 / np.pi))
# Gauss-Hermite rule for the population mean of a softplus-normal increment.
_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(40)


def _normal(mu: float, sigma: float) -> dict[str, Any]:
    return {"name": "Normal", "mu": mu, "sigma": sigma}


def _half_normal(sigma: float) -> dict[str, Any]:
    return {"name": "HalfNormal", "sigma": sigma}


# Default priors (math doc §3.2), on the link scale.  The population means of
# a, z and t are HSSM's HDDM group priors moment-matched onto the link scale:
# Gamma(mean 1.5, sd 0.75) for a, Beta(10, 10) for z and Gamma(mean 0.2,
# sd 0.2) for t.
_DEFAULT_PRIORS: dict[str, dict[str, Any]] = {
    "v_mu": _normal(0.0, 2.0),
    "v_sigma": _half_normal(0.4),
    "a_mu": _normal(0.294, 0.472),
    "a_sigma": _half_normal(0.3),
    "z_mu": _normal(0.0, 0.458),
    "z_sigma": _half_normal(0.5),
    "t_mu": _normal(-1.956, 0.833),
    "t_sigma": _half_normal(0.5),
}

# Priors of an increment's population, per distribution: v's gap
# (typically about 1.5) and a's shift on the log scale (typically about 0.3).
_INCREMENT_PRIORS: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
    # The default.  v's gap: N(mu, sigma) truncated at zero, with a positive
    # location whose prior is the log-normal gap's prior on the median gap.
    # a's shift: signed, mu + sigma * eps, with a mean of either sign.
    "truncated": {
        "v_gap": {
            "mu": {"name": "LogNormal", "mu": 0.0, "sigma": 1.0},
            "sigma": _half_normal(1.0),
        },
        "a_shift": {"mu": _normal(0.0, 0.5), "sigma": _half_normal(0.3)},
    },
    "lognormal": {
        "v_gap": {"mu": _normal(0.0, 1.0), "sigma": _half_normal(0.4)},
        "a_shift": {"mu": _normal(-1.5, 1.0), "sigma": _half_normal(0.5)},
    },
    # softplus(x) is about exp(x) for small x and about x for large x; the
    # location priors put the median increment where the log-normal's is.
    "softplus": {
        "v_gap": {"mu": _normal(0.541, 1.0), "sigma": _half_normal(0.6)},
        "a_shift": {"mu": _normal(-1.5, 1.0), "sigma": _half_normal(0.5)},
    },
    # A half-normal increment has a scale only: its mean is sigma * sqrt(2/pi).
    "halfnormal": {
        "v_gap": {"sigma": _half_normal(2.0)},
        "a_shift": {"sigma": _half_normal(0.5)},
    },
}


def increment_node_names(prefix: str, gap: GapDistribution) -> list[str]:
    """Return the population nodes of increment ``prefix``."""
    return [f"{prefix}_{part}" for part in _INCREMENT_PRIORS[gap][prefix]]


def population_node_names(
    pooled: tuple[str, ...], switching: list[str], gap: GapDistribution
) -> list[str]:
    """Return the names of the population nodes a pooling spec creates.

    These are the nodes ``PartialPooling.priors`` may set.
    """
    names: list[str] = []
    for name in pooled:
        names += [f"{name}_mu", f"{name}_sigma"]
        if name == "v":
            names += increment_node_names("v_gap", gap)
        if name == "a" and "a" in switching:
            names += increment_node_names("a_shift", gap)
    return names


def _population_node(node: str, prior, shape=None, initval=None):
    """Create a population node from a prior dict or ``bmb.Prior``."""
    if isinstance(prior, bmb.Prior):
        if prior.dist is not None:
            raise NotImplementedError(
                f"The prior for {node!r} has bounds or a custom `dist`, which "
                "RSSSM does not support."
            )
        dist_name, args = prior.name, dict(prior.args)
    else:
        args = dict(prior)
        dist_name = args.pop("name")
    extra: dict[str, Any] = {}
    if shape is not None:
        extra["shape"] = shape
    if initval is not None:
        extra["initval"] = initval
    return getattr(pm, dist_name)(node, **args, **extra)


def softplus_normal_mean(mu, sigma):
    """Return ``E[softplus(mu + sigma * eps)]`` for ``eps ~ N(0, 1)``.

    By Gauss-Hermite quadrature (40 nodes), on tensors or arrays.
    """
    x = mu + np.sqrt(2.0) * sigma * _GH_NODES
    return pt.sum(_GH_WEIGHTS * pt.softplus(x), axis=-1) / np.sqrt(np.pi)


def truncated_normal_mean(mu, sigma):
    """Return the mean of ``N(mu, sigma)`` truncated to positive values.

    ``mu + sigma * phi(mu / sigma) / Phi(mu / sigma)``, on tensors or arrays.
    """
    ratio = mu / sigma
    return mu + sigma * pt.exp(-0.5 * ratio**2) / (
        np.sqrt(2.0 * np.pi) * 0.5 * pt.erfc(-ratio / np.sqrt(2.0))
    )


def truncated_normal_from_offset(mu, sigma, eps):
    """Map a standard-normal offset onto ``N(mu, sigma)`` truncated at zero.

    The truncated normal's quantile function at ``Phi(eps)``, written with
    the upper tail ``Phi(-eps)`` so that it stays accurate for large offsets:
    ``mu - sigma * Phi^-1(Phi(mu / sigma) * Phi(-eps))``.  It increases with
    ``eps``, tends to zero as ``eps`` tends to minus infinity and to
    ``mu + sigma * eps`` as ``mu / sigma`` grows.  On tensors.
    """
    r2 = np.sqrt(2.0)
    tail = 0.5 * pt.erfc(-mu / (sigma * r2)) * pt.erfc(eps / r2)  # 2 Phi(m) Phi(-eps)
    return mu + sigma * r2 * pt.erfcinv(tail)


@dataclass
class PooledBuilder:
    """Create the population nodes and person-level values of pooled parameters.

    Parameters
    ----------
    spec
        The partial-pooling spec.
    n_participants, K
        The panel's number of participants and of regimes.
    switching
        The switching parameters.
    direction
        The anchor's order, ``"asc"`` or ``"desc"``.
    """

    spec: PartialPooling
    n_participants: int
    K: int
    switching: list[str]
    direction: str = "asc"
    #: Names of the free variables whose starting value nutpie should jitter:
    #: the offsets, the population mean of v and of v's gap (math doc §3.2).
    jitter_names: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    def _prior(self, node: str, default: dict[str, Any]) -> dict[str, Any] | bmb.Prior:
        return self.spec.priors.get(node, default)

    def _node(self, node: str, default: dict[str, Any], shape=None, initval=None):
        """Create a population node from its (possibly user-set) prior."""
        return _population_node(node, self._prior(node, default), shape, initval)

    def _spread(self, node: str, default: dict[str, Any], shape=None):
        init = INIT_SPREAD if shape is None else np.full(shape, INIT_SPREAD)
        return self._node(node, default, shape=shape, initval=init)

    def _offset(self, node: str, shape, half: bool = False):
        self.jitter_names.append(node)
        if half:
            return pm.HalfNormal(node, sigma=1.0, shape=shape)
        return pm.Normal(node, mu=0.0, sigma=1.0, shape=shape)

    def _increment(self, prefix: str, offset_shape, pop_shape=None, jitter_mu=False):
        """Return an increment per participant and its population mean.

        The increment is positive, except a's shift under ``gap="truncated"``,
        which is signed.
        """
        gap = self.spec.gap
        priors = _INCREMENT_PRIORS[gap][prefix]
        if gap == "halfnormal":
            sigma = self._spread(f"{prefix}_sigma", priors["sigma"], pop_shape)
            eps = self._offset(f"{prefix}_offset", offset_shape, half=True)
            return sigma * eps, sigma * _HALF_NORMAL_MEAN
        mu = self._node(f"{prefix}_mu", priors["mu"], shape=pop_shape)
        if jitter_mu:
            self.jitter_names.append(f"{prefix}_mu")
        sigma = self._spread(f"{prefix}_sigma", priors["sigma"], pop_shape)
        eps = self._offset(f"{prefix}_offset", offset_shape)
        x = mu + sigma * eps
        if gap == "truncated":
            # v's gap through the truncated normal's quantile function: one
            # offset per gap and one gap per offset.  A signed gap let a
            # participant's v swap order while a and P kept theirs, and a
            # folded gap |x| let a participant sit in a mirror image x < 0
            # that pulled the population mean and spread (math doc §9).
            # Coinciding regimes are the limit of a very negative offset.
            # a's shift stays signed.
            if prefix == "v_gap":
                return (
                    truncated_normal_from_offset(mu, sigma, eps),
                    truncated_normal_mean(mu, sigma),
                )
            return x, mu
        if gap == "lognormal":
            return pt.exp(x), pt.exp(mu + 0.5 * sigma**2)
        # softplus-normal: the mean has no closed form.
        mean = softplus_normal_mean(pt.shape_padright(mu), pt.shape_padright(sigma))
        return pt.softplus(x), mean

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def make(self, name: str) -> tuple[pt.TensorVariable, bool]:
        """Create pooled parameter ``name``; return (value, has_regime)."""
        if name == "v":
            return self._make_v(), True
        if name == "a":
            if "a" in self.switching:
                return self._make_switching_a(), True
            return self._make_shared("a", pt.exp), False
        if name in ("z", "t") and name in self.switching:
            raise NotImplementedError(
                f"{name!r} is pooled the same in every regime only; drop it from "
                "switching_params."
            )
        if name == "z":
            return self._make_shared("z", pt.sigmoid), False
        if name == "t":
            return self._make_shared("t", pt.exp, init_mu=float(np.log(INIT_T))), False
        raise NotImplementedError(f"{name!r} cannot be pooled.")

    def _make_v(self) -> pt.TensorVariable:
        """Return v (N, K), each participant ordered by construction."""
        N, K = self.n_participants, self.K
        mu = self._node("v_mu", _DEFAULT_PRIORS["v_mu"])
        self.jitter_names.append("v_mu")
        sigma = self._spread("v_sigma", _DEFAULT_PRIORS["v_sigma"])
        eps = self._offset("v_offset", (N,))
        base = mu + sigma * eps  # (N,)
        gaps, gap_means = self._increment(
            "v_gap", (N, K - 1), pop_shape=(K - 1,), jitter_mu=True
        )
        sign = 1.0 if self.direction == "asc" else -1.0
        steps = pt.concatenate([base[:, None], sign * gaps], axis=1)  # (N, K)
        v = pm.Deterministic("v", pt.cumsum(steps, axis=1))
        # Per-regime population means: v_mu, then the gaps' population means
        # added (subtracted, descending) in turn.
        mean_steps = pt.concatenate([pt.atleast_1d(mu), sign * gap_means])
        pm.Deterministic("v_regime_mean", pt.cumsum(mean_steps))
        return v

    def _make_shared(self, name: str, inverse_link, init_mu: float | None = None):
        """Return a parameter the same in every regime, one value per participant."""
        N = self.n_participants
        mu = self._node(f"{name}_mu", _DEFAULT_PRIORS[f"{name}_mu"], initval=init_mu)
        sigma = self._spread(f"{name}_sigma", _DEFAULT_PRIORS[f"{name}_sigma"])
        eps = self._offset(f"{name}_offset", (N,))
        return pm.Deterministic(name, inverse_link(mu + sigma * eps))

    def _make_switching_a(self) -> pt.TensorVariable:
        """Return a (N, 2): a baseline plus a centred shift.

        The shift is signed under ``gap="truncated"`` and has the fixed sign
        ``shift_direction`` under the positive gap distributions.
        """
        N, K = self.n_participants, self.K
        if K != 2:
            raise NotImplementedError(
                "Switching `a` under partial pooling is implemented for K = 2 "
                f"only, got K = {K}: how a baseline plus a shift generalises "
                "beyond two regimes is open."
            )
        mu = self._node("a_mu", _DEFAULT_PRIORS["a_mu"])
        sigma = self._spread("a_sigma", _DEFAULT_PRIORS["a_sigma"])
        eps = self._offset("a_offset", (N,))
        b = mu + sigma * eps  # (N,) log baseline
        d, _ = self._increment("a_shift", (N,))  # (N,) shift magnitude
        s = 1.0 if self.spec.shift_direction == "asc" else -1.0
        c = np.array([-0.5, 0.5])
        log_a = b[:, None] + s * d[:, None] * c[None, :]
        return pm.Deterministic("a", pt.exp(log_a))


# ---------------------------------------------------------------------------
# A transition matrix per participant (math doc §3.3)
# ---------------------------------------------------------------------------

#: Default priors of the switch logits: centred at log(2 / 20), where the
#: softmax gives the mean of the default sticky Dirichlet(20, 2) for any K.
#: The spread's HalfNormal(1) replaced HalfNormal(0.5), which pulled the
#: participants' stay probabilities together too much (math doc §9).
_SWITCH_LOGIT_PRIORS: dict[str, dict[str, Any]] = {
    "switch_logit_mu": _normal(-2.303, 1.0),
    "switch_logit_sigma": _half_normal(1.0),
}


def person_log_transition_matrix(
    spec: LogisticNormalTransitions, n_participants: int, K: int
) -> tuple[pt.TensorVariable, list[str]]:
    """Create each participant's log transition matrix, ``(N, K, K)``.

    Row ``j`` of participant ``n``'s matrix is the softmax of switch logits
    against the stay entry: ``l[n, j, j] = 0`` and, for ``k != j``,
    ``l[n, j, k] = switch_logit_mu[j, k'] + switch_logit_sigma[j] *
    eps[n, j, k']`` (non-centred), or with ``spec.centered`` ``l[n, j, k] ~
    Normal(switch_logit_mu[j, k'], switch_logit_sigma[j])`` sampled directly.
    Each participant's ``P`` is exposed as the deterministic ``P``.

    Returns
    -------
    The log transition matrices and the names of the free variables nutpie
    should jitter (the offsets, or the centred logits).
    """
    N = n_participants
    mu = _population_node(
        "switch_logit_mu",
        spec.priors.get("switch_logit_mu", _SWITCH_LOGIT_PRIORS["switch_logit_mu"]),
        shape=(K, K - 1),
    )
    sigma = _population_node(
        "switch_logit_sigma",
        spec.priors.get(
            "switch_logit_sigma", _SWITCH_LOGIT_PRIORS["switch_logit_sigma"]
        ),
        shape=(K,),
        initval=np.full(K, INIT_SPREAD),
    )
    if spec.centered:
        jitter = "switch_logit"
        switch = pm.Normal(
            jitter, mu=mu[None, :, :], sigma=sigma[None, :, None], shape=(N, K, K - 1)
        )
    else:
        jitter = "switch_logit_offset"
        eps = pm.Normal(jitter, mu=0.0, sigma=1.0, shape=(N, K, K - 1))
        switch = mu[None, :, :] + sigma[None, :, None] * eps  # (N, K, K - 1)
    zero = pt.zeros_like(switch[:, 0, :1])  # (N, 1)
    rows = [
        pt.concatenate([switch[:, j, :j], zero, switch[:, j, j:]], axis=-1)
        for j in range(K)
    ]
    logits = pt.stack(rows, axis=1)  # (N, K, K), 0 on the diagonal
    log_P = logits - pt.logsumexp(logits, axis=-1, keepdims=True)
    pm.Deterministic("P", pt.exp(log_P))
    return log_P, [jitter]
