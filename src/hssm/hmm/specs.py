"""Typed-union spec dataclasses for :class:`~hssm.hmm.config.RSSSMConfig`.

Each user-facing config field on ``RSSSMConfig`` (transition prior, initial
distribution, ordering, pooling) is a *typed union of small dataclasses*.  Each
union ships a few concrete cases and leaves room for the deferred
v2/v3 variants without ever changing the constructor signature (see the design
doc, §4.4 and §8).

These dataclasses are the **internal** representation.  Users may pass them
directly (advanced path) or use the HSSM-style prior dict / value shorthand on
the main constructor; :func:`resolve_transition_prior` and
:func:`resolve_initial_distribution` normalise the shorthand into these objects
(mirroring HSSM's ``UserParam -> Param`` pipeline).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, Literal, Union

import bambi as bmb
import numpy as np

from .utils import split_prior

_logger = logging.getLogger("hssm")

# ---------------------------------------------------------------------------
# Transition-matrix prior
# ---------------------------------------------------------------------------


@dataclass
class StickyDirichlet:
    """Sticky-diagonal Dirichlet prior on each row of ``P``.

    The concentration matrix has ``diag`` on the diagonal and ``offdiag``
    everywhere else, encoding the belief that regimes persist (switches are
    rare).  This is the v1 default.
    """

    diag: float = 20.0
    offdiag: float = 2.0

    def concentration(self, K: int) -> np.ndarray:
        """Return the ``(K, K)`` Dirichlet concentration matrix."""
        # A Dirichlet requires strictly positive concentrations; caught here
        # because `RSSSMConfig.validate` calls this eagerly.
        if self.diag <= 0 or self.offdiag <= 0:
            raise ValueError(
                f"transition_prior concentrations must be > 0, got "
                f"diag={self.diag}, offdiag={self.offdiag}."
            )
        alpha = np.full((K, K), float(self.offdiag))
        np.fill_diagonal(alpha, float(self.diag))
        return alpha


@dataclass
class DirichletConcentration:
    """Explicit Dirichlet concentration for the transition matrix.

    ``alpha`` may be a full ``(K, K)`` matrix (one concentration vector per
    row), a single ``(K,)`` vector (shared across rows), or a scalar
    (broadcast to every entry).
    """

    alpha: Any

    def concentration(self, K: int) -> np.ndarray:
        """Return the ``(K, K)`` Dirichlet concentration matrix."""
        alpha = np.asarray(self.alpha, dtype=float)
        if np.any(alpha <= 0):
            raise ValueError(
                f"transition_prior alpha must be > 0 everywhere, got {alpha.tolist()}."
            )
        if alpha.ndim == 0:
            return np.full((K, K), float(alpha))
        if alpha.ndim == 1:
            if alpha.shape[0] != K:
                raise ValueError(
                    f"transition_prior alpha vector has length {alpha.shape[0]}, "
                    f"expected K={K}."
                )
            return np.tile(alpha, (K, 1))
        if alpha.shape != (K, K):
            raise ValueError(
                f"transition_prior alpha matrix has shape {alpha.shape}, "
                f"expected ({K}, {K})."
            )
        return alpha


@dataclass
class LogisticNormalTransitions:
    """A transition matrix per participant, logistic-normal across participants.

    Each row of participant ``n``'s matrix is the softmax of switch logits
    taken against the stay entry (math doc §3.3)::

        P[n, j, :] = softmax(l[n, j, :]),  l[n, j, j] = 0,
        l[n, j, k] = switch_logit_mu[j, k'] + switch_logit_sigma[j] * eps[n, j, k']

    for ``k != j``, where ``k'`` indexes the ``K - 1`` off-diagonal entries of
    row ``j`` in column order and ``eps`` is standard normal (non-centred).  At
    K = 2, ``logit P[n, k, k] = -l[n, k, 1 - k]`` is participant ``n``'s
    persistence in regime ``k``, with an expected dwell time of
    ``1 / (1 - P[n, k, k])`` trials.

    The default priors are ``switch_logit_mu ~ Normal(-2.303, 1)``, centred at
    ``log(2 / 20)`` so that at zero spread the matrix is the mean of the
    default :class:`StickyDirichlet` for any K, and ``switch_logit_sigma ~
    HalfNormal(1)``, which leaves room for stay probabilities that differ
    widely between participants (math doc §9).  ``priors`` replaces them by
    node name, as in :class:`PartialPooling`.  The posterior holds each
    participant's ``P``, shape ``(N, K, K)``.  The spread starts at 0.1.  It
    was validated with ``v``, ``a``, ``z`` and ``t`` all partially pooled, and
    ``RSSSM`` warns when a free one of them is not.

    ``centered=True`` samples the switch logits themselves,
    ``l[n, j, k'] ~ Normal(switch_logit_mu[j, k'], switch_logit_sigma[j])``
    (free variable ``switch_logit``), instead of the standard-normal offsets
    (free variable ``switch_logit_offset``).  The model is the same; only the
    geometry the sampler sees changes.  The centred form suits switch logits
    that each participant's data pin down well relative to the spread, the
    non-centred form (the default) logits the data say little about (math
    doc §6).
    """

    priors: dict[str, Any] = field(default_factory=dict)
    centered: bool = False

    #: The population nodes, whose priors ``priors`` can set.
    NODES: ClassVar[tuple[str, ...]] = ("switch_logit_mu", "switch_logit_sigma")

    def __post_init__(self) -> None:
        """Check that ``priors`` names population nodes only."""
        unknown = sorted(set(self.priors) - set(self.NODES))
        if unknown:
            raise ValueError(
                f"LogisticNormalTransitions.priors sets {unknown}; its population "
                f"nodes are {list(self.NODES)}."
            )


# CovariateDrivenTransition is the documented v2 hook; not shipped in v1.
TransitionPriorSpec = Union[
    StickyDirichlet, DirichletConcentration, LogisticNormalTransitions
]


# ---------------------------------------------------------------------------
# Initial-state distribution
# ---------------------------------------------------------------------------


@dataclass
class UniformInitialDistribution:
    """Fixed uniform initial-state distribution ``pi0 = 1/K`` (v1 default)."""

    def pi0_value(self, K: int) -> np.ndarray:
        """Return the fixed ``(K,)`` initial distribution."""
        return np.full(K, 1.0 / K)


@dataclass
class FixedInitialDistribution:
    """Fixed (non-estimable) initial-state distribution from a user vector."""

    pi0: Any

    def pi0_value(self, K: int) -> np.ndarray:
        """Return the fixed ``(K,)`` initial distribution."""
        pi0 = np.asarray(self.pi0, dtype=float)
        if pi0.shape != (K,):
            raise ValueError(
                f"initial_distribution pi0 has shape {pi0.shape}, expected ({K},)."
            )
        # Summing to 1 is not enough: `[1.5, -0.5]` does, and a negative entry
        # makes `log(pi0)` (and hence the whole marginal) NaN at build time.
        if np.any(pi0 < 0):
            raise ValueError(
                f"initial_distribution pi0 must be non-negative, got {pi0.tolist()}."
            )
        if not np.isclose(pi0.sum(), 1.0):
            raise ValueError(
                f"initial_distribution pi0 must sum to 1, got {pi0.sum()}."
            )
        return pi0


@dataclass
class DirichletInitialDistribution:
    """Estimable (global) initial-state distribution ``pi0 ~ Dirichlet(alpha)``.

    ``pi0`` is informed only by each participant's first trial, so it is weakly
    identified at small ``N`` (it recovers the empirical first-state frequency).
    It is global across participants in v1.
    """

    alpha: Any = None

    def concentration(self, K: int) -> np.ndarray:
        """Return the ``(K,)`` Dirichlet concentration vector."""
        if self.alpha is None:
            return np.ones(K)
        alpha = np.asarray(self.alpha, dtype=float)
        if np.any(alpha <= 0):
            raise ValueError(
                f"initial_distribution alpha must be > 0 everywhere, "
                f"got {alpha.tolist()}."
            )
        if alpha.ndim == 0:
            return np.full(K, float(alpha))
        if alpha.shape != (K,):
            raise ValueError(
                f"initial_distribution alpha has shape {alpha.shape}, expected ({K},)."
            )
        return alpha


@dataclass
class StationaryInitialDistribution:
    """Initial-state distribution set to the stationary distribution of ``P``.

    ``pi0`` solves ``pi0 P = pi0``: the long-run share of trials in each
    regime.  It adds no parameters.  The model's ``P`` is global, so every
    participant starts from the same ``pi0``, exposed as the deterministic
    ``pi0``.  The post-hoc methods (``compute_log_likelihood``,
    ``infer_regimes``) also take a posterior ``P`` of shape ``(chain, draw,
    N, K, K)``, and then give each participant the ``pi0`` of their own ``P``.

    This assumes each participant's session starts in equilibrium, i.e. that
    the regime chain has already run long enough to forget where it started.
    A warm-up phase breaks that assumption: if early trials favour one regime
    (say, everyone starts attentive), the first trial's regime is not drawn
    from the stationary distribution.  A fixed vector that favours that
    regime, or an estimable Dirichlet ``pi0``, describes such a start.
    """


InitialDistributionSpec = Union[
    UniformInitialDistribution,
    FixedInitialDistribution,
    DirichletInitialDistribution,
    StationaryInitialDistribution,
]

# The string shorthands `initial_distribution` accepts, and the spec each
# names; `None` also means "uniform".
_INITIAL_DISTRIBUTION_SHORTHANDS: dict[str, type] = {
    "uniform": UniformInitialDistribution,
    "stationary": StationaryInitialDistribution,
}
_INITIAL_DISTRIBUTION_SPECS = (
    UniformInitialDistribution,
    FixedInitialDistribution,
    DirichletInitialDistribution,
    StationaryInitialDistribution,
)


def _initial_distribution_options() -> str:
    """List what ``initial_distribution`` accepts, for error messages."""
    names = ", ".join(repr(name) for name in _INITIAL_DISTRIBUTION_SHORTHANDS)
    specs = ", ".join(f"{cls.__name__}(...)" for cls in _INITIAL_DISTRIBUTION_SPECS)
    return (
        f"use one of {names} (None means 'uniform'), a fixed length-K vector, a "
        "Dirichlet prior dict such as {'name': 'Dirichlet', 'alpha': 1.0}, or a "
        f"spec: {specs}"
    )


# ---------------------------------------------------------------------------
# Label-switching / ordering
# ---------------------------------------------------------------------------


@dataclass
class AutoOrdering:
    """Automatically pick an anchor switching parameter and order it (default).

    The anchor's length-K prior is declared with PyMC's ``ordered`` transform,
    making permuted-label modes unreachable (ascending: regime 0 is the
    lowest-anchor-value regime).
    """


@dataclass
class OrderByParam:
    """Order on a user-chosen anchor parameter and direction."""

    name: str
    direction: Literal["asc", "desc"] = "asc"


@dataclass
class NoOrdering:
    """Escape hatch: no ordering transform (posteriors may be multi-modal)."""


OrderingSpec = Union[AutoOrdering, OrderByParam, NoOrdering]


# ---------------------------------------------------------------------------
# Pooling across participants
# ---------------------------------------------------------------------------


@dataclass
class FullPooling:
    """Global SSM parameters shared across participants (v1 default)."""


@dataclass
class NoPooling:
    """Independent per-participant SSM parameters (``pooling="none"``).

    ``P`` and ``pi0`` remain global.  :class:`PartialPooling` pools named
    parameters across participants instead.
    """


#: How a pooled increment (v's gap between consecutive regimes, a's shift
#: between regimes) is distributed across participants.  v's gaps are always
#: positive; a's shift is signed under ``"truncated"``, the default.
GapDistribution = Literal["truncated", "lognormal", "halfnormal", "softplus"]
_GAP_DISTRIBUTIONS: tuple[str, ...] = (
    "truncated",
    "lognormal",
    "halfnormal",
    "softplus",
)


@dataclass
class PartialPooling:
    """Hierarchical (partial) pooling of the named SSM parameters.

    Each pooled parameter gets one value per participant, drawn from a
    population distribution whose mean and spread are fitted in the same model
    (non-centred, on the parameter's link scale: identity for ``v``, log for
    ``a`` and ``t``, logit for ``z``).  Parameters not named here stay global,
    as under full pooling.  See the design doc §11 and the math doc §3.2.

    Parameters
    ----------
    params
        The pooled parameters, e.g. ``("v", "a", "z", "t")``.  It must be
        given: naming them keeps a call's meaning as more parameters become
        poolable.  Poolable: ``v``, ``a``, ``z``, ``t``.
    gap
        Distribution of each participant's increments: v's gap between
        consecutive regimes, which keeps each participant's ``v`` ordered by
        construction, and a's shift between regimes when ``a`` switches.
        ``"truncated"`` (the default) draws v's gaps from ``N(v_gap_mu,
        v_gap_sigma)`` truncated at zero, through its quantile function, and
        a signed shift ``a_shift_mu + a_shift_sigma * eps`` for ``a``.  A
        participant's regimes may then coincide, in the limit of a very
        negative offset, while a's shift and the transition matrix's rows
        stay attached to the ordered regimes.  The alternatives draw both
        increments from one positive distribution, a's shift with the fixed
        sign ``shift_direction``: ``"lognormal"`` (``exp(mu + sigma * eps)``),
        ``"halfnormal"`` (``sigma * |eps|``, mass near zero) or
        ``"softplus"`` (``softplus(mu + sigma * eps)``).  The math doc §9
        records the recovery checks behind the default.
    shift_direction
        When ``a`` both switches and is pooled (K = 2), the sign of
        ``log a(n, 1) - log a(n, 0)`` for every participant: ``"asc"`` for
        ``a`` larger in regime 1, ``"desc"`` for ``a`` larger in regime 0.
        It is fixed, not estimated, so that it cannot bring back the swapped
        labelling: a participant whose true shift has the other sign gets a
        shift near zero (or, if their regimes are hard to tell apart, may be
        fitted with the regimes swapped).  Under ``gap="truncated"`` the
        shift is signed and this is only the sign convention of
        ``a_shift_mu``.
    priors
        Optional priors for the population nodes, keyed by node name (e.g.
        ``{"v_sigma": {"name": "HalfNormal", "sigma": 0.5}}``), as prior dicts
        or ``bmb.Prior``.  The defaults are those of the math doc §3.2.

    Notes
    -----
    The population nodes are ``<name>_mu`` and ``<name>_sigma`` for each
    pooled parameter, ``v_gap_mu`` and ``v_gap_sigma`` for v's gaps and
    ``a_shift_mu`` and ``a_shift_sigma`` for a's shift (the half-normal
    increments have a ``_sigma`` node only).  Each participant's values are
    the deterministics ``v`` ``(N, K)``, ``a`` ``(N,)`` or ``(N, 2)``, ``z``
    ``(N,)`` and ``t`` ``(N,)``, and ``v_regime_mean`` ``(K,)`` holds the
    population mean of ``v`` in each regime.  Every spread starts at 0.1, and
    a partially pooled model samples with nutpie by default.
    """

    params: tuple[str, ...]
    gap: GapDistribution = "truncated"
    shift_direction: Literal["asc", "desc"] = "asc"
    priors: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalise ``params`` to a tuple and check the options."""
        if isinstance(self.params, str):
            self.params = (self.params,)
        self.params = tuple(self.params)
        if not self.params:
            raise ValueError("PartialPooling needs at least one parameter to pool.")
        if len(set(self.params)) != len(self.params):
            raise ValueError(f"PartialPooling.params repeats a name: {self.params}.")
        if self.gap not in _GAP_DISTRIBUTIONS:
            raise ValueError(
                f"Unknown gap distribution {self.gap!r}; use one of "
                f"{list(_GAP_DISTRIBUTIONS)}."
            )
        if self.shift_direction not in ("asc", "desc"):
            raise ValueError(
                f"shift_direction must be 'asc' or 'desc', got "
                f"{self.shift_direction!r}."
            )
        self.priors = dict(self.priors or {})


PoolingSpec = Union[FullPooling, NoPooling, PartialPooling]


# ---------------------------------------------------------------------------
# Resolvers: HSSM-style shorthand -> internal spec dataclasses
# ---------------------------------------------------------------------------


def _prior_dict_alpha(spec: dict[str, Any] | bmb.Prior) -> Any:
    """Extract the Dirichlet ``alpha`` from a prior dict / ``bmb.Prior``."""
    name, args = split_prior(spec)
    if name is not None and name != "Dirichlet":
        raise ValueError(
            f"Only the 'Dirichlet' distribution is supported for simplex/matrix "
            f"priors on P / pi0, got {name!r}."
        )
    if "alpha" not in args:
        raise ValueError("Dirichlet prior spec must provide an 'alpha' concentration.")
    return args["alpha"]


def resolve_transition_prior(
    spec: TransitionPriorSpec | dict[str, Any] | bmb.Prior | None,
) -> TransitionPriorSpec:
    """Normalise a user transition-prior input into a spec dataclass.

    Accepts ``None`` (sticky-diagonal default), a ``StickyDirichlet`` /
    ``DirichletConcentration`` / ``LogisticNormalTransitions`` instance, a
    sticky-shorthand dict
    (``{"sticky_diag": ..., "sticky_offdiag": ...}``), or an HSSM-style
    ``{"name": "Dirichlet", "alpha": ...}`` prior dict / ``bmb.Prior``.
    """
    if spec is None:
        return StickyDirichlet()
    if isinstance(spec, (StickyDirichlet, DirichletConcentration)):
        return spec
    if isinstance(spec, LogisticNormalTransitions):
        return spec
    if isinstance(spec, bmb.Prior):
        return DirichletConcentration(alpha=_prior_dict_alpha(spec))
    if isinstance(spec, dict):
        if "sticky_diag" in spec or "sticky_offdiag" in spec:
            return StickyDirichlet(
                diag=spec.get("sticky_diag", 20.0),
                offdiag=spec.get("sticky_offdiag", 2.0),
            )
        return DirichletConcentration(alpha=_prior_dict_alpha(spec))
    raise TypeError(
        f"Unsupported transition_prior input of type {type(spec)!r}. Provide a "
        "spec dataclass, a sticky-shorthand dict, or a Dirichlet prior dict."
    )


def resolve_initial_distribution(
    spec: InitialDistributionSpec | dict[str, Any] | bmb.Prior | str | Any | None,
) -> InitialDistributionSpec:
    """Normalise a user initial-distribution input into a spec dataclass.

    Accepts ``None`` / ``"uniform"`` (uniform default), ``"stationary"`` (the
    stationary distribution of ``P``), a spec dataclass, an HSSM-style
    ``{"name": "Dirichlet", "alpha": ...}`` dict / ``bmb.Prior`` (estimable),
    or a fixed vector (list / ``np.ndarray``).  Any other string raises
    ``ValueError``.
    """
    if spec is None:
        return UniformInitialDistribution()
    if isinstance(spec, str):
        if spec in _INITIAL_DISTRIBUTION_SHORTHANDS:
            return _INITIAL_DISTRIBUTION_SHORTHANDS[spec]()
        raise ValueError(
            f"Unknown initial_distribution {spec!r}; {_initial_distribution_options()}."
        )
    if isinstance(spec, _INITIAL_DISTRIBUTION_SPECS):
        return spec
    if isinstance(spec, type) and issubclass(spec, _INITIAL_DISTRIBUTION_SPECS):
        raise TypeError(
            f"initial_distribution got the class {spec.__name__}; pass an "
            f"instance, e.g. {spec.__name__}()."
        )
    if isinstance(spec, (bmb.Prior, dict)):
        name = spec.name if isinstance(spec, bmb.Prior) else spec.get("name")
        if isinstance(name, str) and name.lower() in _INITIAL_DISTRIBUTION_SHORTHANDS:
            raise ValueError(
                f"initial_distribution {name!r} is not a prior; pass the string "
                f"{name.lower()!r} instead of a prior dict."
            )
        return DirichletInitialDistribution(alpha=_prior_dict_alpha(spec))
    if isinstance(spec, (list, tuple, np.ndarray)):
        return FixedInitialDistribution(pi0=spec)
    raise TypeError(
        f"Unsupported initial_distribution input of type {type(spec)!r}; "
        f"{_initial_distribution_options()}."
    )


def resolve_ordering(
    spec: OrderingSpec | str | dict[str, Any] | None,
) -> OrderingSpec:
    """Normalise a user ordering input into a spec dataclass."""
    if spec is None:
        return AutoOrdering()
    if isinstance(spec, (AutoOrdering, OrderByParam, NoOrdering)):
        return spec
    if isinstance(spec, str):
        if spec == "auto":
            return AutoOrdering()
        if spec == "none":
            return NoOrdering()
        return OrderByParam(name=spec)
    if isinstance(spec, dict):
        # Validate the keys up front: `OrderByParam(**spec)` would surface an
        # unexpected key as a raw TypeError from the constructor.
        allowed = {f.name for f in fields(OrderByParam)}
        unknown = sorted(set(spec) - allowed)
        if unknown:
            raise ValueError(
                f"Unknown ordering key(s) {unknown}; valid keys are {sorted(allowed)}."
            )
        if "name" not in spec:
            raise ValueError("An ordering dict must include the 'name' key.")
        return OrderByParam(**spec)
    raise TypeError(f"Unsupported ordering input of type {type(spec)!r}.")


def resolve_pooling(spec: PoolingSpec | str | None) -> PoolingSpec:
    """Normalise a user pooling input into a spec dataclass.

    ``None`` / ``"full"`` give :class:`FullPooling`, ``"none"`` gives
    :class:`NoPooling`.  Partial pooling has no string shorthand: it names the
    parameters it pools, ``PartialPooling(params=("v", ...))``.
    """
    if spec is None:
        return FullPooling()
    if isinstance(spec, (FullPooling, NoPooling, PartialPooling)):
        return spec
    if isinstance(spec, str):
        if spec in ("full", "none"):
            return FullPooling() if spec == "full" else NoPooling()
        if spec == "partial":
            raise ValueError(
                "Partial pooling names the parameters it pools: pass "
                'pooling=PartialPooling(params=("v", ...)) instead of "partial".'
            )
        raise ValueError(
            f"Unknown pooling option {spec!r}; use 'full', 'none' or "
            "PartialPooling(params=(...))."
        )
    raise TypeError(f"Unsupported pooling input of type {type(spec)!r}.")
