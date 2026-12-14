"""Configuration class for regime-switching SSMs (:class:`RSSSM`).

``RSSSMConfig`` extends :class:`~hssm.config.BaseModelConfig` with the fields
that define the Markov-chain structure (``K``, ``switching_params``, the
transition prior, the initial distribution), the emission (``model`` /
``loglik_kind``), the label-switching ``ordering``, and the cross-participant
``pooling``.  See the design doc §5.1.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..config import BaseModelConfig
from .hierarchy import POOLABLE_SUPPORT, population_node_names
from .ordering import resolve_anchor
from .specs import (
    AutoOrdering,
    FullPooling,
    InitialDistributionSpec,
    LogisticNormalTransitions,
    NoOrdering,
    OrderingSpec,
    PartialPooling,
    PoolingSpec,
    TransitionPriorSpec,
    UniformInitialDistribution,
    resolve_initial_distribution,
    resolve_ordering,
    resolve_pooling,
    resolve_transition_prior,
)

if TYPE_CHECKING:
    from .._types import LoglikKind

_logger = logging.getLogger("hssm")


def _is_fixed_vector(spec: Any) -> bool:
    """Whether `spec` is a fixed per-regime vector (list/tuple or 1-D ndarray).

    A scalar (shared) and a 0-D ndarray are *not* per-regime — the single
    predicate keeps the `p_outlier` check, the length-K check, and the
    degeneracy check agreeing on what counts as per-regime.
    """
    return isinstance(spec, (list, tuple)) or (
        isinstance(spec, np.ndarray) and spec.ndim == 1
    )


@dataclass
class RSSSMConfig(BaseModelConfig):
    """Config for regime-switching sequential sampling models.

    Parameters
    ----------
    K
        Number of hidden regimes (``>= 2``).
    switching_params
        SSM parameters that are *inferred per regime* (each becomes a length-K
        vector).  Parameters not listed here are shared (scalar) unless a
        per-regime fixed value is supplied via ``param_specs``.
    model
        The SSM identifier (e.g. ``"ddm"``) or a pre-built ``BaseModelConfig``.
        Required: the emission is always resolved from the registry entry named
        by this identifier.
    transition_prior
        The (resolved) transition-matrix prior spec.
    initial_distribution
        The (resolved) initial-state distribution spec.  Defaults to uniform.
        ``StationaryInitialDistribution`` sets ``pi0`` to the stationary
        distribution of ``P``, which assumes each session starts in
        equilibrium (see its docstring).
    ordering
        The (resolved) label-switching spec.  Defaults to ``AutoOrdering``.
    pooling
        The (resolved) cross-participant pooling spec.  Defaults to
        ``FullPooling``.
    param_specs
        Per-parameter user inputs implementing the three-mode rule: a scalar
        means *shared*, a length-K list means *fixed per regime*, a prior dict
        / ``bmb.Prior`` means *inferred* with that prior.  Parameters absent
        here fall back to the SSM model's default / a bounds-based prior.
    """

    # --- Markov chain structure ---
    K: int = field(default=2, kw_only=True)
    switching_params: list[str] = field(default_factory=list, kw_only=True)
    transition_prior: TransitionPriorSpec | None = field(default=None, kw_only=True)
    initial_distribution: InitialDistributionSpec = field(
        default_factory=UniformInitialDistribution, kw_only=True
    )

    # --- Emission ---
    model: str | BaseModelConfig | None = field(default=None, kw_only=True)
    # loglik_kind / backend are inherited from BaseModelConfig.

    # --- Label-switching ---
    ordering: OrderingSpec = field(default_factory=AutoOrdering, kw_only=True)

    # --- Pooling across participants ---
    pooling: PoolingSpec = field(default_factory=FullPooling, kw_only=True)

    # --- Per-parameter input specs (three-mode rule) ---
    param_specs: dict[str, Any] = field(default_factory=dict, kw_only=True)

    @classmethod
    def from_defaults(  # noqa: D102
        cls, model_name: str, loglik_kind: "LoglikKind" | None
    ) -> "RSSSMConfig":
        raise NotImplementedError(
            "RSSSMConfig is constructed by RSSSM.__init__ or directly; it does "
            "not support from_defaults()."
        )

    def get_defaults(  # noqa: D102
        self, param: str
    ) -> tuple[None, tuple[float, float] | None]:
        return None, self.bounds.get(param)

    def validate(self) -> None:
        """Validate the regime-switching configuration."""
        if self.K < 2:
            raise ValueError(f"K must be >= 2, got K={self.K}.")
        # A hand-built config may hold shorthands such as "stationary", "none" or
        # a sticky dict.  They are resolved here, where both construction paths
        # meet, so that a bad value fails now, not once the data have been
        # checked and padded, and so that a string `pooling` is never mistaken
        # for full pooling by the `isinstance` dispatch in the model builder.
        self.initial_distribution = resolve_initial_distribution(
            self.initial_distribution
        )
        self.pooling = resolve_pooling(self.pooling)
        self.ordering = resolve_ordering(self.ordering)
        if self.transition_prior is not None:
            self.transition_prior = resolve_transition_prior(self.transition_prior)
        # The emission is always resolved from the SSM model, so it is required —
        # and it is checked first because `list_params` is derived from it.
        if self.model is None:
            raise ValueError(
                "`model` must be provided: the emission is resolved from the SSM "
                "identifier (a string such as 'ddm', or a `BaseModelConfig` "
                "naming a registered SSM)."
            )
        if self.list_params is None:
            raise ValueError(
                "list_params must be populated from the SSM model before validation."
            )
        unknown = [p for p in self.switching_params if p not in self.list_params]
        if unknown:
            raise ValueError(
                f"switching_params {unknown} are not parameters of model "
                f"{self.model!r} (list_params={self.list_params})."
            )
        # Per-regime `p_outlier` only (decision 10.1.9): a single lapse
        # probability shared across regimes double-models the lapse regime.  The
        # granular path enforces this in `RSSSM._resolve_p_outlier_spec`, which a
        # hand-built config bypasses — so it is re-checked here, where both
        # construction paths meet.  (No registered SSM carries `p_outlier` in its
        # own `list_params`, so its presence always means the RSSSM lapse.)
        if "p_outlier" in self.list_params:
            spec = self.param_specs.get("p_outlier")
            per_regime = "p_outlier" in self.switching_params or _is_fixed_vector(spec)
            if not per_regime:
                raise NotImplementedError(
                    "RSSSM rejects a global iid `p_outlier`: a single lapse "
                    "probability shared across regimes double-models the lapse "
                    "regime (decision 10.1.9). Pass `p_outlier` per regime — list "
                    "it in `switching_params` (inferred) or give a length-K "
                    "`param_specs` entry (fixed per regime)."
                )
        # The transition prior must be shape-consistent with K (eagerly, so a
        # mismatched concentration matrix is caught here, not at build time).
        if self.transition_prior is not None and not isinstance(
            self.transition_prior, LogisticNormalTransitions
        ):
            self.transition_prior.concentration(self.K)
        # Fixed-per-regime values supplied through param_specs must have length K.
        for name, spec in self.param_specs.items():
            if name not in self.list_params:
                raise ValueError(
                    f"param_specs key {name!r} is not a parameter of the SSM "
                    f"(list_params={self.list_params})."
                )
            if _is_fixed_vector(spec) and len(spec) != self.K:
                raise ValueError(
                    f"Fixed-per-regime value for {name!r} has length {len(spec)}, "
                    f"expected K={self.K}."
                )
        if isinstance(self.pooling, PartialPooling):
            self._validate_partial_pooling(self.pooling)
        # A model in which no parameter differs across regimes is degenerate: the
        # emission is identical in every regime, so the regimes are interchangeable
        # and the transition structure is unidentifiable.  This happens when there
        # are no switching_params and no fixed-per-regime vectors.  It is a valid
        # graph (and occasionally useful as a null model), so warn rather than raise.
        has_per_regime = bool(self.switching_params) or any(
            _is_fixed_vector(spec) for spec in self.param_specs.values()
        )
        if not has_per_regime:
            _logger.warning(
                "No parameter differs across regimes (switching_params is empty and "
                "no fixed-per-regime values were given): the %d regimes are "
                "interchangeable and the transition structure is unidentifiable. "
                "Add at least one parameter to switching_params or supply a "
                "length-K fixed value to make the regimes distinguishable.",
                self.K,
            )

    def _validate_partial_pooling(self, spec: PartialPooling) -> None:
        """Raise on what partial pooling does not support (design doc §11.2).

        Checked here, where both construction paths meet, so that an
        unsupported model fails before the data are checked and padded.
        """
        list_params = list(self.list_params or [])
        if self.loglik_kind != "analytical":
            raise NotImplementedError(
                "Partial pooling supports analytical likelihoods only, got "
                f"loglik_kind={self.loglik_kind!r}: approximate (LAN) emissions "
                "are untested under nutpie, its default sampler (math doc §6)."
            )
        for name in spec.params:
            if name == "p_outlier":
                raise NotImplementedError(
                    "`p_outlier` is never pooled across participants (math doc "
                    "§3.2); under partial pooling pass it as a fixed length-K "
                    "vector."
                )
            if name not in list_params:
                raise ValueError(
                    f"PartialPooling.params names {name!r}, which is not a "
                    f"parameter of model {self.model!r} (list_params={list_params})."
                )
            if name not in POOLABLE_SUPPORT:
                raise NotImplementedError(
                    f"{name!r} cannot be pooled yet; the poolable parameters are "
                    f"{list(POOLABLE_SUPPORT)}."
                )
            bounds = self.bounds.get(name)
            support = POOLABLE_SUPPORT[name]
            if bounds is None or tuple(float(b) for b in bounds) != support:
                raise NotImplementedError(
                    f"Pooling {name!r} needs its bounds to be {support}, which its "
                    f"link maps the real line onto; model {self.model!r} declares "
                    f"{bounds}."
                )
            value = self.param_specs.get(name)
            if _is_fixed_vector(value):
                raise NotImplementedError(
                    f"{name!r} is pooled across participants, so it cannot also be "
                    f"fixed per regime ({value!r}). Drop it from "
                    "PartialPooling.params to fix it."
                )
            if isinstance(value, (int, float, np.number)) and not isinstance(
                value, (bool, np.bool_)
            ):
                raise ValueError(
                    f"{name!r} is pooled across participants, so it cannot also be "
                    f"fixed ({value!r}). Drop it from PartialPooling.params to fix it."
                )
            if value is not None:
                raise NotImplementedError(
                    f"{name!r} is pooled across participants, so its prior is that "
                    "of its population nodes. Set them with "
                    f"PartialPooling(priors={{'{name}_mu': ..., '{name}_sigma': "
                    "...}) instead of a prior for the parameter itself."
                )
        if "p_outlier" in self.switching_params:
            raise NotImplementedError(
                "A switching (inferred) `p_outlier` is not supported under "
                "partial pooling; pass a fixed length-K vector instead."
            )
        if "a" in spec.params and "a" in self.switching_params and self.K != 2:
            raise NotImplementedError(
                "Switching `a` under partial pooling is implemented for K = 2 "
                f"only, got K = {self.K}: how a shift of the same sign for everyone "
                "generalises beyond two regimes is open."
            )
        for name in ("z", "t"):
            if name in spec.params and name in self.switching_params:
                raise NotImplementedError(
                    f"{name!r} is pooled the same in every regime only; drop it "
                    "from switching_params, or from PartialPooling.params to let "
                    "it switch with one value for everyone."
                )
        if isinstance(self.ordering, NoOrdering):
            raise NotImplementedError(
                "Partial pooling needs an ordering: each participant's `v` is "
                "ordered by construction, which keeps the regime labels the same "
                "for everyone. NoOrdering is not supported."
            )
        if "v" not in self.switching_params:
            raise NotImplementedError(
                "Partial pooling needs `v` in switching_params: it orders the "
                "regimes of every participant."
            )
        anchor = resolve_anchor(self.ordering, list(self.switching_params))
        if anchor is None or anchor.name != "v":
            raise NotImplementedError(
                "Partial pooling orders the regimes on `v`; an anchor other than "
                f"`v` ({anchor.name if anchor else None!r}) is not supported."
            )
        valid = population_node_names(
            spec.params, list(self.switching_params), spec.gap
        )
        unknown = sorted(set(spec.priors) - set(valid))
        if unknown:
            raise ValueError(
                f"PartialPooling.priors sets {unknown}, which this model does not "
                f"have; its population nodes are {valid}."
            )
