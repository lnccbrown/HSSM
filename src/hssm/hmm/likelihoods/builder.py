"""Layer 3: compose the emission (L2) and forward recursion (L1).

``make_hmm_logp_op`` closes over the panel shape, ``K``, the switching-param
identity, and the resolved emission distribution.  It returns a *model-builder
closure* that, given the regime parameter tensors plus ``log_P`` / ``log_pi0``,
adds the joint-marginal ``pm.Potential`` to the active ``pm.Model`` — identical
for the analytical and (Phase 3) LAN emission backends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal

import pymc as pm
import pytensor.tensor as pt

from .emissions import per_regime_emission_logp
from .forward import forward_log_marginal

if TYPE_CHECKING:
    from collections.abc import Collection

    import numpy as np

#: How the SSM parameters vary across participants: all global (``"full"``),
#: all per participant (``"none"``), or per participant for the parameters in
#: ``person_params`` only (``"partial"``).
PoolingMode = Literal["full", "none", "partial"]


def make_hmm_logp_op(
    dist_class,
    data_padded: np.ndarray,
    mask: np.ndarray,
    K: int,
    n_participants: int,
    n_trials: int,
    regime_params: set[str],
    pooling: PoolingMode = "full",
    broadcast_params: bool = False,
    potential_name: str = "hmm_loglik",
    person_params: Collection[str] = (),
) -> Callable[..., pt.TensorVariable]:
    """Build the forward-marginal model-builder closure.

    Parameters
    ----------
    dist_class
        The per-regime emission distribution class (from L2).
    data_padded
        ``(N, T, n_cols)`` padded panel data.
    mask
        ``(N, T)`` emission mask (1.0 real, 0.0 padded).
    K, n_participants, n_trials
        Panel/regime dimensions.
    regime_params
        Names of parameters carrying a regime axis (switching + fixed-per-regime).
    pooling
        ``"full"`` (global params), ``"none"`` (per-participant params) or
        ``"partial"`` (per-participant for ``person_params``, global for the
        rest).
    broadcast_params
        When ``True`` (the LAN ``backend="jax"`` path), each per-regime parameter
        value is broadcast to a per-row ``(M,)`` vector so it lines up with the
        JAX ``vmap`` over data rows.
    potential_name
        Name of the ``pm.Potential`` added to the model.
    person_params
        Under ``pooling="partial"``, the parameters whose values carry a leading
        participant axis: ``(N, K)`` with a regime axis, ``(N,)`` without.

    Returns
    -------
    Callable
        ``builder(param_values, log_P, log_pi0)`` which adds the
        ``pm.Potential`` to the active model and returns its tensor.
        ``log_P`` is ``(K, K)``/``(1, K, K)`` (shared) or ``(N, K, K)`` (per
        participant), ``log_pi0`` is ``(K,)`` or ``(N, K)``; see
        :func:`~hssm.hmm.likelihoods.forward.forward_log_marginal`.
    """
    N, T = n_participants, n_trials
    n_cols = data_padded.shape[-1]
    n_rows = N * T
    data_flat_np = pm.pytensorf.floatX(data_padded.reshape(n_rows, n_cols))
    mask_np = pm.pytensorf.floatX(mask)

    def builder(
        param_values: dict[str, pt.TensorVariable],
        log_P: pt.TensorVariable,
        log_pi0: pt.TensorVariable,
    ) -> pt.TensorVariable:
        log_emission = build_log_emission(
            dist_class=dist_class,
            param_values=param_values,
            data_flat_np=data_flat_np,
            K=K,
            n_participants=N,
            n_trials=T,
            regime_params=regime_params,
            pooling=pooling,
            broadcast_params=broadcast_params,
            person_params=person_params,
        )
        mask_t = pt.as_tensor_variable(mask_np, name="hmm_mask")
        marginal = forward_log_marginal(log_emission, log_P, log_pi0, mask_t)
        return pm.Potential(potential_name, marginal)

    return builder


def build_log_emission(
    dist_class,
    param_values: dict[str, pt.TensorVariable],
    data_flat_np: np.ndarray,
    K: int,
    n_participants: int,
    n_trials: int,
    regime_params: set[str],
    pooling: PoolingMode = "full",
    broadcast_params: bool = False,
    person_params: Collection[str] = (),
) -> pt.TensorVariable:
    """Compose the ``(N, T, K)`` per-trial, per-regime emission log-density.

    Shared by the sampling-time builder (which feeds it into the forward
    recursion + ``pm.Potential``) and the post-hoc FFBS / per-trial-logp path
    (Section 5.5/5.6), which compiles it to a NumPy callable via
    ``pytensor.function``.  Both consume the *same* emission so the post-hoc
    regime reconstruction is exactly consistent with what NUTS was fit on.

    Parameters mirror :func:`make_hmm_logp_op`; ``param_values`` maps each SSM
    parameter name to its tensor (the model RV at sampling time, or a symbolic
    input when compiling the FFBS callable).
    """
    person = person_param_set(pooling, param_values, person_params)
    N, T = n_participants, n_trials
    n_rows = N * T
    # `floatX` (not a hard float32 cast): the hard cast truncated genuine
    # float64 RTs under the float64 default.  (The emission graph itself comes
    # out float64 either way — the analytical logp upcasts — so this is about
    # the data, not the emission dtype.)  The call is *not* redundant with the
    # one in `make_hmm_logp_op`: the post-hoc FFBS path (`ffbs.py`) calls this
    # function with a raw `model._data_padded.reshape(...)` that never passed
    # through `floatX`.
    data_flat = pt.as_tensor_variable(
        pm.pytensorf.floatX(data_flat_np), name="hmm_data"
    )

    regime_param_dicts: list[dict[str, pt.TensorVariable]] = []
    for k in range(K):
        params_k: dict[str, pt.TensorVariable] = {}
        for name, val in param_values.items():
            has_regime = name in regime_params
            if name not in person:
                # global: switching/fixed-per-regime (K,) -> scalar val[k];
                # shared: scalar broadcast.
                value = val[k] if has_regime else val
            else:  # per participant
                # switching: (N, K) -> column (N,); shared: (N,).
                col = val[:, k] if has_regime else val
                # Expand each participant's value across its T trials to
                # align with the (participant-major, trial-minor) data rows.
                value = pt.repeat(col, T)
            if broadcast_params:
                value = pt.broadcast_to(value, (n_rows,))  # type: ignore[arg-type]
            params_k[name] = value
        regime_param_dicts.append(params_k)

    emission_flat = per_regime_emission_logp(
        dist_class, data_flat, regime_param_dicts
    )  # (M, K)
    return emission_flat.reshape((N, T, K))


def person_param_set(
    pooling: PoolingMode, names: Collection[str], person_params: Collection[str] = ()
) -> frozenset[str]:
    """Return the parameters among ``names`` that carry a participant axis.

    ``"full"`` gives none and ``"none"`` all; ``"partial"`` gives
    ``person_params``, which only it takes.
    """
    # Guard the Literal at runtime: a typo would otherwise silently build the
    # wrong expansion.
    if pooling not in ("full", "none", "partial"):
        raise ValueError(
            f"`pooling` must be 'full', 'none' or 'partial', got {pooling!r}."
        )
    if pooling != "partial" and person_params:
        raise ValueError(
            f"`person_params` applies to pooling='partial' only, got "
            f"pooling={pooling!r} with person_params={sorted(person_params)}."
        )
    if pooling == "full":
        return frozenset()
    if pooling == "none":
        return frozenset(names)
    unknown = sorted(set(person_params) - set(names))
    if unknown:
        raise ValueError(f"`person_params` {unknown} are not among the parameters.")
    return frozenset(person_params)
