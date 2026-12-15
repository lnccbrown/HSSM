"""Helper functions for creating a `pymc.Distribution`.

This module provides functions for producing for Wiener First-Passage Time (WFPT)
distributions that support arbitrary log-likelihood functions and random number
generation ops.
"""

import logging
from collections.abc import Callable, Sequence
from functools import partial
from os import PathLike
from typing import Any, Literal, Protocol, cast, get_args

import bambi as bmb
import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from bambi.backend.utils import get_distribution_from_prior
from pytensor.tensor.random.op import RandomVariable
from ssms.config import ModelConfigBuilder
from ssms.hssm_support import (
    get_simulator_fun_internal,
    validate_simulator_fun,
)
from ssms.hssm_support import rng_fn as ssms_rng_fn

from .._types import LogLikeFunc, LoglikKind, NDTEdgeShift, SupportedModels
from .blackbox import make_blackbox_op
from .jax import make_jax_logp_funcs_from_callable, make_jax_logp_ops
from .onnx import (
    make_jax_logp_funcs_from_onnx,
    make_pytensor_logp_from_onnx,
)
from .onnx_utils.model import load_onnx_model

_logger = logging.getLogger("hssm")

# The placeholder `rt` value that marks missing-RT and omission (deadline) rows.
MISSING_RT = -999.0

LOGP_LB = -66.1  # a Python float takes the graph's dtype (see likelihoods.analytical)

# Keyword arguments of `pm.Distribution` and its `.dist()` (plus `observed` and
# `dims`, which Bambi adds). The parameters reach PyMC as keywords, so a
# parameter with one of these names would be read as the keyword instead.
PYMC_RESERVED_NAMES = frozenset(
    {
        "name",
        "shape",
        "size",
        "dims",
        "observed",
        "rng",
        "initval",
        "total_size",
        "transform",
        "default_transform",
        "dtype",
        "return_next_rng",
    }
)


def apply_param_bounds_to_loglik(
    logp: Any,
    list_params: list[str],
    *dist_params: Any,
    bounds: dict[str, tuple[float, float]],
):
    """Adjust the log probability of a model based on parameter boundaries.

    Parameters
    ----------
    logp
        The log probability of the model.
    list_params
        A list of strings representing the names of the distribution parameters.
    dist_params
        The distribution parameters.
    bounds
        Boundaries for parameters in the likelihood.

    Returns
    -------
        The adjusted log likelihoods.
    """
    dist_params_dict = dict(zip(list_params, dist_params))

    bounds = {
        k: (pm.pytensorf.floatX(v[0]), pm.pytensorf.floatX(v[1]))
        for k, v in bounds.items()
    }
    out_of_bounds_mask = pt.zeros_like(logp, dtype=bool)

    for param_name, param in dist_params_dict.items():
        # It cannot be assumed that each parameter will have bounds.
        # Skip the paramters that do not have bounds.
        if param_name not in bounds:
            continue

        lower_bound, upper_bound = bounds[param_name]

        param_mask = pt.bitwise_or(pt.lt(param, lower_bound), pt.gt(param, upper_bound))
        out_of_bounds_mask = pt.bitwise_or(out_of_bounds_mask, param_mask)

    logp = pt.where(out_of_bounds_mask, LOGP_LB, logp)

    return logp


# AF-TODO: define clip params


def ensure_positive_ndt(
    data: Any,
    logp: Any,
    lower_edge: Any,
) -> pt.TensorVariable:
    """Floor the log-likelihood of response times outside the model's support.

    Parameters
    ----------
    data
        A two-column numpy array with response time and response.
    logp
        The log-likelihoods.
    lower_edge
        The fastest response time the model admits, as a scalar or a trial-wise
        tensor. See :func:`_ndt_lower_edge` for how it is resolved.

    Returns
    -------
    pt.TensorVariable
        The log-likelihoods, with LOGP_LB substituted for responses at or below
        the support edge; missing responses (-999.0) are left alone.
    """
    rt = data[:, 0]

    # Skip the check for missing data (encoded as -999.0)
    missing_mask = pt.eq(rt, MISSING_RT)

    return pt.where(
        # consistent with the epsilon in the analytical likelihood
        pt.bitwise_and(rt - lower_edge <= 1e-15, pt.bitwise_not(missing_mask)),
        LOGP_LB,
        logp,
    )


def _ndt_lower_edge(
    list_params: list[str],
    dist_params: Sequence[Any],
    ndt_edge_shift: NDTEdgeShift | None,
) -> Any | None:
    """Resolve the lower edge of the response-time support.

    This is the one place that reads the ``"t"`` naming convention for the
    non-decision time and a likelihood's ``ndt_edge_shift`` declaration; the
    guard in :func:`ensure_positive_ndt` knows no parameter names.

    Parameters
    ----------
    list_params
        A list of parameters that the log-likelihood accepts, in the order of
        ``dist_params``.
    dist_params
        The distribution parameters, scalars or trial-wise tensors.
    ndt_edge_shift
        The likelihood's declaration of which parameter shifts the edge and by
        how much: the support starts at ``t - scale * <param>``. ``None`` keeps
        the edge at ``t``.

    Returns
    -------
    tensor or None
        The lower edge, or ``None`` when ``t`` is not among the parameters, in
        which case no floor applies.
    """
    if "t" not in list_params:
        return None

    t = dist_params[list_params.index("t")]

    if ndt_edge_shift is None:
        return t

    shift_param = dist_params[list_params.index(ndt_edge_shift["param"])]

    return t - pm.pytensorf.floatX(ndt_edge_shift["scale"]) * shift_param


class _RandomVariable(Protocol):  # for mypy
    _list_params: list[str]
    _lapse: bmb.Prior | float | None


def _extract_size(args, kwargs):
    """Extract size from args and kwargs.

    Returns
    -------
    size : int
        The size of the random sample to generate.
    args : tuple
        The original arguments, with size removed if it was present.
    kwargs : dict
        The original keyword arguments, with size removed if it was present.
    """
    if "size" in kwargs:
        size = kwargs.pop("size")
    else:
        size = args[-1]
        args = args[:-1]

    if size is None:
        size = 1

    return size, args, kwargs


def _create_arg_arrays(cls: type[_RandomVariable], args: tuple) -> list[np.ndarray]:
    """
    Create argument arrays from input arguments.

    Parameters
    ----------
    cls : type
        The class containing `_list_params`.
    args : tuple
        Input arguments.

    Returns
    -------
    list of np.ndarray
        List of argument arrays.
    """
    num_params = len(cls._list_params)
    n_args = min(num_params, len(args))
    arg_arrays = [np.asarray(arg) for arg in args[:n_args]]
    return arg_arrays


def _get_p_outlier(cls: type[_RandomVariable], arg_arrays):
    """Get p_outlier from arg_arrays and update arg_arrays."""
    list_params = cls._list_params
    p_outlier = None
    if list_params and list_params[-1] == "p_outlier":
        p_outlier = arg_arrays.pop(-1)
    return p_outlier, arg_arrays


def make_hssm_rv(
    simulator_fun: Callable | str,
    list_params: list[str],
    lapse: bmb.Prior | float | None = None,
    is_choice_only: bool = False,
    expected_obs_dim: int | None = None,
    fixed_vector_params: dict[str, np.ndarray] | None = None,
) -> type[RandomVariable]:
    """Build a RandomVariable Op according to the list of parameters.

    Parameters
    ----------
    simulator_fun
        A simulator function with the `model_name` and `choices` attributes.
    list_params
        A list of str of all parameters for this `RandomVariable`.
    lapse : optional
        A bmb.Prior object representing the lapse distribution.
    is_choice_only : bool
        Whether the model is a choice-only model.
    expected_obs_dim : int, optional
        Configured number of physical response columns. This is checked against
        a real simulator and sets the support width of a likelihood-only model.
    fixed_vector_params : optional
        A dictionary mapping parameter names to their fixed ``np.ndarray``
        values, one per row of the data. ``rng_fn`` simulates with these vectors
        in place of the scalar placeholders it receives for these parameters.

    Returns
    -------
    type[RandomVariable]
        A class of RandomVariable that are to be used in a `pm.Distribution`.
    """
    simulator_fun_internal = get_simulator_fun_internal(simulator_fun)
    model_name, choices, declared_obs_dim = validate_simulator_fun(
        simulator_fun_internal
    )
    if isinstance(simulator_fun, str):
        try:
            config = ModelConfigBuilder.from_model(simulator_fun)
        except ValueError:
            # ssms supplies a non-sampling placeholder for unknown names. Its
            # default width of two says nothing about a custom likelihood.
            if expected_obs_dim is not None:
                declared_obs_dim = expected_obs_dim
        else:
            # Older ssms adapters miss the choices of models registered at runtime.
            choices = config.get("choices", choices)

    # A named choice-only simulator is checked after its legacy choice projection.
    comparison_obs_dim = (
        1 if is_choice_only and isinstance(simulator_fun, str) else declared_obs_dim
    )
    if expected_obs_dim is not None and comparison_obs_dim != expected_obs_dim:
        raise ValueError(
            f"The simulator observation width {comparison_obs_dim} does not match "
            f"the configured response width {expected_obs_dim}."
        )

    if lapse is not None and list_params[-1] != "p_outlier":
        list_params.append("p_outlier")

    fixed_vectors = {
        list_params.index(name): pm.pytensorf.floatX(np.asarray(vector))
        for name, vector in (fixed_vector_params or {}).items()
    }

    # pylint: disable=W0511, R0903
    class HSSMRV(RandomVariable):
        """HSSMRV random variable.

        The class attributes below are deliberately NOT type-annotated. On
        Python 3.14, class-body annotations generate a PEP 649
        ``__annotate_func__`` whose closure references the class namespace —
        including ABCMeta's unpicklable ``_abc_impl`` (``HSSMRV``'s metaclass
        chain is rooted in ``ABCMeta`` via pytensor's ``MetaType``). This
        dynamic ``<locals>`` class is pickled by value by numba's vendored
        cloudpickle whenever the numba backend object-mode-lifts an RV
        ``perform`` (posterior/prior predictive sampling), and that vendored
        cloudpickle cannot serialize the annotate function:
        ``TypeError: cannot pickle '_abc._abc_data' object``. Plain
        assignments create no ``__annotate_func__`` and pickle cleanly.
        Types, for reference: ``name``/``signature``/``dtype``: ``str``;
        ``_print_name``: ``tuple[str, str]``; ``_extra_fields``: ``dict | None``.
        """

        name = model_name + "_RV"
        # Scalar parameters; the observation is scalar only for choice-only models.
        output = "()" if is_choice_only else f"({declared_obs_dim})"
        signature = f"{','.join(['()'] * len(list_params))}->{output}"

        dtype = "floatX"
        _print_name = ("SSM", "\\operatorname{SSM}")
        _list_params = list_params
        _lapse = lapse
        # Optional per-inference covariates forwarded to the simulator so the
        # generative path (posterior/prior predictive) can condition on observed
        # per-trial inputs — e.g. aDDM fixations. Populated on the RV class at PPC
        # time (see aDDM._update_extra_fields); ``None`` keeps every existing
        # model's generative path byte-for-byte unchanged (a plain **{} splat).
        _extra_fields = None

        # pylint: disable=arguments-renamed,bad-option-value,W0221
        # NOTE: `rng` now is a np.random.Generator instead of RandomState
        # since the latter is now deprecated from numpy

        # AF-TODO: I think the doc-string about sizes is too confusing.
        # We are missing the separation of concepts between the
        # `size` argument that is passed
        # and the parameter vector shapes that are passed?
        @classmethod
        def rng_fn(
            cls,
            rng: np.random.Generator,
            *args,
            **kwargs,
        ) -> np.ndarray:
            """Generate random variables from this distribution.

            Note
            ----
            How size is handled in this method:

            We apply multiple tricks to get this method to work with ssm_simulators.

            First, size could be an array with one element. We squeeze the array and
            use that element as size.

            Then, size could depend on whether the parameters passed to this method.
            If all parameters passed are scalar, that is the easy case. We just
            assemble all parameters into a 1D array and pass it to the `theta`
            argument. In this case, size is number of observations.

            If one of the parameters is a vector, which happens one or more parameters
            is the target of a regression. In this case, we take the size of the
            parameter with the largest size. If size is None, we will set size to be
            this largest size. If size is not None, we check if size is a multiple of
            the largest size. If not, an error is thrown. Otherwise, we assemble the
            parameter as a matrix and pass it as the `theta` argument. The multiple then
            becomes how many samples we draw from each trial.
            """
            # First figure out what the size specified here is
            # Since the number of unnamed arguments is undetermined,
            # we are going to use this hack.
            requested_size = kwargs.get("size", args[-1])
            size, args, kwargs = _extract_size(args, kwargs)
            arg_arrays = _create_arg_arrays(cls, args)
            # A parameter fixed to a vector reaches this RV as the scalar 0.0
            # placeholder that Bambi holds for it (see `make_distribution`).
            # Simulate with the vector, as HSSMDistribution.logp() does (#1453).
            for idx, vector in fixed_vectors.items():
                arg_arrays[idx] = vector
            param_shapes = [arr.shape for arr in arg_arrays]
            p_outlier, arg_arrays = _get_p_outlier(cls, arg_arrays)

            # A trial-wise p_outlier (a p_outlier regression) or a fixed vector
            # needs one simulated trial per value, even when the other model
            # parameters are scalar.
            if fixed_vectors or (p_outlier is not None and p_outlier.size > 1):
                try:
                    batch_shape = np.broadcast_shapes(*param_shapes)
                except ValueError as err:
                    other_shapes = [
                        shape
                        for i, shape in enumerate(param_shapes)
                        if i not in fixed_vectors
                    ]
                    # Blame the fixed vector only when the other parameters
                    # broadcast with each other; otherwise the mismatch is
                    # elsewhere, and the original error says where.
                    try:
                        np.broadcast_shapes(*other_shapes)
                    except ValueError:
                        raise err from None
                    # The vector has one value per row the model was built on,
                    # so it cannot be matched to any other set of rows.
                    raise ValueError(
                        "Cannot simulate: the parameter(s) fixed to a vector "
                        f"({', '.join(list_params[i] for i in fixed_vectors)}) have "
                        "one value per row of the model's data, which does not match "
                        f"the shapes of the other parameters ({param_shapes})."
                    ) from err
                arg_arrays = [np.broadcast_to(arr, batch_shape) for arr in arg_arrays]
                # p_outlier was taken out of arg_arrays above, so a fixed-vector
                # p_outlier needs the same broadcast, one probability per trial.
                if p_outlier is not None and p_outlier.size > 1:
                    p_outlier = np.broadcast_to(p_outlier, batch_shape)

            # Forward observed per-trial covariates to the simulator when the RV
            # has been given them (covariate-conditioned PPC); a no-op otherwise.
            if cls._extra_fields is not None:
                kwargs.setdefault("extra_fields", cls._extra_fields)

            sims_out = ssms_rng_fn(
                arg_arrays,
                size,
                rng,
                simulator_fun_internal,
                declared_obs_dim,
                *args,
                **kwargs,
            )

            # A choice-only observation is a scalar, so the observation axis goes.
            # A named ssm-simulators model returns (rt, response) pairs: keep
            # the response. With parameters that vary by draw or trial,
            # ssm-simulators appends that axis for a width-1 simulator too. Left
            # in, the array has one axis more than the graph was built for, and
            # the numba backend then reads its values from the wrong memory
            # instead of raising.
            all_scalar = all(arr.size == 1 for arr in arg_arrays)
            if is_choice_only and (declared_obs_dim > 1 or not all_scalar):
                sims_out = sims_out[..., -1]

            # With all-scalar parameters ssm-simulators squeezes a single draw's
            # batch axis away; restore the batch shape PyMC expects.
            if all_scalar:
                batch_shape = (
                    np.broadcast_shapes(*param_shapes)
                    if requested_size is None
                    else tuple(np.atleast_1d(requested_size))
                )
                support_shape = () if is_choice_only else (declared_obs_dim,)
                sims_out = sims_out.reshape(batch_shape + support_shape)

            sims_out = _apply_lapse_model(
                sims_out=sims_out,
                p_outlier=p_outlier,
                rng=rng,
                lapse_dist=cls._lapse,
                choices=choices,
                is_choice_only=is_choice_only,
            )

            return sims_out

    return HSSMRV


def _apply_lapse_model(
    sims_out: np.ndarray,
    p_outlier: np.ndarray | float | None,
    rng: np.random.Generator,
    lapse_dist: bmb.Prior | float | None,
    choices: list,
    is_choice_only: bool = False,
) -> np.ndarray:
    """Apply lapse model to the simulation output.

    Parameters
    ----------
    sims_out : np.ndarray
        The simulation output to apply lapse model to
    p_outlier : np.ndarray | float
        Probability of outlier/lapse for each trial
    rng : np.random.Generator
        Random number generator
    lapse_dist : bmb.Prior
        The lapse distribution to draw from
    choices : list
        List of possible choices
    is_choice_only : bool
        Whether `sims_out` holds responses only, without a reaction-time column.
        Lapses then draw a uniformly random choice, matching the choice-only
        lapse likelihood of 1 / n_choices.

    Returns
    -------
    np.ndarray
        The simulation output with lapse model applied
    """
    if p_outlier is None:
        return sims_out

    if lapse_dist is None:
        raise ValueError(
            "You have specified `p_outlier`, the probability of the lapse "
            "distribution but did not specify the distribution."
        )

    if not is_choice_only and not isinstance(lapse_dist, bmb.Prior):
        # A numeric `lapse` has no reaction-time distribution to draw lapse RTs
        # from, so it cannot drive simulation via this RT/response path.
        raise TypeError(
            "Lapse simulation is not supported for models with reaction times "
            f"and a numeric lapse ({lapse_dist!r}). Provide a `bmb.Prior` lapse "
            "distribution to simulate lapses, or disable `p_outlier`."
        )

    out_shape = sims_out.shape if is_choice_only else sims_out.shape[:-1]

    # Handle p_outlier shape/type to ensure consistent shape:
    # - 0-dim numpy array (scalar array) -> convert to float
    # - 1-dim array with single value -> broadcast to match output shape
    # - n-dim array -> reshape to match output shape
    # - Python scalar (float) -> fill array of output shape
    if isinstance(p_outlier, np.ndarray):
        if p_outlier.ndim == 0:  # scalar array
            p_outlier = float(p_outlier)
        elif p_outlier.shape[-1] == 1:  # vector with single value
            p_outlier = np.broadcast_to(p_outlier, out_shape)
        else:  # reshape to match output shape
            p_outlier = p_outlier.reshape(out_shape)
    else:  # p_outlier is a float/scalar
        p_outlier = np.full(out_shape, p_outlier)

    replace = rng.binomial(n=1, p=p_outlier, size=out_shape).astype(bool)
    replace_n = int(np.sum(replace, axis=None))
    if replace_n == 0:
        return sims_out

    if is_choice_only:
        sims_out[replace] = rng.choice(choices, size=replace_n)
        return sims_out

    lapse_prior = cast("bmb.Prior", lapse_dist)  # numeric lapse rejected above

    # One (rt, response) draw per lapse row, assigned through the row mask.
    # `np.putmask` picks values by flat position in `sims_out` instead, which
    # wrote the same draw to several rows (#1507).
    lapse_rt = cast(
        "np.ndarray",
        pm.draw(
            get_distribution_from_prior(lapse_prior).dist(**lapse_prior.args),
            replace_n,
            random_seed=rng,
        ),
    ).reshape(replace_n)

    lapse_response = rng.choice(
        choices,
        p=1 / len(choices) * np.ones(len(choices)),
        size=replace_n,
    )
    sims_out[replace] = np.stack([lapse_rt, lapse_response], axis=-1)
    return sims_out


def _to_numpy(data: Any) -> np.ndarray:
    """Evaluate a (constant) data tensor to a numpy array."""
    if isinstance(data, pt.TensorVariable):
        return np.asarray(data.eval())
    return np.asarray(data)


def _make_lapse_func(
    lapse: float | bmb.Prior,
    is_choice_only: bool,
    has_deadline: bool,
    n_choices: int | None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build the function that evaluates the per-row lapse term of the mixture.

    The observation model is the mixture
    ``f(rt, c) = (1 - p) * s(rt, c) + p * l(rt) * q(c)``, with ``s`` the SSM
    likelihood, ``l`` the lapse RT distribution and ``q(c) = 1 / n_choices``.
    Rows with ``rt == -999.0`` are not observed at their RT, so the lapse term
    has to be marginalised in the same way as the SSM term
    (see :func:`assemble_callables`):

    - observed rows: ``log l(rt)`` (unchanged; see issue #1323 for ``q(c)``),
    - missing-RT rows without a deadline (choice observed): ``-log(n_choices)``,
    - omission rows with a deadline ``d`` in the last column:
      ``log(1 - CDF_l(d))``.

    Parameters
    ----------
    lapse
        A ``bmb.Prior`` describing the lapse RT distribution, or a float for
        choice-only models. The float enters the mixture as ``exp(lapse)``
        without transformation; ``HSSMBase`` passes ``1 / n_choices`` (a
        probability, not a log-probability), which is tracked in issue #1323.
    is_choice_only
        Whether the model is a choice-only model. Choice-only models keep the
        historical behaviour: the lapse term is evaluated on the whole data.
    has_deadline
        Whether the last column of the data is the trial deadline.
    n_choices
        The number of response options, needed for missing-RT rows without a
        deadline.

    Returns
    -------
    Callable[[np.ndarray], np.ndarray]
        A function mapping the full ``(n_obs, k)`` data matrix to an
        ``(n_obs,)`` vector of per-row lapse log-terms.
    """
    if isinstance(lapse, float):
        lapse_logp_func: Callable[[np.ndarray], np.ndarray] | None = None
        lapse_logsf_func: Callable[[np.ndarray], np.ndarray] | None = None
    else:
        lapse_dist = get_distribution_from_prior(lapse).dist(**lapse.args)
        data_vector = pt.dvector("lapse_rt")
        lapse_logp_func = pytensor.function(
            [data_vector], pm.logp(lapse_dist, data_vector)
        )
        lapse_logsf_func = None
        if has_deadline and not is_choice_only:
            deadline_vector = pt.dvector("lapse_deadline")
            try:
                lapse_logcdf = pm.logcdf(lapse_dist, deadline_vector)
            except NotImplementedError as e:
                raise ValueError(
                    f"The lapse distribution `{lapse.name}` does not implement a "
                    "log-CDF, which is required to marginalise the lapse "
                    "process on omission (deadline) rows. Please choose a lapse "
                    "distribution with a `logcdf` implementation in PyMC."
                ) from e
            # log(1 - CDF(d)), numerically safe for CDF close to 1.
            lapse_logsf_func = pytensor.function(
                [deadline_vector], pt.log1mexp(lapse_logcdf)
            )

    if is_choice_only:
        if lapse_logp_func is None:
            return lambda data: np.full_like(data, lapse)
        return lapse_logp_func

    def lapse_func(data: np.ndarray) -> np.ndarray:
        data = np.asarray(data)
        rt = np.asarray(data[:, 0], dtype=np.float64)
        is_missing = rt == MISSING_RT
        out = np.empty(rt.shape[0], dtype=np.float64)

        if lapse_logp_func is None:
            # Float lapse: a fixed log-probability per observed row.
            if is_missing.any():
                raise ValueError(
                    "A float `lapse` cannot be combined with missing-RT or "
                    "deadline rows (rt == -999.0): there is no lapse RT "
                    "distribution to marginalise. Please provide the lapse as a "
                    "`bmb.Prior`."
                )
            out[:] = lapse
            return out

        out[~is_missing] = lapse_logp_func(rt[~is_missing])

        if is_missing.any():
            if has_deadline:
                assert lapse_logsf_func is not None
                deadline = np.asarray(data[is_missing, -1], dtype=np.float64)
                out[is_missing] = lapse_logsf_func(deadline)
            else:
                if n_choices is None:
                    raise ValueError(
                        "The data contains missing-RT rows (rt == -999.0) "
                        "without a deadline, so the lapse process contributes "
                        "1 / n_choices to those rows, but `n_choices` was not "
                        "provided to `make_distribution`."
                    )
                out[is_missing] = -np.log(n_choices)

        return out

    return lapse_func


def make_distribution(
    rv: str | type[RandomVariable] | RandomVariable | Callable[..., Any],
    loglik: LogLikeFunc | pytensor.graph.Op,
    list_params: list[str],
    bounds: dict | None = None,
    lapse: float | bmb.Prior | None = None,
    extra_fields: list[np.ndarray] | None = None,
    fixed_vector_params: dict[str, np.ndarray] | None = None,
    params_is_trialwise: list[bool] | None = None,
    is_choice_only: bool = False,
    ndt_edge_shift: NDTEdgeShift | None = None,
    n_choices: int | None = None,
    has_deadline: bool = False,
    expected_obs_dim: int | None = None,
) -> type[pm.Distribution]:
    """Make a `pymc.Distribution`.

    Constructs a `pymc.Distribution` from a log-likelihood function and a
    RandomVariable op.

    Parameters
    ----------
    rv
        A RandomVariable Op (a class, not an instance) or a string indicating the model.
        If a string, a RandomVariable class will be created automatically with its
        `rng_fn` class method generated using the simulator identified with this string
        from the `ssm_simulators` package. If the string is not one of the supported
        models in the `ssm_simulators` package, a warning will be raised, and any
        attempt to sample from the RandomVariable will result in an error.
    loglik
        A loglikelihood function. It can be any Callable in Python.
    list_params
        A list of parameters that the log-likelihood accepts. The order of the
        parameters in the list will determine the order in which the parameters
        are passed to the log-likelihood function.
    bounds : optional
        A dictionary with parameters as keys (a string) and its boundaries as values.
        Example: {"parameter": (lower_boundary, upper_boundary)}.
    lapse : optional
        A float or bmb.Prior object representing the lapse distribution.
    extra_fields : optional
        An optional list of arrays that are stored in the class created and will be
        used in likelihood calculation. Defaults to None.
    fixed_vector_params : optional
        A dictionary mapping parameter names to their fixed ``np.ndarray``
        values.  These parameters are removed from Bayesian estimation:
        Bambi receives a scalar ``0.0`` placeholder, and the real vector is
        injected as a constant PyTensor tensor inside
        ``HSSMDistribution.logp()``, replacing the placeholder at the
        correct position in ``dist_params``.  When ``rv`` is a string or a
        simulator function, the RV's ``rng_fn`` likewise simulates with the
        vector.  Defaults to ``None`` (no fixed-vector parameters).
    params_is_trialwise : optional
        A list of booleans, one per parameter in ``list_params`` (plus extra
        fields), indicating whether each parameter is trial-wise (i.e. should
        be broadcast to ``(n_obs,)`` in the symbolic graph).  This ensures
        that vmapped JAX log-likelihoods receive consistently shaped inputs,
        regardless of whether Bambi produces ``(1,)`` or ``(n_obs,)`` tensors.
        When ``None``, no graph-level broadcasting is applied.
    is_choice_only : optional
        Whether the model is a choice-only model.
    ndt_edge_shift : optional
        Declares which parameter shifts the lower edge of the response-time
        support and by how much: the log-likelihood is floored at ``LOGP_LB``
        for response times at or below ``t - scale * <param>``. ``None`` (the
        default) keeps the edge at ``t``. Ignored when ``is_choice_only`` or
        when ``"t"`` is not in ``list_params``.
    n_choices : optional
        The number of response options. Required when ``lapse`` is a
        ``bmb.Prior`` and the data contains missing-RT rows (``rt == -999.0``)
        without a deadline: the lapse process then contributes ``1 / n_choices``
        (a uniform choice) to such rows. Defaults to ``None``.
    has_deadline : optional
        Whether the last column of the data holds a per-trial deadline. When
        ``True``, rows with ``rt == -999.0`` are omissions and the lapse process
        contributes its survival probability at the deadline,
        ``1 - CDF_lapse(deadline)``. Defaults to ``False``.
    expected_obs_dim : int, optional
        Configured number of physical response columns. This is checked against
        generated RandomVariable metadata.

    Returns
    -------
    type[pm.Distribution]
        A pymc.Distribution that uses the log-likelihood function.

    Raises
    ------
    ValueError
        If a name in ``list_params`` is one of ``PYMC_RESERVED_NAMES``.
    """
    reserved = sorted(PYMC_RESERVED_NAMES.intersection(list_params))
    if reserved:
        raise ValueError(
            f"Parameter name(s) {reserved} cannot be used: PyMC reads them as "
            "keyword arguments of the distribution (`shape`, for example, sets "
            "the shape of the response), not as parameters of the model. "
            "Rename them in `list_params` and wherever the model refers to them."
        )

    is_ready_made_rv = isinstance(rv, RandomVariable) or (
        isinstance(rv, type) and issubclass(rv, RandomVariable)
    )
    if fixed_vector_params and is_ready_made_rv:
        # A ready-made RandomVariable is used as given: its rng_fn receives the
        # scalar 0.0 placeholder for these parameters (#1453).
        _logger.warning(
            "Parameter(s) %s are fixed to a vector, but `rv` is a RandomVariable, "
            "whose rng_fn receives the placeholder 0.0 for them, not the vector. "
            "The likelihood uses the vector; draws from the predictive "
            "distributions do not. Pass a simulator function or a model name as "
            "`rv` to simulate with the vector.",
            sorted(fixed_vector_params),
        )
    # The isinstance checks stay in the branches so that type checkers narrow `rv`.
    if isinstance(rv, type) and issubclass(rv, RandomVariable):
        rv_instance = rv()
    elif not isinstance(rv, type) and isinstance(rv, RandomVariable):
        rv_instance = rv
    elif isinstance(rv, str) or callable(rv):
        random_variable = make_hssm_rv(
            simulator_fun=rv,
            list_params=list_params,
            lapse=lapse,
            is_choice_only=is_choice_only,
            fixed_vector_params=fixed_vector_params,
            expected_obs_dim=expected_obs_dim,
        )
        rv_instance = random_variable()
    else:
        raise ValueError(f"rv is {rv}, which is not a valid type.")

    extra_fields = [] if extra_fields is None else extra_fields

    # Pre-build PyTensor tensors for fixed-vector params. These replace the
    # scalar constants that Bambi provides, at the correct positions in the
    # dist_params list inside logp().
    _fixed_vector_substitutions: dict[int, pt.TensorVariable] = {}
    if fixed_vector_params:
        for name, vector in fixed_vector_params.items():
            idx = list_params.index(name)
            _fixed_vector_substitutions[idx] = pt.as_tensor_variable(
                pm.pytensorf.floatX(vector)
            )

    if lapse is not None:
        if list_params[-1] != "p_outlier":
            list_params.append("p_outlier")

        lapse_func = _make_lapse_func(
            lapse,
            is_choice_only=is_choice_only,
            has_deadline=has_deadline,
            n_choices=n_choices,
        )
    else:
        lapse_func = None

    class HSSMDistribution(pm.Distribution):
        """Wiener first-passage time (WFPT) log-likelihood for LANs."""

        # This is just a placeholder because pm.Distribution requires an rv_op
        # Might be updated in the future once

        # NOTE: rv_op is an INSTANCE of RandomVariable
        rv_op = rv_instance
        _params = list_params

        @classmethod
        # PyMC idiom (cf. pm.Flat.dist): named params in, a list to super().dist.
        # pyrefly: ignore[bad-override]
        def dist(cls, **kwargs):  # pylint: disable=arguments-renamed
            dist_params = [
                pt.as_tensor_variable(pm.pytensorf.floatX(kwargs[param]))
                for param in cls._params
            ]
            other_kwargs = {k: v for k, v in kwargs.items() if k not in cls._params}
            return super().dist(dist_params, **other_kwargs)

        def logp(data, *dist_params):  # pylint: disable=E0213
            """Calculate log probability of the data given the parameters.

            Parameters
            ----------
            data : array-like
                The observed data
            dist_params : tuple
                Distribution parameters

            Returns
            -------
            tensor
                Log probability
            """
            # Substitute fixed-vector params for Bambi's scalar constants
            if _fixed_vector_substitutions:
                dist_params = tuple(
                    _fixed_vector_substitutions.get(i, p)
                    for i, p in enumerate(dist_params)
                )

            # Extract p_outlier before broadcasting (params_is_trialwise
            # excludes p_outlier, so we must strip it first to align indices).
            p_outlier = None
            if list_params[-1] == "p_outlier":
                p_outlier = dist_params[-1]
                dist_params = dist_params[:-1]

            # Graph-level broadcast: ensure trialwise params have shape
            # (n_obs,).  Bambi >= 0.17 produces (1,)-shaped tensors for
            # intercept-only parent parameters.  The vmapped JAX
            # log-likelihoods require all mapped inputs to share the same
            # batch dimension.  Broadcasting here — in the symbolic graph
            # — lets PyTensor handle gradient reduction for broadcast
            # dimensions automatically, keeping the JAX Ops simple.
            if params_is_trialwise is not None:
                n_obs = data.shape[0]
                dist_params = tuple(
                    pt.broadcast_to(p, (n_obs,)) if params_is_trialwise[i] else p
                    for i, p in enumerate(dist_params)
                )

            # The fastest response time the model admits; None when nothing is
            # to be floored (choice-only models, or no non-decision time).
            lower_edge = (
                None
                if is_choice_only
                else _ndt_lower_edge(list_params, dist_params, ndt_edge_shift)
            )

            # AF-TODO: Apply clipping here
            if p_outlier is not None:
                if not callable(lapse_func):
                    raise ValueError(
                        "lapse_func is not defined. "
                        "Make sure lapse is properly initialized."
                    )
                # The lapse term is a graph constant: it is evaluated once on
                # the (constant) observed data, and p_outlier's gradient flows
                # through the mixture weights only. In floatX: a float64
                # constant would upcast a float32 graph.
                lapse_logp = lapse_func(_to_numpy(data)).astype(pytensor.config.floatX)

                # AF-TODO potentially apply clipping here
                logp = loglik(data, *dist_params, *extra_fields)
                if lower_edge is not None:
                    logp = ensure_positive_ndt(data, logp, lower_edge)
                logp = pt.log(
                    (1.0 - p_outlier) * pt.exp(logp)
                    + p_outlier * pt.exp(lapse_logp)
                    + 1e-29
                )
            else:
                logp = loglik(data, *dist_params, *extra_fields)
                if lower_edge is not None:
                    logp = ensure_positive_ndt(data, logp, lower_edge)

            if bounds is not None:
                logp = apply_param_bounds_to_loglik(
                    logp, list_params, *dist_params, bounds=bounds
                )

            return logp

    return HSSMDistribution


def make_distribution_for_supported_model(
    model: SupportedModels,
    loglik_kind: LoglikKind | None = None,
    backend: Literal["pytensor", "jax", "other"] = "pytensor",
    reg_params: list[str] | None = None,
    lapse: bmb.Prior | None = None,
    is_choice_only: bool = False,
) -> type[pm.Distribution]:
    """Make a pm.Distribution class for a supported model.

    This is a convenience function that makes it easy to create a pm.Distribution
    class that can be used for PyMC modeling.

    Parameters
    ----------
    model
        The name of the supported model.
    loglik_kind: optional
        The kind of the log-likelihood for the model. Must be one of "analytical",
        "approx_differentiable", or "blackbox". Defaults to the first kind the
        model's config lists, as in `HSSM`.
    backend : optional
        The backend to use for the log-likelihood function. Must be one of "pytensor",
        "jax", or "other". Defaults to "pytensor".
    reg_params: optional
        A list of regression parameters, if any. If not specified, no regression
        parameters are assumed.
    lapse : optional
        A bmb.Prior object representing the lapse distribution.
    is_choice_only : optional
        Whether the model is a choice-only model.
    """
    # Lazy imports to avoid circular imports
    from ..config import Config
    from ..modelconfig import DEPRECATED_MODEL_NAMES

    supported_models = get_args(SupportedModels)
    if DEPRECATED_MODEL_NAMES.get(model, model) not in supported_models:
        raise ValueError(f"`model` must be one of {supported_models}, but got {model}.")

    # Build loglik callable

    # As in HSSM: a deprecated name resolves to the current one with its kind, and
    # without a kind the model's default one is used.
    config = Config.from_defaults(model, loglik_kind)
    params_is_reg = (
        None
        if reg_params is None
        else [param in reg_params for param in config.list_params]
    )
    likelihood_callable = make_likelihood_callable(
        loglik=config.loglik,
        loglik_kind=cast("LoglikKind", config.loglik_kind),
        backend=backend,
        params_is_reg=params_is_reg,
    )

    # Build pm.Distribution
    return make_distribution(
        # The simulator the likelihood's config names, as in HSSM.
        rv=config.rv or config.model_name,
        loglik=likelihood_callable,
        list_params=config.list_params,
        bounds=config.bounds,
        lapse=lapse,
        is_choice_only=is_choice_only,
        ndt_edge_shift=config.ndt_edge_shift,
    )


def make_family(
    dist: type[pm.Distribution],
    list_params: list[str],
    link: str | dict[str, str | bmb.families.Link],
    parent: str = "v",
    likelihood_name: str = "SSM Likelihood",
    family_name="SSM Family",
    is_choice_only: bool = False,
    obs_dim: int = 2,
) -> bmb.Family:
    """Build a family in bambi.

    Parameters
    ----------
    dist
        A pm.Distribution class (not an instance).
    list_params
        A list of parameters for the likelihood function.
    link
        A link function or a dictionary of parameter: link functions.
    parent
        The parent parameter of the likelihood function. Defaults to v.
    likelihood_name
        the name of the likelihood function. Defaults to "SSM Likelihood".
    family_name
        the name of the family. Defaults to "SSM Family".
    is_choice_only : optional
        Whether the model is choice-only. Choice-only draws have no (rt, response)
        axis, so the family must not add one to the posterior predictive coords.
    obs_dim
        Number of physical response columns in posterior-predictive draws.

    Returns
    -------
    bmb.Family
        An instance of a bambi family.
    """
    likelihood = bmb.Likelihood(
        likelihood_name, parent=parent, params=list_params, dist=dist
    )

    family = SSMFamily(
        family_name,
        likelihood=likelihood,
        link=link,
        obs_dim=1 if is_choice_only else obs_dim,
    )

    return family


class OrderedFamily(bmb.Family):
    """A bmb.Family whose auxiliary parameters keep the likelihood's order.

    bambi returns them as a set, so the components that bambi builds from them,
    and the free random variables of the PyMC model, follow Python's string-hash
    seed. NUTS then explores a different ordering in each process, and a seeded
    ``sample()`` gives different draws (#1492). Drop this override once the bambi
    floor reaches a release that keeps the order
    (bambinos/bambi#1091).
    """

    @property
    def auxiliary_parameters(self):
        """Get the likelihood's parameters other than the parent, in order."""
        parent = self.likelihood.parent
        return [param for param in self.likelihood.params if param != parent]


class SSMFamily(OrderedFamily):
    """Extends bmb.Family to get around the dimensionality mismatch."""

    def __init__(self, name, likelihood, link, obs_dim: int = 2):
        super().__init__(name, likelihood, link)
        if obs_dim > 1:
            self.create_extra_pps_coord = partial(np.arange, obs_dim)


def make_likelihood_callable(
    loglik: pytensor.graph.Op | Callable[..., Any] | PathLike | str,
    loglik_kind: Literal["analytical", "approx_differentiable", "blackbox"],
    backend: Literal["pytensor", "jax", "other"] | None,
    params_is_reg: list[bool] | None = None,
    params_only: bool | None = None,
) -> pytensor.graph.Op | Callable:
    """Make a callable for the likelihood function.

    This function is intended to be general to support different kinds of likelihood
    functions.

    Parameters
    ----------
    loglik
        The log-likelihood function. It can be a string, a path to an ONNX model, a
        pytensor Op, or a python function.
    loglik_kind
        The kind of the log-likelihood for the model. This parameter controls
        how the likelihood function is wrapped.
    backend : Optional
        The backend to use for the log-likelihood function.
    params_is_reg : Optional
        A list of boolean values indicating whether the parameters are regression
        parameters. Defaults to None.
    params_only : Optional
        Controls the expected signature of the ``loglik`` callable.
        If False (the default when None), the callable signature is
        ``f(data, *params)``, where ``data`` is a 2-column array of
        [rt, choice].  This is the standard case for LANs and other
        likelihoods that condition on observed data.
        If True, the callable signature is ``f(*params)`` with no data
        argument, for networks that take only the parameters. CPN and OPN
        artifacts do **not** use this: they take the observed choice (CPN)
        or the deadline (OPN) as their last input, so ``data`` is the
        corresponding single column and the input vector is
        ``[*params, column]`` (see `make_missing_data_callable`).
        Defaults to None (treated as False).
    """
    if isinstance(loglik, pytensor.graph.Op):
        return loglik

    if callable(loglik):
        # In the analytical case, if `backend` is None or `pytensor`, we can use the
        # callable directly. Otherwise, we wrap it in a BlackBoxOp.
        if loglik_kind == "analytical":
            if backend is None or backend == "pytensor":
                return cast("Callable[..., Any]", loglik)
            logp_funcs = make_jax_logp_funcs_from_callable(
                cast("Callable[..., Any]", loglik),
                vmap=False,
                params_only=False if params_only is None else params_only,
            )
            lan_logp_jax = make_jax_logp_ops(*logp_funcs)
            return lan_logp_jax
        elif loglik_kind == "blackbox":
            return make_blackbox_op(cast("Callable[..., Any]", loglik))
        elif loglik_kind == "approx_differentiable":
            if backend is None or backend == "jax":
                if params_is_reg is None:
                    raise ValueError(
                        "You set `loglik_kind` to `approx_differentiable` "
                        + "and `backend` to `jax` and supplied a jax callable, "
                        + "but did not set `params_is_reg`."
                    )
                _params_only = False if params_only is None else params_only
                logp_funcs = make_jax_logp_funcs_from_callable(
                    cast("Callable[..., Any]", loglik),
                    vmap=True,
                    params_is_reg=params_is_reg,
                    params_only=_params_only,
                )
                lan_logp_jax = make_jax_logp_ops(*logp_funcs)
                return lan_logp_jax
            if backend == "pytensor":
                raise ValueError(
                    "You set `backend` to `pytensor`, `loglik_kind` to"
                    + "`approx_differentiable` and provided a callable."
                    + "Currently we support only jax callables in this case."
                )

    # Other cases, when `loglik` is a string or a PathLike.
    if isinstance(loglik, str) or isinstance(loglik, PathLike):
        if loglik_kind != "approx_differentiable":
            raise ValueError(
                "You set `loglik_kind` to `approx_differentiable "
                + "but did not provide a pm.Distribution, an Op, or a callable "
                + "as `loglik`."
            )

        loglik_path = cast("str | PathLike", loglik)
        onnx_model = load_onnx_model(loglik_path)

        if backend == "pytensor":
            lan_logp_pt = make_pytensor_logp_from_onnx(onnx_model)
            return lan_logp_pt

        if params_is_reg is None:
            raise ValueError(
                "You set `loglik_kind` to `approx_differentiable` "
                + "and `backend` to `jax` but did not provide `params_is_reg`."
            )

        _params_only = False if params_only is None else params_only
        logp, logp_grad, logp_nojit = make_jax_logp_funcs_from_onnx(
            onnx_model,
            params_is_reg,
            params_only=_params_only,
        )

        lan_logp_jax = make_jax_logp_ops(logp, logp_grad, logp_nojit)

        return lan_logp_jax
    raise TypeError("loglik must be a Callable, str, or PathLike")


def make_missing_data_callable(
    loglik: pytensor.graph.Op | Callable | PathLike | str,
    backend: Literal["pytensor", "jax", "other"] | None = "jax",
    params_is_reg: list[bool] | None = None,
    params_only: bool | None = None,
) -> pytensor.graph.Op | Callable:
    """Make a secondary network for the likelihood function.

    The secondary network scores the rows whose RT is ``-999.0``. Its input
    follows the single-trial convention of the main likelihood -- the model
    parameters (in ``list_params`` order, without ``p_outlier``), then any
    extra fields, then one data column **last** -- so its input width is
    ``n_params + 1``:

    - choice-probability network (CPN, no deadline):
      ``[*params, choice] -> log P(choice | params)``; the data column is the
      missing rows' ``response``, coded as in the model's ``choices``;
    - omission-probability network (OPN, deadline):
      ``[*params, deadline] -> log P(rt > deadline | params)``.

    HSSM builds both with ``params_only=False``. ``params_only=True`` is only
    for user-supplied callables that take the parameters alone; it is then
    invoked as ``f(None, *params)`` by `assemble_callables`. See
    lnccbrown/HSSM#1324 for the CPN contract and the documentation of
    `make_likelihood_callable` for the remaining arguments.
    """
    # AF-TODO: Remove this once clear that it is actually not needed
    if backend == "jax":
        if params_is_reg is None:
            raise ValueError(
                "You have chosen `jax` as the backend for "
                + "the missing data likelihood. "
                + "However, you have not provided any values to `params_is_reg`."
            )
        if params_only is None:
            raise ValueError(
                "You have chosen `jax` as the backend "
                + "for the missing data likelihood. "
                + "However, you have not provided any values to `params_only`."
            )

    # We assume that the missing data network is always approx_differentiable
    return make_likelihood_callable(
        loglik=loglik,
        loglik_kind="approx_differentiable",
        backend=backend,
        params_is_reg=params_is_reg,
        params_only=params_only,
    )


def assemble_callables(
    callable: pytensor.graph.Op | Callable,
    missing_data_callable: pytensor.graph.Op | Callable,
    params_only: bool | None,
    has_deadline: bool,
    params_is_trialwise: list[bool] | None = None,
) -> Callable:
    """Assemble the likelihood callables into a single callable.

    Parameters
    ----------
    callable
        The callable for the likelihood function.
    missing_data_callable
        The callable for the secondary network for the likelihood function.
    params_only
        Whether the missing-data likelihood takes only the model parameters
        (``f(None, *params)``). When ``False`` it takes a data column as its
        first argument: the deadline column when ``has_deadline`` is ``True``
        (omission networks, OPN), the response column otherwise
        (choice-probability networks, CPN). ONNX CPN/OPN artifacts consumed
        by HSSM always take that column as their last input, so HSSM passes
        ``params_only=False`` for both; ``True`` remains available for
        user-supplied callables that take only parameters.
    has_deadline
        Whether the last column of the data holds a per-trial deadline.
    params_is_trialwise : optional
        A list of booleans, one per entry in ``dist_params`` (model params +
        extra fields, excluding p_outlier), indicating whether each input is
        trial-wise.  Trialwise inputs are broadcast to ``(n_obs,)`` after
        squeezing; non-trialwise inputs are simply squeezed to scalars.
        When ``None``, all inputs are squeezed without broadcasting.
    """

    def likelihood_callable(data, *dist_params):
        """Compute the log-likelihoood of the model."""
        # Assuming the first column of the data is always rt
        data = pt.as_tensor_variable(data)

        # New in PyMC 5.16+: PyMC uses the signature of the RandomVariable to
        # determine the dimensions of the inputs to the likelihood function.
        # It automatically adds one additional dimension to our input variable
        # if it is a scalar. We need to squeeze this dimension out.
        #
        # For trialwise params we additionally broadcast to (n_obs,) so that
        # the vmapped JAX Ops always receive consistently sized arrays on
        # mapped axes. This also handles Bambi >= 0.17 intercept-only (1,)
        # shapes and the missing-data path where pt.squeeze can produce ()
        # scalars. Broadcasting in the symbolic graph lets PyTensor handle
        # gradient reduction automatically.
        n_obs = data.shape[0]
        if params_is_trialwise is not None:
            dist_params = [
                pt.broadcast_to(pt.squeeze(param), (n_obs,))
                if params_is_trialwise[i]
                else pt.squeeze(param)
                for i, param in enumerate(dist_params)
            ]
        else:
            dist_params = [pt.squeeze(param) for param in dist_params]

        # AF-TODO: This part actually overrides what
        #          is treated as missing to always be -999.0
        n_missing = pt.sum(pt.eq(data[:, 0], MISSING_RT)).astype(int)
        if n_missing == 0:
            raise ValueError("No missing data in the data.")

        observed_data = data[n_missing:, :]

        dist_params_observed = [
            param[n_missing:] if param.ndim >= 1 else param for param in dist_params
        ]

        dist_params_missing = [
            param[:n_missing] if param.ndim >= 1 else param for param in dist_params
        ]

        if has_deadline:
            # Omission rows: the OPN takes the deadline (last column) as its
            # last input, [theta..., deadline] -> log P(rt > deadline | theta).
            logp_observed = callable(observed_data[:, :-1], *dist_params_observed)
            missing_data = data[:n_missing, -1:]
        else:
            # Missing-RT rows: the CPN takes the observed choice (response
            # column) as its last input, [theta..., choice] -> log P(choice |
            # theta). See lnccbrown/HSSM#1324.
            logp_observed = callable(observed_data, *dist_params_observed)
            missing_data = data[:n_missing, 1:2]

        if params_only:
            # User-supplied callables that take only the parameters.
            logp_missing = missing_data_callable(None, *dist_params_missing)
        else:
            logp_missing = missing_data_callable(missing_data, *dist_params_missing)

        logp = pt.empty_like(data[:, 0], dtype=pytensor.config.floatX)
        logp = pt.set_subtensor(logp[n_missing:], logp_observed)
        logp = pt.set_subtensor(logp[:n_missing], logp_missing)
        return logp

    return likelihood_callable
