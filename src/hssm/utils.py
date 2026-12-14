"""Utility functions and classes.

HSSM has to reconcile with two representations: it's own representation as an HSSM and
the representation acceptable to Bambi. The two are not equivalent. This file contains
the Param class that reconcile these differences.

The Param class is an abstraction that stores the parameter specifications and turns
these representations in Bambi-compatible formats through convenience function
_parse_bambi().
"""

import contextlib
import functools
import itertools
import logging
import os
from typing import Any, Callable, Hashable, Literal

import bambi as bmb
import formulae as fm
import jax
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import xarray as xr
from bambi.terms import CommonTerm, GroupSpecificTerm, HSGPTerm, OffsetTerm

from .param.param import Param

_logger = logging.getLogger("hssm")


def _response_evaluate_new_data(model: bmb.Model, data: pd.DataFrame) -> np.ndarray:
    """Evaluate a model's response term against a new dataframe.

    Replaces ``bambi.utils.response_evaluate_new_data``, which was removed in the
    bambi rewrite. The logic is unchanged: rebuild the response side of the
    formula against ``data`` using the environment the model was created in.

    Parameters
    ----------
    model
        The bambi model whose response term is to be evaluated.
    data
        The dataframe to evaluate the response term against.

    Returns
    -------
    np.ndarray
        The evaluated response.
    """
    # `full_name` is the response term as formulae wrote it, which is what has to go
    # back into a formula. `name` is bambi's friendlier, transformation-stripped name.
    name = model.response_term.full_name
    # The parent parameter holds the model's full design matrices; going through it
    # avoids the deprecated `response_component` adapter.
    env = model.parameters[model.family.likelihood.parent].design.response.env

    # We add an intercept to have a valid formula, but it's not used
    design = fm.design_matrices(name + " ~ 1", data, env=env)
    return np.asarray(design.response)


def _get_alias_dict(
    model: bmb.Model, parent: Param, response_c: str, response_str: str
) -> dict[str, str | dict]:
    """Make a list of aliases.

    Iterates through a list of Param objects, and aliases a Bambi model's parameters
    to make it more HSSM-friendly.

    Parameters
    ----------
    model
        A Bambi model.
    parent
        The Param representation of the parent parameter.
    response_c
        The name of the response parameters in the c() format.
    response_str
        The name of the response parameters in the comma-separated format.

    Returns
    -------
    dict[str, str | dict]
        A dict that indicates how Bambi should alias its parameters.
    """
    parent_name = parent.name
    alias_dict: dict[str, Any] = {response_c: response_str}

    if len(model.conditional_parameters) == 1:
        if not parent.is_regression or (
            parent.is_regression and parent.formula is None
        ):
            alias_dict[parent_name] = f"{parent_name}_mean"
            alias_dict["Intercept"] = parent_name
        else:
            for name, term in model.parameters[parent_name].terms.items():
                if isinstance(
                    term, (CommonTerm, GroupSpecificTerm, HSGPTerm, OffsetTerm)
                ):
                    alias_dict[name] = f"{parent_name}_{name}"

        return alias_dict

    for component_name, component in model.conditional_parameters.items():
        if component_name == parent_name:
            alias_dict[component_name] = {}
            if not parent.is_regression:
                # Most likely this branch will not be reached
                alias_dict[component_name]["Intercept"] = f"{parent_name}_Intercept"
            else:
                for name, term in component.terms.items():
                    if isinstance(
                        term, (CommonTerm, GroupSpecificTerm, HSGPTerm, OffsetTerm)
                    ):
                        alias_dict[component_name] |= {name: f"{parent_name}_{name}"}
            break

    return alias_dict


def _compute_log_likelihood(
    model: bmb.Model,
    dt: xr.DataTree,
    data: pd.DataFrame | None,
    inplace: bool = True,
    compile_mode: str | None = None,
    random_seed: int | np.random.Generator | None = None,
) -> xr.DataTree | None:
    """Compute the model's log-likelihood.

    Parameters
    ----------
    model : bmb.Model
        The fitted Bambi model for which the log-likelihood is to be computed.
    dt : xr.DataTree
        The `DataTree` instance returned by `.fit()`.
    data : pandas.DataFrame or None
        An optional data frame with values for the predictors and the response on which
        the model's log-likelihood function is evaluated.
        If omitted, the original dataset is used.
    inplace : bool
        If True` it will modify `dt` in-place. Otherwise, it will return a copy of
        `dt` with the `log_likelihood` group added.
    compile_mode : str, optional
        PyTensor compilation mode for the response log-probability graph. JAX-backed
        HSSM models pass ``"JAX"`` so their custom likelihood Ops use their
        ``jax_funcify`` registrations instead of PyMC's default Numba linker.
    random_seed : optional
        Seed for the coefficients generated for new or unidentified groups in
        ``data``. See ``_compute_likelihood_params``.

    Returns
    -------
    xr.DataTree | None
    """
    # Get the aliased response name
    response_aliased_name = model.response_term.label

    if not inplace:
        dt = dt.copy(deep=True)

    # Populate `dt` with the likelihood parameters and collect them into one
    # posterior-like dataset. It does not make sense to compute the
    # log-likelihood omitting the group-specific components of the model, so
    # they are always included.
    posterior = _compute_likelihood_params(
        model, dt, data=data, include_group_specific=True, random_seed=random_seed
    )

    required_kwargs = {
        "model": model,
        "posterior": posterior,
        "data": data,
        "compile_mode": compile_mode,
    }

    if not model.family:
        raise ValueError("Model family is not defined. Cannot compute log-likelihood.")
    # bambi annotates `posterior` as a DataArray, but a DataTree's "posterior"
    # child is itself a DataTree, which is what it is handed and handles.
    # pyrefly: ignore[bad-argument-type]
    log_likelihood_out = log_likelihood(model.family, **required_kwargs).to_dataset(
        name=response_aliased_name
    )

    # Drop the existing log_likelihood group if it exists
    if "log_likelihood" in dt:
        _logger.warning("Replacing existing log_likelihood group in dt.")
        del dt["log_likelihood"]

    log_likelihood_out = log_likelihood_out.assign_attrs(
        modeling_interface="bambi", modeling_interface_version=bmb.__version__
    )

    # Assign the log-likelihood group to the DataTree object
    dt["log_likelihood"] = log_likelihood_out
    return dt


def _compute_likelihood_params(
    model: bmb.Model,
    dt: xr.DataTree,
    data: pd.DataFrame | None = None,
    include_group_specific: bool = True,
    random_seed: int | np.random.Generator | None = None,
) -> xr.Dataset:
    """Evaluate the likelihood parameters and gather them into one dataset.

    bambi no longer stores the (trial-wise) likelihood parameters while sampling;
    they are evaluated on demand with ``Model.predict(kind="response_params")``.
    In sample, bambi adds them to the ``posterior`` group of ``dt``. Out of sample
    (``data`` given), bambi writes them to a ``predictions`` group instead, while
    the marginal parameters stay in ``posterior``; that group is only an
    intermediate here, so it is removed from ``dt`` again.

    Parameters
    ----------
    model : bmb.Model
        The fitted bambi model.
    dt : xr.DataTree
        The trace returned by ``.fit()``. Modified in place.
    data : pandas.DataFrame or None
        Optional data frame on which to evaluate the likelihood parameters. If
        omitted, the original dataset is used.
    include_group_specific : bool
        Whether the group-specific effects contribute to the parameters.
    random_seed : optional
        Seed for bambi's prediction machinery. It fixes the coefficients that are
        generated for new or unidentified groups in ``data``; fitted groups are
        deterministic given the posterior.

    Returns
    -------
    xr.Dataset
        A dataset with every posterior variable, where the trial-wise likelihood
        parameters have been evaluated on ``data`` (or on the original dataset).
    """
    model.predict(
        dt,
        kind="response_params",
        data=data,
        inplace=True,
        include_group_specific=include_group_specific,
        random_seed=random_seed,
    )
    posterior = dt["posterior"].to_dataset()

    if data is None:
        return posterior

    predictions = dt["predictions"].to_dataset()
    for group in ("predictions", "predictions_constant_data"):
        if group in dt:
            del dt[group]

    # The posterior may still carry in-sample versions of the trial-wise
    # parameters (from a previous `predict`); those have the wrong `__obs__`
    # length, so they are replaced by the out-of-sample ones.
    posterior = posterior.drop_dims("__obs__", errors="ignore")
    return posterior.merge(predictions, compat="override")


def _expand_array(x: np.ndarray, ndim: int) -> np.ndarray:
    """Append trailing axes to ``x`` until it has ``ndim`` dimensions.

    Draws of a trial-wise parameter have shape ``(chain, draw, n_obs)`` while
    draws of a scalar parameter have shape ``(chain, draw)``. Appending a trailing
    axis to the latter makes both broadcast inside ``pm.logp``.
    """
    if x.ndim >= ndim:
        return x
    return np.expand_dims(x, tuple(range(x.ndim, ndim)))


def _make_dist_kwargs_and_coords(
    family: bmb.Family,
    model: bmb.Model,
    posterior: xr.Dataset,
    **kwargs,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Map the likelihood parameters to posterior draws, plus the response coords.

    A port of the ``Family._make_dist_kwargs_and_coords`` helper that bambi
    removed in its rewrite; HSSM still evaluates the log-likelihood draw by draw and
    needs the parameters as plain arrays.

    Parameters
    ----------
    family : bmb.Family
        The model family; its likelihood lists the parameters to collect.
    model : bmb.Model
        The bambi model, used to resolve parameter aliases and fixed values.
    posterior : xr.Dataset
        Posterior draws, including the evaluated trial-wise parameters (see
        ``_compute_likelihood_params``).
    kwargs :
        Extra distribution arguments that do not appear in the posterior.

    Returns
    -------
    tuple[dict[str, np.ndarray], dict[str, Any]]
        The keyword arguments for the response distribution, each broadcast to
        ``(chain, draw, ...)``, and the ``chain``, ``draw`` and ``__obs__``
        coordinates of the response.
    """
    kwargs.pop("data", None)
    dont_reshape = kwargs.pop("dont_reshape", [])

    params_coords: dict[Hashable, Any] = {}

    for param in family.likelihood.params:
        # The posterior uses aliases, but the PyMC distribution wants the
        # parameter names.
        parameter = model.parameters[param]
        var_name = parameter.label

        if var_name in posterior:
            kwargs[param] = posterior[var_name].to_numpy()
            params_coords.update(posterior[var_name].coords)
        elif isinstance(getattr(parameter, "prior", None), (int, float)):
            kwargs[param] = np.asarray(parameter.prior)
        else:
            raise ValueError(
                f"Likelihood parameter '{param}' ('{var_name}') was not found in the "
                "posterior. This error shouldn't have happened!"
            )

    ndims_max = max(x.ndim for x in kwargs.values())
    for key, values in kwargs.items():
        if key not in dont_reshape:
            kwargs[key] = _expand_array(values, ndims_max)

    coords = {name: params_coords[name] for name in ("chain", "draw", "__obs__")}

    return kwargs, coords


def log_likelihood(
    family: bmb.Family,
    model: bmb.Model,
    posterior: xr.Dataset,
    data: pd.DataFrame | None = None,
    compile_mode: str | None = None,
    **kwargs,
) -> xr.DataArray:
    """Evaluate the model log-likelihood.

    This is a variation on the `bambi.utils.log_likelihood` function that
    loops over the chains and draws to evaluate the log-likelihood for each
    instead of attempting to batch the computation as is done in the orignal.

    Parameters
    ----------
    model : bambi.Model
        The model
    posterior : xr.Dataset
        The xarray dataset that contains the draws for
        all the parameters in the posterior.
        It must contain the parameters that are needed
        in the distribution of the response, or
        the parameters that allow to derive them.
    compile_mode : str, optional
        PyTensor compilation mode for the response log-probability graph.
    kwargs :
        Parameters that are used to get draws but do
        not appear in the posterior object or
        other configuration parameters.
        For instance, the 'n' in binomial models and multinomial models.

    Returns
    -------
    xr.DataArray
        A data array with the value of the log-likelihood
        for each chain, draw, and value of the response variable.
    """
    # Child classes pass "y_values" through the "y" kwarg
    y_values = kwargs.pop("y", None)

    response_term = model.response_term
    # HSSM builds its own response, so Bambi's multi-column responses are
    # refused here instead of re-implementing Bambi's PyMC backend (#1452).
    if any(
        getattr(response_term, flag, False)
        for flag in ("is_constrained", "is_truncated", "is_censored")
    ):
        raise NotImplementedError(
            "`log_likelihood` does not support Bambi's `constrained(...)`, "
            "`truncated(...)` and `censored(...)` responses."
        )

    # Get the values of the outcome variable
    if y_values is None:  # when it's not handled by the specific family
        if data is None:
            y_values = np.squeeze(response_term.data)
        else:
            y_values = _response_evaluate_new_data(model, data)

    response_dist = get_response_dist(model.family)
    kwargs, coords = _make_dist_kwargs_and_coords(family, model, posterior, **kwargs)

    # If it's multivariate, it's going to have a fourth coord,
    # but we actually don't need it. We just need "chain", "draw", "__obs__"
    coords = dict(list(coords.items())[:3])

    n_chains = len(coords["chain"])
    n_draws = len(coords["draw"])
    output_array = np.zeros((n_chains, n_draws, len(y_values)))
    kwargs_prep = {key_: val[0][0] for key_, val in kwargs.items()}
    shape_dict = {key_: val.shape for key_, val in kwargs_prep.items()}
    pt_dict = {
        key_: (pt.vector(key_, shape=((1,) if val[0] == 1 else (None,))))
        for key_, val in shape_dict.items()
    }

    # Compile likelihood function.
    # on_unused_input="ignore" is needed because fixed-vector parameters
    # are substituted with constants inside HSSMDistribution.logp(), making
    # the corresponding input variable unused in the compiled graph.
    # pyrefly: ignore[no-matching-overload]
    rv_logp = pm.logp(response_dist.dist(**pt_dict), y_values)
    logp_compiled = pm.compile(
        [val for key_, val in pt_dict.items()],
        rv_logp,
        mode=compile_mode,
        allow_input_downcast=True,
        on_unused_input="ignore",
    )

    # Loop through chain and draws by position: the coordinate values need not
    # be 0, 1, ..., e.g. once burn-in draws are dropped or the trace is thinned.
    for i_chain, i_draw in itertools.product(range(n_chains), range(n_draws)):
        kwargs_tmp = {
            key_: (
                val[i_chain, i_draw, ...]
                if (val.shape[0] == n_chains and val.shape[1] == n_draws)
                else val[0, 0, ...]
            )
            for key_, val in kwargs.items()
        }

        output_array[i_chain, i_draw, :] = logp_compiled(**kwargs_tmp)

    # output_array
    return xr.DataArray(output_array, coords=coords)


def get_response_dist(family: bmb.Family) -> type[pm.Distribution]:
    """Get the PyMC distribution for the response.

    Parameters
    ----------
    family : bambi.Family
        The family for which the response distribution is wanted

    Returns
    -------
    type[pm.Distribution]
        The response distribution class
    """
    mapping = {"Cumulative": pm.Categorical, "StoppingRatio": pm.Categorical}

    if family.likelihood.dist:
        dist = family.likelihood.dist
    elif family.likelihood.name in mapping:
        dist = mapping[family.likelihood.name]
    else:
        dist = getattr(pm, family.likelihood.name)
    return dist


def set_floatX(dtype: Literal["float32", "float64"], update_jax: bool = True):
    """Set float types for pytensor and Jax.

    Often we wish to work with a specific type of float in both PyTensor and JAX.
    This function helps set float types in both packages.

    Parameters
    ----------
    dtype
        Either `float32` or `float64`. Float type for pytensor (and jax if `jax=True`).
    update_jax : optional
        Whether this function also sets float type for JAX by changing the
        `jax_enable_x64` setting in JAX config. Defaults to True.

    Notes
    -----
    With `dtype="float32"` and `update_jax=True`, JAX's
    `jax_default_matmul_precision` is also set to `"highest"`, unless you have
    already chosen a precision (through the `JAX_DEFAULT_MATMUL_PRECISION`
    environment variable or `jax.config.update`). JAX's default runs float32
    matrix multiplications on NVIDIA GPUs from Ampere on as TF32, whose 10-bit
    mantissa can stall NUTS on LAN likelihoods. On TPUs, `"highest"` likewise
    replaces JAX's default of bfloat16 matrix multiplications. On CPUs the
    setting changes nothing. Full float32 costs speed: on one RTX A5000, a LAN
    log-likelihood and its gradient on 10,000 or more trials took about 1.3x as
    long as under TF32, and data-center GPUs (A100, H100), whose TF32
    throughput is much higher than their float32 throughput, can lose more. To
    trade precision for speed, set `JAX_DEFAULT_MATMUL_PRECISION=tensorfloat32`
    before importing JAX. Calling
    `jax.config.update("jax_default_matmul_precision", "tensorfloat32")` after
    this function works too, but only in the current process (see below).

    The precision is also written to the environment (`floatX` into
    `PYTENSOR_FLAGS`, and JAX's matmul precision into
    `JAX_DEFAULT_MATMUL_PRECISION`). Processes started afterwards, such as
    PyMC's chains under the `"spawn"` or `"forkserver"` start method, are fresh
    interpreters that read these settings from the environment. A forkserver that
    is already running keeps the environment it started with, so call this
    function before the first multi-process PyMC fit. A `jax.config.update`
    after this function does not reach the environment, so the workers keep the
    precision written here; the environment variable set before importing JAX
    covers both. With `update_jax=False`, `PYTENSOR_FLAGS` still carries
    `floatX`, and PyTensor's JAX dispatch sets `jax_enable_x64` from it in the
    workers, so float32 turns x64 off there.
    """
    if dtype not in ["float32", "float64"]:
        raise ValueError('`dtype` must be either "float32" or "float64".')

    pytensor.config.floatX = dtype
    _logger.info("Setting PyTensor floatX type to %s.", dtype)
    # A fresh interpreter imports PyTensor with floatX from PYTENSOR_FLAGS, and
    # PyTensor's JAX dispatch then sets jax_enable_x64 from it.
    flags = [
        flag
        for flag in os.environ.get("PYTENSOR_FLAGS", "").split(",")
        if flag.strip() and flag.split("=")[0].strip() != "floatX"
    ]
    os.environ["PYTENSOR_FLAGS"] = ",".join([*flags, f"floatX={dtype}"])

    if update_jax:
        jax_enable_x64 = dtype == "float64"
        jax.config.update("jax_enable_x64", jax_enable_x64)

        _logger.info(
            'Setting "jax_enable_x64" to %s. '
            + "If this is not intended, please set `jax` to False.",
            jax_enable_x64,
        )

        # None: nobody has chosen a precision, so JAX would use TF32 on GPUs.
        if dtype == "float32" and jax.config.jax_default_matmul_precision is None:
            jax.config.update("jax_default_matmul_precision", "highest")
            _logger.info(
                'Setting "jax_default_matmul_precision" to "highest" '
                "(full float32 matrix multiplications, no TF32 on GPUs)."
            )
        if precision := jax.config.jax_default_matmul_precision:
            os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = precision


def _print_prior(term: CommonTerm | GroupSpecificTerm) -> str:
    """Make the output string of a term.

    If prior is a float, print x: prior. Otherwise, print x ~ prior.

    Parameters
    ----------
    term
        A BaseTerm in Bambi

    Returns
    -------
        A string representing the term_name ~ prior pair
    """
    term_name = term.alias or term.name
    prior = term._prior

    if isinstance(prior, float):
        return f"        {term_name}: {prior}"

    return f"        {term_name} ~ {prior}"


def _generate_random_indices(
    n_samples: int | float | None,
    n_draws: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray | None:
    """Generate random indices for sampling an InferenceData object.

    Parameters
    ----------
    n_samples
        When an interger >= 1, the number of samples to be extracted from the draw
        dimension. If this integer is larger than n_draws, returns None, which means
        all samples are extracted. When a float between 0 and 1, the proportion of
        samples to be extracted from the draw dimension. If this proportion is very
        small, at least one sample will be drawn. When None, returns None.
    n_draws
        The number of total draws in the InferenceData object.
    rng
        A seeded Generator to draw the indices from. When None (default), the
        global NumPy RNG is used, preserving the legacy unseeded behavior.

    Returns
    -------
    np.ndarray
        A 2D array of shape (n_chains, n_draws) with random indices or None, which means
        using the entire dataset without random sampling.
    """
    if n_draws <= 0:
        raise ValueError("n_draws must be >= 1.")

    if n_samples is None:
        return None

    if n_samples > n_draws:
        _logger.warning("n_samples > n_draws. Using the entire dataset.")
        return None

    if isinstance(n_samples, float):
        if n_samples <= 0 or n_samples > 1:
            raise ValueError("When a float, n_samples must be between 0 and 1.")
        n_samples = max(int(n_samples * n_draws), 1)

    if n_samples < 1:
        raise ValueError("When an int, n_samples must be >= 1.")

    choice = rng.choice if rng is not None else np.random.choice
    sampling_indices = choice(n_draws, size=n_samples, replace=False)

    return sampling_indices


def _random_sample(
    data: xr.DataArray | xr.Dataset,
    n_samples: int | float | None,
    rng: np.random.Generator | None = None,
) -> xr.DataArray | xr.Dataset:
    """Randomly sample a DataArray or Dataset.

    Parameters
    ----------
    data
        A DataArray or Dataset to be sampled.
    n_samples
        When an interger >= 1, the number of samples to be extracted from the draw
        dimension. If this integer is larger than n_draws, returns None, which means
        all samples are extracted. When a float between 0 and 1, the proportion of
        samples to be extracted from the draw dimension. If this proportion is very
        small, at least one sample will be drawn. When None, returns None.
    rng
        A seeded Generator for the draw selection; None keeps the legacy
        global-RNG behavior.

    Returns
    -------
    xr.DataArray | xr.Dataset
        The sampled InferenceData object.
    """
    n_draws = data.draw.size
    sampling_indices = _generate_random_indices(n_samples, n_draws, rng=rng)

    if sampling_indices is None:
        return data
    return data.isel(draw=sampling_indices)


def _rearrange_data(data: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
    """Rearrange a dataframe so that missing values are on top.

    Missing values are coded as -999.0 in the ``rt`` column of a dataframe (its
    first column if it has no ``rt`` column) and in the first column of an array.

    Parameters
    ----------
    df
        The dataframe or numpy array to be rearranged.

    Returns
    -------
    pd.DataFrame | np.ndarray
        The rearranged dataframe.
    """
    if isinstance(data, pd.DataFrame):
        # `rt` need not be the first column, e.g. after a `participant_id` column.
        rt = data["rt"] if "rt" in data.columns else data.iloc[:, 0]
        # `fillna`: with a nullable dtype, `pd.NA` compares to `pd.NA`, and such a row
        # would fall out of both splits below.
        missing_indices = (rt == -999.0).fillna(False)
        split_missing = data.loc[missing_indices, :]
        split_not_missing = data.loc[~missing_indices, :]

        return pd.concat([split_missing, split_not_missing])

    missing_indices = data[:, 0] == -999.0
    split_missing = data[missing_indices, :]
    split_not_missing = data[~missing_indices, :]

    return np.concatenate([split_missing, split_not_missing])


def _split_array(data: np.ndarray | list[int], divisor: int) -> list[np.ndarray]:
    num_splits = len(data) // divisor + (1 if len(data) % divisor != 0 else 0)
    return [tmp.astype(int) for tmp in np.array_split(data, num_splits)]


def check_data_for_rl(
    data: pd.DataFrame,
    participant_id_col: str = "participant_id",
    trial_id_col: str = "trial_id",
) -> tuple[pd.DataFrame, int, int]:
    """Check if the data is suitable for Reinforcement Learning (RL) models.

    Parameters
    ----------
    data : pd.DataFrame
        The data to check.
    participant_id_col : str
        The name of the column containing participant IDs.
    trial_id_col : str
        The name of the column containing trial IDs.

    Returns
    -------
    tuple[pd.DataFrame, int, int]
        A tuple containing the cleaned data, number of participants,
        and number of trials.
    """
    if participant_id_col not in data.columns:
        raise ValueError(f"Column '{participant_id_col}' not found in data.")
    if trial_id_col not in data.columns:
        raise ValueError(f"Column '{trial_id_col}' not found in data.")

    sorted_data = data.sort_values(
        by=[participant_id_col, trial_id_col], ignore_index=True
    )

    n_participants = data[participant_id_col].nunique()
    trials_by_participant = sorted_data.groupby(participant_id_col)[trial_id_col].size()

    if not np.all(trials_by_participant == trials_by_participant.iloc[0]):
        raise ValueError("All participants must have the same number of trials.")

    n_trials = trials_by_participant.iloc[0]

    return sorted_data, n_participants, n_trials


def predictive_dt_to_dataframe(
    dt: xr.DataTree,
    predictive_group: Literal[
        "posterior_predictive", "prior_predictive"
    ] = "posterior_predictive",
    response_str: str = "rt,response",
    response_dim: str = "rt,response_dim",
) -> pd.DataFrame:
    """Convert a predictive DataTree object to a dataframe.

    Parameters
    ----------
    dt : xr.DataTree
        The DataTree object to convert.
    predictive_group : Literal["posterior_predictive", "prior_predictive"]
        The predictive group to convert.
    response_str
        Comma-separated physical response column names in configured order.
    response_dim
        Name of the vector response coordinate. Scalar responses have no such
        coordinate.

    Returns
    -------
    pd.DataFrame:
        A dataframe with the predictive samples.
    """
    predictive = dt[predictive_group].ds[response_str]
    df = predictive.to_dataframe().reset_index()
    response_names = response_str.split(",")
    if response_dim not in df.columns:
        if any(dim not in {"chain", "draw", "__obs__"} for dim in predictive.dims):
            raise ValueError(
                f"Predictive response coordinate {response_dim!r} is missing."
            )
        return df.loc[:, ["chain", "draw", "__obs__", response_str]].rename(
            columns={response_str: response_names[0]}
        )

    df_wide = df.pivot_table(
        index=["chain", "draw", "__obs__"], columns=response_dim, values=response_str
    ).reset_index()

    df_wide.columns.name = None
    df_wide = df_wide.rename(columns=dict(enumerate(response_names)))
    return df_wide


class SuppressOutput:
    """Context manager for suppressing output.

    This context manager redirects both stdout and stderr to `os.devnull`,
    effectively silencing all output during the execution of the block.
    It also disables logging by setting the logging level to `CRITICAL`.

    Examples
    --------
    >>> with SuppressOutput():
    ...     grad_func = pytensor.function(
    ...         [v, a, z, t],
    ...         grad,
    ...         mode=nan_guard_mode,
    ...     )

    Methods
    -------
    __enter__()
        Redirects stdout and stderr, and disables logging.

    __exit__(exc_type, exc_value, traceback)
        Restores stdout, stderr, and logging upon exit.
    """

    def __enter__(self):  # noqa: D105
        self._null_file = open(os.devnull, "w")
        self._stdout_context = contextlib.redirect_stdout(self._null_file)
        self._stderr_context = contextlib.redirect_stderr(self._null_file)
        self._stdout_context.__enter__()
        self._stderr_context.__enter__()
        logging.disable(logging.CRITICAL)  # Disable logging

    def __exit__(self, exc_type, exc_value, traceback):  # noqa: D105
        self._stdout_context.__exit__(exc_type, exc_value, traceback)
        self._stderr_context.__exit__(exc_type, exc_value, traceback)
        self._null_file.close()
        logging.disable(logging.NOTSET)  # Re-enable logging


def annotate_function(**kwargs):
    """Attach arbitrary metadata as attributes to a function.

    Parameters
    ----------
    **kwargs
        Arbitrary keyword arguments to attach as attributes.

    Returns
    -------
    Callable
        Decorator that adds metadata attributes to the wrapped function.
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **inner_kwargs):
            return func(*args, **inner_kwargs)

        for key, value in kwargs.items():
            setattr(wrapper, key, value)
        return wrapper

    return decorator
