"""HSSM: Hierarchical Sequential Sampling Models.

A package based on pymc and bambi to perform Bayesian inference for hierarchical
sequential sampling models.

This file defines the entry class HSSM.
"""

import logging
from copy import deepcopy
from inspect import isclass
from os import PathLike
from typing import TYPE_CHECKING, Any, Callable, Literal
from typing import cast as typing_cast

import bambi as bmb
import numpy as np
import pandas as pd
import pymc as pm

from hssm import tracking
from hssm._types import LoglikKind, SupportedModels
from hssm.defaults import (
    INITVAL_JITTER_SETTINGS,
    MissingDataNetwork,
    missing_data_networks_suffix,
)
from hssm.distribution_utils import (
    assemble_callables,
    make_distribution,
    make_likelihood_callable,
    make_missing_data_callable,
)
from hssm.distribution_utils.onnx_utils.model import load_onnx_model
from hssm.modelconfig import DEPRECATED_MODEL_LOGLIK_KINDS, resolve_model_name
from hssm.utils import (
    _rearrange_data,
)

from .base import HSSMBase
from .config import Config, ModelConfig

if TYPE_CHECKING:
    from pytensor.graph.op import Op

_logger = logging.getLogger("hssm")

# The data column each missing-data network takes as its last input.
_MISSING_DATA_NETWORK_LAST_INPUT: dict[MissingDataNetwork, tuple[str, str]] = {
    MissingDataNetwork.CPN: ("CPN", "the observed choice"),
    MissingDataNetwork.OPN: ("OPN", "the deadline"),
}


def _check_missing_data_network_input_width(
    loglik_missing_data: "Op | Callable[..., Any] | PathLike | str",
    network: MissingDataNetwork,
    n_params: int,
) -> None:
    """Reject an ONNX missing-data network whose input width is not n_params + 1.

    CPN and OPN artifacts take one data column (the observed choice, resp. the
    deadline) as their last input, after the model parameters and the extra
    fields; see lnccbrown/HSSM#1324. Only ONNX artifacts (a path or Hub file
    name) are checked; callables and Ops are the user's responsibility. A
    symbolic batch axis is skipped (the feature width is still checked); other
    symbolic dimensions are left to the loader's own check.
    The artifact is loaded once more by `make_missing_data_callable` afterwards
    (a Hub download is cached, so this costs one extra ``onnx.load``).
    """
    if network not in _MISSING_DATA_NETWORK_LAST_INPUT:
        return
    if not isinstance(loglik_missing_data, (str, PathLike)):
        return

    onnx_model = load_onnx_model(loglik_missing_data)
    dims = [
        dim.dim_value for dim in onnx_model.graph.input[0].type.tensor_type.shape.dim
    ]
    if len(dims) > 1 and dims[0] <= 0:
        dims = dims[1:]  # symbolic batch axis: the feature width is still known
    if not dims or any(dim <= 0 for dim in dims):
        return
    width = int(np.prod(dims))
    expected = n_params + 1
    if width == expected:
        return

    label, last_input = _MISSING_DATA_NETWORK_LAST_INPUT[network]
    raise ValueError(
        f"{label} artifacts take {last_input} as their last input since HSSM "
        f"0.6.0 (input width n_params + 1 = {expected}); this network has input "
        f"width {width}. See https://github.com/lnccbrown/HSSM/issues/1324."
    )


# NOTE: Temporary mapping from old sampler names to new ones in bambi 0.16.0
_new_sampler_mapping: dict[str, Literal["pymc", "numpyro", "blackjax"]] = {
    "mcmc": "pymc",
    "nuts_numpyro": "numpyro",
    "nuts_blackjax": "blackjax",
}


class HSSM(HSSMBase):
    """The basic Hierarchical Sequential Sampling Model (HSSM) class.

    Parameters
    ----------
    data
        A pandas DataFrame containing the physical response columns declared in
        `hssm.ModelConfig.response`, plus any configured extra fields. Built-in RT
        models typically use the columns "rt" and "response".
    model
        The name of the model to use. Currently supported models are "ddm", "ddm_sdv",
        "full_ddm", "angle", "levy", "ornstein", "weibull",
        "race_no_bias_angle_4",
        "ddm_seq2_no_bias", "gamma_drift", "gamma_drift_angle". If any other string
        is passed, the model will be considered custom, in which case `loglik` and
        `loglik_kind` have to be provided by the user. If ssm-simulators knows the
        name (one of its built-in models, or a model registered with
        `ssms.config.register_model_config`), `list_params`, `bounds` and `choices`
        default to its ssm-simulators config; otherwise `model_config` has to
        provide at least `list_params`.
    choices : optional
        Legacy shorthand for the allowed labels of one categorical non-RT response.
        An integer gives the number of choices: `2` means [-1, 1] and `n > 2` means
        [0, 1, ..., n - 1]. A list or tuple gives the labels directly. Defaults to
        the model's choices. For supported models this argument is ignored unless
        `model_config` is also passed; choices in `model_config` take precedence.
        Omit this argument when declaring `model_config.response_domains`.
    include : optional
        A list of dictionaries specifying parameter specifications to include in the
        model. If left unspecified, defaults will be used for all parameter
        specifications. Defaults to None.

        In a regression's ``"prior"`` dictionary, each key is a term of the
        formula and each value is a number, a ``bmb.Prior``, or a dict spec
        (with a ``"name"`` key) that is converted to one. The exception is
        ``hsgp(...)`` terms: bambi requires their prior to be a *dictionary*
        mapping covariance-function parameters (e.g. ``"sigma"``, ``"ell"``)
        to priors or numbers, so such values are passed through as dicts.
        Omitting the ``hsgp(...)`` key defers to bambi's automatic HSGP priors.
    model_config : optional
        A `hssm.config.BaseModelConfig` / `hssm.config.Config`
        instance or a ``dict`` with model configuration information. The
        constructor accepts a typed ``ModelConfig`` or a plain ``dict``; when a
        ``dict`` is provided the library will build a typed `Config`
        via the factory function. If ``None`` is provided, defaults will be
        used where available. Fields for this config are usually:

        - `"list_params"`: a list of parameters indicating the parameters of the model.
            The order in which the parameters are specified in this list is important.
            Values for each parameter will be passed to the likelihood function in this
            order.
        - `"backend"`: Only used when `loglik_kind` is `approx_differentiable` and
            an onnx file is supplied for the likelihood approximation network (LAN).
            Valid values are `"jax"` or `"pytensor"`. It determines whether the LAN in
            ONNX should be converted to `"jax"` or `"pytensor"`. If not provided,
            `jax` will be used for maximum performance.
        - `"default_priors"`: A `dict` indicating the default priors for each parameter.
        - `"bounds"`: A `dict` indicating the boundaries for each parameter. In the case
            of LAN, these bounds are training boundaries.
        - `"ndt_edge_shift"`: Optional. A `dict` with keys `"param"` and `"scale"`
            declaring that the likelihood's support starts at `t - scale * param`
            rather than at `t`, so that only response times at or below that edge
            are floored. Overrides the declaration bundled with the likelihood.
        - `"rv"`: Optional. Can be a `RandomVariable` class containing the user's own
            `rng_fn` function for sampling from the distribution that the user is
            supplying. If not supplied, HSSM will automatically generate a
            `RandomVariable` using the simulator identified by `model` from the
            `ssm_simulators` package. If `model` is not supported in `ssm_simulators`,
            a warning will be raised letting the user know that sampling from the
            `RandomVariable` will result in errors.
        - `"extra_fields"`: Optional. A list of strings indicating the additional
            columns in `data` that will be passed to the likelihood function for
            calculation. This is helpful if the likelihood function depends on data
            other than the observed data and the parameter values.
    loglik : optional
        A likelihood function. Defaults to None. Requirements are:

        1. if `loglik_kind` is `"analytical"` or `"blackbox"`, a pm.Distribution, a
           pytensor Op, or a Python callable can be used. Signatures are:
            - `pm.Distribution`: needs to have parameters specified exactly as listed in
            `list_params`
            - `pytensor.graph.Op` and `Callable`: needs to accept the parameters
            specified exactly as listed in `list_params`
        2. If `loglik_kind` is `"approx_differentiable"`, then in addition to the
            specifications above, a `str` or `Pathlike` can also be used to specify a
            path to an `onnx` file. If a `str` is provided, HSSM will first look locally
            for an `onnx` file. If that is not successful, HSSM will try to download
            that `onnx` file from Hugging Face hub.
        3. It can also be `None`, in which case a default likelihood function will be
            used
    loglik_kind : optional
        A string that specifies the kind of log-likelihood function specified with
        `loglik`. Defaults to `None`. Can be one of the following:

        - `"analytical"`: an analytical (approximation) likelihood function. It is
            differentiable and can be used with samplers that requires differentiation.
        - `"approx_differentiable"`: a likelihood approximation network (LAN) likelihood
            function. It is differentiable and can be used with samplers that requires
            differentiation.
        - `"blackbox"`: a black box likelihood function. It is typically NOT
            differentiable.
        - `None`, in which a default will be used. For `ddm` type of models, the default
            will be `analytical`. For other models supported, it will be
            `approx_differentiable`. If the model is a custom one, a ValueError
            will be raised.
    p_outlier : optional
        The fixed lapse probability or the prior distribution of the lapse probability.
        Defaults to a fixed value of 0.05. When `None`, the lapse probability will not
        be included in estimation.
    lapse : optional
        The lapse distribution. This argument is required only if `p_outlier` is not
        `None`. Defaults to Uniform(0.0, 20.0). The lapse process is mixed into the
        likelihood with weight `p_outlier`, marginalised per row type: observed
        rows use the lapse density at the observed `rt`; missing-RT rows (choice
        observed, no deadline) use `1 / n_choices`; omission rows (deadline) use
        the lapse survival probability at the deadline. Choice-only models accept
        only the uniform lapse over choices, `1 / n_choices`, which is their
        default; any other value raises a `ValueError`.
    global_formula : optional
        A string that specifies a regressions formula which will be used for all model
        parameters. If you specify parameter-wise regressions in addition, these will
        override the global regression for the respective parameter.
    link_settings : optional
        A preset for regression parameters whose link is not specified explicitly.
        Helpful for hierarchical models where sampling might get stuck or become very
        slow. Can be one of the following:

        - `"log_logit"`: uses identity for bounds `(-inf, inf)`, log for
        `(0, inf)`, and generalized logit when both bounds are finite.
        - `None`: uses the `"identity"` link unless a regression parameter specifies
        another link. A bounded parameter used in a regression with the identity link
        does not have its bounds built into the parameterization: a draw that puts any
        observation's value outside them is penalised by the likelihood rather than
        mapped back inside. This is usually harmless when the parameter sits well
        inside its bounds. If you see divergences, `"log_logit"` composes the
        regression on the link scale (it also changes the generated default priors).

        Explicit per-parameter links take precedence. Parameters without a regression
        formula have no linear predictor and are unaffected. Defaults to `None`.
    prior_settings : optional
        A preset for generated regression-term priors. Helpful for hierarchical models
        where sampling might get stuck or become very slow. Can be one of the
        following:

        - `"safe"`: fills eligible missing common and group-specific regression-term
        priors with HSSM's weakly informative defaults. An identity-link intercept
        of a parameter with finite bounds gets a Normal centered in the bounds,
        with an SD of a quarter of their width (`ddm`, `ddm_sdv` and `full_ddm`
        without a LAN likelihood use HDDM-based priors instead). If the bounds are
        much wider than the parameter's plausible values, that prior is nearly
        flat: give the parameter an explicit `prior`.
        - `None`: leaves missing regression-term priors to Bambi. This is not
        recommended for hierarchical models.

        Explicit regression-term priors take precedence. This setting does not alter
        explicit, model-configuration, or bounds-derived priors for parameters without
        a regression formula. Defaults to `"safe"`.
    extra_namespace : optional
        Additional user supplied variables with transformations or data to include in
        the environment where the formula is evaluated. Defaults to `None`.
    missing_data : optional
        Specifies whether the model should handle missing data. Can be a `bool` or a
        `float`. If `False`, and if the `rt` column contains in the data -999.0,
        the model will drop these rows and produce a warning. If `True`, the model will
        treat code -999.0 as missing data. If a `float` is provided, the model will
        treat this value as the missing data value. Defaults to `False`.
    deadline : optional
        Specifies whether the model should handle deadline data. Can be a `bool` or a
        `str`. If `False`, the model will not do nothing even if a deadline column is
        provided. If `True`, the model will treat the `deadline` column as deadline
        data. If a `str` is provided, the model will treat this value as the name of the
        deadline column. Defaults to `False`.
    loglik_missing_data : optional
        A likelihood function for missing data. Please see the `loglik` parameter to see
        how to specify the likelihood function this parameter. If nothing is provided,
        a default likelihood function will be used. This parameter is required only if
        either `missing_data` or `deadline` is not `False`. Defaults to `None`.

        The network follows the same single-trial input convention as the main
        likelihood, with the model parameters (in `list_params` order, without
        `p_outlier`) followed by any `extra_fields` and then one data column
        **last**:

        - without a deadline (choice-probability network, CPN):
          `[θ..., choice] -> log P(choice | θ)`; HSSM passes each missing-RT
          row's `response`, coded exactly as in `choices` (no remapping), so
          such rows must carry a valid response;
        - with a deadline (omission-probability network, OPN):
          `[θ..., deadline] -> log P(rt > deadline | θ)`.

        Either way the input width is `n_params + 1`; an ONNX network of a
        different width is rejected at construction. A user-supplied callable
        that takes only the parameters is still supported at the
        `hssm.distribution_utils` level via `params_only=True`.
    process_initvals : optional
        If `True`, the model will process the initial values. Defaults to `True`.
        Processing also clamps a default initial value that falls outside its
        parameter's declared `bounds` to a point just inside them; initial values
        you supply yourself are used as given.
    initval_jitter : optional
        The jitter value for the initial values. Defaults to `0.01`.
    **kwargs
        Additional arguments passed to the `bmb.Model` object. Most notably
        ``noncentered``, which controls the centered vs. non-centered
        parameterization of group-specific (hierarchical) terms: ``True``
        (bambi's default) requests non-centering and ``False`` requests centered.
        Safe generated group-only terms that own a population location may be
        centered term by term, with a warning, when current bambi cannot preserve
        that location under non-centering. A ``dict`` keyed by HSSM parameter name
        (e.g. ``{"v": False, "a": True}``) sets it per parameter; an unknown
        key raises at construction. A per-prior ``noncentered`` field (inside
        a prior ``dict`` or on an ``hssm.Prior``) overrides the model-level
        value for that term (precedence: per-prior > model-level dict >
        default ``True``). Only affects parameters that have a group-specific
        term (e.g. ``... + (1|participant_id)``); setting it for a
        non-hierarchical parameter is a silent no-op.

    Attributes
    ----------
    data
        The pandas DataFrame containing the physical response columns declared by the
        model configuration.
    list_params
        The list of strs of parameter names.
    model_name
        The name of the model.
    loglik:
        The likelihood function or a path to an onnx file.
    loglik_kind:
        The kind of likelihood used.
    model_config
        A dictionary representing the model configuration.
    model_distribution
        The likelihood function of the model in the form of a pm.Distribution subclass.
    family
        A Bambi family object.
    priors
        A dictionary containing the prior distribution of parameters.
    formula
        A string representing the model formula.
    link
        A string or a dictionary representing the link functions for all parameters.
    params
        A list of Param objects representing model parameters.
    initval_jitter
        The jitter value for the initial values.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        model: SupportedModels | str = "ddm",
        choices: int | np.integer | list[int] | tuple[int, ...] | None = None,
        include: list[dict[str, Any] | Any] | None = None,
        model_config: ModelConfig | dict | None = None,
        loglik: (
            str | PathLike | Callable | pm.Distribution | type[pm.Distribution] | None
        ) = None,
        loglik_kind: LoglikKind | None = None,
        p_outlier: float | dict | bmb.Prior | None = 0.05,
        lapse: float | dict | bmb.Prior | None = None,
        global_formula: str | None = None,
        link_settings: Literal["log_logit"] | None = None,
        prior_settings: Literal["safe"] | None = "safe",
        extra_namespace: dict[str, Any] | None = None,
        missing_data: bool | float = False,
        deadline: bool | str = False,
        loglik_missing_data: (str | PathLike | Callable | None) = None,
        process_initvals: bool = True,
        initval_jitter: float = INITVAL_JITTER_SETTINGS["jitter_epsilon"],
        **kwargs: Any,
    ) -> None:
        # A deprecated model name is replaced before anything reads it. One that
        # stood for a single likelihood of its model also selects that kind.
        if loglik_kind is None:
            loglik_kind = DEPRECATED_MODEL_LOGLIK_KINDS.get(model)
        model = resolve_model_name(model)

        # ===== save/load serialisation =====
        self._init_args = self._store_init_args(locals(), kwargs)

        # Build typed Config via factory
        config = Config._build_model_config(
            model, loglik_kind, model_config, choices, loglik
        )

        super().__init__(
            data=data,
            model_config=config,
            include=include,
            p_outlier=p_outlier,
            lapse=lapse,
            global_formula=global_formula,
            link_settings=link_settings,
            prior_settings=prior_settings,
            extra_namespace=extra_namespace,
            missing_data=missing_data,
            deadline=deadline,
            loglik_missing_data=loglik_missing_data,
            process_initvals=process_initvals,
            initval_jitter=initval_jitter,
            **kwargs,
        )

    def _validate_fixed_vectors(self) -> None:
        """Also reject fixed vectors when `loglik` is a `pm.Distribution` class.

        Such a class is used as given (see `_make_model_distribution`), so its
        logp and its RV receive Bambi's scalar 0.0 placeholder, not the vector.
        """
        super()._validate_fixed_vectors()
        if isclass(self.loglik) and issubclass(self.loglik, pm.Distribution):
            self._reject_fixed_vectors(
                context="when `loglik` is a `pm.Distribution` class"
            )

    def _make_model_distribution(self) -> type[pm.Distribution]:
        """Make a pm.Distribution for the model."""
        ### Logic for different types of likelihoods:
        # -`analytical` and `blackbox`:
        #     loglik should be a `pm.Distribution`` or a Python callable (any arbitrary
        #     function).
        # - `approx_differentiable`:
        #     In addition to `pm.Distribution` and any arbitrary function, it can also
        #     be an str (which we will download from hugging face) or a Pathlike
        #     which we will download and make a distribution.

        # If user has already provided a log-likelihood function as a distribution
        # Use it directly as the distribution
        if isclass(self.loglik) and issubclass(self.loglik, pm.Distribution):
            return self.loglik

        # At this point, loglik should not be a type[Distribution] and should be set

        assert self.loglik is not None, "loglik should be set"
        assert self.loglik_kind is not None, "loglik_kind should be set"
        assert not (isclass(self.loglik) and issubclass(self.loglik, pm.Distribution))
        loglik_callable = typing_cast(
            "Op | Callable[..., Any] | PathLike | str", self.loglik
        )

        # params_is_trialwise_base: one entry per model param (excluding
        # p_outlier). Used for graph-level broadcasting in logp() and
        # make_distribution, where dist_params does not include extra_fields.
        params_is_trialwise_base = [
            param.is_trialwise
            for param_name, param in self.params.items()
            if param_name != "p_outlier"
        ]

        # params_is_trialwise: extends the base list with extra_fields
        # (always trialwise). Used for vmap construction in
        # make_likelihood_callable and for assemble_callables, where
        # dist_params includes extra_fields flattened in.
        params_is_trialwise = list(params_is_trialwise_base)
        if self.extra_fields is not None:
            params_is_trialwise += [True for _ in self.extra_fields]

        if self.loglik_kind == "approx_differentiable":
            if self.model_config.backend == "jax":
                likelihood_callable = make_likelihood_callable(
                    loglik=loglik_callable,
                    loglik_kind="approx_differentiable",
                    backend="jax",
                    params_is_reg=params_is_trialwise,
                )
            else:
                likelihood_callable = make_likelihood_callable(
                    loglik=loglik_callable,
                    loglik_kind="approx_differentiable",
                    backend=self.model_config.backend,
                )
        else:
            likelihood_callable = make_likelihood_callable(
                loglik=loglik_callable,
                loglik_kind=self.loglik_kind,
                backend=self.model_config.backend,
            )

        self.loglik = likelihood_callable

        # Make the callable for missing data
        # And assemble it with the callable for the likelihood
        if self.missing_data_network != MissingDataNetwork.NONE:
            # Both the OPN ([theta..., deadline]) and the CPN
            # ([theta..., choice]) take one data column as their last input;
            # see lnccbrown/HSSM#1324 for the CPN contract.
            if self.missing_data_network in (
                MissingDataNetwork.OPN,
                MissingDataNetwork.CPN,
            ):
                params_only = False
            else:
                params_only = None

            if self.loglik_missing_data is None:
                self.loglik_missing_data = (
                    self.model_name
                    + missing_data_networks_suffix[self.missing_data_network]
                    + ".onnx"
                )

            backend_tmp: Literal["pytensor", "jax", "other"] | None = (
                "jax"
                if self.model_config.backend != "pytensor"
                else self.model_config.backend
            )
            # The width check loads the network too, so it must run under the
            # missing-data role or tracking records it as the likelihood.
            with tracking.network_role(tracking.MISSING_DATA_ROLE):
                _check_missing_data_network_input_width(
                    self.loglik_missing_data,
                    self.missing_data_network,
                    n_params=len(params_is_trialwise),
                )
                missing_data_callable = make_missing_data_callable(
                    self.loglik_missing_data,
                    backend_tmp,
                    params_is_trialwise,
                    params_only,
                )

            self.loglik_missing_data = missing_data_callable

            self.loglik = assemble_callables(
                self.loglik,
                self.loglik_missing_data,
                params_only,
                has_deadline=self.deadline,
                params_is_trialwise=params_is_trialwise,
            )

        if self.missing_data:
            _logger.info(
                "Re-arranging data to separate missing and observed datapoints. "
                "Missing data (rt == %s) will be on top, "
                "observed datapoints follow.",
                self.missing_data_value,
            )

        # Move missing rows on top, keeping the row positions in `order` so that
        # fixed-vector params, given in the user's row order, follow their rows.
        rearranged = _rearrange_data(self.data.reset_index(drop=True))
        order = typing_cast("pd.DataFrame", rearranged).index.to_numpy()
        self.data = self.data.iloc[order]

        # Collect fixed-vector params to substitute in the distribution logp
        fixed_vector_params = {
            name: param.prior[order]
            for name, param in self.params.items()
            if isinstance(param.prior, np.ndarray)
        }

        # Use the typed `model_config` attributes directly
        _list_params = self.model_config.list_params
        assert _list_params is not None, "list_params should be set"  # for type checker
        rv_name = getattr(self.model_config, "rv", None) or self.model_config.model_name
        # HSSM.__init__ always builds a Config, which is where ndt_edge_shift lives.
        ndt_edge_shift = typing_cast("Config", self.model_config).ndt_edge_shift

        # make_distribution() reads a float lapse as a log probability, while
        # _check_lapse() sets the choice-only lapse as the probability 1 / n_choices.
        lapse = (
            float(np.log(self.lapse))
            if self.is_choice_only and isinstance(self.lapse, int | float)
            else self.lapse
        )

        return make_distribution(
            rv=rv_name,
            loglik=self.loglik,
            list_params=_list_params,
            bounds=self.bounds,
            lapse=lapse,
            extra_fields=(
                None
                if not self.extra_fields
                else [
                    deepcopy(np.asarray(self.data[field].values))
                    for field in self.extra_fields
                ]
            ),
            fixed_vector_params=fixed_vector_params if fixed_vector_params else None,
            params_is_trialwise=params_is_trialwise_base,
            # TODO: add to HSSMBase
            is_choice_only=self.is_choice_only,
            ndt_edge_shift=ndt_edge_shift,
            n_choices=self.n_choices,
            has_deadline=bool(self.deadline),
            expected_obs_dim=self._obs_dim,
        )
