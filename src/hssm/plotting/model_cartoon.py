"""Plotting functionalities for HSSM."""

import logging
import warnings
from copy import deepcopy
from itertools import product
from types import MappingProxyType
from typing import Any, Iterable, Literal, Mapping, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from seaborn import FacetGrid
from ssms.basic_simulators.simulator import simulator

# Original model cartoon plot from gui
from ..defaults import SupportedModels, default_model_config
from ..simulator import ssms_model_name
from .predictive import _legend_order, _process_colors, _process_lines
from .theme import targets_axes, themed
from .utils import (
    DEFAULT_PREDICTIVE_COLORS,
    _band_alphas,
    _check_groups_and_groups_order,
    _curve_xy,
    _draw_observed,
    _get_plotting_df,
    _get_title,
    _hdi_to_intervals,
    _set_facet_suptitle,
    _subset_df,
    _to_dt_group,
    _use_traces_or_sample,
)

_logger = logging.getLogger("hssm")

# Fraction of the vertical headroom that hist_height="auto" hands to the
# tallest histogram curve (the rest stays as breathing room below ylim_high).
HIST_HEIGHT_MARGIN = 0.9

TRAJ_COLOR_DEFAULT_DICT: Mapping[Any, str] = MappingProxyType(
    {
        -1: "black",
        0: "black",
        1: "green",
        2: "blue",
        3: "red",
        4: "orange",
        5: "purple",
        6: "brown",
    }
)


class PlotFunctionProtocol(Protocol):
    """Protocol for plot functions."""

    def __call__(self, *args, **kwargs) -> Axes:
        """Plot function."""
        ...


def _cartoon_model_meta(model) -> tuple[list[str], list[int]]:
    """Return ``(list_params, choices)`` for a fitted model.

    Built-in models live in ``default_model_config`` (dict, keyed by the
    ``SupportedModels`` literal). ``HSSMBase`` subclasses (aDDM, RLSSM) are absent
    from that registry — they carry their config on ``model.model_config`` (an
    ``aDDMConfig``/``RLSSMConfig`` dataclass with ``list_params`` + ``choices``), so
    fall back to it. Generalizing the registry to hold subclass models is tracked
    in lnccbrown/HSSM#1031; until then this is the single source of truth.
    """
    cfg = default_model_config.get(model.model_name)
    if cfg is not None:
        return list(cfg["list_params"]), list(cfg.get("choices") or model.choices)
    mc = model.model_config
    return list(mc.list_params), list(mc.choices)


def _resolve_uncertainty_from_legacy(
    plot_predictive_mean: bool | None,
    plot_predictive_samples: bool | None,
    uncertainty: Literal["band", "samples", "both"] | None,
    alpha_mean: float,
) -> tuple[Literal["band", "samples", "both"] | None, float]:
    """Map the deprecated boolean pair onto the ``uncertainty=`` vocabulary.

    Returns the resolved ``(uncertainty, alpha_mean)``. The booleans only take
    effect when ``uncertainty`` was left at its default; passing both spellings
    explicitly is an error. Mapping: ``(True, False)`` (the old default) means
    mean-only, i.e. ``uncertainty=None``; anything with samples on maps to
    ``"samples"``, with the mean suppressed via ``alpha_mean=0.0`` when
    ``plot_predictive_mean=False``.
    """
    if plot_predictive_mean is None and plot_predictive_samples is None:
        return uncertainty, alpha_mean
    if uncertainty != "band":
        raise ValueError(
            "Pass either `uncertainty=` or the deprecated `plot_predictive_mean`/"
            "`plot_predictive_samples` booleans, not both."
        )
    mean_flag = True if plot_predictive_mean is None else plot_predictive_mean
    samples_flag = False if plot_predictive_samples is None else plot_predictive_samples
    if not (mean_flag or samples_flag):
        raise ValueError(
            "At least one of plot_predictive_mean or "
            "plot_predictive_samples must be True"
        )
    warnings.warn(
        "plot_predictive_mean/plot_predictive_samples are deprecated; use "
        "uncertainty=None (mean only), 'samples', 'band', or 'both' instead.",
        FutureWarning,
        stacklevel=3,
    )
    if samples_flag:
        return "samples", (alpha_mean if mean_flag else 0.0)
    return None, alpha_mean


@targets_axes
def _plot_model_cartoon_1D(
    data: pd.DataFrame,
    model_name: str,
    plot_data: bool = True,
    plot_mean: bool = True,
    plot_samples: bool = False,
    predictive_group: Literal[
        "posterior_predictive", "prior_predictive"
    ] = "posterior_predictive",
    bins: int | np.ndarray | str | None = None,
    step: bool = True,
    uncertainty: Literal["band", "samples", "both"] | None = None,
    intervals: list[tuple[float, float]] | None = None,
    alpha_mean: float = 1.0,
    alpha_uncertainty: float | None = None,
    hist_height: float | Literal["auto"] | None = None,
    colors: str | list[str] | None = None,
    linestyles: list[str] | None = None,
    linewidths: list[float] | None = None,
    title: str | None = "Model Plots",
    xlabel: str | None = "Response Time",
    ylabel: str | None = "",
    legend: bool = True,
    list_params: list[str] | None = None,
    choices: list[int] | None = None,
    **kwargs,
) -> Axes:
    """Plot the posterior predictive distribution against the observed data.

    Check the `plot_model_cartoon` function below for docstring.

    Returns
    -------
    mpl.Axes
        A matplotlib Axes object containing the plot.
    """
    if not (plot_mean or plot_samples):
        raise ValueError("At least one of plot_mean or plot_samples must be True")

    if "color" in kwargs:
        del kwargs["color"]
    colors = colors or list(DEFAULT_PREDICTIVE_COLORS)

    if plot_data and isinstance(colors, str):
        raise ValueError("When `plot_data=True`, `colors` must be a list or dict.")

    # Translate the processed [predicted, observed] style pairs into the
    # renderer's per-artist parameters. These were previously documented but
    # silently swallowed by **kwargs.
    linestyles = linestyles if linestyles is not None else ["-", "-"]
    linewidths = linewidths if linewidths is not None else [1.25, 1.25]
    style_kwargs: dict[str, Any] = dict(
        color_predictive=colors[0],
        color_predictive_mean=colors[0],
        color_data=colors[1] if len(colors) > 1 else DEFAULT_PREDICTIVE_COLORS[1],
        linestyle_histogram=linestyles[0],
        linestyle_histogram_data=linestyles[1] if len(linestyles) > 1 else None,
        linewidth_histogram=linewidths[0],
        linewidth_histogram_data=linewidths[1] if len(linewidths) > 1 else None,
    )

    if "ax" in kwargs:
        ax = kwargs.pop("ax")
    else:
        ax = plt.gca()

    # list_params/choices are resolved by plot_model_cartoon via _cartoon_model_meta
    # (model.model_config) so HSSMBase subclasses (aDDM/RLSSM) — absent from
    # default_model_config — work. Fall back to the registry for built-in models
    # called without them.
    if list_params is None or choices is None:
        config_tmp = default_model_config[cast("SupportedModels", model_name)]
        list_params = list_params or config_tmp["list_params"]
        choices = choices or config_tmp.get("choices")
        if choices is None:
            raise ValueError("Model cartoons require categorical responses.")
    model_params = list_params

    n_choices = len(choices)

    is_predictive_mean = data.source == predictive_group + "_mean"
    is_predictive_samples = data.source == predictive_group
    is_observed = data.observed == "observed"
    is_predicted = data.observed == "predicted"

    data_predictive_mean = data.loc[
        is_predictive_mean & is_predicted,
        :,
    ]

    data_observed = None
    if plot_mean:
        data_observed = data.loc[is_predictive_mean & is_observed, :]
    elif plot_samples and (not plot_mean):
        data_observed = data.loc[is_predictive_samples & is_observed, :]

    data_predictive = data.loc[is_predictive_samples & is_predicted, :]

    plot_function: PlotFunctionProtocol | None = None
    if n_choices == 2:
        plot_function = plot_func_model
    elif n_choices > 2:
        plot_function = plot_func_model_n

    if plot_function is None:
        raise NotImplementedError(
            "The model plot works only for >=2 choice models at the moment"
        )

    # plot_func_model (2-choice) derives choices from sim metadata; only the
    # >2-choice renderer needs choices threaded in (avoids its registry lookup).
    plot_function_kwargs: dict[str, Any] = (
        {} if n_choices == 2 else {"choices": choices}
    )
    ax = plot_function(
        model_name=model_name,
        axis=ax,
        # Keep the obs_n labels on the mean pseudo-draw frame: the θ-reduction
        # selects trials by label, and facet subsets carry non-contiguous
        # labels. (The mean DataTree has a single (chain, draw), so dropping
        # those levels is lossless.)
        theta_mean=(
            data_predictive_mean[model_params].droplevel(["chain", "draw"])
            if plot_mean
            else None
        ),
        theta_samples=(data_predictive[model_params] if plot_samples else None),
        data=(
            None
            if not plot_data or data_observed is None
            else data_observed.reset_index()
        ),
        bins=bins,
        step=step,
        uncertainty=uncertainty,
        intervals=intervals,
        alpha_mean=alpha_mean,
        alpha_uncertainty=alpha_uncertainty,
        hist_height=hist_height,
        legend=legend,
        **style_kwargs,
        **plot_function_kwargs,
        **kwargs,
    )

    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    return ax


def _plot_model_cartoon_2D(
    data: pd.DataFrame,
    model_name: str,
    plot_data: bool = True,
    plot_mean: bool = True,
    plot_samples: bool = False,
    predictive_group: Literal[
        "posterior_predictive", "prior_predictive"
    ] = "posterior_predictive",
    row: str | None = None,
    col: str | None = None,
    col_wrap: int | None = None,
    bins: int | np.ndarray | str | None = None,
    step: bool = True,
    uncertainty: Literal["band", "samples", "both"] | None = None,
    intervals: list[tuple[float, float]] | None = None,
    alpha_mean: float = 1.0,
    alpha_uncertainty: float | None = None,
    hist_height: float | Literal["auto"] | None = None,
    colors: str | list[str] | None = None,
    linestyles: list[str] | None = None,
    linewidths: list[float] | None = None,
    title: str | None = "Model Cartoon",
    xlabel: str | None = "Response Time",
    ylabel: str | None = "",
    legend: bool = True,
    grid_kwargs: dict | None = None,
    list_params: list[str] | None = None,
    choices: list[int] | None = None,
    **kwargs,
) -> FacetGrid:
    """Plot the posterior predictive distribution against the observed data.

    Check the function below for docstring.

    Returns
    -------
    FacetGrid
        A seaborn FacetGrid object containing the plot.
    """
    g = FacetGrid(
        data=data,
        col=col,
        row=row,
        col_wrap=col_wrap,
        legend_out=True,
        **(grid_kwargs or {}),
    )

    g.map_dataframe(
        _plot_model_cartoon_1D,
        model_name=model_name,
        list_params=list_params,
        choices=choices,
        plot_data=plot_data,
        plot_mean=plot_mean,
        plot_samples=plot_samples,
        predictive_group=predictive_group,
        bins=bins,
        step=step,
        uncertainty=uncertainty,
        intervals=intervals,
        alpha_mean=alpha_mean,
        alpha_uncertainty=alpha_uncertainty,
        hist_height=hist_height,
        colors=colors,
        linestyles=linestyles,
        linewidths=linewidths,
        title=None,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=False,
        **kwargs,
    )

    # One grid-level legend harvested from the labeled artists across all
    # figure axes (twin axes register on the figure too). Mapped facets run
    # with legend=False, so there are no per-facet legends to collide with.
    if legend:
        handles_by_label: dict[str, Any] = {}
        for ax_ in g.figure.axes:
            h_, l_ = ax_.get_legend_handles_labels()
            for handle, lab in zip(h_, l_):
                handles_by_label.setdefault(lab, handle)
        if handles_by_label:
            labels_all = list(handles_by_label)
            ordered = [labels_all[i] for i in _legend_order(labels_all)]
            g.add_legend(
                {lab: handles_by_label[lab] for lab in ordered},
                title="",
                label_order=ordered,
            )

    if title:
        _set_facet_suptitle(g, title)

    g.set_xlabels(xlabel)
    g.set_ylabels(ylabel)

    return g


def compute_merge_necessary_deterministics(
    model, dt, dt_group: Literal["posterior", "prior"] = "posterior"
):
    """Compute the necessary deterministic variables for the model."""
    # Get the list of deterministic variables
    necessary_params, _ = _cartoon_model_meta(model)
    deterministics_list: list[xr.Dataset] = []
    group_ds = dt[dt_group].to_dataset()
    dt_group_keys = list(group_ds.data_vars)
    # A trace recorded under another floatX (e.g. a float64 trace loaded after
    # `hssm.set_floatX("float32")`) breaks the compiled graph; cast it to the
    # model's dtypes as `pm.sample_posterior_predictive` does.
    inputs_ds = group_ds.assign(
        {
            rv.name: group_ds[rv.name].astype(rv.dtype)
            for rv in model.pymc_model.free_RVs
            if rv.name in group_ds
        }
    )
    # Compute the deterministic variables
    for param in necessary_params:
        if param not in dt_group_keys:
            if param in [
                deterministic.name for deterministic in model.pymc_model.deterministics
            ]:
                deterministics_list.append(
                    # compute_deterministics is annotated Dataset | DataTree;
                    # it returns a Dataset when given one (group_ds)
                    cast(
                        "xr.Dataset",
                        pm.compute_deterministics(
                            inputs_ds, model=model.pymc_model, var_names=[param]
                        ),
                    )
                )

    deterministics_dt = xr.merge(deterministics_list)
    dt[dt_group] = xr.merge([group_ds, deterministics_dt])
    return dt


def attach_trialwise_params_to_df(
    model, df, dt, dt_group: Literal["posterior", "prior"] = "posterior"
):
    """Attach the trial-wise parameters to the dataframe.

    Handles both trial-wise parameters (shape ``(n_obs,)`` after selecting
    chain/draw, e.g. from regression models) and scalar parameters
    (shape ``(1,)`` after selecting chain/draw, e.g. from intercept-only
    models where Bambi >= 0.17 no longer broadcasts the intercept to all
    observations).
    """
    necessary_params, _ = _cartoon_model_meta(model)
    df[necessary_params] = 0.0

    # Sort the (chain, draw, obs_n) MultiIndex once so the per-draw .loc
    # assignments below use a lexsorted index — otherwise pandas emits one
    # PerformanceWarning per assignment (over a thousand per plot at the
    # default draw counts).
    df = df.sort_index()

    group_ds = dt[dt_group].to_dataset()
    for chain_tmp, draw_tmp in {(x[0], x[1]) for x in list(df.index) if x[0] != -1}:
        n_rows = len(df.loc[(chain_tmp, draw_tmp, slice(None))])
        for param in necessary_params:
            values = group_ds.sel(chain=chain_tmp, draw=draw_tmp)[param].values
            # Handle scalar / intercept-only params that don't have the
            # full observation dimension. Bambi >= 0.17 returns shape (1,)
            # for intercept-only deterministics; directly-sampled scalars
            # come back as 0-dim arrays.
            if values.ndim == 0 or values.shape[0] != n_rows:
                values = np.broadcast_to(values.flat[0], (n_rows,))
            df.loc[(chain_tmp, draw_tmp, slice(None)), param] = values
    return df


def _make_dt_mean_group(
    dt: xr.DataTree, group: Literal["posterior", "prior"]
) -> xr.DataTree:
    """Create a new DataTree containing only the mean of a given group.

    Takes a DataTree object and computes the mean across chains and draws of the
    requested group (``"posterior"`` or ``"prior"``), then restructures it to have
    a single chain and draw. Removes the corresponding predictive samples if present.

    Parameters
    ----------
    dt : xarray.DataTree
        The DataTree object to process.
    group : {"posterior", "prior"}
        The group to reduce to its mean.

    Returns
    -------
    xarray.DataTree
        A new DataTree object containing only the mean of the requested group.
    """
    group_ds = dt[group].to_dataset().mean(dim=["chain", "draw"])
    group_ds = group_ds.assign_coords(chain=[0], draw=[0])
    for data_var in list(group_ds.data_vars):
        group_ds[data_var] = group_ds[data_var].expand_dims(
            dim=["chain", "draw"], axis=[0, 1]
        )
    dt[group] = group_ds

    predictive_group = group + "_predictive"
    if predictive_group in dt:
        del dt[predictive_group]
    return dt


def _make_dt_mean_posterior(dt: xr.DataTree) -> xr.DataTree:
    """Create a new DataTree object containing only the posterior mean."""
    return _make_dt_mean_group(dt, "posterior")


def _make_dt_mean_prior(dt: xr.DataTree) -> xr.DataTree:
    """Create a new DataTree object containing only the prior mean."""
    return _make_dt_mean_group(dt, "prior")


@themed
def plot_model_cartoon(
    model,
    dt: xr.DataTree | None = None,
    data: pd.DataFrame | None = None,
    predictive_group: Literal[
        "posterior_predictive", "prior_predictive"
    ] = "posterior_predictive",
    plot_data: bool = True,
    n_samples: int | float | None = 20,
    n_samples_prior: int = 500,
    row: str | None = None,
    col: str | None = None,
    col_wrap: int | None = None,
    groups: str | Iterable[str] | None = None,
    groups_order: Iterable[str] | dict[str, Iterable[str]] | None = None,
    bins: int | np.ndarray | str | None = None,
    step: bool = True,
    hdi: float | str | tuple[float, float] | list | None = None,
    uncertainty: Literal["band", "samples", "both"] | None = "band",
    alpha_mean: float = 1.0,
    alpha_uncertainty: float | None = None,
    hist_height: float | Literal["auto"] | None = None,
    plot_predictive_mean: bool | None = None,
    plot_predictive_samples: bool | None = None,
    colors: str | list[str] | dict[str, str] | None = None,
    linestyles: str | list[str] | tuple[str] | dict[str, str] = "-",
    linewidths: float | list[float] | tuple[float] | dict[str, float] = 1.25,
    title: str | None = "Posterior Predictive Distribution",
    xlabel: str | None = "Response Time",
    ylabel: str | None = "",
    legend: bool = True,
    obs: int | None = None,
    random_state: int | np.random.Generator | None = None,
    n_trajectories: int | None = None,
    xlims: tuple[float, float] | None = None,
    ylims: tuple[float, float] | Literal["auto"] | None = None,
    grid_kwargs: dict | None = None,
    **kwargs,
) -> Axes | FacetGrid | list[FacetGrid]:
    """Plot the posterior predictive distribution against the observed data.

    Note (aDDM / covariate models): this cartoon re-simulates at the posterior-mean
    parameters with the simulator self-sampling its own fixation sequence (Mode 1)
    and regenerates its predictive with the model's default continuation policy. It
    does NOT condition on the observed fixations, and a ``continuation_mode`` passed
    to ``sample_posterior_predictive`` does not reach it, so it is a schematic of the
    fitted drift/boundary geometry, not the fixation-conditioned predictive check.
    Tracked in lnccbrown/HSSM#1039.

    Parameters
    ----------
    model : hssm.HSSM
        A fitted HSSM model.
    dt : optional
        The DataTree object with posterior samples. If not provided, will use the
        traces object stored inside the model. If posterior predictive samples are not
        present in this object, will generate posterior predictive samples using the
        this DataTree object and the original data.
    data : optional
        The observed data.

        - If `data` is provided and the `dt` object does not contain a
        `"posterior_predictive"` group, will generate posterior predictive samples using
        covariate provided in this object. If the group does exist, it is assumed that
        the posterior predictive samples are generated with the covariates provided in
        this DataFrame.
        - If `data` is not provided (i.e., `data=None`), the behavior depends on whether
        "plot_data" is true or not. If `plot_data=True`, the plotting function will use
        the data stored in the `model` object and proceed as the case above. If
        `plot_data=False`, if posterior predictive samples are not present in the
        `dt` object, the plotting function will generate posterior predictive samples
        using the data stored in the `model` object. If posterior predictive samples
        exist in the `dt` object, these samples will be used for plotting, but a
        ValueError will be thrown if any of `col` or `row` is not None.
    predictive_group : optional
        The type of predictive distribution to plot, by default "posterior_predictive".
        Can be "posterior_predictive" or "prior_predictive".
    plot_data : optional
        Whether to plot the observed data, by default True. The data are drawn
        as a light filled layer beneath the prediction.
    n_samples : optional
        When dt is provided, the number or proportion of predictive samples
        randomly drawn to be used from each chain for plotting. When dt is not
        provided, the number or proportion of posterior/prior
        samples to be used to generate predictive samples.
        The number or proportion are defined as follows:

        - When an integer >= 1, the number of samples to be extracted from the draw
          dimension.
        - When a float between 0 and 1, the proportion of samples to be extracted from
          the draw dimension.
        - When None, all samples are extracted.
    n_samples_prior : int
        When predictive_group is "prior_predictive", the number or proportion of prior
        samples to be used to generate predictive samples. The number or proportion are
        defined as follows:
        - When an integer >= 1, the number of samples to be drawn from the prior and
          respectively from the prior predictive.
    row : optional
        Variables that define subsets of the data, which will be drawn on the row
        dimension of the facets in the grid. When both row and col are None, one single
        plot will be produced, by default None.
    col : optional
        Variables that define subsets of the data, which will be drawn on the column
        dimension of the facets in the grid. When both row and col are None, one single
        plot will be produced, by default None.
    col_wrap : optional
        “Wrap” the column variable at this width, so that the column facets span
        multiple rows. Incompatible with a row facet., by default None.
    groups : optional
        Additional dimensions along which to plot different groups. This is useful when
        there are 3 or more dimensions of covariates to plot against, by default None.
    groups_order : optional
        The order to plot the groups, by default None, in which case the order is the
        order in which the groups appear in the data. Only when `groups` is a string,
        this can be an iterable of strings. Otherwise, this is a dictionary mapping the
        dimension name to the order of the groups in that dimension.
    bins : optional
        Specification of the RT-histogram bins, by default None, which keeps the
        legacy grid of `bin_size`-spaced edges over the x-range (`bin_size` can be
        passed as a keyword argument, default 0.05). Otherwise one of:
        - A string describing the binning strategy (passed to `np.histogram_bin_edges`).
        - A list-like defining the bin edges.
        - An integer defining the number of bins to be used.
        An explicit `bins` wins over `bin_size`.
    step : optional
        If True (default), histogram curves are drawn as edge-anchored step
        outlines; if False, as frequency polygons through the bin centers.
    hdi : optional
        The interval(s) displayed by the uncertainty bands, by default None,
        which becomes graded 50% and 94% equal-tailed intervals. Accepts a
        float mass (0.94), a "94%" string, a legacy (lo, hi) quantile tuple,
        or a list of any of these for multiple graded bands. Despite the
        name, intervals are equal-tailed, not highest-density.
    uncertainty : optional
        How posterior predictive uncertainty is displayed (same vocabulary as
        `plot_predictive`), by default "band":
        - "band": graded pointwise quantile bands on the RT histograms, fan-chart
          ribbons on the decision bounds, a graded drift-quantile fan, graded
          non-decision-time spans, and a starting-point whisker.
        - "samples": per-draw translucent curves (the classic spaghetti), with a
          rug of non-decision-time ticks instead of per-draw vertical lines.
        - "both": samples underneath bands.
        - None: the mean-only rendering (the previous default look).
    alpha_mean : optional
        Opacity of the predictive-mean / reference-geometry artists, by
        default 1.0.
    alpha_uncertainty : optional
        Opacity of the uncertainty layer, by default None: bands use a 0.25
        base with a graded ladder, and sample curves get an automatic
        per-curve value that keeps total ink roughly constant. An explicit
        0.0 is honored.
    hist_height : optional
        If a float, rescale all RT-histogram curves by one common factor so
        the tallest curve has this height in y-data units above its bound.
        If ``"auto"``, fit the tallest curve to 90% of the vertical headroom
        between the histogram baseline (or the highest visible boundary-
        ribbon point, whichever is higher) and the upper y-limit, so
        histograms can never overrun the axes; under faceting the fit is
        per facet. By default None (raw defective-density units, which can
        overrun the y-limits for very peaked distributions).
    plot_predictive_mean, plot_predictive_samples : optional
        Deprecated boolean spellings of `uncertainty`; mapped with a
        FutureWarning. (True, False) means `uncertainty=None`; any
        combination with samples on maps to "samples" (mean suppressed via
        `alpha_mean=0` when `plot_predictive_mean=False`). Passing these
        together with an explicit `uncertainty` raises a ValueError.
    colors : optional
        Colors to use for the different levels of the hue variable. When a `str`, the
        color of posterior predictives, in which case an error will be thrown if
        `plot_data` is `True`. When a length-2 iterable, indicates the colors in the
        order of posterior predictives and observed data. The values must be
        interpretable by matplotlib. When None, use the design-system colors:
        `plot-predicted` for the prediction and `plot-observed` for the data, by
        default None.
    linestyles : optional
        Linestyles to use for the different levels of the hue variable. When a `str`,
        the linestyle of both distributions. When a length-2 iterable, indicates the
        linestyles in the order of posterior predictives and observed data. The values
        must be interpretable by matplotlib. When None, use solid lines, by default "-".
        When dictionary, the keys must be 'predicted' and/or 'observed', and the values
        must be interpretable by matplotlib.
    linewidths : optional
        Linewidths to use for the different levels of the hue variable. When a `float`,
        the linewidth of both distributions. When a length-2 iterable, indicates the
        linewidths in the order of posterior predictives and observed data, by default
        1.25.
    title : optional
        The title of the plot, by default "Posterior Predictive Distribution". Ignored
        when `groups` is provided.
    xlabel : optional
        The label for the x-axis, by default "Response Time".
    ylabel : optional
        The label for the y-axis, by default "Density".
    legend : optional
        Whether to draw a legend assembled from the labeled plot layers, by
        default True.
    obs : optional
        The ``obs_n`` label of one trial to condition the cartoon on. By
        default (None), the drawn geometry of each posterior draw derives from
        that draw's **trial-mean** parameter vector, while the RT histograms
        stay marginal over all trials (they are a predictive check against the
        pooled observed data). With ``obs`` set, every simulated layer —
        geometry, predicted histograms, and trajectories — conditions on that
        trial's parameters; the observed-data histogram remains pooled (a
        warning notes this). Under faceting, the label must be present in
        every facet. Note the geometry is nonlinear in the parameters, so the
        curve drawn at the trial-mean θ is not the mean of per-trial curves
        and need not sit mid-band; the reduction is a display convention.
    random_state : optional
        Seed (or an existing ``np.random.Generator``) making the whole figure
        reproducible: which posterior draws are displayed, every simulator
        seed, and the trajectories. Stream order: the predictive draw subset
        first, then per facet the plug-in simulation seed, one seed per
        posterior draw, and one trial pick + seed per trajectory. By default
        None (fresh entropy — a new figure every call).
    n_trajectories : optional
        Number of example diffusion trajectories drawn at the reduced
        reference θ. By default None, keeping each renderer's default (0 for
        2-choice, 10 for >2-choice — a historical inconsistency preserved for
        compatibility).
    xlims : optional
        The x-axis limits ``(t_low, t_high)`` in seconds. Also determines the
        geometry simulation horizon (``max_t = xlim_high + 0.5``). By default
        None, keeping renderer defaults ((-0.05, 5) for 2-choice, (0, 5) for
        >2-choice).
    ylims : optional
        The y-axis limits. If ``"auto"``, keep the histograms at raw density
        scale and grow the frame instead so nothing is clipped (the tallest
        drawn side plus the visible boundary-ribbon top get 90% of the
        frame; limits never shrink below the defaults, and the 2-choice
        frame stays symmetric). Mutually exclusive with
        ``hist_height="auto"`` — one fits the content into the frame, the
        other fits the frame around the content. By default None, keeping
        renderer defaults ((-3, 3) for 2-choice, (0, 5) for >2-choice).
    grid_kwargs : optional
        Additional keyword arguments are passed to the [`FacetGrid` constructor]
        (https://seaborn.pydata.org/generated/seaborn.FacetGrid.html#seaborn.FacetGrid.__init__)
        when any of row or col is provided. When producing a single plot, these
        arguments are ignored.
    kwargs : optional
        Additional keyword arguments passed to ax.plot() functions.

    Returns
    -------
    Axes | FacetGrid | list[FacetGrid]
        The matplotlib `axis` or seaborn `FacetGrid` object containing the plot.

    Notes
    -----
    Figures this function creates use the HSSM theme (IBM Plex Sans, ink text
    on white). Drawing into a figure that was already open, an `ax` you pass
    or pyplot's current figure, keeps that figure's style.
    """
    if model.n_choices is None:
        raise ValueError("Model cartoons require categorical responses.")
    if uncertainty is not None and uncertainty not in ("band", "samples", "both"):
        raise ValueError(
            f"`uncertainty` must be one of 'band', 'samples', 'both', or None, "
            f"but got {uncertainty!r}. Did you pass a positional argument in the "
            "wrong slot?"
        )

    # Deprecated boolean spellings map onto the `uncertainty` vocabulary.
    if obs is not None and (
        isinstance(obs, bool) or not isinstance(obs, (int, np.integer)) or obs < 0
    ):
        raise ValueError(f"`obs` must be a non-negative integer or None, got {obs!r}")
    if obs is not None and plot_data:
        _logger.warning(
            "obs=%s conditions the predicted histograms and geometry on one "
            "trial; the observed-data histogram remains pooled over trials.",
            obs,
        )

    # One seeded stream for everything random in this figure: which posterior
    # draws are displayed, every simulator seed, and the trajectories. The
    # Generator object itself is handed to the renderers, so each facet
    # consumes a later segment of the same stream (distinct per facet,
    # reproducible across calls).
    rng = np.random.default_rng(random_state)

    if ylims == "auto" and hist_height == "auto":
        raise ValueError(
            "`hist_height='auto'` and `ylims='auto'` are mutually exclusive: "
            "one fits the histograms into the frame, the other fits the "
            "frame around the histograms."
        )

    uncertainty, alpha_mean = _resolve_uncertainty_from_legacy(
        plot_predictive_mean, plot_predictive_samples, uncertainty, alpha_mean
    )

    # Resolve the band intervals once, widest-first (mirrors plot_predictive).
    # Resolved for every uncertainty mode: samples mode has no histogram or
    # boundary bands, but the non-decision-time envelope uses the intervals in
    # all modes.
    intervals = (
        _hdi_to_intervals([0.5, 0.94] if hdi is None else hdi)
        if uncertainty is not None
        else None
    )

    # The mean pipeline always runs: the reference geometry and the histogram
    # baselines need it. The samples pipeline runs whenever uncertainty is
    # displayed.
    run_mean = True
    run_samples = uncertainty is not None

    # Process colors / linestyles / linewidths into [predicted, observed] pairs
    colors_ = _process_colors(colors, plot_data)
    linestyles_ = _process_lines(linestyles, mode="linestyles")
    linewidths_ = _process_lines(linewidths, mode="linewidths")

    groups, groups_order = _check_groups_and_groups_order(
        groups, groups_order, row, col
    )

    extra_dims = [e for e in [row, col] if e is not None] or None
    if extra_dims is not None and groups is not None:
        extra_dims += list(groups)

    if data is None:
        if (
            (not extra_dims)
            and (not plot_data)
            and (dt is not None)
            and (predictive_group in dt)
        ):
            # Allows data to be None only when plot_data=False and no extra_dims
            # and posterior predictive samples are available
            data = None
        else:
            data = model.data

    # Mean version of plot
    plotting_df_mean = None
    if run_mean:
        if predictive_group == "posterior_predictive":
            dt_mean = _make_dt_mean_posterior(
                deepcopy(model.traces if dt is None else dt)
            )
            dt_mean, _ = _use_traces_or_sample(
                model,
                data,
                dt_mean,
                n_samples=None,
                predictive_group="posterior_predictive",
            )
        else:
            # Need to sample from prior predictive here to get samples from the prior
            dt, _ = _use_traces_or_sample(
                model,
                data,
                dt,
                n_samples=n_samples_prior,
                predictive_group=predictive_group,
            )

            dt_mean = _make_dt_mean_prior(deepcopy(dt))
            # AF-COMMENT: This is a hack to get the prior predictive mean
            # we should find a better way to do this eventually.
            mean_dt = xr.DataTree.from_dict(
                {"posterior": dt_mean["prior"].to_dataset()}
            )
            dt_mean_tmp = model.predict(
                idata=mean_dt,  # bambi.Model.predict still uses idata
                kind="response",
                inplace=False,
            )

            dt_mean["prior_predictive"] = dt_mean_tmp[
                "posterior_predictive"
            ].to_dataset()

        # # Get the plotting dataframe by chain and sample
        plotting_df_mean = _get_plotting_df(
            dt_mean,
            data,
            extra_dims=extra_dims,
            n_samples=None,
            response_str=model.response_str,
            predictive_group=predictive_group,
        )

        # Get plotting dataframe for predictive mean
        # df by chain and sample
        dt_mean = compute_merge_necessary_deterministics(
            model, dt_mean, dt_group=_to_dt_group(predictive_group)
        )

        plotting_df_mean = attach_trialwise_params_to_df(
            model,
            plotting_df_mean,
            dt_mean,
            dt_group=_to_dt_group(predictive_group),
        )

        # Flip the rt values if necessary
        if np.any(plotting_df_mean["response"] == 0) and model.n_choices == 2:
            plotting_df_mean["response"] = np.where(
                plotting_df_mean["response"] == 0, -1, 1
            )
        if model.n_choices == 2:
            plotting_df_mean["rt"] = (
                plotting_df_mean["rt"] * plotting_df_mean["response"]
            )

        plotting_df_mean["source"] = predictive_group + "_mean"

    if run_samples:
        dt, sampled = _use_traces_or_sample(
            model,
            data,
            dt,
            n_samples=n_samples,
            predictive_group=predictive_group,
            rng=rng,
        )

        # Get the plotting dataframe by chain and sample. The rng seeds the
        # draw-subset selection, which used the unseeded global RNG before —
        # random_state could never make the displayed draws reproducible.
        plotting_df = _get_plotting_df(
            dt,
            data,
            extra_dims=extra_dims,
            n_samples=None if sampled else n_samples,
            response_str=model.response_str,
            predictive_group=predictive_group,
            rng=rng,
        )

        # Get plotting dataframe for posterior mean
        # df by chain and sample
        dt = compute_merge_necessary_deterministics(
            model,
            dt,
            dt_group=_to_dt_group(predictive_group),
        )

        plotting_df = attach_trialwise_params_to_df(
            model,
            plotting_df,
            dt,
            dt_group=_to_dt_group(predictive_group),
        )

        # Flip the rt values if necessary
        if np.any(plotting_df["response"] == 0) and model.n_choices == 2:
            plotting_df["response"] = np.where(plotting_df["response"] == 0, -1, 1)
        if model.n_choices == 2:
            plotting_df["rt"] = plotting_df["rt"] * plotting_df["response"]

        plotting_df["source"] = predictive_group
    else:
        plotting_df = None

    if (plotting_df is not None) and (plotting_df_mean is not None):
        plotting_df = pd.concat([plotting_df, plotting_df_mean])
    elif plotting_df_mean is not None:
        plotting_df = plotting_df_mean

    if plotting_df is None:  # pragma: no cover — run_mean is always True
        raise ValueError("Could not assemble a plotting dataframe.")

    # return plotting_df

    # Then, plot the posterior predictive distribution against the observed data
    # Determine whether we are producing a single plot or a grid of plots

    # Resolve (list_params, choices) once from the model so subclass models
    # (aDDM/RLSSM, absent from default_model_config) render like built-ins.
    _list_params, _choices = _cartoon_model_meta(model)

    shared_plot_kwargs: dict[str, Any] = dict(
        model_name=model.model_name,
        list_params=_list_params,
        choices=_choices,
        plot_data=plot_data,
        plot_mean=run_mean,
        plot_samples=run_samples,
        predictive_group=predictive_group,
        bins=bins,
        step=step,
        uncertainty=uncertainty,
        intervals=intervals,
        alpha_mean=alpha_mean,
        alpha_uncertainty=alpha_uncertainty,
        hist_height=hist_height,
        obs=obs,
        random_state=rng,
        colors=colors_,
        linestyles=linestyles_,
        linewidths=linewidths_,
        xlabel=xlabel,
        ylabel=ylabel,
    )

    # Promoted parameters with None sentinels: only forwarded when set, so
    # each renderer's own default is preserved. The named parameter wins over
    # a legacy **kwargs spelling (popped to avoid duplicate-keyword errors).
    for name_, value_ in (
        ("n_trajectories", n_trajectories),
        ("xlims", xlims),
        ("ylims", ylims),
    ):
        legacy_value = kwargs.pop(name_, None)
        resolved = value_ if value_ is not None else legacy_value
        if resolved is not None:
            shared_plot_kwargs[name_] = resolved

    if not extra_dims:
        # The legend is assembled inside the renderer from the labeled
        # artists (replacing the old hard-coded two-entry proxy legend).
        return _plot_model_cartoon_1D(
            data=plotting_df,
            title=title,
            legend=legend,
            **shared_plot_kwargs,
            **kwargs,
        )

    # The multiple dimensions case
    # If group is not provided, we are producing a grid of plots
    if groups is None:
        return _plot_model_cartoon_2D(
            data=plotting_df,
            row=row,
            col=col,
            col_wrap=col_wrap,
            title=title,
            legend=legend,
            grid_kwargs=grid_kwargs,
            **shared_plot_kwargs,
            **kwargs,
        )

    # The group dimension case
    plots = []
    if not isinstance(groups_order, dict):
        raise ValueError("groups_order must be a dictionary")

    orders = product(
        *[groups_order.get(g, plotting_df[g].unique().tolist()) for g in groups]
    )

    for order in orders:
        df = _subset_df(plotting_df, groups, order)
        title = _get_title(groups, order)
        if len(df) == 0:
            _logger.warning(
                "No posterior predictive samples found for the group %s."
                + "Skipping this group.",
                title,
            )
            continue
        g = _plot_model_cartoon_2D(
            data=df,
            row=row,
            col=col,
            col_wrap=col_wrap,
            title=title,
            legend=legend,
            grid_kwargs=grid_kwargs,
            **shared_plot_kwargs,
            **kwargs,
        )

        plots.append(g)

    return plots


# Original model cartoon plot from gui
def plot_func_model(
    model_name: str,
    axis: Axes,
    theta_mean: pd.DataFrame | None = None,
    theta_samples: pd.DataFrame | None = None,
    data: pd.DataFrame | None = None,
    n_reps: int = 10,
    bin_size: float = 0.05,
    bins: int | np.ndarray | str | None = None,
    step: bool = True,
    uncertainty: Literal["band", "samples", "both"] | None = None,
    intervals: list[tuple[float, float]] | None = None,
    hist_height: float | Literal["auto"] | None = None,
    n_trajectories: int = 0,
    delta_t_model: float = 0.01,
    random_state: int | np.random.Generator | None = None,
    obs: int | None = None,
    keep_slope: bool = True,
    keep_boundary: bool = True,
    keep_ndt: bool = True,
    keep_starting_point: bool = True,
    markersize_starting_point: float | int = 50,
    markertype_starting_point: str = ">",
    markershift_starting_point: float | int = 0,
    linewidth_histogram: float | int = 1.5,
    linewidth_model: float | int = 1.5,
    linestyle_histogram: str = "-",
    linestyle_histogram_data: str | None = None,
    linewidth_histogram_data: float | None = None,
    color_data: str = "blue",
    color_predictive_mean: str = "black",
    color_predictive: str = "black",
    color_model: str = "black",
    alpha_mean: float = 1,
    alpha_predictive: float | None = None,
    alpha_uncertainty: float | None = None,
    alpha_trajectories: float = 0.5,
    legend: bool = True,
    **kwargs,
) -> Axes:
    """Plot model cartoon with posterior predictive samples.

    Parameters
    ----------
    model_name : str
        Name of the model to plot.
    axis : matplotlib.axes.Axes
        Axis to plot into.
    theta_mean : pd.DataFrame, optional
        DataFrame containing posterior mean parameter values.
    theta_samples : pd.DataFrame, optional
        DataFrame containing posterior samples of parameters.
    data : pd.DataFrame, optional
        DataFrame containing observed data to overlay.
    n_reps : int, optional
        Number of simulation repetitions per parameter row (previously named
        ``n_samples``, which shadowed the public draw-count parameter of
        ``plot_model_cartoon``). Defaults to 10.
    bin_size : float, optional
        Spacing in seconds of the legacy histogram grid, used when `bins` is
        None. Defaults to 0.05.
    bins : int, array-like, or str, optional
        Histogram bins for the RT histograms, as accepted by
        ``np.histogram_bin_edges``. When provided, wins over `bin_size` and is
        resolved on the pooled simulated + observed RTs. Defaults to None
        (legacy `bin_size` grid).
    step : bool, optional
        If True (default), draw histogram curves as edge-anchored step
        outlines; if False, as frequency polygons through the bin centers.
    uncertainty : {"band", "samples", "both"} or None, optional
        How posterior predictive uncertainty is displayed (same vocabulary as
        ``plot_predictive``). ``"band"`` draws graded pointwise quantile
        bands, ``"samples"`` per-draw curves, ``"both"`` combines them. None
        (default here) keeps the legacy rendering: a plug-in mean when
        `theta_mean` is given and per-draw overlays at `alpha_predictive`
        when `theta_samples` is given.
    intervals : list of (float, float), optional
        Pre-resolved quantile pairs for the bands, sorted widest-first (the
        output of ``_hdi_to_intervals``). Required when `uncertainty` is
        "band" or "both".
    hist_height : float or "auto", optional
        If a float, rescale all histogram curves by one common factor so the
        tallest drawn curve has this height (in y-data units above its
        bound). ``"auto"`` fits the tallest curve to 90% of the headroom
        between the (ribbon-aware) baseline and ylim_high. Defaults to None
        (raw defective-density units).
    n_trajectories : int, optional
        Number of trajectories to plot. Defaults to 0.
    delta_t_model : float, optional
        Time step of the drawn model geometry (boundaries, drift, non-decision
        time, starting point) and of the example trajectories. Defaults to
        0.01. It does not apply to the noisy RT simulations behind the
        predicted histograms: those use the simulator's default time step, as
        ``sample_posterior_predictive`` does, because a coarser step lengthens
        the simulated RTs (crossings between grid points go undetected).
    random_state : int | np.random.Generator, optional
        Seed (or an existing Generator, passed through unchanged) for every
        random choice in this renderer. Stream order: one simulator seed for
        the plug-in RT simulation (if ``theta_mean``), then one per posterior
        draw (if ``theta_samples``), then one trial pick + one simulator seed
        per trajectory. Defaults to None (fresh entropy, non-reproducible).
    obs : int, optional
        The ``obs_n`` label of one trial to condition the cartoon on. By
        default (None), the geometry of each draw derives from the trial-mean
        θ while the RT histograms stay marginal over trials; with ``obs`` set,
        every simulated layer conditions on that trial's θ.
    keep_slope : bool, optional
        Whether to plot drift slopes. Defaults to True.
    keep_boundary : bool, optional
        Whether to plot decision boundaries. Defaults to True.
    keep_ndt : bool, optional
        Whether to plot non-decision time. Defaults to True.
    keep_starting_point : bool, optional
        Whether to plot starting point. Defaults to True.
    markersize_starting_point : float or int, optional
        Size of starting point marker. Defaults to 50.
    markertype_starting_point : int, optional
        Type of starting point marker. Defaults to 0.
    markershift_starting_point : float or int, optional
        Shift of starting point marker. Defaults to 0.
    linewidth_histogram : float or int, optional
        Width of predictive histogram lines. Defaults to 1.5.
    linewidth_model : float or int, optional
        Width of model lines. Defaults to 1.5.
    linestyle_histogram : str, optional
        Line style of predictive histogram curves. Defaults to "-".
    linestyle_histogram_data : str, optional
        Line style of the observed-data histogram. Defaults to None (same as
        `linestyle_histogram`).
    linewidth_histogram_data : float, optional
        Width of the observed-data histogram lines. Defaults to None (same as
        `linewidth_histogram`).
    color_data : str, optional
        Color for data histogram. Defaults to "blue".
    color_predictive_mean : str, optional
        Color for posterior mean. Defaults to "black".
    color_predictive : str, optional
        Color for the predictive RT-histogram layers. Defaults to "black".
    color_model : str, optional
        Color for the model geometry — boundaries, drift, non-decision time,
        starting point, and their uncertainty layers. Kept neutral ("black")
        by default so the figure reads as: structure = neutral, predictions =
        predicted color, data = observed color.
    alpha_mean : float, optional
        Transparency of posterior mean. Defaults to 1.
    alpha_predictive : float, optional
        Deprecated alias for `alpha_uncertainty`, kept for GUI-heritage
        callers. In the legacy rendering (``uncertainty=None``) it sets the
        per-draw overlay opacity (default 0.05).
    alpha_uncertainty : float, optional
        Opacity of the uncertainty layer. None (default) resolves to 0.25 for
        bands and an automatic per-curve value for sample curves; an explicit
        0.0 is honored.
    alpha_trajectories : float, optional
        Transparency of trajectories. Defaults to 0.5.
    legend : bool, optional
        Whether to assemble a legend from the labeled artists on the main
        axis and the upper twin axis. Defaults to True.
    **kwargs
        Additional arguments passed to plotting functions.

    Returns
    -------
    matplotlib.axes.Axes
        The axis with the model cartoon plot.
    """
    if "n_samples" in kwargs:
        _logger.warning(
            "plot_func_model(n_samples=...) was renamed to n_reps= (simulation "
            "repetitions per parameter row); the old name will stop working in "
            "a future release."
        )
        n_reps = kwargs.pop("n_samples")
    if "hist_histtype" in kwargs:
        _logger.warning(
            "hist_histtype is no longer used: histogram curves are drawn from "
            "precomputed densities (see the `step` parameter) and the argument "
            "is ignored."
        )
        kwargs.pop("hist_histtype")

    # `alpha_predictive` is the deprecated spelling; map it onto the new knob
    # when the caller has not set `alpha_uncertainty` directly.
    if alpha_predictive is not None and alpha_uncertainty is None:
        alpha_uncertainty = alpha_predictive
    legacy_alpha = alpha_predictive if alpha_predictive is not None else 0.05
    legacy = uncertainty is None

    ylims_setting = kwargs.get("ylims", (-3, 3))
    ylims_auto = False
    if isinstance(ylims_setting, str):
        if ylims_setting != "auto":
            raise ValueError(
                f"`ylims` must be a (low, high) tuple, 'auto', or None; "
                f"got {ylims_setting!r}"
            )
        if hist_height == "auto":
            raise ValueError(
                "`hist_height='auto'` and `ylims='auto'` are mutually "
                "exclusive: one fits the histograms into the frame, the "
                "other fits the frame around the histograms."
            )
        ylims_auto = True
        ylim_low, ylim_high = -3.0, 3.0
    else:
        ylim_low, ylim_high = ylims_setting
    xlim_low, xlim_high = kwargs.get("xlims", (-0.05, 5))

    # One simulation horizon and one time grid for every geometry element.
    # The geometry only needs to exist a little past the visible right edge —
    # not out to the simulator's 20 s default, which put ~75% of every
    # boundary polyline outside the axes. Noisy RT simulations keep the long
    # default horizon: shortening it would censor slow RTs into -999 and
    # silently re-normalize the defective densities. They also keep the
    # simulator's default time step rather than delta_t_model: the walker is
    # only checked against the bounds on the time grid, so a crossing between
    # two grid points is missed, which acts like bounds widened by about
    # 0.58 * sqrt(delta_t) and lengthens the RTs. At delta_t_model=0.01 the
    # predicted histograms were visibly slower than the model's own
    # posterior predictive (sampled at the simulator's default step).
    max_t_geom = xlim_high + 0.5
    t_s = np.arange(0, max_t_geom, delta_t_model)

    # RUN SIMULATIONS
    # -------------------------------

    # One Generator drives every random choice in this renderer; simulator
    # seeds are drawn positionally from it, so no two consumers share a seed
    # (the old `rand_int + i` protocol seeded trajectory i and per-draw sim i
    # identically). An incoming Generator is passed through unchanged, so the
    # facets of one figure consume successive segments of a single stream —
    # distinct per facet, reproducible across calls.
    rng = np.random.default_rng(random_state)

    sim_out = None
    theta_ref: pd.DataFrame | None = None
    theta_draws: pd.DataFrame | None = None
    if theta_mean is not None:
        # RT histograms stay marginal over trials by default (they are a
        # predictive check against the pooled observed data); obs= conditions
        # them on that one trial along with the geometry.
        theta_ref = _reduce_theta(theta_mean, obs)
        sim_out = simulator(
            model=ssms_model_name(model_name),
            theta=theta_mean.values if obs is None else theta_ref.values,
            n_samples=n_reps,
            no_noise=False,
            # No delta_t: the simulator's default step, as in
            # sample_posterior_predictive (see the max_t_geom note).
            random_state=int(rng.integers(0, 2**31 - 1)),
        )

        # Simulate model without noise: posterior mean
        # (this allows to extract the time-dynamics of the drift e.g.)
        # Reduced θ: the reference geometry describes one coherent parameter
        # vector (the trial mean by default, trial `obs` when given), so
        # boundary, drift, ndt, and starting point agree by construction.
        sim_out_no_noise = simulator(
            model=ssms_model_name(model_name),
            theta=theta_ref.values,
            n_samples=1,
            no_noise=True,
            delta_t=delta_t_model,
            max_t=max_t_geom,
            smooth_unif=False,
        )

    # Simulate model without noise: posterior samples
    if theta_samples is not None:
        theta_draws = _reduce_theta(theta_samples, obs)
        posterior_pred_no_noise = {}
        posterior_pred_sims = {}
        for i, (chain, draw) in enumerate(theta_draws.index):
            # Same reduction per draw: one θ per (chain, draw) keeps every
            # geometry element of a draw consistent and comparable with the
            # reference geometry.
            posterior_pred_no_noise[i] = simulator(
                model=ssms_model_name(model_name),
                theta=theta_draws.iloc[[i]].values,
                n_samples=1,
                no_noise=True,
                delta_t=delta_t_model,
                max_t=max_t_geom,
                smooth_unif=False,
            )

            # Simulate model: posterior samples
            posterior_pred_sims[i] = simulator(
                model=ssms_model_name(model_name),
                theta=(
                    theta_samples.loc[(chain, draw), :].values
                    if obs is None
                    else theta_draws.iloc[[i]].values
                ),
                n_samples=n_reps,
                no_noise=False,
                # No delta_t: the simulator's default step, as in
                # sample_posterior_predictive (see the max_t_geom note).
                random_state=int(rng.integers(0, 2**31 - 1)),
            )

    # Simulate trajectories: noisy realizations of the SAME reduced θ that
    # draws the reference geometry, so trajectories illustrate diffusion
    # noise around the bounds actually on screen and their crossing markers
    # land on the drawn boundary by construction. (Previously each trajectory
    # simulated a different random trial's θ against the reference geometry.
    # Posterior uncertainty stays the bands' job.)
    sim_out_traj = {}
    if n_trajectories > 0:
        if theta_ref is not None:
            theta_traj = theta_ref
        elif theta_draws is not None:
            # Direct renderer calls without theta_mean: one real draw's θ —
            # deterministic under the seed, never a composed vector.
            theta_traj = theta_draws.iloc[[int(rng.integers(len(theta_draws)))]]
        else:  # pragma: no cover
            raise ValueError("No theta values provided but n_trajectories is > 0")
        for i in range(n_trajectories):
            sim_out_traj[i] = simulator(
                model=ssms_model_name(model_name),
                theta=theta_traj.values,
                n_samples=1,
                no_noise=False,
                delta_t=delta_t_model,
                max_t=max_t_geom,
                random_state=int(rng.integers(0, 2**31 - 1)),
                smooth_unif=False,
            )

    # ADD DATA HISTOGRAMS. The baseline is anchored to the same no-noise
    # simulation that draws the reference boundary, so the histograms sit
    # exactly on the drawn bound (sim_out's metadata describes a different
    # trial of the noisy mean simulation).
    hist_bottom_high, hist_bottom_low = calculate_histogram_bounds(
        theta_mean,
        theta_samples,
        sim_out_no_noise if (theta_mean is not None) else None,
        posterior_pred_no_noise if (theta_samples is not None) else None,
        **kwargs,
    )

    axis.set_xlim(xlim_low, xlim_high)
    axis.set_ylim(ylim_low, ylim_high)
    axis_twin_up: Axes = axis.twinx()
    axis_twin_down: Axes = axis.twinx()
    axis_twin_up.set_ylim(ylim_low, ylim_high)
    axis_twin_up.set_yticks([])
    axis_twin_down.set_ylim(ylim_high, ylim_low)
    axis_twin_down.set_yticks([])
    axis_twin_down.set_axis_off()
    axis_twin_up.set_axis_off()

    # This ensures zorder across axis elements is correct
    # for the sequence in which they are invoked.
    axis.set_zorder(1)
    axis.set_facecolor("none")

    # Shared bin edges for every histogram in this facet. `bins=None` keeps
    # the legacy bin_size grid bit-for-bit; an explicit `bins` wins and is
    # resolved on the pooled RTs that will actually be drawn.
    if bins is None:
        bin_edges = np.arange(xlim_low, xlim_high, bin_size)
    else:
        if bin_size != 0.05:
            _logger.warning("Both `bins` and `bin_size` were provided; `bins` wins.")
        pooled: list[np.ndarray] = []
        if theta_mean is not None and sim_out is not None:
            rts = np.asarray(sim_out["rts"]).ravel()
            pooled.append(np.abs(rts[rts != -999]))
        if theta_samples is not None:
            for sim_out_tmp in posterior_pred_sims.values():
                rts = np.asarray(sim_out_tmp["rts"]).ravel()
                pooled.append(np.abs(rts[rts != -999]))
        if data is not None:
            obs_rts = data["rt"].to_numpy()
            pooled.append(np.abs(obs_rts[obs_rts != -999]))
        bin_edges = np.histogram_bin_edges(
            np.concatenate(pooled) if pooled else np.array([0.0, 1.0]),
            bins=bins,
            range=(max(xlim_low, 0.0), xlim_high),
        )

    # Per-draw density matrices (and the observed densities) in raw defective-
    # density units. `scale` maps them all with one common factor so up/down
    # and predicted/observed stay comparable.
    densities_up: np.ndarray | None = None
    densities_down: np.ndarray | None = None
    if not legacy and theta_samples is not None:
        densities_up, densities_down = _density_matrices(posterior_pred_sims, bin_edges)
        if densities_up.shape[0] < 10 and uncertainty in ("band", "both"):
            _logger.warning(
                "Quantile bands over fewer than 10 posterior draws are noisy; "
                "consider a larger `n_samples`."
            )
    plugin_up: np.ndarray | None = None
    plugin_down: np.ndarray | None = None
    if theta_mean is not None and sim_out is not None:
        plugin_up, plugin_down = _density_matrices({0: sim_out}, bin_edges)

    obs_up: np.ndarray | None = None
    obs_down: np.ndarray | None = None
    if data is not None:
        obs_up, obs_down = _defective_densities(
            data["rt"].to_numpy(), data["response"].to_numpy(), bin_edges
        )

    def _visible_ribbon_max() -> float:
        # Highest point any (no-noise) boundary reaches inside the visible
        # x-range — expanding bounds rise above their t=0 anchor.
        if not keep_boundary:
            # No ribbon is drawn, so reserving headroom for one just shrinks
            # the histogram for nothing.
            return 0.0
        n_vis = int(xlim_high / delta_t_model) + 1
        if theta_samples is not None:
            return max(
                float(
                    np.max(
                        np.maximum(
                            posterior_pred_no_noise[k]["metadata"]["boundary"][:n_vis],
                            0,
                        )
                    )
                )
                for k in posterior_pred_no_noise
            )
        if theta_mean is not None:
            return float(
                np.max(np.maximum(sim_out_no_noise["metadata"]["boundary"][:n_vis], 0))
            )
        return 0.0

    hist_height_: float | None
    if hist_height == "auto":
        # Fit the tallest curve into the vertical headroom. The baseline must
        # clear the highest point any boundary ribbon reaches inside the
        # visible x-range (expanding bounds rise above the t=0 anchor), on
        # the tighter of the two mirrored sides.
        effective_bottom = max(hist_bottom_high, hist_bottom_low, _visible_ribbon_max())
        headroom = ylim_high - effective_bottom
        if headroom > 0:
            hist_height_ = HIST_HEIGHT_MARGIN * headroom
        else:
            hist_height_ = None
            _logger.warning(
                "hist_height='auto': no positive headroom above the histogram "
                "baseline within ylims; using raw densities."
            )
    elif isinstance(hist_height, str):
        raise ValueError(
            f"`hist_height` must be a float, 'auto', or None; got {hist_height!r}"
        )
    else:
        hist_height_ = hist_height

    if hist_height_ is not None:
        peak = max(
            (
                m.max()
                for m in (densities_up, densities_down, plugin_up, plugin_down)
                if m is not None
            ),
            default=0.0,
        )
        if obs_up is not None and obs_down is not None:
            peak = max(peak, obs_up.max(), obs_down.max())
        hist_scale = hist_height_ / peak if peak > 0 else 1.0
    else:
        hist_scale = 1.0

    if ylims_auto:
        # The mirror image of hist_height="auto": keep the raw density scale
        # and grow the frame so the tallest drawn side (and the visible
        # ribbon top) occupies HIST_HEIGHT_MARGIN of it. Never shrinks below
        # the default limits, and stays symmetric like them.
        peak_up = max(
            (m.max() for m in (densities_up, plugin_up, obs_up) if m is not None),
            default=0.0,
        )
        peak_down = max(
            (m.max() for m in (densities_down, plugin_down, obs_down) if m is not None),
            default=0.0,
        )
        content_top = max(
            hist_bottom_high + hist_scale * peak_up,
            hist_bottom_low + hist_scale * peak_down,
            _visible_ribbon_max(),
        )
        ylim_high = max(ylim_high, float(content_top) / HIST_HEIGHT_MARGIN)
        ylim_low = -ylim_high
        axis.set_ylim(ylim_low, ylim_high)
        axis_twin_up.set_ylim(ylim_low, ylim_high)
        axis_twin_down.set_ylim(ylim_high, ylim_low)

    axis_twin_up.set_zorder(0)
    axis_twin_down.set_zorder(0)

    # Predictive histogram layers. The two twins get identical calls — the
    # lower twin's inverted ylim renders its curves downward from the bound.
    twin_sides = (
        (axis_twin_up, hist_bottom_high, True),
        (axis_twin_down, hist_bottom_low, False),
    )
    if not legacy:
        band_matrices = (
            (densities_up, densities_down)
            if densities_up is not None and densities_down is not None
            else (plugin_up, plugin_down)
        )
        if band_matrices[0] is not None and band_matrices[1] is not None:
            for ax_twin, bottom, is_up in twin_sides:
                _add_uncertain_histograms(
                    ax_twin,
                    bin_edges,
                    bottom,
                    band_matrices[0] if is_up else band_matrices[1],
                    uncertainty=uncertainty,
                    intervals=intervals,
                    step=step,
                    scale=hist_scale,
                    color=color_predictive,
                    linestyle=linestyle_histogram,
                    linewidth=linewidth_histogram,
                    alpha_mean=alpha_mean,
                    alpha_uncertainty=alpha_uncertainty,
                    add_labels=is_up,
                )
    else:
        # Legacy rendering: plug-in mean curve, plus per-draw overlays at the
        # old fixed alpha when samples are given.
        if plugin_up is not None and plugin_down is not None:
            for ax_twin, bottom, is_up in twin_sides:
                _add_uncertain_histograms(
                    ax_twin,
                    bin_edges,
                    bottom,
                    plugin_up if is_up else plugin_down,
                    uncertainty=None,
                    intervals=None,
                    step=step,
                    scale=hist_scale,
                    color=color_predictive_mean,
                    linestyle=linestyle_histogram,
                    linewidth=linewidth_histogram,
                    alpha_mean=alpha_mean,
                    alpha_uncertainty=None,
                    add_labels=is_up,
                )
        if theta_samples is not None:
            legacy_up, legacy_down = _density_matrices(posterior_pred_sims, bin_edges)
            for ax_twin, bottom, is_up in twin_sides:
                _add_uncertain_histograms(
                    ax_twin,
                    bin_edges,
                    bottom,
                    legacy_up if is_up else legacy_down,
                    uncertainty="samples",
                    intervals=None,
                    step=step,
                    scale=hist_scale,
                    color=color_predictive,
                    linestyle=linestyle_histogram,
                    linewidth=linewidth_histogram,
                    alpha_mean=alpha_mean,
                    alpha_uncertainty=legacy_alpha,
                    add_labels=is_up,
                    draw_mean=False,
                )

    # Observed data — the light layer beneath the prediction, never banded.
    if obs_up is not None and obs_down is not None:
        ls_data = (
            linestyle_histogram_data
            if linestyle_histogram_data is not None
            else linestyle_histogram
        )
        lw_data = (
            linewidth_histogram_data
            if linewidth_histogram_data is not None
            else linewidth_histogram
        )
        for ax_twin, bottom, is_up in twin_sides:
            x_o, y_o = _curve_xy(bin_edges, obs_up if is_up else obs_down, step)
            _draw_observed(
                ax_twin,
                x_o,
                bottom + hist_scale * y_o,
                bottom=bottom,
                color=color_data,
                linestyle=ls_data,
                linewidth=lw_data,
                label="observed" if is_up else "_nolegend_",
            )

    z_cnt = 0  # controlling the order of elements in plot

    if theta_samples is not None:
        # ADD MODEL CARTOONS (on the shared t_s grid):
        if legacy:
            # Legacy rendering: one full five-artist cartoon per draw,
            # including the per-draw ndt axvlines.
            for _, sim_out_tmp in posterior_pred_no_noise.items():
                _add_model_cartoon_to_ax(
                    sample=sim_out_tmp,
                    axis=axis,
                    keep_slope=keep_slope,
                    keep_boundary=keep_boundary,
                    keep_ndt=keep_ndt,
                    keep_starting_point=keep_starting_point,
                    markersize_starting_point=markersize_starting_point,
                    markertype_starting_point=markertype_starting_point,
                    markershift_starting_point=markershift_starting_point,
                    delta_t_graph=delta_t_model,
                    alpha=legacy_alpha,
                    lw_m=linewidth_model,
                    ylim_low=ylim_low,
                    ylim_high=ylim_high,
                    t_s=t_s,
                    color=color_model,
                    zorder_cnt=z_cnt,
                )
                z_cnt += 1
        else:
            b_high_m, b_low_m, drifts_m, ndts, z_abs = _geometry_arrays(
                posterior_pred_no_noise, t_s, delta_t_model
            )
            n_geom_draws = b_high_m.shape[0]
            geom_spaghetti_alpha = (
                alpha_uncertainty
                if alpha_uncertainty is not None
                else float(np.clip(4.0 / n_geom_draws, 0.02, 0.25))
            )
            geom_base_alpha = (
                alpha_uncertainty if alpha_uncertainty is not None else 0.25
            )
            ndt_ref = (
                float(np.asarray(sim_out_no_noise["metadata"]["t"]).ravel()[0])
                if theta_mean is not None
                else float(np.mean(ndts))
            )

            if uncertainty in ("samples", "both"):
                # Per-draw geometry spaghetti. The ndt axvlines are replaced
                # by the rug below — N near-vertical dashed lines were the
                # single worst clutter contributor of the old rendering.
                for _, sim_out_tmp in posterior_pred_no_noise.items():
                    _add_model_cartoon_to_ax(
                        sample=sim_out_tmp,
                        axis=axis,
                        keep_slope=keep_slope,
                        keep_boundary=keep_boundary,
                        keep_ndt=False,
                        keep_starting_point=keep_starting_point,
                        markersize_starting_point=markersize_starting_point,
                        markertype_starting_point=markertype_starting_point,
                        markershift_starting_point=markershift_starting_point,
                        delta_t_graph=delta_t_model,
                        alpha=geom_spaghetti_alpha,
                        lw_m=0.6 * linewidth_model,
                        ylim_low=ylim_low,
                        ylim_high=ylim_high,
                        t_s=t_s,
                        color=color_model,
                        zorder_cnt=0,
                    )

            if uncertainty in ("band", "both") and intervals:
                if keep_boundary:
                    _render_boundary_bands(
                        axis,
                        t_s,
                        b_high_m,
                        b_low_m,
                        intervals,
                        geom_base_alpha,
                        color_model,
                    )
                if keep_slope:
                    _render_drift_band(
                        axis,
                        t_s,
                        drifts_m,
                        ndt_ref,
                        intervals,
                        geom_base_alpha,
                        color_model,
                    )
                if keep_starting_point:
                    _render_start_uncertainty(
                        axis,
                        ndt_ref,
                        z_abs,
                        intervals,
                        uncertainty,
                        geom_base_alpha,
                        markershift_starting_point,
                        linewidth_model,
                        color_model,
                    )
            if keep_ndt:
                _render_ndt_uncertainty(
                    axis,
                    ndts,
                    intervals,
                    uncertainty,
                    geom_base_alpha,
                    color_model,
                )

    if theta_mean is not None:
        # Model cartoon for the reference geometry. In uncertainty modes it
        # sits above every band/spaghetti layer (zorder 1030); in legacy mode
        # it keeps its historical slot just above the per-draw cartoons.
        _add_model_cartoon_to_ax(
            sample=sim_out_no_noise,
            axis=axis,
            keep_slope=keep_slope,
            keep_boundary=keep_boundary,
            keep_ndt=keep_ndt,
            keep_starting_point=keep_starting_point,
            markersize_starting_point=markersize_starting_point,
            markertype_starting_point=markertype_starting_point,
            markershift_starting_point=markershift_starting_point,
            delta_t_graph=delta_t_model,
            alpha=alpha_mean,
            lw_m=linewidth_model,
            ylim_low=ylim_low,
            ylim_high=ylim_high,
            t_s=t_s,
            color=color_model,
            zorder_cnt=(z_cnt + 1) if legacy else 30,
        )

    # Add in trajectories
    if n_trajectories > 0:
        _add_trajectories(
            axis=axis,
            sample=sim_out_traj,
            t_s=t_s,
            delta_t_graph=delta_t_model,
            n=n_trajectories,
            alpha=alpha_trajectories,
            **kwargs,
        )

    # Legend: harvest labeled artists from the main axis and the upper twin
    # (the lower twin labels everything "_nolegend_"), order them with the
    # shared predictive-family ranking, and dedupe by label keeping the first.
    if legend:
        handles: list = []
        labels: list[str] = []
        for ax_ in (axis, axis_twin_up):
            h_, l_ = ax_.get_legend_handles_labels()
            handles.extend(h_)
            labels.extend(l_)
        if labels:
            seen: set[str] = set()
            ordered = []
            for i in _legend_order(labels):
                if labels[i] not in seen:
                    seen.add(labels[i])
                    ordered.append(i)
            # Outside the axes: the combined histogram + geometry legend is
            # too tall to float inside the plot without covering data.
            axis.legend(
                [handles[i] for i in ordered],
                [labels[i] for i in ordered],
                frameon=False,
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
            )
    return axis


def calculate_histogram_bounds(
    theta_mean: pd.DataFrame | None,
    theta_samples: pd.DataFrame | None,
    sim_out: dict[str, Any] | None,
    posterior_pred_no_noise: dict[int, dict[str, Any]] | None,
    **kwargs: Any,
) -> tuple[float, float]:
    """Calculate the bounds for histograms in model cartoon plots.

    This function determines appropriate histogram bounds based on either
    the posterior mean or posterior samples. If neither
    is provided, it returns default values.

    Parameters
    ----------
    theta_mean : pd.DataFrame | None
        DataFrame containing posterior mean parameters. If None, will try to use
        theta_samples instead.
    theta_samples : pd.DataFrame | None
        DataFrame containing posterior samples. Only used if theta_mean is None.
    sim_out : dict[str, Any] | None
        Dictionary containing simulation output for posterior mean.
    posterior_pred_no_noise : dict[int, dict[str, Any]] | None
        Dictionary containing simulation output for posterior samples without noise.
    **kwargs : Any
        Additional keyword arguments. Can include:
        - hist_bottom_high: float - override for upper histogram bound
        - hist_bottom_low: float - override for lower histogram bound

    Returns
    -------
    tuple[float, float]
        Upper and lower bounds for the histograms (hist_bottom_high, hist_bottom_low).
    """
    theta_mean_is_none = theta_mean is None
    theta_samples_is_none = theta_samples is None
    b_high = 3
    b_low = 3
    if all([theta_mean_is_none, theta_samples_is_none]):
        _logger.warning(
            'No "theta_mean" provided. Using default values for histogram'
            " location. Likely highly suboptimal choice!"
        )
        return b_high, b_low

    if not theta_mean_is_none:
        if sim_out is None:
            raise ValueError("No sim_out provided but theta_mean is not None")
        else:
            boundary_data = sim_out["metadata"]["boundary"]
            b_high = np.maximum(boundary_data, 0)[0]
            b_low = np.minimum(-boundary_data, 0)[0]
    elif not theta_samples_is_none:
        if posterior_pred_no_noise is None:
            raise ValueError(
                "No posterior_pred_no_noise provided but theta_samples is not None"
            )
        else:
            all_boundaries = [
                posterior_pred_no_noise[key_]["metadata"]["boundary"]
                for key_ in posterior_pred_no_noise
            ]
            b_high = np.max([np.maximum(boundary, 0)[0] for boundary in all_boundaries])
            b_low = np.min([np.minimum(-boundary, 0)[0] for boundary in all_boundaries])
    hist_bottom_high = kwargs.get("hist_bottom_high", b_high)
    hist_bottom_low = kwargs.get("hist_bottom_low", -b_low)
    return hist_bottom_high, hist_bottom_low


# AF-TODO: Add documentation for this function
def _add_trajectories(
    axis: Axes,
    sample: dict[int, Any],
    t_s: np.ndarray,
    delta_t_graph: float = 0.01,
    n: int = 10,
    highlight_rt_choice: bool = True,
    markersize_rt_choice: float | int = 50,
    markertype_rt_choice: str = "*",
    markercolor_rt_choice: str | list[str] | Mapping[Any, str] = "red",
    linewidth: float | int = 1,
    alpha: float | int = 0.5,
    colors: str | list[str] | Mapping[Any, str] | None = None,
    **kwargs,
):
    """Add simulated decision trajectories to a given matplotlib axis.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        The axis to add the trajectories to.
    sample : dict
        Dictionary containing simulation data including trajectories and metadata.
    t_s : numpy.ndarray
        Array of timepoints for plotting.
    delta_t_graph : float, optional
        Time step size for plotting, by default 0.01.
    n : int, optional
        Number of trajectories to plot, by default 10.
    highlight_trajectory_rt_choice : bool, optional
        Whether to highlight the response time and choice with a marker, by default
        True.
    markersize_trajectory_rt_choice : float or int, optional
        Size of marker for response time/choice, by default 50.
    markertype_trajectory_rt_choice : str, optional
        Marker style for response time/choice, by default "*".
    markercolor_trajectory_rt_choice : str, int, list or dict, optional
        Color(s) for response time/choice markers. Can be a single color,
        list of colors, or dict mapping choices to colors. By default "red".
    linewidth : float or int, optional
        Line width for trajectories, by default 1.
    alpha : float or int, optional
        Opacity of trajectories, by default 0.5.
    colors : str, list, dict, or None, optional
        Color(s) for trajectories. Can be a single color, list of colors,
        or dict mapping choices to colors. When ``None`` (default), uses
        ``TRAJ_COLOR_DEFAULT_DICT``.
    **kwargs
        Additional keyword arguments passed to plotting functions.
    """
    # Check markercolor type
    possible_choices = sample[0]["metadata"]["possible_choices"]
    if isinstance(markercolor_rt_choice, str):
        markercolor_rt_choice_dict: Mapping[Any, str] = {
            value_: markercolor_rt_choice for value_ in possible_choices
        }
    elif isinstance(markercolor_rt_choice, list):
        if len(markercolor_rt_choice) < len(possible_choices):
            raise ValueError(
                "The `markercolor_rt_choice` list must have at least as many "
                f"entries as possible choices ({len(possible_choices)}), "
                f"but got {len(markercolor_rt_choice)}."
            )
        markercolor_rt_choice_dict = {
            value_: markercolor_rt_choice[cnt]
            for cnt, value_ in enumerate(possible_choices)
        }
    elif isinstance(markercolor_rt_choice, Mapping):
        markercolor_rt_choice_dict = markercolor_rt_choice
    else:
        raise ValueError(
            "The `markercolor_rt_choice` argument must be a string, list, or mapping."
        )

    # Check trajectory color type
    if colors is None:
        colors_dict: Mapping[Any, str] = dict(TRAJ_COLOR_DEFAULT_DICT)
    elif isinstance(colors, str):
        colors_dict = {value_: colors for value_ in possible_choices}
    elif isinstance(colors, list):
        if len(colors) < len(possible_choices):
            raise ValueError(
                "The `colors` list must have at least as many entries as "
                f"possible choices ({len(possible_choices)}), "
                f"but got {len(colors)}."
            )
        colors_dict = {
            value_: colors[cnt] for cnt, value_ in enumerate(possible_choices)
        }
    elif isinstance(colors, Mapping):
        colors_dict = colors
    else:
        raise ValueError("The `colors` argument must be a string, list, or mapping.")

    # Trajectories. Bounds and ndt-roll derive per trajectory from its OWN
    # simulation metadata (was: sample[0] anchored every marker) — value-
    # identical while all trajectories share one θ, and correct if a caller
    # ever passes per-draw trajectory sims.
    for i in range(n):
        metadata = sample[i]["metadata"]
        b_high = np.maximum(metadata["boundary"], 0)
        b_low = np.minimum((-1) * metadata["boundary"], 0)
        b_h_init = b_high[0]
        b_l_init = b_low[0]
        # .item() extracts a Python scalar; required since NumPy >= 1.25
        # deprecated implicit ndim>0-to-scalar conversion inside int()/float().
        n_roll = int((metadata["t"][0] / delta_t_graph + 1).item())
        b_high = np.roll(b_high, n_roll)
        b_high[:n_roll] = b_h_init
        b_low = np.roll(b_low, n_roll)
        b_low[:n_roll] = b_l_init

        tmp_traj = metadata["trajectory"]
        tmp_traj_choice = float(sample[i]["choices"].flatten().item())
        maxid = np.minimum(np.argmax(np.where(tmp_traj > -999)), t_s.shape[0])

        axis.plot(
            t_s[:maxid] + metadata["t"][0],  # sample.t.values[0],
            tmp_traj[:maxid],
            color=colors_dict[tmp_traj_choice],
            alpha=alpha,
            linewidth=linewidth,
            zorder=2000 + i,
        )

        # Identify boundary value at timepoint of crossing
        if (maxid + n_roll < len(b_high)) and (maxid + n_roll < len(b_low)):
            b_tmp = (
                b_high[maxid + n_roll] if tmp_traj_choice > 0 else b_low[maxid + n_roll]
            )
            if highlight_rt_choice:
                axis.scatter(
                    t_s[maxid] + metadata["t"][0],
                    b_tmp,
                    markersize_rt_choice,
                    color=markercolor_rt_choice_dict[tmp_traj_choice],
                    alpha=1,
                    marker=markertype_rt_choice,
                    zorder=2000 + i,
                )
        else:
            _logger.warning(
                "Timepoint of crossing is out of bounds for boundary values. "
                "Skipping boundary value highlighting."
            )


def _defective_densities(
    rts: np.ndarray,
    choices: np.ndarray,
    bin_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-side defective RT densities for one set of simulated trials.

    The upper density integrates to P(choice == 1 | valid) and the lower to
    the complement, so the two sides jointly integrate to 1 — the invariant
    the old per-point ``ax.hist`` weights encoded. Deadline misses (``-999``)
    are excluded from both the numerator and the denominator, matching the
    previous behavior. ``np.diff(bin_edges)`` generalizes the uniform
    ``bin_size`` assumption so user-supplied edge arrays work.
    """
    rts = np.asarray(rts).ravel()
    choices = np.asarray(choices).ravel()
    valid = rts != -999
    up = np.abs(rts[valid & (choices == 1)])
    down = np.abs(rts[valid & (choices != 1)])
    n_total = up.size + down.size
    n_bins = len(bin_edges) - 1
    if n_total == 0:
        return np.zeros(n_bins), np.zeros(n_bins)
    widths = np.diff(bin_edges)
    dens_up = np.histogram(up, bins=bin_edges)[0] / (n_total * widths)
    dens_down = np.histogram(down, bins=bin_edges)[0] / (n_total * widths)
    return dens_up, dens_down


def _density_matrices(
    sim_outs: Mapping[int, dict],
    bin_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack per-draw defective densities into ``(n_draws, n_bins)`` matrices.

    One row per posterior draw's simulation output, on the shared bin edges —
    the substrate for pointwise mean and quantile-band computation.
    """
    ups, downs = zip(
        *(
            _defective_densities(s["rts"], s["choices"], bin_edges)
            for s in sim_outs.values()
        )
    )
    return np.vstack(ups), np.vstack(downs)


def _defective_densities_n(
    rts: np.ndarray,
    choices_arr: np.ndarray,
    bin_edges: np.ndarray,
    choices: list[int],
) -> dict[int, np.ndarray]:
    """Per-choice defective RT densities for one set of simulated trials.

    The >2-choice sibling of `_defective_densities`: each choice's density
    integrates to P(choice | valid), so the densities jointly integrate to 1.
    Deadline misses (``-999``) are excluded from numerator and denominator.
    """
    rts = np.asarray(rts).ravel()
    choices_arr = np.asarray(choices_arr).ravel()
    valid = rts != -999
    n_total = int(valid.sum())
    n_bins = len(bin_edges) - 1
    if n_total == 0:
        return {choice: np.zeros(n_bins) for choice in choices}
    widths = np.diff(bin_edges)
    return {
        choice: (
            np.histogram(np.abs(rts[valid & (choices_arr == choice)]), bins=bin_edges)[
                0
            ]
            / (n_total * widths)
        )
        for choice in choices
    }


def _density_matrices_n(
    sim_outs: Mapping[int, dict],
    bin_edges: np.ndarray,
    choices: list[int],
) -> dict[int, np.ndarray]:
    """Stack per-draw per-choice densities into ``{choice: (n_draws, n_bins)}``."""
    per_draw = [
        _defective_densities_n(s["rts"], s["choices"], bin_edges, choices)
        for s in sim_outs.values()
    ]
    return {choice: np.vstack([d[choice] for d in per_draw]) for choice in choices}


def _add_uncertain_histograms(
    ax: Axes,
    bin_edges: np.ndarray,
    bottom: float,
    densities: np.ndarray,
    *,
    uncertainty: Literal["band", "samples", "both"] | None,
    intervals: list[tuple[float, float]] | None,
    step: bool,
    scale: float,
    color: str,
    linestyle: str,
    linewidth: float,
    alpha_mean: float,
    alpha_uncertainty: float | None,
    add_labels: bool,
    draw_mean: bool = True,
) -> None:
    """Draw one side's RT histogram layers onto a twin axis.

    Renders the #1123 layer stack — per-draw sample curves (zorder 1), graded
    quantile bands (2), and the mean curve (3) — from a precomputed
    ``(n_draws, n_bins)`` density matrix. All y values are ``bottom +
    scale * density``; the inverted ylim on the lower twin handles mirroring,
    so this function is identical for both sides. Called exactly twice per
    facet; ``add_labels`` is True only for the upper twin so each layer gets
    one legend entry.
    """
    n_draws = densities.shape[0]

    def label(text: str) -> str:
        return text if add_labels else "_nolegend_"

    # Layer 1 — per-draw sample curves ("spaghetti").
    if uncertainty in ("samples", "both"):
        alpha_samples = (
            alpha_uncertainty
            if alpha_uncertainty is not None
            else float(np.clip(4.0 / n_draws, 0.02, 0.25))
        )
        first = True
        for row in densities:
            x, y = _curve_xy(bin_edges, row, step)
            ax.plot(
                x,
                bottom + scale * y,
                color=color,
                linestyle=linestyle,
                linewidth=0.6 * linewidth,
                alpha=alpha_samples,
                zorder=1,
                label=label("predictive draws") if first else "_nolegend_",
            )
            first = False

    # Layer 2 — graded uncertainty bands, widest first so narrower bands
    # print on top with higher opacity.
    if uncertainty in ("band", "both") and intervals:
        base_alpha = alpha_uncertainty if alpha_uncertainty is not None else 0.25
        band_alphas = _band_alphas(base_alpha, len(intervals))
        for (lo, hi), band_alpha in zip(intervals, band_alphas):
            x_b, y_lo = _curve_xy(bin_edges, np.quantile(densities, lo, axis=0), step)
            _, y_hi = _curve_xy(bin_edges, np.quantile(densities, hi, axis=0), step)
            ax.fill_between(
                x_b,
                bottom + scale * y_lo,
                bottom + scale * y_hi,
                color=color,
                alpha=float(band_alpha),
                linewidth=0,
                zorder=2,
                label=label(f"{hi - lo:.0%} interval"),
            )

    # Layer 3 — the predictive mean. With uncertainty on this is the pointwise
    # mean across draws (it cannot exit its own bands); with uncertainty off
    # the caller passes the single plug-in density as the only row. The legacy
    # per-draw overlay path sets `draw_mean=False` because its mean curve, if
    # any, comes from a separate plug-in call.
    if draw_mean:
        x_m, y_m = _curve_xy(bin_edges, densities.mean(axis=0), step)
        ax.plot(
            x_m,
            bottom + scale * y_m,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha_mean,
            zorder=3,
            label=label("predicted"),
        )


def _add_model_cartoon_to_ax(
    sample: dict,
    axis: Axes,
    t_s: np.ndarray,
    ylim_low: float,
    ylim_high: float,
    keep_slope: bool = True,
    keep_boundary: bool = True,
    keep_ndt: bool = True,
    keep_starting_point: bool = True,
    markersize_starting_point: float | int = 80,
    markertype_starting_point: str = ">",
    markershift_starting_point: float | int = -0.05,
    delta_t_graph: float | None = None,
    alpha: float | None = None,
    lw_m: float | None = None,
    tmp_label: str | None = None,
    zorder_cnt: int = 1,
    color: str = "black",
):
    """Add a model cartoon visualization to a matplotlib axis.

    Parameters
    ----------
    sample : dict
        Dictionary containing model metadata including boundary,
        trajectory, time points, etc.
    axis : Axes
        Matplotlib axis to plot on.
    keep_slope : bool, default=True
        Whether to plot the trajectory slope.
    keep_boundary : bool, default=True
        Whether to plot decision boundaries.
    keep_ndt : bool, default=True
        Whether to plot non-decision time marker.
    keep_starting_point : bool, default=True
        Whether to plot starting point marker.
    markersize_starting_point : float or int, default=80
        Size of starting point marker.
    markertype_starting_point : float or int, default=1
        Marker type for starting point.
    markershift_starting_point : float or int, default=-0.05
        Horizontal shift of starting point marker.
    delta_t_graph : float, optional
        Time step size for plotting.
    alpha : float, optional
        Opacity of plot elements.
    lw_m : float, optional
        Line width for plot elements.
    tmp_label : str, optional
        Label for plot legend.
    ylim_low : float or int, optional
        Lower y-axis limit.
    ylim_high : float or int, optional
        Upper y-axis limit.
    t_s : numpy.ndarray, optional
        Time points array.
    zorder_cnt : int, default=1
        Base z-order for plot elements.
    color : str, default="black"
        Color for plot elements.
    """
    # Make bounds
    (b_high, b_low) = (
        np.maximum(sample["metadata"]["boundary"], 0),
        np.minimum((-1) * sample["metadata"]["boundary"], 0),
    )

    # Set initial boundary value
    b_h_init = b_high[0]
    b_l_init = b_low[0]

    # Push boundary forward to accomodate non-decision time
    # Initial boundary value applied from t = 0 to t = t_ndt
    # .item(): NumPy >= 1.25 deprecated implicit ndim>0-to-scalar conversion.
    n_roll = int((sample["metadata"]["t"][0] / delta_t_graph + 1).item())
    b_high = np.roll(b_high, n_roll)
    b_high[:n_roll] = b_h_init
    b_low = np.roll(b_low, n_roll)
    b_low[:n_roll] = b_l_init

    tmp_traj = sample["metadata"]["trajectory"]
    maxid = np.minimum(np.argmax(np.where(tmp_traj > -999)), t_s.shape[0])

    if keep_boundary:
        # Upper bound
        axis.plot(
            t_s,
            b_high[: t_s.shape[0]],
            color=color,
            alpha=alpha,
            zorder=1000 + zorder_cnt,
            linewidth=lw_m,
            label=tmp_label,
        )

        # Lower bound
        axis.plot(
            t_s,
            b_low[: t_s.shape[0]],
            color=color,
            alpha=alpha,
            zorder=1000 + zorder_cnt,
            linewidth=lw_m,
        )

    # Slope
    if keep_slope:
        axis.plot(
            t_s[:maxid] + sample["metadata"]["t"][0],
            tmp_traj[:maxid],
            color=color,
            alpha=alpha,
            zorder=1000 + zorder_cnt,
            linewidth=lw_m,
        )  # TOOK AWAY LABEL

    # Non-decision time
    if keep_ndt:
        axis.axvline(
            x=sample["metadata"]["t"][0],
            ymin=ylim_low,
            ymax=ylim_high,
            color=color,
            linestyle="--",
            linewidth=lw_m,
            zorder=1000 + zorder_cnt,
            alpha=alpha,
        )
    # Starting point
    if keep_starting_point:
        axis.scatter(
            sample["metadata"]["t"][0] + markershift_starting_point,
            b_low[0] + (sample["metadata"]["z"][0] * (b_high[0] - b_low[0])),
            markersize_starting_point,
            marker=markertype_starting_point,
            color=color,
            alpha=alpha,
            zorder=1000 + zorder_cnt,
        )


def _reduce_theta(theta: pd.DataFrame, obs: int | None = None) -> pd.DataFrame:
    """Reduce a θ frame to one row per posterior draw.

    The geometry of a cartoon must describe one coherent parameter vector —
    this is that reduction. Frames carrying a ``(chain, draw, obs_n)``
    MultiIndex reduce within each ``(chain, draw)`` group: the across-trials
    mean by default, or the row whose ``obs_n`` label equals ``obs``. Frames
    indexed by ``obs_n`` alone (the posterior-mean pseudo-draw) reduce to a
    single row. Raises ``ValueError`` when ``obs`` is not among the frame's
    ``obs_n`` labels (under faceting, labels are facet-local).
    """
    is_multi = isinstance(theta.index, pd.MultiIndex)
    if obs is not None:
        obs_labels = theta.index.get_level_values("obs_n") if is_multi else theta.index
        if obs not in obs_labels:
            raise ValueError(
                f"obs={obs} is not an observation of this facet; available "
                f"obs_n labels range from {obs_labels.min()} to {obs_labels.max()}."
            )
    if is_multi:
        if obs is None:
            return theta.groupby(level=["chain", "draw"], sort=True).mean()
        return cast("pd.DataFrame", theta.xs(obs, level="obs_n"))
    if obs is None:
        return theta.mean().to_frame().T
    return theta.loc[[obs]]


def _geometry_arrays(
    sims: Mapping[int, dict],
    t_s: np.ndarray,
    delta_t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stack per-draw geometry into matrices on the shared time grid.

    Returns ``(b_high, b_low, drifts, ndts, z_abs)``. Boundaries are rolled by
    each draw's own non-decision time (the same roll `_add_model_cartoon_to_ax`
    applies), so pointwise quantiles across rows describe "where the bound can
    be at absolute time t". Drift paths stay in decision time (their natural
    frame) and are NaN beyond each draw's absorption point so
    ``np.nanquantile`` sees only live draws.
    """
    n_t = t_s.shape[0]
    n_draws = len(sims)
    b_high_m = np.empty((n_draws, n_t))
    b_low_m = np.empty((n_draws, n_t))
    drifts = np.full((n_draws, n_t), np.nan)
    ndts = np.empty(n_draws)
    z_abs = np.empty(n_draws)

    for i, sample in enumerate(sims.values()):
        meta = sample["metadata"]
        b_high = np.maximum(meta["boundary"], 0)
        b_low = np.minimum((-1) * meta["boundary"], 0)
        b_h_init = b_high[0]
        b_l_init = b_low[0]
        n_roll = int((meta["t"][0] / delta_t + 1).item())
        b_high = np.roll(b_high, n_roll)
        b_high[:n_roll] = b_h_init
        b_low = np.roll(b_low, n_roll)
        b_low[:n_roll] = b_l_init
        # The simulator's grid can be a sample shorter or longer than t_s;
        # constant-extend the last value rather than assume len >= n_t.
        m = min(b_high.shape[0], n_t)
        b_high_m[i, :m] = b_high[:m]
        b_high_m[i, m:] = b_high[m - 1]
        b_low_m[i, :m] = b_low[:m]
        b_low_m[i, m:] = b_low[m - 1]

        traj = np.asarray(meta["trajectory"]).ravel()
        maxid = int(np.minimum(np.argmax(np.where(traj > -999)), n_t))
        drifts[i, :maxid] = traj[:maxid]

        ndts[i] = float(np.asarray(meta["t"]).ravel()[0])
        z_val = float(np.asarray(meta["z"]).ravel()[0])
        z_abs[i] = b_l_init + z_val * (b_h_init - b_l_init)

    return b_high_m, b_low_m, drifts, ndts, z_abs


def _drift_matrices_n(
    sims: Mapping[int, dict],
    t_s: np.ndarray,
    n_choices: int,
) -> dict[int, np.ndarray]:
    """Stack per-draw, per-accumulator drift paths onto the shared time grid.

    The n-choice simulator records one trajectory column per accumulator;
    each column is NaN-masked beyond its recorded extent so pointwise
    quantiles across draws see only live paths (mirrors `_geometry_arrays`,
    whose flattened trajectory handling is 2-choice-only).
    """
    n_t = t_s.shape[0]
    n_draws = len(sims)
    drifts = {j: np.full((n_draws, n_t), np.nan) for j in range(n_choices)}
    for i, sample in enumerate(sims.values()):
        traj = np.atleast_2d(np.asarray(sample["metadata"]["trajectory"]))
        for j in range(min(n_choices, traj.shape[1])):
            col = traj[:, j]
            maxid = int(np.minimum(np.argmax(np.where(col > -999)), n_t))
            drifts[j][i, :maxid] = col[:maxid]
    return drifts


def _render_boundary_bands(
    axis: Axes,
    t_s: np.ndarray,
    b_high: np.ndarray,
    b_low: np.ndarray,
    intervals: list[tuple[float, float]],
    base_alpha: float,
    color: str,
) -> None:
    """Graded fan-chart ribbons around the upper and lower decision bounds.

    One ``fill_between`` ribbon per interval per bound — a band *around* the
    boundary curve, not a fill to zero — drawn widest-first so narrower bands
    print on top with higher opacity.
    """
    band_alphas = _band_alphas(base_alpha, len(intervals))
    for (lo, hi), band_alpha in zip(intervals, band_alphas):
        axis.fill_between(
            t_s,
            np.quantile(b_high, lo, axis=0),
            np.quantile(b_high, hi, axis=0),
            color=color,
            alpha=float(band_alpha),
            linewidth=0,
            zorder=1010,
            label=f"boundary {hi - lo:.0%} interval",
        )
        axis.fill_between(
            t_s,
            np.quantile(b_low, lo, axis=0),
            np.quantile(b_low, hi, axis=0),
            color=color,
            alpha=float(band_alpha),
            linewidth=0,
            zorder=1010,
            label="_nolegend_",
        )


def _render_drift_band(
    axis: Axes,
    t_s: np.ndarray,
    drifts: np.ndarray,
    ndt_ref: float,
    intervals: list[tuple[float, float]],
    base_alpha: float,
    color: str,
) -> None:
    """Drift cone: graded filled quantile bands, like every other band layer.

    The same fan-chart treatment as the boundary ribbons and the RT-histogram
    bands, so the figure has one visual vocabulary for uncertainty (and the
    dashed linestyle stays reserved for the non-decision-time reference
    line). The graded alpha ladder keeps the fills light enough not to
    occlude the reference drift path or trajectories. Quantiles are taken in
    decision time (each draw's path starts at its own t=0) and the cone is
    truncated at the first absorption across draws: beyond that point the
    surviving subsample is selection-biased (slow-drift, high-bound draws),
    which visibly bends the quantiles upward. The cone is plotted shifted by
    the reference geometry's non-decision time.
    """
    alive = ~np.isnan(drifts)
    keep = alive.all(axis=0)
    if not keep.any():
        return
    last = int(keep.size if keep.all() else np.argmin(keep))
    if last < 2:
        return
    tt = t_s[:last] + ndt_ref
    band_alphas = _band_alphas(base_alpha, len(intervals))
    for (lo, hi), band_alpha in zip(intervals, band_alphas):
        axis.fill_between(
            tt,
            np.nanquantile(drifts[:, :last], lo, axis=0),
            np.nanquantile(drifts[:, :last], hi, axis=0),
            color=color,
            alpha=float(band_alpha),
            linewidth=0,
            zorder=1012,
            label=f"drift {hi - lo:.0%} interval",
        )


def _render_ndt_uncertainty(
    axis: Axes,
    ndts: np.ndarray,
    intervals: list[tuple[float, float]] | None,
    mode: Literal["band", "samples", "both"] | None,
    base_alpha: float,
    color: str,
) -> None:
    """Non-decision-time uncertainty: a graded axvspan envelope.

    Replaces the per-draw ``axvline`` smear (N near-identical dashed verticals
    was the single worst clutter contributor). Drawn in every uncertainty mode
    — a vertical envelope hugging the dashed reference line is the natural
    reading of "where can the non-decision time be", and when the posterior
    spread is tiny the spans read as a slight thickening of the line, which is
    the honest rendering of "almost no uncertainty".
    """
    if mode is not None and intervals:
        band_alphas = _band_alphas(base_alpha, len(intervals))
        for (lo, hi), band_alpha in zip(intervals, band_alphas):
            axis.axvspan(
                float(np.quantile(ndts, lo)),
                float(np.quantile(ndts, hi)),
                color=color,
                alpha=float(band_alpha),
                linewidth=0,
                zorder=1002,
                label="_nolegend_",
            )


def _render_start_uncertainty(
    axis: Axes,
    ndt_ref: float,
    z_abs: np.ndarray,
    intervals: list[tuple[float, float]] | None,
    mode: Literal["band", "samples", "both"],
    base_alpha: float,
    markershift: float,
    linewidth: float,
    color: str,
) -> None:
    """Starting-point uncertainty: a vertical interval whisker.

    The starting point is a scalar per draw, so the minimal honest device is
    a capped whisker spanning the widest interval's quantiles at the reference
    non-decision time. The per-draw scatter cloud in samples mode is emitted
    by the per-draw cartoon calls themselves.
    """
    if mode in ("band", "both") and intervals:
        lo, hi = intervals[0]
        x = ndt_ref + markershift
        axis.plot(
            [x, x],
            [float(np.quantile(z_abs, lo)), float(np.quantile(z_abs, hi))],
            color=color,
            linewidth=linewidth,
            alpha=min(1.0, 2.0 * base_alpha),
            marker="_",
            markersize=8,
            zorder=1031,
            label="_nolegend_",
        )


def plot_func_model_n(
    model_name: str,
    axis: Axes,
    theta_mean: pd.DataFrame | None = None,
    theta_samples: pd.DataFrame | None = None,
    data: pd.DataFrame | None = None,
    n_trajectories: int = 10,
    bin_size: float = 0.05,
    bins: int | np.ndarray | str | None = None,
    step: bool = True,
    uncertainty: Literal["band", "samples", "both"] | None = None,
    intervals: list[tuple[float, float]] | None = None,
    hist_height: float | Literal["auto"] | None = None,
    n_reps: int = 10,
    linewidth_histogram: float | int = 0.5,
    linewidth_model: float | int = 0.5,
    linestyle_histogram: str = "-.",
    linestyle_histogram_data: str | None = "-",
    linewidth_histogram_data: float | None = None,
    legend_fontsize: int = 7,
    legend_shadow: bool = True,
    legend_location: str = "upper right",
    delta_t_model: float = 0.01,
    add_legend: bool = True,
    alpha_mean: float = 1.0,
    alpha_predictive: float | None = None,
    alpha_uncertainty: float | None = None,
    alpha_trajectories: float = 0.5,
    keep_frame: bool = False,
    random_state: int | np.random.Generator | None = None,
    obs: int | None = None,
    choices: list[int] | None = None,
    **kwargs,
) -> Axes:
    """Calculate and plot posterior predictive for a model.

    Parameters
    ----------
    model_name : str
        Name of the model to simulate.
    axis : matplotlib.axes.Axes
        The axis to plot on.
    theta_mean : pandas.DataFrame, optional
        Mean parameter values for simulation.
    theta_samples : pandas.DataFrame, optional
        Posterior samples of parameters.
    data : pandas.DataFrame, optional
        Observed data to plot.
    n_trajectories : int, default=10
        Number of trajectories to plot.
    bin_size : float, default=0.05
        Size of bins for histograms.
    n_samples : int, default=10
        Number of posterior samples to use.
    linewidth_histogram : float or int, default=0.5
        Line width for histogram elements.
    linewidth_model : float or int, default=0.5
        Line width for model cartoon elements.
    legend_fontsize : int, default=7
        Font size for legend.
    legend_shadow : bool, default=True
        Whether to add shadow to legend box.
    legend_location : str, default="upper right"
        Location of legend.
    delta_t_model : float, default=0.01
        Time step of the drawn model geometry and of the example
        trajectories. The noisy RT simulations behind the predicted
        histograms use the simulator's default time step instead; see
        ``plot_func_model``.
    add_legend : bool, default=True
        Whether to add legend to plot.
    alpha_mean : float, default=1.0
        Transparency for main plot elements.
    alpha_predictive : float, default=0.05
        Transparency for posterior predictive samples.
    alpha_trajectories : float, default=0.5
        Transparency for trajectory paths.
    keep_frame : bool, default=False
        Whether to keep the frame around the plot.
    random_state : int | np.random.Generator, optional
        Seed (or an existing Generator, passed through unchanged) for every
        random choice in this renderer; stream order as in
        ``plot_func_model``. Defaults to None (fresh entropy).
    obs : int, optional
        The ``obs_n`` label of one trial to condition the cartoon on; see
        ``plot_func_model``. Defaults to None (trial-mean geometry, marginal
        histograms).
    **kwargs
        Additional keyword arguments passed to plotting functions.

    Notes
    -----
    This function visualizes model predictions by plotting simulated trajectories,
    histograms of response times, and model cartoons. It can show both the mean
    prediction and uncertainty from posterior samples. `uncertainty` follows the
    same vocabulary as `plot_func_model`; None keeps the legacy rendering.
    """
    if "n_samples" in kwargs:
        _logger.warning(
            "plot_func_model_n(n_samples=...) was renamed to n_reps= (simulation "
            "repetitions per parameter row); the old name will stop working in "
            "a future release."
        )
        n_reps = kwargs.pop("n_samples")
    if alpha_predictive is not None and alpha_uncertainty is None:
        alpha_uncertainty = alpha_predictive
    legacy_alpha = alpha_predictive if alpha_predictive is not None else 0.05
    legacy = uncertainty is None

    ylims_setting = kwargs.get("ylims", (0, 5))
    ylims_auto = False
    if isinstance(ylims_setting, str):
        if ylims_setting != "auto":
            raise ValueError(
                f"`ylims` must be a (low, high) tuple, 'auto', or None; "
                f"got {ylims_setting!r}"
            )
        if hist_height == "auto":
            raise ValueError(
                "`hist_height='auto'` and `ylims='auto'` are mutually "
                "exclusive: one fits the histograms into the frame, the "
                "other fits the frame around the histograms."
            )
        ylims_auto = True
        ylim_low, ylim_high = 0.0, 5.0
    else:
        ylim_low, ylim_high = ylims_setting
    xlim_low, xlim_high = kwargs.get("xlims", (0, 5))

    # Shared horizon/grid; see plot_func_model for why noisy RT sims keep the
    # simulator's long default horizon and default time step instead.
    max_t_geom = xlim_high + 0.5
    t_s = np.arange(0, max_t_geom, delta_t_model)

    axis.set_xlim(xlim_low, xlim_high)
    axis.set_ylim(ylim_low, ylim_high)

    # ADD MODEL:

    # RUN SIMULATIONS
    # -------------------------------

    # One Generator drives every random choice; see plot_func_model.
    rng = np.random.default_rng(random_state)
    theta_ref: pd.DataFrame | None = None
    theta_draws: pd.DataFrame | None = None
    if theta_mean is not None:
        # See plot_func_model: histograms marginal by default, conditioned on
        # one trial when obs= is given; geometry always from the reduced θ.
        theta_ref = _reduce_theta(theta_mean, obs)
        sim_out = simulator(
            model=ssms_model_name(model_name),
            theta=theta_mean.values if obs is None else theta_ref.values,
            n_samples=n_reps,
            no_noise=False,
            # No delta_t: the simulator's default step, as in
            # sample_posterior_predictive (see the max_t_geom note).
            random_state=int(rng.integers(0, 2**31 - 1)),
        )

        sim_out_no_noise = simulator(
            model=ssms_model_name(model_name),
            theta=theta_ref.values,
            n_samples=1,
            no_noise=True,
            delta_t=delta_t_model,
            max_t=max_t_geom,
            smooth_unif=False,
        )

    # Simulate model without noise: posterior samples
    if theta_samples is not None:
        theta_draws = _reduce_theta(theta_samples, obs)
        posterior_pred_no_noise = {}
        posterior_pred_sims = {}
        for i, (chain, draw) in enumerate(theta_draws.index):
            # Simulate model: no noise
            # One reduced θ per (chain, draw); see plot_func_model.
            posterior_pred_no_noise[i] = simulator(
                model=ssms_model_name(model_name),
                theta=theta_draws.iloc[[i]].values,
                n_samples=1,
                no_noise=True,
                delta_t=delta_t_model,
                max_t=max_t_geom,
                smooth_unif=False,
            )

            # Simulate model: posterior samples. n_reps was silently ignored
            # here (n_samples=1), so the per-choice bands summarized
            # single-rep, near-degenerate histograms.
            posterior_pred_sims[i] = simulator(
                model=ssms_model_name(model_name),
                theta=(
                    theta_samples.loc[(chain, draw), :].values
                    if obs is None
                    else theta_draws.iloc[[i]].values
                ),
                n_samples=n_reps,
                no_noise=False,
                # No delta_t: the simulator's default step, as in
                # sample_posterior_predictive (see the max_t_geom note).
                random_state=int(rng.integers(0, 2**31 - 1)),
            )

    # Simulate trajectories at the reduced reference θ; see plot_func_model.
    sim_out_traj = {}
    if n_trajectories > 0:
        if theta_ref is not None:
            theta_traj = theta_ref
        elif theta_draws is not None:
            # Direct renderer calls without theta_mean: one real draw's θ —
            # deterministic under the seed, never a composed vector.
            theta_traj = theta_draws.iloc[[int(rng.integers(len(theta_draws)))]]
        else:
            raise ValueError("No theta values provided but n_trajectories is > 0")
        for i in range(n_trajectories):
            sim_out_traj[i] = simulator(
                model=ssms_model_name(model_name),
                theta=theta_traj.values,
                n_samples=1,
                no_noise=False,
                delta_t=delta_t_model,
                max_t=max_t_geom,
                random_state=int(rng.integers(0, 2**31 - 1)),
                smooth_unif=False,
            )

    # ADD HISTOGRAMS
    # -------------------------------
    # choices is threaded in by _plot_model_cartoon_1D (from model.model_config);
    # fall back to the registry for built-in models called directly.
    if choices is None:
        choices = default_model_config[cast("SupportedModels", model_name)].get(
            "choices"
        )
        if choices is None:
            raise ValueError("Model cartoons require categorical responses.")

    # Shared bin edges for every histogram on this axis (see plot_func_model).
    if bins is None:
        bin_edges = np.arange(xlim_low, xlim_high, bin_size)
    else:
        if bin_size != 0.05:
            _logger.warning("Both `bins` and `bin_size` were provided; `bins` wins.")
        pooled: list[np.ndarray] = []
        if theta_mean is not None:
            rts_arr = np.asarray(sim_out["rts"]).ravel()
            pooled.append(np.abs(rts_arr[rts_arr != -999]))
        if theta_samples is not None:
            for sim_out_tmp in posterior_pred_sims.values():
                rts_arr = np.asarray(sim_out_tmp["rts"]).ravel()
                pooled.append(np.abs(rts_arr[rts_arr != -999]))
        if data is not None:
            obs_rts = data["rt"].to_numpy()
            pooled.append(np.abs(obs_rts[obs_rts != -999]))
        bin_edges = np.histogram_bin_edges(
            np.concatenate(pooled) if pooled else np.array([0.0, 1.0]),
            bins=bins,
            range=(max(xlim_low, 0.0), xlim_high),
        )

    # One shared baseline: the reference no-noise boundary at t=0 when a mean
    # is drawn (the same anchor the reference cartoon uses), else the max over
    # the sampled draws' boundaries, else the axis floor (data-only call).
    if theta_mean is not None:
        bottom = float(np.maximum(sim_out_no_noise["metadata"]["boundary"], 0)[0])
    elif theta_samples is not None:
        bottom = float(
            np.max(
                [
                    np.maximum(
                        posterior_pred_no_noise[key_]["metadata"]["boundary"], 0
                    )[0]
                    for key_ in posterior_pred_no_noise
                ]
            )
        )
    else:
        bottom = 0.0

    # Per-choice density matrices in raw defective-density units.
    sample_densities: dict[int, np.ndarray] | None = None
    if theta_samples is not None:
        sample_densities = _density_matrices_n(posterior_pred_sims, bin_edges, choices)
        n_hist_draws = next(iter(sample_densities.values())).shape[0]
        if n_hist_draws < 10 and uncertainty in ("band", "both"):
            _logger.warning(
                "Quantile bands over fewer than 10 posterior draws are noisy; "
                "consider a larger `n_samples`."
            )
    plugin_densities: dict[int, np.ndarray] | None = None
    if theta_mean is not None:
        plugin_densities = _density_matrices_n({0: sim_out}, bin_edges, choices)
    obs_densities: dict[int, np.ndarray] | None = None
    if data is not None:
        obs_densities = _defective_densities_n(
            data["rt"].to_numpy(), data["response"].to_numpy(), bin_edges, choices
        )

    def _visible_ribbon_max() -> float:
        # Highest point any (no-noise) boundary reaches inside the visible
        # x-range — expanding bounds rise above their t=0 anchor.
        n_vis = int(xlim_high / delta_t_model) + 1
        if theta_samples is not None:
            return max(
                float(
                    np.max(
                        np.maximum(
                            posterior_pred_no_noise[k]["metadata"]["boundary"][:n_vis],
                            0,
                        )
                    )
                )
                for k in posterior_pred_no_noise
            )
        if theta_mean is not None:
            return float(
                np.max(np.maximum(sim_out_no_noise["metadata"]["boundary"][:n_vis], 0))
            )
        return 0.0

    hist_height_: float | None
    if hist_height == "auto":
        # Single, non-mirrored axis: one shared baseline; the ribbon exists
        # only on the single upward bound. See plot_func_model.
        effective_bottom = max(bottom, _visible_ribbon_max())
        headroom = ylim_high - effective_bottom
        if headroom > 0:
            hist_height_ = HIST_HEIGHT_MARGIN * headroom
        else:
            hist_height_ = None
            _logger.warning(
                "hist_height='auto': no positive headroom above the histogram "
                "baseline within ylims; using raw densities."
            )
    elif isinstance(hist_height, str):
        raise ValueError(
            f"`hist_height` must be a float, 'auto', or None; got {hist_height!r}"
        )
    else:
        hist_height_ = hist_height

    if hist_height_ is not None:
        peak = max(
            (
                float(v.max())
                for group in (sample_densities, plugin_densities, obs_densities)
                if group is not None
                for v in group.values()
            ),
            default=0.0,
        )
        hist_scale = hist_height_ / peak if peak > 0 else 1.0
    else:
        hist_scale = 1.0

    if ylims_auto:
        # See plot_func_model: raw density scale kept, frame grown instead.
        peak_all = max(
            (
                float(v.max())
                for group in (sample_densities, plugin_densities, obs_densities)
                if group is not None
                for v in group.values()
            ),
            default=0.0,
        )
        content_top = max(bottom + hist_scale * peak_all, _visible_ribbon_max())
        ylim_high = max(ylim_high, content_top / HIST_HEIGHT_MARGIN)
        axis.set_ylim(ylim_low, ylim_high)

    if not legacy:
        band_densities = (
            sample_densities if sample_densities is not None else plugin_densities
        )
        if band_densities is not None:
            for i, choice in enumerate(choices):
                _add_uncertain_histograms(
                    axis,
                    bin_edges,
                    bottom,
                    band_densities[choice],
                    uncertainty=uncertainty,
                    intervals=intervals,
                    step=step,
                    scale=hist_scale,
                    color=TRAJ_COLOR_DEFAULT_DICT[choice],
                    linestyle=linestyle_histogram,
                    linewidth=linewidth_histogram,
                    alpha_mean=alpha_mean,
                    alpha_uncertainty=alpha_uncertainty,
                    add_labels=(i == 0),
                )
    else:
        if plugin_densities is not None:
            for i, choice in enumerate(choices):
                _add_uncertain_histograms(
                    axis,
                    bin_edges,
                    bottom,
                    plugin_densities[choice],
                    uncertainty=None,
                    intervals=None,
                    step=step,
                    scale=hist_scale,
                    color=TRAJ_COLOR_DEFAULT_DICT[choice],
                    linestyle=linestyle_histogram,
                    linewidth=linewidth_histogram,
                    alpha_mean=alpha_mean,
                    alpha_uncertainty=None,
                    add_labels=(i == 0),
                )
        if sample_densities is not None:
            for i, choice in enumerate(choices):
                _add_uncertain_histograms(
                    axis,
                    bin_edges,
                    bottom,
                    sample_densities[choice],
                    uncertainty="samples",
                    intervals=None,
                    step=step,
                    scale=hist_scale,
                    color=TRAJ_COLOR_DEFAULT_DICT[choice],
                    linestyle=linestyle_histogram,
                    linewidth=linewidth_histogram,
                    alpha_mean=alpha_mean,
                    alpha_uncertainty=legacy_alpha,
                    add_labels=(i == 0),
                    draw_mean=False,
                )

    if obs_densities is not None:
        ls_data = (
            linestyle_histogram_data
            if linestyle_histogram_data is not None
            else linestyle_histogram
        )
        lw_data = (
            linewidth_histogram_data
            if linewidth_histogram_data is not None
            else linewidth_histogram
        )
        for i, choice in enumerate(choices):
            x_o, y_o = _curve_xy(bin_edges, obs_densities[choice], step)
            _draw_observed(
                axis,
                x_o,
                bottom + hist_scale * y_o,
                bottom=bottom,
                color=TRAJ_COLOR_DEFAULT_DICT[choice],
                linestyle=ls_data,
                linewidth=lw_data,
                label="observed" if i == 0 else "_nolegend_",
            )

    # ADD MODEL CARTOONS:

    tmp_label = None
    z_cnt = 0
    if theta_samples is not None:
        if legacy or uncertainty in ("samples", "both"):
            # Per-draw cartoons. In the uncertainty modes the per-draw ndt
            # axvline (drawn via keep_starting_point in this renderer) is
            # replaced by the rug/spans below.
            spaghetti_alpha = (
                legacy_alpha
                if legacy
                else (
                    alpha_uncertainty
                    if alpha_uncertainty is not None
                    else float(np.clip(4.0 / len(posterior_pred_no_noise), 0.02, 0.25))
                )
            )
            for _, sim_out_tmp in posterior_pred_no_noise.items():
                _add_model_n_cartoon_to_ax(
                    sample=sim_out_tmp,
                    axis=axis,
                    delta_t_graph=delta_t_model,
                    alpha=spaghetti_alpha,
                    lw_m=linewidth_model if legacy else 0.6 * linewidth_model,
                    tmp_label=tmp_label,
                    linestyle="-",
                    ylim=ylim_high,
                    t_s=t_s,
                    color_dict=TRAJ_COLOR_DEFAULT_DICT,
                    zorder_cnt=z_cnt if legacy else 0,
                    keep_starting_point=legacy,
                )
                z_cnt += 1

        if not legacy:
            b_high_m, _, _, ndts, _ = _geometry_arrays(
                posterior_pred_no_noise, t_s, delta_t_model
            )
            geom_base_alpha = (
                alpha_uncertainty if alpha_uncertainty is not None else 0.25
            )
            if uncertainty in ("band", "both") and intervals:
                # Single upward boundary: one graded ribbon per interval.
                band_alphas_ = _band_alphas(geom_base_alpha, len(intervals))
                for (lo, hi), band_alpha in zip(intervals, band_alphas_):
                    axis.fill_between(
                        t_s,
                        np.quantile(b_high_m, lo, axis=0),
                        np.quantile(b_high_m, hi, axis=0),
                        color="black",
                        alpha=float(band_alpha),
                        linewidth=0,
                        zorder=1010,
                        label=f"boundary {hi - lo:.0%} interval",
                    )
                # Per-choice drift cones, one graded band per interval in
                # that accumulator's color. The graded-alpha ladder keeps
                # the overlap readable (the reason cones were previously
                # left to the samples display).
                drifts_n = _drift_matrices_n(posterior_pred_no_noise, t_s, len(choices))
                ndt_ref_n = (
                    float(np.asarray(sim_out_no_noise["metadata"]["t"]).ravel()[0])
                    if theta_mean is not None
                    else float(np.mean(ndts))
                )
                for j, choice in enumerate(choices):
                    _render_drift_band(
                        axis,
                        t_s,
                        drifts_n[j],
                        ndt_ref_n,
                        intervals,
                        geom_base_alpha,
                        TRAJ_COLOR_DEFAULT_DICT[choice],
                    )
            _render_ndt_uncertainty(
                axis,
                ndts,
                intervals,
                uncertainty,
                geom_base_alpha,
                "black",
            )

    if theta_mean is not None:
        _add_model_n_cartoon_to_ax(
            sample=sim_out_no_noise,
            axis=axis,
            delta_t_graph=delta_t_model,
            alpha=alpha_mean,
            lw_m=linewidth_model,
            tmp_label=tmp_label,
            linestyle="-",
            ylim=ylim_high,
            t_s=t_s,
            color_dict=TRAJ_COLOR_DEFAULT_DICT,
            zorder_cnt=(z_cnt + 1) if legacy else 30,
        )

    if (n_trajectories > 0) and (
        (theta_mean is not None) or (theta_samples is not None)
    ):
        _add_trajectories_n(
            axis=axis,
            sample=sim_out_traj,
            t_s=t_s,
            delta_t_graph=delta_t_model,
            n=n_trajectories,
            alpha=alpha_trajectories,
            **kwargs,
        )
    elif n_trajectories > 0:
        raise ValueError("Trajectories are requested but no theta values are provided.")

    if add_legend:
        custom_elems = [
            Line2D([0], [0], color=TRAJ_COLOR_DEFAULT_DICT[choice], lw=1)
            for choice in choices
        ]
        custom_titles = ["response: " + str(choice) for choice in choices]

        custom_elems.append(Line2D([0], [0], color="black", lw=1.0, linestyle="dashed"))
        custom_titles.append("ndt")

        axis.legend(
            custom_elems,
            custom_titles,
            fontsize=legend_fontsize,
            shadow=legend_shadow,
            loc=cast("Any", legend_location),
        )  # type: ignore

    # FRAME
    if not keep_frame:
        axis.set_frame_on(False)

    return axis


def _add_trajectories_n(
    axis: Axes,
    sample: dict[Any, Any],
    t_s: np.ndarray,
    delta_t_graph: float = 0.01,
    n: int = 10,
    highlight_rt_choice: bool = True,
    marker_size_rt_choice: float = 50,
    marker_type_rt_choice: str = "*",
    linewidth: float = 1,
    alpha: float = 0.5,
    **kwargs,
):
    """Add simulated decision trajectories to a given matplotlib axis.

    Parameters
    ----------
    axis : matplotlib.axes.Axes, optional
        The axis to plot on
    sample : list of dict, optional
        List of dictionaries containing simulated trajectories and metadata
    t_s : numpy.ndarray, optional
        Array of time points for plotting
    delta_t_graph : float, default=0.01
        Time step size for plotting
    n : int, default=10
        Number of trajectories to plot
    highlight_rt_choice : bool, default=True
        Whether to highlight response time and choice with markers
    marker_size_rt_choice : float, default=50
        Size of markers for response time/choice
    marker_type_rt_choice : str, default="*"
        Marker style for chosen response
    linewidth: float, default=1
        Line width for trajectory paths
    alpha : float, default=0.5
        Transparency of trajectory paths
    **kwargs
        Additional keyword arguments passed to plotting functions

    Notes
    -----
    This function visualizes multiple simulated decision paths, optionally highlighting
    the response times and choices. Each trajectory shows the evidence accumulation
    process leading to a decision. Trajectory colors are taken from
    ``TRAJ_COLOR_DEFAULT_DICT``.
    """
    colors_dict = TRAJ_COLOR_DEFAULT_DICT

    # Trajectories. Bounds and ndt-roll derive per trajectory from its own
    # metadata; see _add_trajectories.
    for i in range(n):
        metadata = sample[i]["metadata"]
        b = np.maximum(metadata["boundary"], 0)
        b_init = b[0]
        # .item(): NumPy >= 1.25 deprecated implicit ndim>0-to-scalar
        # conversion.
        n_roll = int((metadata["t"][0] / delta_t_graph + 1).item())
        b = np.roll(b, n_roll)
        b[:n_roll] = b_init

        tmp_traj = metadata["trajectory"]
        tmp_traj_choice = float(sample[i]["choices"].flatten().item())

        for j in range(len(metadata["possible_choices"])):
            tmp_maxid = np.minimum(
                np.argmax(np.where(tmp_traj[:, j] > -999)), t_s.shape[0]
            )

            # Identify boundary value at timepoint of crossing
            b_tmp = b[tmp_maxid + n_roll]

            axis.plot(
                t_s[:tmp_maxid] + metadata["t"][0],
                tmp_traj[:tmp_maxid, j],
                color=colors_dict[j],
                alpha=alpha,
                linewidth=linewidth,
                zorder=2000 + i,
            )

            if highlight_rt_choice and tmp_traj_choice == j:
                axis.scatter(
                    t_s[tmp_maxid] + metadata["t"][0],
                    b_tmp,
                    marker_size_rt_choice,
                    color=colors_dict[tmp_traj_choice],
                    alpha=1,
                    marker=marker_type_rt_choice,
                    zorder=2000 + i,
                )
            elif highlight_rt_choice and tmp_traj_choice != j:
                axis.scatter(
                    t_s[tmp_maxid] + metadata["t"][0],  #  + 0.05,
                    tmp_traj[tmp_maxid, j],
                    marker_size_rt_choice,
                    color=colors_dict[j],
                    alpha=1,
                    marker="|",
                    zorder=2000 + i,
                )


def _add_model_n_cartoon_to_ax(
    sample: dict,
    axis: Axes,
    delta_t_graph: float,
    lw_m: float,
    tmp_label: str | None,
    linestyle: str,
    ylim: float,
    t_s: np.ndarray,
    color_dict: Mapping[Any, str],
    zorder_cnt: int,
    alpha: float | None = None,
    keep_boundary: bool = True,
    keep_slope: bool = True,
    keep_starting_point: bool = True,
) -> None:
    """Add model cartoon visualization to a matplotlib axis.

    Parameters
    ----------
    sample : dict
        Dictionary containing model metadata and trajectories
    axis : matplotlib.axes.Axes
        The axis to plot on
    delta_t_graph : float
        Time step size for plotting
    lw_m : float
        Line width for plotting model elements
    tmp_label : str | None
        Label for the plot legend
    linestyle : str
        Style of lines in plot
    ylim : float
        Y-axis limit value
    t_s : np.ndarray
        Array of time points
    color_dict : dict
        Dictionary mapping choice indices to colors
    zorder_cnt : int
        Base z-order for plot elements
    alpha : float | None, optional
        Transparency value, by default None
    keep_boundary : bool, optional
        Whether to plot decision boundaries, by default True
    keep_slope : bool, optional
        Whether to plot drift slopes, by default True
    keep_starting_point : bool, optional
        Whether to plot starting point marker, by default True

    Returns
    -------
    None
        Modifies the provided axis in place
    """
    b = np.maximum(sample["metadata"]["boundary"], 0)
    b_init = b[0]
    # .item(): NumPy >= 1.25 deprecated implicit ndim>0-to-scalar conversion.
    n_roll = int((sample["metadata"]["t"][0] / delta_t_graph + 1).item())
    b = np.roll(b, n_roll)
    b[:n_roll] = b_init

    # Upper bound
    if keep_boundary:
        axis.plot(
            t_s,
            b[: t_s.shape[0]],
            color="black",
            alpha=alpha,
            zorder=1000 + zorder_cnt,
            linewidth=lw_m,
            linestyle=linestyle,
            label=tmp_label,
        )

    # Starting point
    if keep_starting_point:
        axis.axvline(
            x=sample["metadata"]["t"][0],
            ymin=-ylim,
            ymax=ylim,
            color="black",
            linestyle=linestyle,
            linewidth=lw_m,
            alpha=alpha,
        )

    # Slopes
    if keep_slope:
        tmp_traj = sample["metadata"]["trajectory"]

        for i in range(len(sample["metadata"]["possible_choices"])):
            tmp_maxid = np.minimum(
                np.argmax(np.where(tmp_traj[:, i] > -999)), t_s.shape[0]
            )

            # Slope
            axis.plot(
                t_s[:tmp_maxid] + sample["metadata"]["t"][0],
                tmp_traj[:tmp_maxid, i],
                color=color_dict[i],
                linestyle=linestyle,
                alpha=alpha,
                zorder=1000 + zorder_cnt,
                linewidth=lw_m,
            )
