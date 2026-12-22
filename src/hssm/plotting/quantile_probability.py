"""Code for producing quantile probability plots."""

import logging
from itertools import product
from typing import Any, Iterable, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.cbook import normalize_kwargs
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.stats import chi2
from seaborn import FacetGrid

from .theme import LINE_WAVE, targets_axes, themed, wave_colors
from .utils import (
    _check_groups_and_groups_order,
    _get_plotting_df,
    _get_title,
    _process_df_for_qp_plot,
    _set_facet_suptitle,
    _subset_df,
    _use_traces_or_sample,
)

_logger = logging.getLogger("hssm")

# The quantiles conventionally shown in quantile-probability plots.
DEFAULT_QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)


def _confidence_to_n_std(confidence: float, n_dim: int = 2) -> float:
    """
    Convert confidence level to number of standard deviations for an ellipse.

    For a bivariate Gaussian, the ellipse at n_std standard deviations
    contains a certain percentage of the probability mass.

    Parameters
    ----------
    confidence : float
        Confidence level between 0 and 1 (e.g., 0.95 for 95%)
    n_dim : int, default=2
        Number of dimensions (default: 2 for bivariate)

    Returns
    -------
    float
        Number of standard deviations

    Notes
    -----
    The relationship is n_std = sqrt(chi2.ppf(confidence, df=n_dim))
    """
    if not 0 < confidence < 1:
        raise ValueError(f"Confidence must be between 0 and 1, got {confidence}")

    chi2_val = chi2.ppf(confidence, df=n_dim)
    n_std = np.sqrt(chi2_val)

    return n_std


def _compute_ellipse_params(
    df_group: pd.DataFrame,
    x_col: str,
    y_col: str,
    confidence: float = 0.95,
) -> dict[str, Any] | None:
    """
    Compute ellipse parameters from a group of points.

    Parameters
    ----------
    df_group : pd.DataFrame
        Group of points (single quantile + condition combo)
    x_col : str
        Column name for x values (proportion)
    y_col : str
        Column name for y values (rt)
    confidence : float, default=0.95
        Confidence level for ellipse

    Returns
    -------
    dict or None
        Dictionary with 'center', 'width', 'height', 'angle', 'n_points'
        or None if insufficient data
    """
    # Need at least 3 points to compute covariance
    if len(df_group) < 3:
        return None

    # Extract points
    points = df_group[[x_col, y_col]].values

    # Compute mean and covariance
    mean = points.mean(axis=0)
    cov = np.cov(points.T)

    # Stabilize covariance matrix by adding a small constant to the diagonal
    # and symmetrizing the matrix
    cov = (cov + cov.T) / 2 + 1e-10 * np.eye(cov.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # if np.any(eigenvalues <= 0):
    #     return None

    # Compute ellipse parameters
    n_std = _confidence_to_n_std(confidence)
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width, height = 2 * n_std * np.sqrt(eigenvalues)

    _logger.debug(
        "Ellipse parameters: len(df_group)=%d, "
        "mean=%s, width=%f, height=%f, angle=%f, n_points=%d",
        len(df_group),
        mean,
        width,
        height,
        angle,
        len(df_group),
    )

    return {
        "center": mean,
        "width": width,
        "height": height,
        "angle": angle,
        "n_points": len(df_group),
    }


@targets_axes
def _plot_quantile_probability_1D(
    data: pd.DataFrame,
    cond: str,
    x: str = "proportion",
    y: str = "rt",
    hue: str = "quantile",
    plot_predictive: bool = True,
    predictive_style: Literal["points", "ellipse", "both"] = "points",
    ellipse_confidence: float = 0.95,
    ellipse_min_points: int = 5,
    correct: str | None = None,
    q: int | Iterable[float] = DEFAULT_QUANTILES,
    quantile_by: list[str] | str | None = None,
    title: str | None = "Quantile Probability Plot",
    xlabel: str | None = "Proportion",
    ylabel: str | None = None,
    xticklabels: Iterable["str"] | None = None,
    data_kwargs: dict[str, Any] | None = None,
    predictive_samples_kwargs: dict[str, Any] | None = None,
    ellipse_kwargs: dict[str, Any] | None = None,
    **kwargs,
) -> Axes:
    """Produce one quantile probability plot.

    Used internally by the functions below to produce the plot.
    See the functions below for docstrings.

    Parameters
    ----------
    predictive_style : {'points', 'ellipse', 'both'}
        How to plot posterior predictive samples:
        - 'points': Traditional scatter plot (default)
        - 'ellipse': Confidence ellipses for each quantile+condition group
        - 'both': Both points and ellipses
    ellipse_confidence : float, default=0.95
        Confidence level for ellipses (0 to 1)
    ellipse_min_points : int, default=5
        Minimum number of points required to draw an ellipse
    ellipse_kwargs : dict, optional
        Additional kwargs for ellipse patches (facecolor, edgecolor, alpha, etc.)

    Notes
    -----
    Ellipses show the bivariate confidence region for the (proportion, rt)
    pairs within each quantile+condition group. This is useful for:
    - Visualizing uncertainty more compactly than point clouds
    - Showing correlation structure in the predictions
    - Reducing visual clutter with many posterior samples
    """
    plot_data = _process_df_for_qp_plot(data, q, cond, correct, quantile_by)
    df_data = plot_data.loc[plot_data["observed"] == "observed", :]
    # Each quantile line runs through its cells in a fixed order: by proportion, then
    # error cells before correct ones (so tied proportions never interleave the two
    # branches), then by rt. Seaborn keeps this order as given (sort=False).
    df_data = df_data.sort_values(["proportion", "is_correct", "rt"], kind="stable")

    ax = kwargs.pop("ax", None) or plt.gca()

    # Seaborn outlines markers in white, which cuts the line around each marker and
    # hides its step between conditions with nearly equal proportions. Cells that share
    # a proportion (e.g. equal accuracy) must stay separate points, so the default mean
    # aggregation is off (estimator=None, sort=False), which also drops the error band.
    data_kwargs_default: dict[str, Any] = {
        "marker": "X",
        "markeredgewidth": 0,
        "estimator": None,
        "sort": False,
    }
    if hue is not None:
        # Quantiles are ordered, so they take ordered colors, dark to light along the
        # wave. A `palette` in the kwargs or the dicts below replaces it. Levels a
        # `hue_order` names come first: a facet may lack some, and seaborn needs a
        # color for each.
        hue_orders = (
            layer.get("hue_order")
            for layer in (kwargs, data_kwargs or {}, predictive_samples_kwargs or {})
        )
        named = [level for order in hue_orders if order is not None for level in order]
        values = plot_data[hue]
        # Seaborn colors every category of a categorical, used here or not.
        data_levels = (
            list(values.cat.categories)
            if isinstance(values.dtype, pd.CategoricalDtype)
            else sorted(values.unique())
        )
        levels = list(dict.fromkeys([*named, *data_levels]))
        data_kwargs_default["palette"] = dict(
            zip(levels, wave_colors(len(levels), LINE_WAVE))
        )

    # Top-level kwargs apply to both plots; the explicit dict overrides them.
    # Normalized, so that an alias such as `mew` overrides the default
    data_kwargs = (
        data_kwargs_default
        | normalize_kwargs(kwargs, Line2D)
        | normalize_kwargs(data_kwargs or {}, Line2D)
    )

    # Plot observed data (always as line plot)
    ax = sns.lineplot(
        data=df_data,
        x=x,
        y=y,
        hue=hue,
        ax=ax,
        **data_kwargs,  # pyrefly: ignore[bad-argument-type]
    )

    # The ellipses take the colors of the observed quantile lines. Read them now,
    # before predictive points add legend lines with the same labels. Only lines
    # carry the quantile colors; the axes may already hold other labelled
    # artists (e.g. the bands of `plot_predictive`)
    handles, labels = ax.get_legend_handles_labels()
    color_map = {
        label: handle.get_color()
        for handle, label in zip(handles, labels)
        if isinstance(handle, Line2D)
    }

    if plot_predictive:
        df_predictive = plot_data.loc[plot_data["observed"] == "predicted", :]

        # Determine if we need to plot points, ellipses, or both
        plot_points = predictive_style in ["points", "both"]
        plot_ellipses = predictive_style in ["ellipse", "both"]

        # Plot points if requested
        if plot_points:
            # The points take the lines' palette, so a quantile keeps one color.
            predictive_samples_kwargs_default = {"marker": "o", "alpha": 0.3} | (
                {"palette": data_kwargs["palette"]} if "palette" in data_kwargs else {}
            )

            # Normalize each layer before merging so aliases such as ``lw`` and
            # ``linewidth`` do not collide in the predictive scatter options.
            predictive_samples_kwargs = (
                predictive_samples_kwargs_default
                | normalize_kwargs(kwargs, PathCollection)
                | normalize_kwargs(predictive_samples_kwargs or {}, PathCollection)
            )
            ax = sns.scatterplot(
                data=df_predictive,
                x=x,
                y=y,
                hue=hue,
                ax=ax,
                **predictive_samples_kwargs,  # pyrefly: ignore[bad-argument-type]
            )

        # Plot ellipses if requested
        if plot_ellipses:
            if ellipse_kwargs is None:
                ellipse_kwargs = {}

            ellipse_kwargs_default = {
                "facecolor": "none",
                "linewidth": 1.5,
                "alpha": 0.6,
            }
            ellipse_kwargs = ellipse_kwargs_default | ellipse_kwargs

            # Get unique quantiles, conditions, and x-values
            quantiles = df_predictive[hue].unique()
            conditions = df_predictive[cond].unique()
            correct_vals = df_predictive["is_correct"].unique()

            # Group by quantile, condition, and x-value
            for quantile in quantiles:
                # Get color for this quantile from the existing plot
                quantile_color = color_map.get(str(quantile), None)
                if quantile_color is None:  # pragma: no cover
                    _logger.warning(
                        "Could not find color for quantile=%s in legend", quantile
                    )
                    continue

                for cond_val in conditions:
                    for correct_val in correct_vals:
                        # Filter data for this specific point
                        # (quantile, condition, x-value)
                        mask = (
                            (df_predictive[hue] == quantile)
                            & (df_predictive[cond] == cond_val)
                            & (df_predictive["is_correct"] == correct_val)
                        )

                        df_group = df_predictive[mask]

                        # Skip if insufficient points
                        if len(df_group) < ellipse_min_points:
                            _logger.debug(
                                "Skipping ellipse for quantile=%s, %s=%s, %s=%s: "
                                "only %d points (need %d)",
                                quantile,
                                cond,
                                cond_val,
                                x,
                                correct_val,
                                len(df_group),
                                ellipse_min_points,
                            )
                            continue

                        # Compute ellipse parameters
                        ellipse_params = _compute_ellipse_params(
                            df_group, x, y, confidence=ellipse_confidence
                        )

                        if ellipse_params is None:  # pragma: no cover
                            _logger.warning(
                                "Could not compute ellipse for quantile=%s, "
                                "%s=%s, %s=%s (singular covariance)",
                                quantile,
                                cond,
                                cond_val,
                                x,
                                correct_val,
                            )
                            continue

                        # Create ellipse patch with quantile color
                        ellipse = Ellipse(
                            xy=ellipse_params["center"],
                            width=ellipse_params["width"],
                            height=ellipse_params["height"],
                            angle=ellipse_params["angle"],
                            edgecolor=quantile_color,
                            **ellipse_kwargs,
                        )
                        ax.add_patch(ellipse)
                        # add_patch bounds a rotated ellipse by its Bezier segment
                        # endpoints only; add its exact extents to the data limits
                        ax.update_datalim(
                            ellipse.get_path()
                            .get_extents(ellipse.get_patch_transform())
                            .get_points()
                        )

            # add_patch does not rescale the view, so rescale it to include the
            # ellipses (limits the user fixed before the call are kept)
            ax.autoscale_view()

    ticks_and_labels = (
        df_data.groupby(x, observed=True)[cond].first().reset_index(x, drop=False)
    )
    xticks = ticks_and_labels[x]
    xticklabels = xticklabels or ticks_and_labels[cond]
    secax = ax.twiny()
    secax.set_xticks(xticks)
    secax.set_xticklabels(xticklabels)
    secax.set_xlim(*ax.get_xlim())
    secax.set_label(cond)

    # Conditions with close proportions get overlapping labels; lift a label that
    # would overlap the previous label of the bottom row by one row.
    # ponytail: two rows; a label overlapping neighbours on both sides still
    # collides, add a third row if that turns up
    right_edge = -np.inf
    for tick in secax.xaxis.get_major_ticks():
        box = tick.label2.get_window_extent()
        if box.x0 < right_edge + box.height / 2:
            # matplotlib's stubs type the pad as optional and the size as
            # float | str; both are floats here
            tick.set_pad((tick.get_pad() or 0.0) + float(tick.label2.get_fontsize()))
        else:
            right_edge = box.x1

    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    ax.legend(ncol=2)

    return ax


def _plot_quantile_probability_2D(
    data: pd.DataFrame,
    cond: str,
    x: str = "proportion",
    y: str = "rt",
    hue: str = "quantile",
    row: str | None = None,
    col: str | None = None,
    col_wrap: int | None = None,
    plot_predictive: bool = True,
    predictive_style: Literal["points", "ellipse", "both"] = "points",
    ellipse_confidence: float = 0.95,
    ellipse_min_points: int = 5,
    correct: str | None = None,
    q: int | Iterable[float] = DEFAULT_QUANTILES,
    quantile_by: list[str] | str | None = None,
    title: str | None = "Quantile Probability Plot",
    xlabel: str | None = "Proportion",
    ylabel: str | None = None,
    xticklabels: Iterable["str"] | None = None,
    grid_kwargs: dict[str, Any] | None = None,
    data_kwargs: dict[str, Any] | None = None,
    predictive_samples_kwargs: dict[str, Any] | None = None,
    ellipse_kwargs: dict[str, Any] | None = None,
    **kwargs,
) -> FacetGrid:
    """Plot the quantile probabilities against the observed data.

    Check the function below for docstring.

    Returns
    -------
    FacetGrid
        A seaborn FacetGrid object containing the plot.
    """
    g = FacetGrid(
        data=data,
        row=row,
        col=col,
        col_wrap=col_wrap,
        legend_out=True,
        **(grid_kwargs or {}),
    )
    g.map_dataframe(
        _plot_quantile_probability_1D,
        x=x,
        y=y,
        cond=cond,
        hue=hue,
        plot_predictive=plot_predictive,
        predictive_style=predictive_style,
        ellipse_confidence=ellipse_confidence,
        ellipse_min_points=ellipse_min_points,
        correct=correct,
        q=q,
        quantile_by=quantile_by,
        title=None,
        xlabel=xlabel,
        ylabel=ylabel,
        xticklabels=xticklabels,
        data_kwargs=data_kwargs,
        predictive_samples_kwargs=predictive_samples_kwargs,
        ellipse_kwargs=ellipse_kwargs,
        **kwargs,
    )

    g.add_legend()
    if title:
        _set_facet_suptitle(g, title)

    g.set_xlabels(xlabel)
    g.set_ylabels(ylabel)

    # Ensures that the x-limits for the axes on top are correct.
    first_ax = g.figure.axes[0]
    for ax in g.figure.get_axes():
        if ax.get_label() == cond:
            ax.set_xlim(first_ax.get_xlim())

    return g


@themed
def plot_quantile_probability(
    model,
    cond: str,
    data: pd.DataFrame | None = None,
    dt: xr.DataTree | None = None,
    predictive_group: Literal["posterior_predictive", "prior_predictive"]
    | None = "posterior_predictive",
    n_samples: int = 20,
    x: str = "proportion",
    y: str = "rt",
    hue: str = "quantile",
    row: str | None = None,
    col: str | None = None,
    col_wrap: int | None = None,
    groups: str | Iterable[str] | None = None,
    groups_order: Iterable[str] | dict[str, Iterable[str]] | None = None,
    predictive_style: Literal["points", "ellipse", "both"] = "points",
    ellipse_confidence: float = 0.95,
    ellipse_min_points: int = 5,
    correct: str | None = None,
    q: int | Iterable[float] = DEFAULT_QUANTILES,
    quantile_by: list[str] | str | None = None,
    title: str | None = "Quantile Probability Plot",
    xlabel: str | None = "Proportion",
    ylabel: str | None = None,
    xticklabels: Iterable["str"] | None = None,
    grid_kwargs: dict[str, Any] | None = None,
    data_kwargs: dict[str, Any] | None = None,
    predictive_samples_kwargs: dict[str, Any] | None = None,
    ellipse_kwargs: dict[str, Any] | None = None,
    random_seed: int | np.random.Generator | None = None,
    **kwargs,
) -> Axes | FacetGrid | list[FacetGrid]:
    """Plot the quantile probabilities against the observed data.

    Parameters
    ----------
    model
        A model object that has a `plot_quantile_probability` method.
    cond
        The column in `data` that indicates the conditions.
    data : optional
        A pandas DataFrame containing the observed data. If None, the data from
        `dt.observed_data` will be used.
    dt : optional
        An xarray DataTree object. If None, the model's trace will be used.
        If the model's trace does not contain posterior predictive samples, and
        "plot_predictive" is True, will use the model and `data` to produce posterior
        predictive samples.
    predictive_group : optional
        The type of predictive distribution to plot, by default "posterior_predictive".
        Can be "posterior_predictive" or "prior_predictive".
    n_samples : optional
        When dt is provided, the number or proportion of posterior predictive samples
        randomly drawn to be used from each chain for plotting. When dt is not
        provided, the number or proportion of posterior samples to be used to generate
        posterior predictive samples. The number or proportion are defined as follows:

        - When an integer >= 1, the number of samples to be extracted from the draw
          dimension.
        - When a float between 0 and 1, the proportion of samples to be extracted from
          the draw dimension.
        - When None, all samples are extracted.
    x : optional
        The column in `data` that indicates the x-axis variable. By default, this is
        "proportion", which is the proportion of (in)correct responses in each group in
        `cond`.
    y : optional
        The column in `data` that indicates the y-axis variable. By default, this is
        "rt", which is the response time.
    hue : optional
        The column in `data` that indicates the hue variable. By default, this is
        "quantile", which is the quantile of the response time.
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
    predictive_style : {'points', 'ellipse', 'both'}, default='points'
        How to plot posterior predictive samples:
        - 'points': Traditional scatter plot (default)
        - 'ellipse': Confidence ellipses for each quantile+condition group
        - 'both': Both points and ellipses
    ellipse_confidence : float, default=0.95
        Confidence level for ellipses (0 to 1). Only used when predictive_style is
        'ellipse' or 'both'. For example, 0.95 creates ellipses that
        contain approximately 95% of the probability mass for
        each quantile+condition group.
    ellipse_min_points : int, default=5
        Minimum number of points required to draw an ellipse. Groups with fewer points
        will be skipped with a debug warning.
    correct : optional
        The column in `data` that indicates the correct responses. If None, `response`
        column from `data` indicates whether the response is correct or not. By default
        None.
    q : optional
        The quantiles to plot, by default (0.1, 0.3, 0.5, 0.7, 0.9). If an `int`,
        quantiles will be determined using np.linspace(0, 1, q), with 0 and 1
        excluded, so `q=5` gives the three quantiles 0.25, 0.5 and 0.75.
    title : optional
        The title of the plot, by default "Quantile Probability Plot". Ignored
        when `groups` is provided.
    xlabel : optional
        The label for the x-axis, by default "Proportion".
    ylabel : optional
        The label for the y-axis, by default None.
    xticklabels : optional
        The labels for groups on the top x-axis, by default None, which will be inferred
        from the data.
    grid_kwargs : optional
        Keyword arguments passed to seaborn.FacetGrid.
    data_kwargs : optional
        Keyword arguments passed to seaborn.lineplot.
    predictive_samples_kwargs : optional
        Keyword arguments passed to seaborn.scatterplot.
    ellipse_kwargs : optional
        Keyword arguments passed to matplotlib.patches.Ellipse. Useful for customizing
        ellipse appearance (e.g., facecolor, edgecolor, alpha, linewidth).
    random_seed : optional
        Seeds the samples the plot draws itself (an `int` or a
        `numpy.random.Generator`): which posterior draws are used, and, when `dt` has
        no predictive group yet, the simulated responses. The same seed gives the same
        plot. Defaults to None, which keeps the previous, unseeded behavior.
    kwargs : optional
        Keyword arguments passed to both seaborn.lineplot and seaborn.scatterplot.
        By default the quantiles take ordered colors from the design-system wave,
        dark to light; pass `palette` to choose others.

    Returns
    -------
    Axes | FacetGrid | list[FacetGrid]
        If neither `row`, `col`, nor `groups` is provided, returns a single Axes object.
        If `row` or `col` is provided (but not `groups`), returns a FacetGrid object.
        If `groups` is provided, returns a list of FacetGrid objects, one for each
        group.

    Notes
    -----
    Figures this function creates use the HSSM theme (IBM Plex Sans, ink text
    on white). Drawing into an `ax` you created keeps that figure's style.
    """
    if model.n_choices is None:
        raise ValueError("Quantile-probability plots require categorical responses.")

    # TODO: Should provide a few more safeguards to ensure
    # 1. quantile_by dimension is a column(s) of strings
    # 2. there is no overlap between quantile_by and extra_dims

    # Location of those safeguards doesn't have to be directly
    # in this function, but the logic pertains how this
    # function is supposed to be used.

    if data is None:
        data = model.data

    groups, groups_order = _check_groups_and_groups_order(
        groups, groups_order, row, col
    )

    extra_dims = (
        list(set([e for e in [cond, correct, row, col] if e is not None])) or None
    )
    if extra_dims is not None and groups is not None:
        extra_dims += list(groups)

    if predictive_group is not None:
        # Use the model's trace if dt is None
        rng = None if random_seed is None else np.random.default_rng(random_seed)
        dt, sampled = _use_traces_or_sample(
            model, data, dt, n_samples, predictive_group, rng=rng
        )

        plotting_df = _get_plotting_df(
            dt,
            data,
            extra_dims=extra_dims,
            quantile_by_dims=quantile_by,
            n_samples=None if sampled else n_samples,
            response_str=model.response_str,
            predictive_group=predictive_group,
            rng=rng,
        )
    else:
        # Note if dt is passed as None,
        # predictive_group is ignored in _get_plotting_df
        plotting_df = _get_plotting_df(
            None,
            data,
            extra_dims=extra_dims,
            quantile_by_dims=quantile_by,
            n_samples=None,
            response_str=model.response_str,
        )

    # Flip the rt values if necessary
    if np.any(plotting_df["response"] == 0) and model.n_choices == 2:
        plotting_df["response"] = np.where(plotting_df["response"] == 0, -1, 1)
    if model.n_choices == 2:
        plotting_df["rt"] = plotting_df["rt"] * plotting_df["response"]

    # If neither row, col, nor groups is provided, produce a single plot
    if row is None and col is None and groups is None:
        ax = _plot_quantile_probability_1D(
            plotting_df,
            cond=cond,
            x=x,
            y=y,
            hue=hue,
            plot_predictive=predictive_group is not None,
            predictive_style=predictive_style,
            ellipse_confidence=ellipse_confidence,
            ellipse_min_points=ellipse_min_points,
            correct=correct,
            q=q,
            quantile_by=quantile_by,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            xticklabels=xticklabels,
            data_kwargs=data_kwargs,
            predictive_samples_kwargs=predictive_samples_kwargs,
            ellipse_kwargs=ellipse_kwargs,
            **kwargs,
        )

        return ax

    # If groups is not provided, produce a grid of plots
    if groups is None:
        g = _plot_quantile_probability_2D(
            plotting_df,
            cond=cond,
            x=x,
            y=y,
            hue=hue,
            row=row,
            col=col,
            col_wrap=col_wrap,
            plot_predictive=predictive_group is not None,
            predictive_style=predictive_style,
            ellipse_confidence=ellipse_confidence,
            ellipse_min_points=ellipse_min_points,
            correct=correct,
            q=q,
            quantile_by=quantile_by,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            xticklabels=xticklabels,
            grid_kwargs=grid_kwargs,
            data_kwargs=data_kwargs,
            predictive_samples_kwargs=predictive_samples_kwargs,
            ellipse_kwargs=ellipse_kwargs,
            **kwargs,
        )

        return g

    # If group is provided, we are producing a list of plots
    plots = []
    assert isinstance(groups_order, dict)
    orders = product(
        *[groups_order.get(g, plotting_df[g].unique().tolist()) for g in groups]
    )

    for order in orders:
        df = _subset_df(plotting_df, groups, order)
        title = _get_title(groups, order)
        if len(df) == 0:
            _logger.warning("No data for group %s. Skipping this group", title)
            continue
        g = _plot_quantile_probability_2D(
            df,
            cond=cond,
            x=x,
            y=y,
            hue=hue,
            row=row,
            col=col,
            col_wrap=col_wrap,
            plot_predictive=predictive_group is not None,
            predictive_style=predictive_style,
            ellipse_confidence=ellipse_confidence,
            ellipse_min_points=ellipse_min_points,
            correct=correct,
            q=q,
            quantile_by=quantile_by,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            xticklabels=xticklabels,
            grid_kwargs=grid_kwargs,
            data_kwargs=data_kwargs,
            predictive_samples_kwargs=predictive_samples_kwargs,
            ellipse_kwargs=ellipse_kwargs,
            **kwargs,
        )

        plots.append(g)

    return plots
