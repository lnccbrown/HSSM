"""Tests for quantile-probability plotting helpers and public API."""

import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection

import hssm
from hssm.plotting.quantile_probability import (
    DEFAULT_QUANTILES,
    _plot_quantile_probability_1D,
    _plot_quantile_probability_2D,
    plot_quantile_probability,
)
from hssm.plotting import theme
from hssm.plotting.utils import _get_plotting_df

hssm.set_floatX("float32")


def has_twin(ax):
    """Check whether an axes has a twin axes with the same bounds."""
    for other_ax in ax.figure.axes:
        if other_ax is ax:
            continue
        if other_ax.bbox.bounds == ax.bbox.bounds:
            return True
    return False


def test__plot_quantile_probability_1D_uses_passed_ax():
    """A user-supplied ``ax`` is drawn on, not forwarded to seaborn twice."""
    rng = np.random.default_rng(0)
    groups = [("observed", -1, [-1]), ("predicted", 0, [0, 1])]
    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "observed": observed,
                    "chain": chain,
                    "draw": draw,
                    "stim": stim,
                    "rt": rng.uniform(0.3, 2.0, 50),
                    "response": rng.choice([-1, 1], 50),
                }
            )
            for observed, chain, draws in groups
            for draw in draws
            for stim in ["LL", "WW"]
        ],
        ignore_index=True,
    )
    fig, ax = plt.subplots()

    assert _plot_quantile_probability_1D(df, cond="stim", ax=ax) is ax
    assert ax.lines
    plt.close(fig)


def test_plot_quantile_probability_forwards_marker_to_seaborn():
    """A top-level ``marker`` styles the lines instead of being read as a column."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "rt": rng.uniform(0.3, 2.0, 200),
            "response": rng.choice([-1.0, 1.0], 200),
            "stim": rng.choice(["LL", "WW"], 200),
        }
    )
    model = hssm.HSSM(data=df, model="ddm")
    fig, ax = plt.subplots()

    plot_quantile_probability(
        model, cond="stim", data=df, predictive_group=None, ax=ax, marker="s"
    )

    # "s" is not a default marker of either seaborn call, so it must come from kwargs.
    assert {line.get_marker() for line in ax.lines} == {"s"}
    plt.close(fig)


def _qp_df_with_wide_predictions():
    """Observed data plus 10 predictive draws whose RTs spread far beyond the data."""
    rng = np.random.default_rng(0)
    frames = []
    for stim in ["LL", "WW"]:
        frames.append(
            pd.DataFrame(
                {
                    "observed": "observed",
                    "chain": -1,
                    "draw": -1,
                    "stim": stim,
                    "rt": rng.uniform(0.8, 1.6, 200),
                    "response": rng.choice([-1, 1], 200),
                }
            )
        )
        for draw in range(10):
            frames.append(
                pd.DataFrame(
                    {
                        "observed": "predicted",
                        "chain": 0,
                        "draw": draw,
                        "stim": stim,
                        "rt": rng.uniform(0.3, 1.0, 200) * rng.uniform(1.0, 4.0),
                        "response": rng.choice([-1, 1], 200),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def test_plot_quantile_probability_observed_lines_keep_tied_cells():
    """Cells that share a proportion stay separate points on the observed lines."""
    rng = np.random.default_rng(1)
    # Two conditions with the same accuracy (30 of 40 correct): their correct cells
    # share x = 0.75 and their error cells share x = 0.25.
    frames = []
    for stim, fast in [("LL", 0.4), ("WW", 0.9)]:
        frames.append(
            pd.DataFrame(
                {
                    "rt": fast + rng.uniform(0, 0.2, 30),
                    "response": 1.0,
                    "stim": stim,
                }
            )
        )
        frames.append(
            pd.DataFrame(
                {
                    "rt": fast + 0.6 + rng.uniform(0, 0.2, 10),
                    "response": -1.0,
                    "stim": stim,
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    model = hssm.HSSM(data=df, model="ddm")
    fig, ax = plt.subplots()

    plot_quantile_probability(model, cond="stim", data=df, predictive_group=None, ax=ax)

    # Four cells (2 conditions x correct/error) per quantile line, none averaged.
    # Empty placeholder lines (no data) are ignored.
    point_counts = {len(line.get_xdata()) for line in ax.lines} - {0}
    assert point_counts == {4}

    # Each cell sits at its own proportion and its own rt quantile. The error cells
    # (x = 0.25) come before the correct cells (x = 0.75), each in ascending rt.
    cells = df.assign(correct=df["response"] > 0).groupby(["stim", "correct"])
    expected = [
        sorted(
            (0.75 if correct else 0.25, float(np.quantile(group["rt"], q)))
            for (_, correct), group in cells
        )
        for q in DEFAULT_QUANTILES
    ]
    actual = [
        [(float(x), float(y)) for x, y in zip(line.get_xdata(), line.get_ydata())]
        for line in ax.lines
        if len(line.get_xdata()) == 4
    ]
    assert len(actual) == len(DEFAULT_QUANTILES)
    np.testing.assert_allclose(sorted(actual), sorted(expected), atol=1e-4)
    plt.close(fig)


def test__plot_quantile_probability_1D_default_quantiles():
    """By default the plot shows the conventional five quantiles."""
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(_qp_df_with_wide_predictions(), cond="stim", ax=ax)

    labels = set(ax.get_legend_handles_labels()[1])
    assert labels == {"0.1", "0.3", "0.5", "0.7", "0.9"}
    plt.close(fig)


def _quantile_line_colors(ax):
    handles, labels = ax.get_legend_handles_labels()
    return {
        label: mcolors.to_hex(handle.get_color())
        for handle, label in zip(handles, labels)
        if isinstance(handle, Line2D) and handle.get_marker() == "X"
    }


def test__plot_quantile_probability_1D_colors_the_quantiles_along_the_wave():
    """Ordered quantiles take ordered colors, dark to light."""
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(_qp_df_with_wide_predictions(), cond="stim", ax=ax)

    colors = _quantile_line_colors(ax)
    assert [colors[q] for q in ["0.1", "0.3", "0.5", "0.7", "0.9"]] == (
        theme.wave_colors(5, theme.LINE_WAVE)
    )
    plt.close(fig)


def test__plot_quantile_probability_1D_palette_overrides_the_wave():
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(
        _qp_df_with_wide_predictions(), cond="stim", ax=ax, palette=["#000000"] * 5
    )

    assert set(_quantile_line_colors(ax).values()) == {"#000000"}
    plt.close(fig)


def test__plot_quantile_probability_1D_data_palette_also_colors_the_points():
    """A palette for the observed lines alone keeps the points matching them."""
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(
        _qp_df_with_wide_predictions(),
        cond="stim",
        ax=ax,
        data_kwargs={"palette": ["#000000"] * 5},
    )

    (points,) = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert {mcolors.to_hex(c) for c in points.get_facecolors()} == {"#000000"}
    plt.close(fig)


def test__plot_quantile_probability_1D_palette_covers_unused_categories():
    """Seaborn wants a color for every category, used here or not."""
    df = _qp_df_with_wide_predictions()
    facet = df[df["stim"] == "LL"].copy()
    facet["stim"] = pd.Categorical(facet["stim"], categories=["LL", "WW"])
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(facet, cond="stim", hue="stim", ax=ax)

    assert ax.lines
    plt.close(fig)


def test__plot_quantile_probability_1D_without_hue():
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(
        _qp_df_with_wide_predictions(), cond="stim", hue=None, ax=ax
    )

    assert ax.lines
    plt.close(fig)


@pytest.mark.parametrize("where", ["kwargs", "data_kwargs"])
def test__plot_quantile_probability_1D_palette_covers_hue_order_levels_absent_here(
    where,
):
    """A facet without some `hue_order` level still gets a color for it."""
    df = _qp_df_with_wide_predictions()
    facet = df[df["stim"] == df["stim"].iloc[0]]
    hue_order = sorted(df["stim"].unique())
    order = {"hue_order": hue_order}
    kwargs = order if where == "kwargs" else {"data_kwargs": order}
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(facet, cond="stim", hue="stim", ax=ax, **kwargs)

    assert ax.lines
    plt.close(fig)


def test_plot_quantile_probability_draws_in_the_theme():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "rt": rng.uniform(0.3, 2.0, 200),
            "response": rng.choice([-1.0, 1.0], 200),
            "stim": rng.choice(["LL", "WW"], 200),
        }
    )
    model = hssm.HSSM(data=df, model="ddm")
    plt.close("all")

    ax = plot_quantile_probability(model, cond="stim", data=df, predictive_group=None)
    ax.figure.canvas.draw()

    assert mcolors.to_hex(ax.figure.get_facecolor()) == theme.PAPER
    assert mcolors.to_hex(ax.title.get_color()) == theme.INK
    assert ax.title.get_fontfamily() != ["sans-serif"]
    plt.close("all")


def test__plot_quantile_probability_1D_ignores_legend_entries_without_color():
    """Labelled artists already in the axes do not break the ellipse colors."""
    fig, ax = plt.subplots()
    ax.fill_between([0, 1], [0, 1], label="94% interval")  # as left by plot_predictive

    _plot_quantile_probability_1D(
        _qp_df_with_wide_predictions(), cond="stim", ax=ax, predictive_style="ellipse"
    )

    line_colors = {
        label: handle.get_color()
        for handle, label in zip(*ax.get_legend_handles_labels())
        if label != "94% interval"
    }
    assert ax.patches
    # Every quantile line lends its color to its ellipses.
    assert {p.get_edgecolor()[:3] for p in ax.patches} == {
        mcolors.to_rgb(c) for c in line_colors.values()
    }
    plt.close(fig)


def test__plot_quantile_probability_1D_ellipses_keep_observed_line_colors():
    """Predictive points in another palette do not recolor the ellipses."""
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(
        _qp_df_with_wide_predictions(),
        cond="stim",
        ax=ax,
        predictive_style="both",
        predictive_samples_kwargs={"palette": "Reds"},
    )

    # The observed quantile lines are the lines that hold data; legend proxies
    # are empty.
    observed_colors = {
        mcolors.to_rgb(line.get_color()) for line in ax.lines if len(line.get_xdata())
    }
    assert ax.patches
    assert {p.get_edgecolor()[:3] for p in ax.patches} == observed_colors
    plt.close(fig)


@pytest.mark.parametrize("margin", [None, 0.0])
def test__plot_quantile_probability_1D_view_includes_ellipses(margin):
    """The view is rescaled to the ellipses, and the top axis follows it.

    With zero margins the view must still hold the exact extent of each rotated
    ellipse, not only the endpoints of its Bezier segments.
    """
    fig, ax = plt.subplots()
    if margin is not None:
        ax.margins(margin)

    _plot_quantile_probability_1D(
        _qp_df_with_wide_predictions(), cond="stim", ax=ax, predictive_style="ellipse"
    )
    fig.canvas.draw()

    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    to_data = ax.transData.inverted()
    tol = 1e-9  # display-to-data round trip
    assert ax.patches
    for patch in ax.patches:
        box = patch.get_window_extent().transformed(to_data)
        assert x0 - tol <= box.x0 and box.x1 <= x1 + tol
        assert y0 - tol <= box.y0 and box.y1 <= y1 + tol
    (top_ax,) = [a for a in fig.axes if a is not ax]
    assert top_ax.get_xlim() == ax.get_xlim()
    plt.close(fig)


def test__plot_quantile_probability_1D_keeps_limits_fixed_by_user():
    """Axis limits set before the call are not overridden by the ellipses."""
    fig, ax = plt.subplots()
    ax.set_xlim(0.15, 0.85)
    ax.set_ylim(0, 1.5)

    _plot_quantile_probability_1D(
        _qp_df_with_wide_predictions(), cond="stim", ax=ax, predictive_style="ellipse"
    )

    assert ax.get_xlim() == (0.15, 0.85)
    assert ax.get_ylim() == (0, 1.5)
    plt.close(fig)


def _qp_df_observed(accuracy):
    """Observed rows only, 100 trials per condition with the given accuracy."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "observed": "observed",
            "chain": -1,
            "draw": -1,
            "stim": np.repeat(list(accuracy), 100),
            "rt": rng.uniform(0.3, 2.0, 100 * len(accuracy)),
            "response": np.concatenate(
                [np.where(np.arange(100) < 100 * p, 1, -1) for p in accuracy.values()]
            ),
        }
    )


@pytest.mark.parametrize("data_kwargs, expected", [(None, 0), ({"mew": 1.5}, 1.5)])
def test__plot_quantile_probability_1D_markers_without_edge(data_kwargs, expected):
    """Markers have no white edge cutting the line, unless the user sets one."""
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(
        _qp_df_observed({"LL": 0.6, "WW": 0.57}),
        cond="stim",
        ax=ax,
        plot_predictive=False,
        data_kwargs=data_kwargs,
    )

    assert {line.get_markeredgewidth() for line in ax.lines} == {expected}
    plt.close(fig)


def test__plot_quantile_probability_1D_kwargs_kept_with_data_kwargs():
    """Top-level kwargs still style the observed lines when ``data_kwargs`` is given."""
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(
        _qp_df_observed({"LL": 0.6, "WW": 0.57}),
        cond="stim",
        ax=ax,
        plot_predictive=False,
        linewidth=3,
        data_kwargs={"linestyle": "--"},
    )

    assert {line.get_linewidth() for line in ax.lines} == {3.0}
    assert {line.get_linestyle() for line in ax.lines} == {"--"}
    plt.close(fig)


def test__plot_quantile_probability_1D_kwargs_kept_with_predictive_samples_kwargs():
    """Top-level kwargs still style the predictive points when a dict is given."""
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(
        _qp_df_with_wide_predictions(),
        cond="stim",
        ax=ax,
        predictive_style="points",
        alpha=0.5,
        predictive_samples_kwargs={"marker": "s"},
    )

    scatters = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert scatters
    assert {c.get_alpha() for c in scatters} == {0.5}
    plt.close(fig)


def test__plot_quantile_probability_1D_explicit_dict_overrides_kwargs():
    """An explicit dict wins over top-level kwargs for the same key."""
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(
        _qp_df_with_wide_predictions(),
        cond="stim",
        ax=ax,
        predictive_style="points",
        linewidth=3,
        alpha=0.5,
        data_kwargs={"linewidth": 1},
        predictive_samples_kwargs={"alpha": 0.9},
    )

    # Observed lines carry the "X" marker; the scatter legend adds "o" lines too
    observed = [line for line in ax.lines if line.get_marker() == "X"]
    assert {line.get_linewidth() for line in observed} == {1.0}
    scatters = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert scatters
    assert {c.get_alpha() for c in scatters} == {0.9}
    plt.close(fig)


def test__plot_quantile_probability_1D_merges_aliases_across_kwargs_layers():
    """An explicit canonical option wins over a top-level Matplotlib alias."""
    fig, ax = plt.subplots()

    _plot_quantile_probability_1D(
        _qp_df_with_wide_predictions(),
        cond="stim",
        ax=ax,
        predictive_style="points",
        lw=3,
        predictive_samples_kwargs={"linewidth": 1},
    )

    scatters = [
        collection
        for collection in ax.collections
        if isinstance(collection, PathCollection)
    ]
    assert scatters
    assert all(
        np.allclose(collection.get_linewidths(), [1.0]) for collection in scatters
    )
    plt.close(fig)


def test__plot_quantile_probability_1D_lifts_overlapping_labels():
    """Of two condition labels that would overlap, the second sits one row higher."""
    fig, ax = plt.subplots()

    # Proportions, sorted: C .2, A .4, B .41, B .59, A .6, C .8
    _plot_quantile_probability_1D(
        _qp_df_observed({"A": 0.4, "B": 0.41, "C": 0.8}),
        cond="stim",
        ax=ax,
        plot_predictive=False,
    )

    (secax,) = [other for other in fig.axes if other is not ax]
    pads = [tick.get_pad() for tick in secax.xaxis.get_major_ticks()]
    pad = plt.rcParams["xtick.major.pad"]
    assert pads[0] == pads[1] == pads[3] == pads[5] == pad
    assert pads[2] == pads[4] > pad
    plt.close(fig)


@pytest.mark.slow
class TestQuantileProbabilityPlotting:
    """Tests for functions in hssm.plotting.quantile_probability."""

    @pytest.mark.parametrize("predictive_style", ["points", "ellipse", "both"])
    def test__plot_quantile_probability_1D(
        self, cav_dt, cavanagh_test, predictive_style
    ):
        """Check 1D quantile-probability plotting attributes."""
        df = _get_plotting_df(cav_dt, cavanagh_test, extra_dims=["stim"])
        ax = _plot_quantile_probability_1D(
            df, cond="stim", predictive_style=predictive_style
        )

        assert has_twin(ax)
        assert ax.get_xlabel() == "Proportion"
        assert ax.get_ylabel() == "rt"
        assert ax.get_title() == "Quantile Probability Plot"

    @pytest.mark.parametrize("predictive_style", ["points", "ellipse", "both"])
    def test__plot_quantile_probability_2D(
        self, cav_dt, cavanagh_test, predictive_style
    ):
        """Check 2D quantile-probability plotting grid dimensions."""
        df = _get_plotting_df(
            cav_dt, cavanagh_test, extra_dims=["participant_id", "stim"]
        )
        g = _plot_quantile_probability_2D(
            df,
            cond="stim",
            col="participant_id",
            col_wrap=3,
            predictive_style=predictive_style,
        )
        assert len(g.figure.axes) == 10

        df = _get_plotting_df(
            cav_dt, cavanagh_test, extra_dims=["participant_id", "stim", "conf"]
        )
        g = _plot_quantile_probability_2D(
            df,
            cond="stim",
            col="participant_id",
            row="conf",
            predictive_style=predictive_style,
        )
        assert len(g.figure.axes) == 5 * 4

    @pytest.mark.parametrize("predictive_style", ["points", "ellipse", "both"])
    def test_plot_quantile_probability(self, cav_dt, cavanagh_test, predictive_style):
        """Check public quantile-probability plotting API behavior."""
        model = hssm.HSSM(
            data=cavanagh_test,
            include=[
                {
                    "name": "v",
                    "prior": {
                        "Intercept": {"name": "Normal", "mu": 0.0, "sigma": 1.0},
                        "theta": {"name": "Normal", "mu": 0.0, "sigma": 1.0},
                    },
                    "formula": "v ~ theta + (1|participant_id)",
                    "link": "identity",
                },
            ],
        )
        with pytest.raises(ValueError):
            plot_quantile_probability(
                model, cond="stim", predictive_style=predictive_style
            )

        model._inference_obj = cav_dt.copy()
        ax1 = plot_quantile_probability(
            model, cond="stim", data=cavanagh_test, predictive_style=predictive_style
        )
        assert ax1 is not None

        del model.traces["posterior_predictive"]
        ax2 = plot_quantile_probability(
            model, cond="stim", data=cavanagh_test, n_samples=2
        )
        assert ax2 is not None
        assert "posterior_predictive" in model.traces
        assert model.traces["posterior_predictive"].draw.size == 2

        with pytest.raises(ValueError):
            plot_quantile_probability(
                model,
                groups="participant_id",
                cond="stim",
                predictive_style=predictive_style,
            )
        with pytest.raises(ValueError):
            plot_quantile_probability(
                model,
                groups_order=["5", "4"],
                cond="stim",
                predictive_style=predictive_style,
            )

        plots = plot_quantile_probability(
            model,
            row="dbs",
            col="participant_id",
            cond="stim",
            groups="conf",
            predictive_style=predictive_style,
        )
        assert len(plots) == 2

    def test_plot_quantile_probability_no_predictive(self, cavanagh_test):
        """Test plotting only observed data when predictive_group is None."""
        model = hssm.HSSM(
            data=cavanagh_test,
            include=[
                {
                    "name": "v",
                    "prior": {
                        "Intercept": {"name": "Normal", "mu": 0.0, "sigma": 1.0},
                    },
                    "formula": "v ~ 1",
                    "link": "identity",
                },
            ],
        )

        ax = plot_quantile_probability(
            model,
            cond="stim",
            data=cavanagh_test,
            predictive_group=None,
        )

        assert ax is not None

    def test_plot_quantile_probability_with_quantile_by(self, cav_dt, cavanagh_test):
        """Test quantile_probability plotting with quantile_by enabled."""
        model = hssm.HSSM(
            data=cavanagh_test,
            include=[
                {
                    "name": "v",
                    "prior": {
                        "Intercept": {"name": "Normal", "mu": 0.0, "sigma": 1.0},
                        "theta": {"name": "Normal", "mu": 0.0, "sigma": 1.0},
                    },
                    "formula": "v ~ theta + (1|participant_id)",
                    "link": "identity",
                },
            ],
        )
        model._inference_obj = cav_dt.copy()

        ax1 = plot_quantile_probability(
            model,
            cond="stim",
            data=cavanagh_test,
            quantile_by="participant_id",
            n_samples=10,
        )
        assert ax1 is not None
        assert has_twin(ax1)

        g1 = plot_quantile_probability(
            model,
            cond="stim",
            data=cavanagh_test,
            col="conf",
            quantile_by="participant_id",
            n_samples=10,
        )
        assert g1 is not None
        assert len(g1.figure.axes) > 0

        ax2 = plot_quantile_probability(
            model,
            cond="stim",
            data=cavanagh_test,
            quantile_by=["participant_id"],
            n_samples=10,
        )
        assert ax2 is not None

        ax_no_grouping = plot_quantile_probability(
            model, cond="stim", data=cavanagh_test, quantile_by=None, n_samples=10
        )
        ax_with_grouping = plot_quantile_probability(
            model,
            cond="stim",
            data=cavanagh_test,
            quantile_by="participant_id",
            n_samples=10,
        )

        assert ax_no_grouping is not None
        assert ax_with_grouping is not None

        for style in ["points", "ellipse", "both"]:
            ax = plot_quantile_probability(
                model,
                cond="stim",
                data=cavanagh_test,
                quantile_by="participant_id",
                predictive_style=style,
                n_samples=10,
            )
            assert ax is not None


def test_plot_quantile_probability_groups_plot_only_their_own_data():
    """Each per-group grid holds that group's rows, not the whole dataset."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "rt": rng.uniform(0.3, 2.0, n),
            "response": rng.choice([-1.0, 1.0], n),
            "stim": rng.choice(["LL", "WW"], n),
            "conf": rng.choice(["high", "low"], n),
            "block": rng.choice(["b1", "b2"], n),
            "participant_id": np.repeat(["p1", "p2"], n // 2),
        }
    )
    model = hssm.HSSM(data=df, model="ddm")

    plots = plot_quantile_probability(
        model,
        cond="stim",
        data=df,
        predictive_group=None,
        row="conf",
        col="block",
        groups="participant_id",
    )

    assert [sorted(g.data["participant_id"].unique()) for g in plots] == [
        ["p1"],
        ["p2"],
    ]
    plt.close("all")
