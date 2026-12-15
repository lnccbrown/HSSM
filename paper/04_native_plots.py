"""HSSM paper, section "Native Plots": predictive, quantile probability, cartoon.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168). Every
code cell headed "Listing N" is the revised paper's listing verbatim; the
other cells fit the models, display results, or save the paper's figures into
``paper/figures/`` under the file names the manuscript uses in ``graphics/``:
``hssm_plot_predictive.png`` (Listing 8), ``hssm_plot_quantile_simple.png``
(Listing 9), ``qp_plots_angle_vs_ddm.png`` (Figure 6), ``hssm_plot_cartoon.png``
(Listing 10) and ``model_cartoon_anatomy_simple.png`` (Figure 7).

The plots need a fitted model, so the notebook first repeats Listing 5
(notebook 02): the angle regression on ``cavanagh_theta``, fitted with the
argument-less ``.sample()``. It does not depend on any other notebook.

Run from the repository root::

    python paper/04_native_plots.py        # run every cell, about 11 minutes
    marimo edit paper/04_native_plots.py   # explore interactively

The Listing 5 fit is not seeded, exactly as printed, and posterior predictive
draws cannot be seeded through the plotting functions, so the figures of
Listings 8-10 differ slightly between runs. The fits behind Figures 6 and 7
are seeded.
"""

# ruff: noqa: B018, D401, E501, PLR1711  (generated marimo notebook)
import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import logging
    import warnings

    warnings.filterwarnings("ignore")
    logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)
    logging.getLogger("pytensor").setLevel(logging.ERROR)

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.transforms import Bbox

    import hssm

    # Seeds only the figure-only fits of Figures 6 and 7 (and HSSM's
    # initial-value jitter, which uses the global NumPy RNG).
    SEED = 42
    np.random.seed(SEED)

    FIG_DIR = mo.notebook_dir() / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DPI = 300

    def save_top_rows(grid, path, n_axes=6):
        """Save the first two rows (six panels) of a FacetGrid, as v1 printed."""
        fig = grid.figure
        top = list(grid.axes.flat)[:n_axes]
        y_min = min(ax.get_position().y0 for ax in top)
        for ax in fig.axes:  # includes twin axes that some plots add per panel
            if ax.get_position().y1 < y_min:
                ax.set_visible(False)
        # The kept bottom row gets the x tick labels and x label of the grid.
        xlabel = grid.axes.flat[-1].get_xlabel()
        for ax in top[-3:]:
            ax.tick_params(axis="x", labelbottom=True)
            for label in ax.get_xticklabels():
                label.set_visible(True)
            ax.set_xlabel(xlabel, visible=True)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [ax.get_tightbbox(renderer) for ax in top]
        if grid.legend is not None:
            # Move the grid legend next to the kept rows.
            anchor = fig.transFigure.inverted().transform(
                (boxes[-1].x1, (boxes[0].y1 + boxes[-1].y0) / 2)
            )
            grid.legend.set_loc("center left")
            grid.legend.set_bbox_to_anchor(tuple(anchor), transform=fig.transFigure)
            fig.canvas.draw()
            boxes.append(grid.legend.get_window_extent(renderer))
        box = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(path, dpi=FIG_DPI, bbox_inches=box.padded(0.05))

    return FIG_DIR, FIG_DPI, SEED, hssm, mo, np, pd, plt, save_top_rows


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Native plots

    Beyond the ArviZ diagnostics, HSSM ships three plot types for sequential
    sampling models: the posterior predictive plot, the quantile probability
    plot and the model cartoon plot. This notebook runs the section's three
    listings and regenerates its five figures.

    ## Setup: the fitted regression model (Listings 1 and 5)

    All three listings plot `hssm_model_reg`, the angle model with
    regressions on `a` and `v` from Listing 5, fitted to the `cavanagh_theta`
    data of Listing 1. Both are repeated here (notebook 02 is their source),
    including the argument-less `.sample()` that fits the model; only the
    `.graph()` call of Listing 5 is left out. The fit takes about 7 of the
    notebook's 11 minutes on a CPU, more on a loaded machine.
    """)
    return


@app.cell
def _(hssm):
    cav_data = hssm.load_data("cavanagh_theta")

    hssm_model_reg = hssm.HSSM(
        data=cav_data,
        model="angle",
        noncentered=False,
        include=[
            hssm.Param(name="a", formula="a ~ 1 + C(stim)"),
            hssm.Param(name="v", formula="v ~ 1 + C(stim) + (1|participant_id)"),
        ],
    )

    # Fit with MCMC
    idata_reg = hssm_model_reg.sample()
    return hssm_model_reg, idata_reg


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Posterior predictive plot

    `plot_predictive` draws the choice-RT distributions of n-choice models.
    For two-choice models, lower-boundary responses go on the negative RT
    axis. It works for the prior and the posterior predictive alike.

    ### Listing 8: posterior predictive plot for a 2-choice model
    """)
    return


@app.cell
def _(hssm, hssm_model_reg):
    # Predictive plot (2-choice models)
    hssm.plotting.plot_predictive(
        hssm_model_reg,
        col="participant_id",
        col_wrap=3,
        predictive_group="posterior_predictive",  # "prior_predictive" viable
    )
    return


@app.cell
def _(FIG_DIR, hssm, hssm_model_reg, plt, save_top_rows):
    # Saves graphics/hssm_plot_predictive.png: the first two rows (participants
    # 0-5) as printed, plus the full grid. The first plotting call stored 20
    # posterior predictive draws per chain in the model's traces; this call
    # reuses them, so it draws the same figure as the listing.
    _grid = hssm.plotting.plot_predictive(
        hssm_model_reg,
        col="participant_id",
        col_wrap=3,
        predictive_group="posterior_predictive",
    )
    _grid.figure.savefig(
        FIG_DIR / "hssm_plot_predictive_full.png", dpi=150, bbox_inches="tight"
    )
    save_top_rows(_grid, FIG_DIR / "hssm_plot_predictive.png")
    # Close the figures, as Jupyter does after every cell: the plotting
    # functions draw into the current axes, and Listing 9 should start fresh.
    plt.close("all")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Changed from the v1 listing: only a second space before the inline
    comment (`ruff format`). The listing needs a fitted model, which v1 never
    produced. Since HSSM 0.5.0 the default `uncertainty="band"` draws the
    predictive mean with 50% and 94% bands across posterior predictive draws;
    the v1 figure showed a single mean curve.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Quantile probability plot

    For each condition the plot places the two choices at their choice
    proportions (x-axis) and shows the RT quantiles of each choice (y-axis).
    Observed data are drawn as lines with crosses; with
    `predictive_style="ellipse"`, ellipses show where the model expects the
    data under posterior uncertainty.

    ### Listing 9: quantile probability plot for a 2-choice model
    """)
    return


@app.cell
def _(hssm, hssm_model_reg):
    # Quantile Probability Plot (2-Choice Models)
    hssm.plotting.plot_quantile_probability(
        hssm_model_reg,
        cond="stim",
        predictive_style="ellipse",
        quantile_by=["participant_id"],
        ellipse_confidence=0.95,
    )
    return


@app.cell
def _(FIG_DIR, FIG_DPI, hssm, hssm_model_reg, plt):
    # Saves graphics/hssm_plot_quantile_simple.png from the same code.
    _fig = plt.figure()
    hssm.plotting.plot_quantile_probability(
        hssm_model_reg,
        cond="stim",
        predictive_style="ellipse",
        quantile_by=["participant_id"],
        ellipse_confidence=0.95,
    )
    _fig.savefig(
        FIG_DIR / "hssm_plot_quantile_simple.png", dpi=FIG_DPI, bbox_inches="tight"
    )
    plt.close(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Changed from the v1 listing: only `ruff format`. Running it as printed
    needed two fixes in HSSM 0.5.1 (#1432, `plot_quantile_probability` with
    ellipses). It read the ellipse colours from every legend entry in the
    current axes, so right after Listing 8 it failed on the predictive bands
    (`AttributeError: 'FillBetweenPolyCollection' object has no attribute
    'get_color'`); and it did not rescale the view to the ellipses, which cut
    off those reaching beyond the observed quantiles (up to about 3.7 s).

    `cavanagh_theta` has three `stim` levels (LL, WL, WW), so the plot has six
    columns of points; the v1 figure showed two conditions, so it was not made
    from this listing.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Figure 6: an angle fit and a misspecified DDM fit

    Data are simulated from the angle model, whose boundaries collapse
    linearly, and then fitted with the angle model and with the simple DDM.
    The paper does not print this code. The setup follows the authors'
    original notebook: one synthetic participant with 1500 trials in the
    `cavanagh_theta` column layout, two conditions (WL, WW), and an angle
    data-generating process in which `v` and `theta` depend on `stim`. Data
    are simulated with HSSM's do-operator (`sample_do`).
    """)
    return


@app.cell
def _(SEED, hssm, np, pd):
    _rng = np.random.default_rng(SEED)
    _n_trials = 1500

    # Covariate scaffold with the cavanagh_theta columns; rt and response are
    # placeholders that sample_do overwrites.
    _qp_scaffold = pd.DataFrame(
        {
            "participant_id": np.repeat(np.arange(1), _n_trials).astype(str),
            "stim": _rng.choice(["WL", "WW"], size=_n_trials),
            "rt": 1.0,
            "response": 1.0,
            "theta": _rng.normal(0.0, 1.0, size=_n_trials),
            "dbs": _rng.integers(0, 2, size=_n_trials),
            "conf": _rng.choice(["HC", "LC"], size=_n_trials),
        }
    )

    _template_angle = hssm.HSSM(
        data=_qp_scaffold,
        model="angle",
        loglik_kind="approx_differentiable",
        noncentered=False,
        include=[
            hssm.Param(name="v", formula="v ~ 1 + C(stim)"),
            hssm.Param(name="theta", formula="theta ~ 1 + C(stim)"),
        ],
    )

    QP_GROUND_TRUTH = {
        "a": 1.3,
        "v_Intercept": 0.75,
        "v_C(stim)": np.array([-0.25]),  # weaker drift for WW
        "theta_Intercept": 0.45,
        "theta_C(stim)": np.array([0.2]),  # faster collapse for WW
        "z": 0.5,  # no starting-point bias
        "t": 0.2,  # non-decision time
    }

    _qp_synth_dt = _template_angle.sample_do(
        params=QP_GROUND_TRUTH, draws=1, random_seed=SEED
    )
    _qp_rt_resp = hssm.utils.predictive_dt_to_dataframe(
        _qp_synth_dt, predictive_group="prior_predictive"
    )
    qp_data = _qp_scaffold.assign(
        rt=_qp_rt_resp["rt"].to_numpy(), response=_qp_rt_resp["response"].to_numpy()
    )
    qp_data.groupby("stim")["response"].value_counts().unstack()
    return (qp_data,)


@app.cell
def _(SEED, hssm, qp_data):
    # Settings of the authors' original notebook.
    FIG_SAMPLE_KW = {
        "draws": 500,
        "tune": 500,
        "chains": 2,
        "sampler": "numpyro",
        "nuts_sampler_kwargs": {"chain_method": "vectorized"},
    }

    hssm_qp_angle = hssm.HSSM(
        data=qp_data,
        model="angle",
        loglik_kind="approx_differentiable",
        noncentered=False,
        include=[
            hssm.Param(name="v", formula="v ~ 1 + C(stim)"),
            hssm.Param(name="a", formula="a ~ 1 + C(stim)"),
            hssm.Param(name="theta", formula="theta ~ 1 + C(stim)"),
        ],
    )

    hssm_qp_ddm = hssm.HSSM(
        data=qp_data,
        model="ddm",
        loglik_kind="approx_differentiable",
        noncentered=False,
        include=[
            hssm.Param(name="v", formula="v ~ 1 + C(stim)"),
            hssm.Param(name="a", formula="a ~ 1 + C(stim)"),
        ],
    )

    hssm_qp_angle.sample(random_seed=SEED, **FIG_SAMPLE_KW)
    hssm_qp_ddm.sample(random_seed=SEED, **FIG_SAMPLE_KW)
    return FIG_SAMPLE_KW, hssm_qp_angle, hssm_qp_ddm


@app.cell
def _(FIG_DIR, FIG_DPI, hssm, hssm_qp_angle, hssm_qp_ddm, plt):
    QP_ELLIPSE_CONFIDENCE = 0.85  # as in the authors' notebook and the Figure 6 caption

    fig_qp_compare, _axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for _ax, _model, _title in [
        (_axes[0], hssm_qp_angle, "True model: angle"),
        (_axes[1], hssm_qp_ddm, "Misspecified model: DDM"),
    ]:
        # Fixed limits set first, so the condition labels on the top axis,
        # which copy the x-limits at the end of the call, stay aligned.
        _ax.set_xlim(0.0, 1.0)
        _ax.set_ylim(0.0, 3.0)
        hssm.plotting.plot_quantile_probability(
            _model,
            cond="stim",
            predictive_style="ellipse",
            quantile_by=["participant_id"],
            ellipse_confidence=QP_ELLIPSE_CONFIDENCE,
            title=_title,
            ax=_ax,
        )
    # 0 to 3 s as in v1, raised if an ellipse reaches higher (the posterior
    # predictive draws behind the ellipses are not seeded).
    _top = max([3.0] + [1.05 * _ax.dataLim.y1 for _ax in _axes])
    for _ax in _axes:
        _ax.set_ylim(0.0, _top)
    fig_qp_compare.tight_layout()

    fig_qp_compare.savefig(
        FIG_DIR / "qp_plots_angle_vs_ddm.png", dpi=FIG_DPI, bbox_inches="tight"
    )
    fig_qp_compare
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Ellipses cover 85% of the posterior predictive draws (bivariate normal
    approximation), the level of the authors' notebook; Listing 9 uses 95%.
    The v1 figure also placed a data frame, model-cartoon insets and the HSSM
    logo between the panels; that hand-made decoration is not regenerated.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Model cartoon plot

    `plot_model_cartoon` overlays a picture of the fitted cognitive process
    (boundaries, drift, non-decision time, example trajectories) on the
    posterior predictive and, optionally, the observed data.

    ### Listing 10: model cartoon plot for a 2-choice SSM
    """)
    return


@app.cell
def _(hssm, hssm_model_reg):
    # Model Cartoon Plot (2-Choice Models)
    hssm.plotting.plot_model_cartoon(
        hssm_model_reg,
        n_samples=100,
        col="stim",
        row="participant_id",
        uncertainty="samples",
        alpha_mean=1.0,
        alpha_trajectories=0.5,
        n_trajectories=2,
    )
    return


@app.cell
def _(FIG_DIR, hssm, hssm_model_reg, save_top_rows):
    # Saves graphics/hssm_plot_cartoon.png: the first two participants as
    # printed, plus the full 14 x 3 grid. Same call; trajectories and the
    # displayed draws are random, so they differ from the cell above.
    _grid = hssm.plotting.plot_model_cartoon(
        hssm_model_reg,
        n_samples=100,
        col="stim",
        row="participant_id",
        uncertainty="samples",
        alpha_mean=1.0,
        alpha_trajectories=0.5,
        n_trajectories=2,
    )
    _grid.figure.savefig(
        FIG_DIR / "hssm_plot_cartoon_full.png", dpi=100, bbox_inches="tight"
    )
    save_top_rows(_grid, FIG_DIR / "hssm_plot_cartoon.png")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Changed from the v1 listing: `**kwargs`, never defined in v1, is spelled
    out from the commented-out argument list below Figure 7 in the tex, in
    the HSSM 0.5.x vocabulary:

    - `plot_predictive_mean=True, plot_predictive_samples=True` is now
      `uncertainty="samples"` (mean curve plus one curve per posterior draw).
      The booleans are deprecated; HSSM maps this pair to `"samples"`.
    - `alpha_predictive=0.01` is dropped: it is a deprecated alias of
      `alpha_uncertainty`, and since 0.5.0 the per-curve opacity is set
      automatically; 0.01 would hide the uncertainty layer.
    - `bins=10` is dropped: v1's HSSM ignored it and always used 0.05 s bins;
      0.5.0 honours it, and 10 bins would be far coarser than the v1 figure.
    - The trailing `;` (a Jupyter idiom) is gone.

    The plots reuse the 20 posterior predictive draws per chain that Listing 8
    stored in the model's traces, so `n_samples=100` displays all of them.
    The v1 figure showed flat boundaries, which this angle model does not
    produce; the regenerated figure shows the collapsing bounds.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Figure 7: anatomy of the model cartoon plot

    The plot is built in layers: (a) the structure of the process model at
    the posterior mean, with no uncertainty and no data; (b) plus posterior
    uncertainty; (c) plus the observed data. The paper does not print this
    code. The setup follows the authors' original notebook: one synthetic
    participant with 1000 trials simulated from the angle model (`a=1.3`,
    `v=0.75`, `z=0.5`, `t=0.2`, `theta=0.3`) and fitted with an angle model
    with `v ~ 1 + C(stim)`. The labels were drawn by hand in v1 and are drawn
    in code here.
    """)
    return


@app.cell
def _(SEED, hssm, np, pd):
    _rng = np.random.default_rng(SEED)
    _n_trials = 1000

    _mc_scaffold = pd.DataFrame(
        {
            "participant_id": np.repeat(np.arange(1), _n_trials).astype(str),
            "stim": _rng.choice(["WL", "WW"], size=_n_trials),
            "rt": 1.0,
            "response": 1.0,
            "theta": _rng.normal(0.0, 1.0, size=_n_trials),
            "dbs": _rng.integers(0, 2, size=_n_trials),
            "conf": _rng.choice(["HC", "LC"], size=_n_trials),
        }
    )

    _template_mc = hssm.HSSM(
        data=_mc_scaffold,
        model="angle",
        loglik_kind="approx_differentiable",
        noncentered=False,
    )

    MC_GROUND_TRUTH = {"a": 1.3, "v": 0.75, "z": 0.5, "t": 0.2, "theta": 0.3}

    _mc_synth_dt = _template_mc.sample_do(
        params=MC_GROUND_TRUTH, draws=1, random_seed=SEED
    )
    _mc_rt_resp = hssm.utils.predictive_dt_to_dataframe(
        _mc_synth_dt, predictive_group="prior_predictive"
    )
    mc_data = _mc_scaffold.assign(
        rt=_mc_rt_resp["rt"].to_numpy(), response=_mc_rt_resp["response"].to_numpy()
    )
    mc_data["response"].value_counts()
    return (mc_data,)


@app.cell
def _(FIG_SAMPLE_KW, SEED, hssm, mc_data):
    hssm_mc_angle = hssm.HSSM(
        data=mc_data,
        model="angle",
        loglik_kind="approx_differentiable",
        noncentered=False,
        include=[hssm.Param(name="v", formula="v ~ 1 + C(stim)")],
    )
    hssm_mc_angle.sample(random_seed=SEED, **FIG_SAMPLE_KW)
    return (hssm_mc_angle,)


@app.cell
def _(FIG_DIR, FIG_DPI, SEED, hssm, hssm_mc_angle, mc_data, np, plt):
    fig_anatomy, _axes = plt.subplots(1, 3, figsize=(18, 4.8))
    _common = dict(
        n_samples=100,
        alpha_mean=1.0,
        alpha_trajectories=0.5,
        n_trajectories=1,
        random_state=SEED,
        legend=False,
    )
    _panels = [
        ("a) Posterior mean", dict(uncertainty=None, plot_data=False)),
        ("b) Full posterior", dict(uncertainty="samples", plot_data=False)),
        ("c) Data contrast", dict(uncertainty="samples", plot_data=True)),
    ]
    for _ax, (_title, _layer) in zip(_axes, _panels, strict=True):
        hssm.plotting.plot_model_cartoon(
            hssm_mc_angle, ax=_ax, title=_title, **_layer, **_common
        )

    # Labels at the posterior-mean geometry (the cartoon's reference values).
    _post = hssm_mc_angle.traces["posterior"]
    _a = float(_post["a"].mean())
    _t = float(_post["t"].mean())
    _slope = np.tan(float(_post["theta"].mean()))
    _v = float(_post["v_Intercept"].mean()) + float(_post["v_C(stim)"].mean()) * float(
        (mc_data["stim"] == "WW").mean()
    )

    def _lower(x):
        return -(_a - _slope * (x - _t))

    _arrow = dict(arrowstyle="->", color="0.2", lw=1.0)
    _text = dict(fontsize=11, fontweight="bold", color="0.1")
    _axes[0].annotate(
        "non-decision time",
        xy=(_t, -2.3),
        xytext=(0.6, -2.6),
        arrowprops=_arrow,
        **_text,
    )
    _axes[0].annotate(
        "drift",
        xy=(_t + 0.5, _v * 0.5),
        xytext=(1.6, -0.45),
        arrowprops=_arrow,
        **_text,
    )
    _axes[0].annotate(
        "boundaries",
        xy=(3.0, _lower(3.0)),
        xytext=(3.2, -1.9),
        arrowprops=_arrow,
        **_text,
    )
    _axes[0].annotate(
        "predicted RTs",
        xy=(1.3, _a + 0.55),
        xytext=(2.0, 2.4),
        arrowprops=_arrow,
        **_text,
    )
    _axes[1].annotate(
        "posterior uncertainty",
        xy=(3.6, _lower(3.6) - 0.08),
        xytext=(2.3, -2.4),
        arrowprops=dict(_arrow, color="0.45"),
        fontsize=11,
        fontweight="bold",
        color="0.45",
    )
    _axes[2].annotate(
        "observed data",
        xy=(1.6, _a + 0.45),
        xytext=(2.2, 2.4),
        arrowprops=dict(_arrow, color="#338fb8"),
        fontsize=11,
        fontweight="bold",
        color="#338fb8",
    )
    fig_anatomy.tight_layout()

    fig_anatomy.savefig(
        FIG_DIR / "model_cartoon_anatomy_simple.png", dpi=FIG_DPI, bbox_inches="tight"
    )
    fig_anatomy
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Translated from the authors' notebook: panel (a) used
    `plot_predictive_mean=True, plot_predictive_samples=False`, now
    `uncertainty=None`; panels (b) and (c) used both booleans set to `True`,
    now `uncertainty="samples"`. Their `alpha_predictive=0.005` is dropped
    for the reason given under Listing 10. Panel (c) was titled "Real data
    contrast" in v1; the data are simulated, so it is now "Data contrast".

    Known glitch: HSSM draws each example trajectory without its last step,
    so with the cartoon's 0.01 s grid a trajectory can stop visibly short of
    its red crossing marker (panel b here).
    """)
    return


if __name__ == "__main__":
    app.run()
