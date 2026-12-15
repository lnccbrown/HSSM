"""HSSM paper, section "HSSM": loading data, model listing, minimal workflow.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168). Every
code cell headed "Listing N" is the paper's listing verbatim; the other cells
only display results or save the paper's figures (``hssm_simple_graph.png``,
``hssm_minimal_trace_plot.png``) into ``paper/figures/``.

Run from the repository root::

    python paper/01_minimal_workflow.py        # run every cell, about a minute
    marimo edit paper/01_minimal_workflow.py   # explore interactively

Sampling is not seeded, exactly as printed, so summary values differ from
the paper in the last digit between runs.
"""

# ruff: noqa: B018, D401, E501, PLR1711  (generated marimo notebook)
import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import logging
    import warnings

    logging.getLogger("pytensor").setLevel(logging.ERROR)
    logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)
    # bambi deprecation noise that HSSM still triggers on every model build
    warnings.filterwarnings("ignore", category=FutureWarning)

    import marimo as mo
    from matplotlib import pyplot as plt

    FIG_DIR = mo.notebook_dir() / "figures"
    FIG_DIR.mkdir(exist_ok=True)
    return FIG_DIR, mo, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # HSSM: loading data, listing models, and a minimal workflow

    This notebook accompanies the section of the HSSM ecosystem paper that
    introduces the `HSSM` package: how to load the example data, how to list
    the supported models, and the shortest complete Bayesian workflow (build,
    inspect, sample, summarise, plot).

    ## Loading data

    HSSM ships the `cavanagh_theta` dataset: the test phase of a probabilistic
    selection task, with trial conditions `stim` (`WW`, `LL`, `WL`), response
    times, binary responses, and trial-wise frontal theta power.

    ### Listing 1: load a dataset that ships with HSSM
    """)
    return


@app.cell
def _():
    import hssm

    cav_data = hssm.load_data("cavanagh_theta")
    return cav_data, hssm


@app.cell
def _(cav_data):
    cav_data
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Listing the supported models

    A model is fully registered when HSSM has both a simulator and a likelihood
    for it, so it supports parameter inference as well as prior and posterior
    predictive sampling.

    ### Listing 2: list the models HSSM supports
    """)
    return


@app.cell
def _(hssm):
    hssm.list_models()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A minimal workflow

    Relying on defaults, a basic Bayesian workflow takes a few lines: build a
    DDM on `cavanagh_theta`, print its parameters and priors, draw its graph,
    sample with PyMC's NUTS, and look at the result with ArviZ.

    ### Listing 3: build a model, print it, and draw its graph
    """)
    return


@app.cell
def _(cav_data, hssm):
    # Instantiate an HSSM model
    hssm_model_simple = hssm.HSSM(data=cav_data, model="ddm")
    print(hssm_model_simple)
    return (hssm_model_simple,)


@app.cell
def _(hssm_model_simple):
    hssm_model_simple.graph()
    return


@app.cell
def _(FIG_DIR, hssm_model_simple):
    # Saves the paper figure graphics/hssm_simple_graph.png at 300 dpi.
    _graph = hssm_model_simple.graph()
    _graph.graph_attr.update(dpi="300")
    _graph.render(outfile=FIG_DIR / "hssm_simple_graph.png", cleanup=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Listing 4: sample, summarise, and plot the traces

    The argument-less `.sample()` runs PyMC's NUTS sampler with its default
    settings (four chains of 1000 draws after 1000 tuning steps).
    """)
    return


@app.cell
def _(hssm_model_simple):
    import arviz as az

    # Fit with MCMC
    idata_simple = hssm_model_simple.sample()
    az.summary(idata_simple, round_to=3)

    # Fit with Variational Inference
    # idata_vi = hssm_model_simple.vi(niter = 100000,
    #                                 method = "fullrank_advi")
    return az, idata_simple


@app.cell
def _(az, idata_simple):
    az.plot_trace_dist(idata_simple)
    return


@app.cell
def _(FIG_DIR, az, idata_simple, plt):
    # Saves the paper figure graphics/hssm_minimal_trace_plot.png.
    _figure = az.plot_trace_dist(idata_simple).get_viz("figure")
    _figure.savefig(
        FIG_DIR / "hssm_minimal_trace_plot.png", dpi=300, bbox_inches="tight"
    )
    plt.close(_figure)
    return


if __name__ == "__main__":
    app.run()
