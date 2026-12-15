"""HSSM paper, section "Specifying Regressions": a hierarchical angle-DDM regression.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168). The
code cell headed "Listing 5" is the paper's listing verbatim; the other cells
load the data, display results, or save the paper's figure
(``hssm_regression_graph.png``) into ``paper/figures/``.

Run from the repository root::

    python paper/02_regressions.py        # run every cell, about 10 minutes
    marimo edit paper/02_regressions.py   # explore interactively

Almost all of the run time is the argument-less ``.sample()`` in Listing 5:
NumPyro's NUTS, four chains of 1000 draws after 1000 tuning steps, which run
one after another on a CPU. Sampling is not seeded, exactly as printed.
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

    FIG_DIR = mo.notebook_dir() / "figures"
    FIG_DIR.mkdir(exist_ok=True)
    return FIG_DIR, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Specifying regressions

    This notebook accompanies the subsection "Specifying Regressions" of the
    HSSM ecosystem paper. HSSM places hierarchical mixed-effect regressions on
    any parameter of the chosen sequential sampling model; Bambi builds the
    parameter-wise design matrices. The example lets the boundary `a` and the
    drift `v` of the angle DDM vary with the task condition, adds a random
    intercept per participant on `v`, and fits the model.

    ## Loading the data

    The same call as Listing 1 (notebook `01_minimal_workflow.py`), repeated
    so that this notebook runs on its own.
    """)
    return


@app.cell
def _():
    import hssm

    cav_data = hssm.load_data("cavanagh_theta")
    return cav_data, hssm


@app.cell(hide_code=True)
def _(cav_data, mo):
    _counts = cav_data.groupby(["stim", "conf"]).size().rename("trials").reset_index()
    mo.vstack(
        [
            mo.md(r"""
            The task condition `stim` has three levels: `LL` (lose-lose),
            `WL` (win-lose) and `WW` (win-win). The column `conf` groups them
            by conflict: `WL` is low conflict (`LC`), `LL` and `WW` are high
            conflict (`HC`). The formula term `C(stim)` treats `stim` as
            categorical and adds two treatment contrasts against the reference
            level `LL`; the model graph below shows them as
            `C(stim)_dim (2)`.
            """),
            _counts,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The angle DDM

    The decision variable $X(\tau)$ starts at $-a + z \cdot 2a$ and
    accumulates noisy evidence with drift $v$,

    $$dX(\tau) = v \, d\tau + \sigma \, dW(\tau),$$

    until it reaches the lower boundary $-a$ (response $-1$) or the upper
    boundary $a$ (response $+1$); the response time adds the non-decision
    time $t$. The boundaries sit at $\pm a$, so they are $2a$ apart. The
    *angle* DDM adds one parameter, $\theta$, that collapses both boundaries
    linearly: the upper boundary is $a - \tan(\theta) \cdot \tau$ and the
    lower one $-a + \tan(\theta) \cdot \tau$. With $\theta = 0$ it is the
    standard DDM. HSSM evaluates the angle model with a likelihood
    approximation network (LAN), downloaded from HuggingFace on first use.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Centered and non-centered group effects

    A centered random intercept, $\beta_j \sim \mathcal{N}(\mu, \sigma)$, can
    produce a funnel: as $\sigma$ shrinks, the $\beta_j$ collapse onto $\mu$
    and NUTS struggles with one global step size. The non-centered form
    samples $\tilde{\beta}_j \sim \mathcal{N}(0, 1)$ and sets
    $\beta_j = \mu + \sigma \cdot \tilde{\beta}_j$: the same posterior, often
    an easier geometry when the groups are weakly informed by the data.

    HSSM uses Bambi's default, non-centered, and exposes the choice through
    the `noncentered` argument. `noncentered=False`, as in Listing 5, asks
    for the centered form for every parameter. Since HSSM 0.4.0 the choice
    can also be made per parameter, for example
    `noncentered={"v": False, "a": True}`, or per group term through a
    `noncentered` field on its prior. See the tutorial "Choosing a
    parameterization per parameter" in the HSSM documentation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The regression model

    The `"angle"` model with default priors for `t`, `z` and `theta`; the
    boundary `a` varies by `stim`, and the drift `v` varies by `stim` with a
    random intercept per participant, `(1|participant_id)`. The last line
    fits the model with HSSM's default sampler, which for this LAN-based
    likelihood is NumPyro's NUTS. The plots of the "Native Plots" section use
    this fit.

    ### Listing 5: a hierarchical regression on `a` and `v` of the angle DDM, specified through `include` and a list of `hssm.Param` objects, then fitted
    """)
    return


@app.cell
def _(cav_data, hssm):
    hssm_model_reg = hssm.HSSM(
        data=cav_data,
        model="angle",
        noncentered=False,
        include=[
            hssm.Param(name="a", formula="a ~ 1 + C(stim)"),
            hssm.Param(name="v", formula="v ~ 1 + C(stim) + (1|participant_id)"),
        ],
    )

    hssm_model_reg.graph()

    # Fit with MCMC
    idata_reg = hssm_model_reg.sample()
    return hssm_model_reg, idata_reg


@app.cell
def _(hssm_model_reg):
    hssm_model_reg.graph()
    return


@app.cell
def _(FIG_DIR, hssm_model_reg):
    # Saves the paper figure graphics/hssm_regression_graph.png at 300 dpi.
    hssm_model_reg.graph(name=str(FIG_DIR / "hssm_regression_graph"))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The fit

    Posterior summary of the population-level parameters (the 14
    participant intercepts of `v` are left out). The paper does not print
    this table. Check it before using the fit: `r_hat` should be close to 1
    and `ess_bulk` in the hundreds or more.
    """)
    return


@app.cell
def _(idata_reg):
    import arviz as az

    az.summary(idata_reg, var_names=["~v_1|participant_id"], round_to=3)
    return


if __name__ == "__main__":
    app.run()
