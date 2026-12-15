"""HSSM paper, worked example C: beyond discrete choice options.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168),
subsection "Example C: Beyond Discrete Choice Options", which closes the
worked examples. The three code cells headed "Listing" are the paper's
listing verbatim, read top to bottom as one program;
the other cells display results or save the paper's figure
(``circular_diffusion_predictive.png``) into ``paper/figures/``.

Needs HSSM 0.6.0 or later, the first release with ``circular_diffusion``.

Run from the repository root::

    python paper/10_circular_diffusion.py        # run every cell, under a minute
    marimo edit paper/10_circular_diffusion.py   # explore interactively

The simulation, the fit and the predictive draws are seeded as printed.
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
    # Example C: beyond discrete choice options

    This notebook closes the paper's worked examples. Examples A and B share
    one assumption: a decision ends in one of a few options. Here the
    ecosystem is extended in another direction: since version 0.6 a model
    declares the type of each response it produces, and the circular
    diffusion model is the first whose response is not a choice. Adding it
    took three pieces: a simulator in `ssm-simulators` that declares its two
    outputs, an analytical likelihood, and a model configuration that
    connects the two. The workflow below is the one used everywhere else.

    In the circular diffusion model (Smith, 2016) the response is a
    direction: a colour on a colour wheel, an orientation, a remembered
    location. Evidence starts at the centre of a disk of radius `a` and drifts
    with the vector `(v_x, v_y)`. The time at which it reaches the circle,
    plus the non-decision time `t`, is the response time; the point where it
    reaches the circle is the reported direction.

    For the user, the one thing that changes is the `response` column: it
    holds an angle in radians on [−π, π) in place of a choice code. The model
    is built in, its likelihood is analytical, and the call is the same
    `hssm.HSSM(...)` as for any other model.

    ### Listing, part 1: simulate data, build the model, and fit it

    A lapse component is not defined for a circular response, so
    `p_outlier=None` switches it off (HSSM raises an error otherwise). The
    argument-less sampler settings are HSSM's defaults: NUTS through NumPyro,
    four chains of 1000 draws after 1000 tuning steps.
    """)
    return


@app.cell
def _():
    import arviz as az

    import hssm

    # One drift vector (v_x, v_y), the radius a and the non-decision time t
    truth = {"v_x": 1.5, "v_y": 0.5, "a": 1.0, "t": 0.2}
    data = hssm.simulate_data(
        "circular_diffusion", theta=truth, size=250, random_state=42
    )

    # The response is an angle, so there is no lapse component
    model = hssm.HSSM(data=data, model="circular_diffusion", p_outlier=None)
    idata = model.sample(random_seed=42)
    return az, data, hssm, idata, model, truth


@app.cell
def _(data):
    data.head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Listing, part 2: compare the estimates with the generating values
    """)
    return


@app.cell
def _(az, idata, truth):
    recovery = az.summary(idata, var_names=list(truth))
    recovery.insert(0, "true", list(truth.values()))
    recovery
    return (recovery,)


@app.cell
def _(idata, mo, recovery):
    # A fit that has not converged fails the run (and the weekly notebook check).
    _n_divergent = int(idata["sample_stats"]["diverging"].sum())
    assert _n_divergent == 0, f"{_n_divergent} divergent transitions"
    assert recovery["r_hat"].max() <= 1.01, recovery["r_hat"]
    _inside = recovery["true"].between(recovery["eti89_lb"], recovery["eti89_ub"])
    mo.md(
        f"No divergent transitions, largest R-hat {recovery['r_hat'].max():.2f}; "
        f"{int(_inside.sum())} of {len(_inside)} generating values lie inside "
        "their 89% intervals."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Listing, part 3: posterior predictive check

    For a circular response, `plot_predictive` draws two panels: the response
    times, and a polar histogram of the reported directions (the radius is the
    fraction of responses in an angular bin). The two other plots of the
    "Native Plots" section, the quantile probability plot and the model
    cartoon, need a response with categories and do not apply here.
    """)
    return


@app.cell
def _(hssm, model):
    hssm.plotting.plot_predictive(model, random_seed=42)
    return


@app.cell
def _(FIG_DIR, hssm, model, plt):
    # Saves the paper figure graphics/circular_diffusion_predictive.png. The
    # listing's call stored its posterior predictive draws in the model's
    # traces; this call reuses them.
    plt.close("all")
    _axes = hssm.plotting.plot_predictive(model, random_seed=42)
    _figure = _axes[0].figure
    _figure.savefig(
        FIG_DIR / "circular_diffusion_predictive.png", dpi=300, bbox_inches="tight"
    )
    plt.close(_figure)
    _figure
    return


if __name__ == "__main__":
    app.run()
