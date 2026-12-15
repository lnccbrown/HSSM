"""HSSM paper, sections "Advanced: Low-level API" and "Exit the Ecosystem".

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168),
subsections "Advanced: Low-level API" and "Advanced: Construct Model and Exit
the Ecosystem". Every code cell headed "Listing N" is the paper's listing
verbatim; the other cells rebuild objects from the minimal workflow or check
the results. The section has no code-generated figures.

Listing 12 needs the third-party ``zeus`` sampler (``pip install zeus-mcmc``;
HSSM's ``notebook`` dependency group includes it).

Run from the repository root::

    python paper/05_low_level_api.py        # run every cell, about two minutes
    marimo edit paper/05_low_level_api.py   # explore interactively

Sampling is not seeded, exactly as printed, so posterior means differ from run
to run in the last digit.
"""

# ruff: noqa: B018, D400, D401, E501, PLR1711  (generated marimo notebook)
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
    import pandas as pd

    return mo, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Advanced: the low-level API and exiting the ecosystem

    This notebook accompanies two short subsections of the HSSM ecosystem
    paper. Listing 11 uses a likelihood that ships with HSSM as a random
    variable inside a hand-written PyMC model. Listing 12 compiles an HSSM
    model's log-posterior into a plain Python function and samples it with the
    `zeus` ensemble slice sampler, outside PyMC.

    ## Objects from the minimal workflow

    Both listings use objects that the paper's minimal workflow creates: the
    `cavanagh_theta` data (`cav_data`, Listing 1) and the plain DDM
    `hssm_model_simple` (Listing 3). The next cell rebuilds them with that code.
    """)
    return


@app.cell
def _():
    import hssm

    cav_data = hssm.load_data("cavanagh_theta")
    hssm_model_simple = hssm.HSSM(data=cav_data, model="ddm")
    return cav_data, hssm_model_simple


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Advanced: Low-level API

    HSSM ships the likelihoods of its named models as PyMC random variables,
    so they can be used inside any PyMC model. The argument-less `pm.sample()`
    runs PyMC's NUTS sampler with its default settings (four chains of 1000
    draws after 1000 tuning steps).

    ### Listing 11: an HSSM random variable inside a custom PyMC model
    """)
    return


@app.cell
def _(cav_data):
    import pymc as pm

    # Import pre-assembled PyMC random variable
    from hssm.likelihoods import DDM

    # Construct Custom PyMC model
    with pm.Model() as ddm_pymc:
        # Priors
        v = pm.Uniform("v", lower=-10.0, upper=10.0)
        a = pm.HalfNormal("a", sigma=2.0)
        z = pm.Uniform("z", lower=0.01, upper=0.99)
        t = pm.Uniform("t", lower=0.0, upper=0.6, initval=0.1)

        # Likelihood / Observed data
        ddm = DDM(
            "ddm", v=v, a=a, z=z, t=t, observed=cav_data[["rt", "response"]].values
        )

        # Sample
        ddm_pymc_trace = pm.sample()
    return ddm, ddm_pymc, ddm_pymc_trace


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Advanced: Construct model and exit the ecosystem

    HSSM can serve as a model-construction engine only. `compile_logp()` turns
    the model's log-posterior (priors plus likelihood, in the natural parameter
    space) into a plain Python function of a parameter dictionary, which any
    sampler can call. Here that sampler is `zeus` (Karamanis et al., 2021),
    which is not an HSSM dependency: install it with `pip install zeus-mcmc`.

    ### Listing 12: compile an HSSM model's log-posterior and sample it with zeus
    """)
    return


@app.cell
def _(hssm_model_simple):
    import numpy as np

    # Compile the log-posterior (priors plus likelihood) of the model
    logp_fun = hssm_model_simple.compile_logp()

    # Write a small wrapper as demanded by the downstream application
    def mylogp_ddm(theta: list[float]) -> float:
        """Wrap function for downstream use with zeus sampler"""
        v, a, z, t = theta
        return logp_fun({"v": v, "a": a, "z": z, "t": t})

    # Sample via zeus library (pip install zeus-mcmc)
    import zeus

    # Start 8 walkers within 0.2 of v=0.5, a=1.5, z=0.5, t=0.3
    starting_point = np.random.uniform(-0.2, 0.2, size=(8, 4)) + [0.5, 1.5, 0.5, 0.3]

    sampler = zeus.EnsembleSampler(8, 4, mylogp_ddm)
    sampler.run_mcmc(starting_point, 1000)
    return (sampler,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Check: zeus against NUTS

    zeus should target the same posterior that NUTS samples when HSSM fits
    `hssm_model_simple` itself (the argument-less `.sample()` of Listing 4).
    The table compares posterior means, after discarding the first half of the
    zeus chain as burn-in. The last column is the Listing 11 fit; that model
    has different priors and no 5% lapse component, so small differences there
    are expected.
    """)
    return


@app.cell
def _(hssm_model_simple):
    # Listing 4 (minimal workflow): fit the same model with NUTS
    idata_simple = hssm_model_simple.sample()
    return (idata_simple,)


@app.cell
def _(ddm_pymc_trace, idata_simple, pd, sampler):
    _params = ["v", "a", "z", "t"]
    _zeus_draws = sampler.get_chain(flat=True, discard=500)
    _nuts = idata_simple["posterior"]
    _pymc = ddm_pymc_trace["posterior"]

    posterior_means = pd.DataFrame(
        {
            "zeus mean (Listing 12)": _zeus_draws.mean(axis=0),
            "NUTS mean (same HSSM model)": [float(_nuts[_p].mean()) for _p in _params],
            "NUTS sd (same HSSM model)": [float(_nuts[_p].std()) for _p in _params],
            "NUTS mean (Listing 11 model)": [float(_pymc[_p].mean()) for _p in _params],
        },
        index=pd.Index(_params, name="parameter"),
    ).round(3)
    print(posterior_means.to_string())
    posterior_means
    return


if __name__ == "__main__":
    app.run()
