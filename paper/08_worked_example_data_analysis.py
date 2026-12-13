"""HSSM paper, "Worked examples" A: a model with a published network.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168). The
example carries one dataset through a complete analysis with HSSM: look at
the data, turn what we see into regressions on the model's parameters, fit,
check convergence, read out the parameters, check the fit against the data,
and compare models. It follows the HSSM tutorial "A complete scientific
workflow" (``docs/tutorials/scientific_workflow_hssm.ipynb``), modernized and
shortened.

The data keep the design of the paper's running example, ``cavanagh_theta``
(participants, trials, conditions and the theta power of every trial), with
responses simulated from a known hierarchical angle model by HSSM's
do-operator (``sample_do``). Every step can therefore be checked against the
truth: the read-out is a parameter recovery check, and the model comparison
is a model recovery check. Every code cell headed "Listing" is meant to be
printed in the paper; the listings share their variable names, so they read
as one program. The other cells display results or draw and save the figures
into ``paper/figures/``.

Run from the repository root::

    python paper/08_worked_example_data_analysis.py            # quick run, see below
    FULL_RUN=1 python paper/08_worked_example_data_analysis.py  # paper scale
    marimo edit paper/08_worked_example_data_analysis.py        # explore interactively

The default run fits every model with short chains (2 chains of 150 tuning
and 150 kept draws), enough to run every cell (CI). ``FULL_RUN=1`` runs four
chains of 1000 tuning and 1000 kept draws per model, the scale behind the
paper's numbers and figures. Wall times on a laptop CPU (Apple M5 Max,
chains in parallel), 2026-11-07 and 2026-11-08:

- default run: 4 min in total (DDM 0.5 min, each angle model 1.5 min);
- ``FULL_RUN=1``: 32 min in total (DDM 2.7 min, angle model 15 min, angle
  model without theta power 13 min).

The last cell prints the fit times of the current run.
"""

# ruff: noqa: B018, D401, E501, PLR1711  (generated marimo notebook)
import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import logging
    import os
    import time
    import warnings

    # numpyro runs chains in parallel only if JAX sees one CPU device per
    # chain; this has to be set before JAX starts.
    os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
    logging.getLogger("pytensor").setLevel(logging.ERROR)
    logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)
    # bambi deprecation noise that HSSM still triggers on every model build
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="`init=.* is ignored by `nuts_sampler")

    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    FULL_RUN = os.environ.get("FULL_RUN", "0") == "1"
    RANDOM_SEED = 20261107
    N_CHAINS = 4 if FULL_RUN else 2
    N_TUNE = 1000 if FULL_RUN else 150
    N_DRAWS = 1000 if FULL_RUN else 150
    N_PPC_DRAWS = 100 if FULL_RUN else 20

    FIG_DIR = mo.notebook_dir() / "figures"
    FIG_DIR.mkdir(exist_ok=True)
    TIMINGS = {}
    return (
        FIG_DIR,
        FULL_RUN,
        N_CHAINS,
        N_DRAWS,
        N_PPC_DRAWS,
        N_TUNE,
        RANDOM_SEED,
        TIMINGS,
        az,
        mo,
        np,
        pd,
        plt,
        time,
    )


@app.cell(hide_code=True)
def _(FULL_RUN, N_CHAINS, N_DRAWS, N_TUNE, mo):
    mo.md(rf"""
    # Worked example A: a model with a published network

    A complete analysis of one dataset with a model that HSSM ships with a
    trained network: look at the data, turn what we see into regressions on
    the model's parameters, fit, check convergence, read out the
    parameters, check the fit against the data, and compare models.

    The responses are **simulated** from a known model, on the design of
    the `cavanagh_theta` dataset. We use the known model only where a real
    analysis cannot: to check that the read-out recovers the parameters
    that generated the data, and that model comparison picks the model
    that generated them. With real data, every other step runs unchanged.

    Mode: **{"FULL_RUN (paper scale)" if FULL_RUN else "quick run (short chains, CI)"}**,
    {N_CHAINS} chains of {N_TUNE} tuning and {N_DRAWS} kept draws per model.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The data

    We start from the `cavanagh_theta` dataset (Box "The cavanagh_theta
    dataset"): 14 participants, 3988 trials of the test phase of a
    probabilistic selection task, in three conditions (`stim`: `WL`,
    `WW`, `LL`), and the frontal theta power recorded on every trial.
    The column `theta` shares its name with the angle model's parameter
    `theta`, the angle of the collapsing boundary, so we rename it.

    ### Listing: load the design
    """)
    return


@app.cell
def _():
    import hssm

    design = hssm.load_data("cavanagh_theta").rename(columns={"theta": "theta_power"})
    design
    return design, hssm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We keep this design (participants, trials, conditions, and the theta
    power of each trial) and replace the recorded responses with
    responses simulated from a known model. HSSM's do-operator,
    `sample_do`, fixes every parameter of a model to a chosen value and
    draws new responses from it. The generating model is an angle model in
    which drift depends on the condition and the boundary on theta power;
    every participant has their own value of each parameter. The analysis
    below does not use this model or its values, except to check its
    answers. With real data, skip this listing.

    Two details make the values in `truth` mean what they say. First,
    `center_predictors=False`: by default, Bambi centers the predictors,
    so the model's intercept would be the drift at the average of the
    condition codes rather than the drift in `LL`. (The fitted models
    report the uncentered intercept either way.) Second, we standardize
    each set of participant draws, so that the 14 participants' values
    have exactly the stated group mean and standard deviation.

    ### Listing: simulate responses with the do-operator
    """)
    return


@app.cell
def _(RANDOM_SEED, design, hssm, np):
    generator = hssm.HSSM(
        data=design,
        model="angle",
        include=[
            hssm.Param("v", formula="v ~ 1 + stim + (1 | participant_id)"),
            hssm.Param("a", formula="a ~ 1 + theta_power + (1 | participant_id)"),
        ],
        global_formula="y ~ 1 + (1 | participant_id)",
        noncentered=False,
        p_outlier=0,
        center_predictors=False,  # v_Intercept is the drift in LL
    )
    truth = {
        "v_Intercept": 0.3,  # drift in LL
        "v_stim": [0.4, -0.1],  # WL and WW, relative to LL
        "a_Intercept": 1.4,
        "a_theta_power": 0.1,  # more theta power, wider boundaries
        "z_Intercept": 0.5,
        "t_Intercept": 0.35,
        "theta_Intercept": 0.35,  # angle of the collapsing boundary
    }
    # Each participant's deviation from the group value, with mean 0 and SD sd
    rng = np.random.default_rng(RANDOM_SEED)
    n_participants = design["participant_id"].nunique()
    for name, sd in {"v": 0.3, "a": 0.15, "z": 0.05, "t": 0.05, "theta": 0.05}.items():
        draws = rng.normal(size=n_participants)
        truth[f"{name}_1|participant_id_sigma"] = sd
        truth[f"{name}_1|participant_id"] = sd * (draws - draws.mean()) / draws.std()

    simulated = generator.sample_do(params=truth, draws=1, random_seed=RANDOM_SEED)
    responses = hssm.utils.predictive_dt_to_dataframe(
        simulated, predictive_group="prior_predictive"
    )
    data = design.assign(
        rt=responses["rt"].to_numpy(), response=responses["response"].to_numpy()
    )
    data
    return data, generator, simulated, truth


@app.cell
def _(generator, truth):
    # Not a listing. The do-operator draws any parameter it is not given
    # from its prior; check that `truth` fixes all of them.
    assert set(truth) == {_rv.name for _rv in generator.pymc_model.free_RVs}
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Before modeling, we look at how choices and response times change
    with the condition and with theta power. `response` is 1 when the
    participant chose the option with the higher learned reward
    probability. For the table and the plots later on, we bin theta power
    into three equal-sized groups.

    ### Listing: choices and mean response time by condition and theta power
    """)
    return


@app.cell
def _(data, pd):
    data["theta_level"] = pd.qcut(
        data["theta_power"], 3, labels=["low", "medium", "high"]
    )
    pd.concat(
        {
            column: data.groupby(column, observed=True).agg(
                p_correct=("response", lambda r: (r == 1).mean()),
                mean_rt=("rt", "mean"),
            )
            for column in ["stim", "theta_level"]
        }
    ).round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two patterns stand out, and each suggests a parameter of a sequential
    sampling model:

    1. Choices are correct most often, and fastest, in `WL`, where
       a learned winner meets a learned loser; in `WW` and `LL` the two
       options are close in value. How well the options are told apart is
       the drift rate, `v`.
    2. With more theta power, responses are slower, and slightly more
       often correct. Slower but more careful responses
       suggest more caution, which is the boundary separation, `a`.

    We write these two hypotheses as regressions. Every participant also
    gets their own intercept for each parameter, through `global_formula`
    for the parameters without a regression.

    Two choices in the listing need a word. First, the parameterization
    of the participant terms (Box "Centered vs. non-centered"). With about
    285 trials per participant, each participant's intercepts are well
    informed by their own data, which favors the centered form
    (`noncentered=False`). Second, the prior on the drift intercept.
    We set Normal(0, 2) for all models. HSSM's default for this intercept
    depends on the model (in 0.6.0, Normal(2, 3) for the DDM and
    Normal(0, 3) for the angle model), and we compare the models below;
    with one prior for all of them, the comparison does not turn on it.

    ## 2. A first model: the hierarchical DDM

    ### Listing: regressions
    """)
    return


@app.cell
def _(hssm):
    # Setting up regression specification to
    # pass to HSSM.
    regressions = [
        hssm.Param(
            name="v",
            formula="v ~ 1 + stim + (1 | participant_id)",
            prior={"Intercept": hssm.Prior("Normal", mu=0.0, sigma=2.0)},
        ),
        hssm.Param(name="a", formula="a ~ 1 + theta_power + (1 | participant_id)"),
    ]
    return (regressions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `z`, `t` and, in the angle model, `theta` get an intercept per
    participant through `global_formula`. The data were simulated without
    lapses, so we switch off HSSM's default 5% lapse component
    (`p_outlier=0`).

    ### Listing: the DDM
    """)
    return


@app.cell
def _(data, hssm, regressions):
    ddm_model = hssm.HSSM(
        data=data,
        model="ddm",
        include=regressions,
        global_formula="y ~ 1 + (1 | participant_id)",
        noncentered=False,
        p_outlier=0,
    )
    ddm_model
    return (ddm_model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Listing: fit
    """)
    return


@app.cell
def _(N_CHAINS, N_DRAWS, N_TUNE, RANDOM_SEED, TIMINGS, ddm_model, time):
    _start = time.perf_counter()
    ddm_idata = ddm_model.sample(
        sampler="numpyro",
        chains=N_CHAINS,
        tune=N_TUNE,
        draws=N_DRAWS,
        random_seed=RANDOM_SEED,
    )
    TIMINGS["DDM fit (s)"] = round(time.perf_counter() - _start)
    return (ddm_idata,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Before reading out any parameter, we ask whether the model can
    reproduce the data at all. The quantile probability plot shows, for
    each condition, the proportion of each response (x-axis) against the
    0.1, 0.3, 0.5, 0.7 and 0.9 quantiles of its response times (y-axis):
    observed (crosses) and simulated from the posterior (ellipses).

    ### Listing: posterior predictive check of the DDM
    """)
    return


@app.cell
def _(N_PPC_DRAWS, ddm_model, hssm):
    ddm_model.sample_posterior_predictive(draws=N_PPC_DRAWS)
    hssm.plotting.plot_quantile_probability(
        ddm_model,
        cond="stim",
        predictive_style="ellipse",
        quantile_by=["participant_id"],
        q=[0.1, 0.3, 0.5, 0.7, 0.9],
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The DDM predicts too many slow responses: in every condition, its 0.9
    quantiles sit about 0.3 s above the observed ones, and its errors in
    `WL` come too early.
    The observed response time distributions have shorter tails than a
    process with fixed boundaries can produce. Boundaries that collapse
    over time cut off the slow tail, which suggests the angle model
    (Box "The angle DDM").

    ## 3. The angle model

    ### Listing: the same regressions in the angle model
    """)
    return


@app.cell
def _(
    N_CHAINS,
    N_DRAWS,
    N_TUNE,
    RANDOM_SEED,
    TIMINGS,
    data,
    hssm,
    regressions,
    time,
):
    _start = time.perf_counter()
    angle_model = hssm.HSSM(
        data=data,
        model="angle",
        include=regressions,
        global_formula="y ~ 1 + (1 | participant_id)",
        noncentered=False,
        p_outlier=0,
    )
    angle_idata = angle_model.sample(
        sampler="numpyro",
        chains=N_CHAINS,
        tune=N_TUNE,
        draws=N_DRAWS,
        random_seed=RANDOM_SEED,
    )
    TIMINGS["angle fit (s)"] = round(time.perf_counter() - _start)
    return angle_idata, angle_model


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A network's likelihood is only meaningful inside the parameter ranges
    it was trained on, which HSSM uses as the parameters' bounds. With real
    data we check that the posterior stays away from these bounds; here we
    can also check that the values that generated every trial lie inside
    them.
    """)
    return


@app.cell
def _(angle_model, pd, simulated):
    # Not a listing. The generating values of every trial, which the
    # do-operator returns with the responses, against the training range.
    _bounds = angle_model.model_config.bounds
    _trials = simulated["prior"]
    _range = pd.DataFrame(
        {
            "true min": {_p: float(_trials[_p].min()) for _p in _bounds},
            "true max": {_p: float(_trials[_p].max()) for _p in _bounds},
            "lower bound": {_p: _b[0] for _p, _b in _bounds.items()},
            "upper bound": {_p: _b[1] for _p, _b in _bounds.items()},
        }
    )
    assert (_range["true min"] > _range["lower bound"]).all()
    assert (_range["true max"] < _range["upper bound"]).all()
    _range.round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Did the sampler converge?

    We use three standard criteria (Vehtari et al. 2021): $\hat{R} \le
    1.01$ for every parameter, a bulk and tail effective sample size of at
    least 100 per chain (400 for four chains), and no divergent
    transitions.

    ### Listing: convergence
    """)
    return


@app.cell
def _(angle_idata, az, ddm_idata, pd):
    def diagnose(idata):
        summary = az.summary(idata)
        return {
            "max R-hat": summary["r_hat"].max(),
            "min bulk ESS": summary["ess_bulk"].min(),
            "min tail ESS": summary["ess_tail"].min(),
            "divergences": int(idata["sample_stats"]["diverging"].sum()),
        }

    pd.DataFrame({"DDM": diagnose(ddm_idata), "angle": diagnose(angle_idata)}).T
    return (diagnose,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Read-out: are the estimates right?

    With real data, we would now interpret the group-level coefficients.
    Here we can also compare them with `truth`, the values that generated
    the data: the group means and standard deviations, which the 14
    participants' values match exactly.
    """)
    return


@app.cell
def _(angle_idata, np, pd, truth):
    # Not a listing. The group-level part of `truth`, with one row per
    # coefficient, labelled as az.summary labels them ("v_stim[WL]").
    group_level = [_n for _n in truth if not _n.endswith("|participant_id")]
    _rows = {}
    for _name in group_level:
        _values = np.ravel(truth[_name])
        if _values.size == 1:
            _rows[_name] = _values[0]
        else:
            _dim = angle_idata["posterior"][_name].dims[-1]
            _levels = angle_idata["posterior"][_name][_dim].values
            _rows.update({f"{_name}[{_l}]": _v for _l, _v in zip(_levels, _values)})
    true_values = pd.Series(_rows)
    true_values
    return group_level, true_values


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Listing: read-out against the truth
    """)
    return


@app.cell
def _(angle_idata, az, group_level, true_values):
    recovery = az.summary(angle_idata, var_names=group_level)
    recovery.insert(0, "true", true_values)
    recovery["covered"] = recovery["true"].between(
        recovery["eti89_lb"], recovery["eti89_ub"]
    )
    recovery[["true", "mean", "sd", "eti89_lb", "eti89_ub", "covered"]]
    return (recovery,)


@app.cell
def _(FIG_DIR, mo, np, plt, recovery):
    # Figure: group-level estimates (89% intervals) and the truth.
    _sd_rows = [_r for _r in recovery.index if _r.endswith("_sigma")]
    _mean_rows = [_r for _r in recovery.index if _r not in _sd_rows]
    _fig, _axes = plt.subplots(
        1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    for _ax, _rows, _title in [
        (_axes[0], _mean_rows, "group mean"),
        (_axes[1], _sd_rows, "group SD"),
    ]:
        _r = recovery.loc[_rows]
        _y = np.arange(len(_r))[::-1]
        _ax.hlines(_y, _r["eti89_lb"], _r["eti89_ub"], color="0.4", lw=2)
        _ax.plot(
            _r["mean"], _y, "o", color="0.2", ms=5, label="posterior mean, 89% ETI"
        )
        _ax.plot(_r["true"], _y, "x", color="C3", ms=8, mew=2, label="truth")
        _ax.set_yticks(_y, _rows)
        _ax.set(title=_title)
    _axes[1].legend(loc="lower right", fontsize="small")
    _fig.tight_layout()
    _fig.savefig(
        FIG_DIR / "worked_example_a_recovery.png", dpi=300, bbox_inches="tight"
    )
    _n = int(recovery["covered"].sum())
    mo.vstack(
        [
            mo.md(
                f"**{_n} of {len(recovery)}** true values inside their 89% intervals."
            ),
            _fig,
        ]
    )
    return


@app.cell
def _(FIG_DIR, angle_idata, plt, truth):
    # Figure: each participant's estimate against the value that generated
    # their data (posterior mean and 89% interval of intercept + deviation).
    _post = angle_idata["posterior"]
    _fig, _axes = plt.subplots(1, 5, figsize=(14, 3.2))
    for _ax, _p in zip(_axes, ["v", "a", "z", "t", "theta"]):
        # Participants are in the same order in the generator and the fit.
        _true = truth[f"{_p}_Intercept"] + truth[f"{_p}_1|participant_id"]
        _draws = (_post[f"{_p}_Intercept"] + _post[f"{_p}_1|participant_id"]).stack(
            sample=("chain", "draw")
        )
        _est = _draws.mean("sample").values
        _lo, _hi = _draws.quantile([0.055, 0.945], dim="sample").values
        _lim = [min(_true.min(), _lo.min()), max(_true.max(), _hi.max())]
        _ax.plot(_lim, _lim, color="0.8", lw=1, zorder=0)
        _ax.errorbar(
            _true,
            _est,
            yerr=[_est - _lo, _hi - _est],
            fmt="o",
            ms=3,
            color="C0",
            ecolor="0.6",
            lw=1,
        )
        _ax.set(title=f"{_p} (participant intercept)", xlabel="true")
    _axes[0].set_ylabel("estimate")
    _fig.tight_layout()
    _fig.savefig(
        FIG_DIR / "worked_example_a_participants.png", dpi=300, bbox_inches="tight"
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Does the angle model reproduce the data?

    The same check as for the DDM. The response time distributions by
    theta power follow in the figure after it.

    ### Listing: posterior predictive check of the angle model
    """)
    return


@app.cell
def _(N_PPC_DRAWS, angle_model, hssm):
    angle_model.sample_posterior_predictive(draws=N_PPC_DRAWS)
    hssm.plotting.plot_quantile_probability(
        angle_model,
        cond="stim",
        predictive_style="ellipse",
        quantile_by=["participant_id"],
        q=[0.1, 0.3, 0.5, 0.7, 0.9],
    )
    return


@app.cell
def _(FIG_DIR, angle_model, ddm_model, hssm, np, plt):
    # Figure: QP plots by condition, DDM (left) and angle model (right), on
    # common axes. (By theta power, the three groups sit at nearly the same
    # proportions and their ellipses overlap; the next figure shows them.)
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for _ax, (_model, _label) in zip(
        _axes, [(ddm_model, "DDM"), (angle_model, "angle")]
    ):
        _ax.set_xlim(0.0, 1.0)
        hssm.plotting.plot_quantile_probability(
            _model,
            cond="stim",
            predictive_style="ellipse",
            quantile_by=["participant_id"],
            q=[0.1, 0.3, 0.5, 0.7, 0.9],
            title=_label,
            # Without seaborn's white marker outline, the short step of each
            # quantile line between LL and WW stays visible.
            data_kwargs={"markeredgewidth": 0},
            ax=_ax,
        )
    _top = 1.05 * max(_ax.dataLim.y1 for _ax in _axes)
    _axes[0].set_ylim(0.0, _top)
    # The condition labels on the top axes sit at the observed proportions,
    # which are close for LL and WW (0.40/0.41, 0.59/0.60); lift the second
    # label of each close pair by one row so they do not overlap.
    for _twin in set(_fig.axes) - set(_axes):
        _gaps = np.diff(_twin.get_xticks())
        for _tick, _gap in zip(_twin.xaxis.get_major_ticks()[1:], _gaps):
            if _gap < 0.03:
                _tick.set_pad(13)
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "worked_example_a_qp.png", dpi=300, bbox_inches="tight")
    _fig
    return


@app.cell
def _(FIG_DIR, angle_model, hssm, plt):
    # Figure: response time distributions, observed and posterior predictive,
    # by condition (rows) and theta power (columns).
    _grid = hssm.plotting.plot_predictive(angle_model, row="stim", col="theta_level")
    _grid.set_titles("stim = {row_name} | theta power {col_name}")
    _grid.figure.savefig(
        FIG_DIR / "worked_example_a_ppc.png", dpi=300, bbox_inches="tight"
    )
    plt.close(_grid.figure)
    _grid.figure
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Model comparison

    Does theta power change the boundary? Besides the posterior of its
    coefficient, we can ask whether the model with this regression
    predicts the data better than the same model without it. We fit the
    angle model without the regression of `a` on theta power and compare
    the three models by their expected log predictive density, estimated
    with Pareto-smoothed leave-one-out cross-validation (LOO). Since the
    data come from the angle model with both regressions, the comparison
    should rank it first.

    ### Listing: the angle model without theta power
    """)
    return


@app.cell
def _(
    N_CHAINS,
    N_DRAWS,
    N_TUNE,
    RANDOM_SEED,
    TIMINGS,
    data,
    diagnose,
    hssm,
    regressions,
    time,
):
    _start = time.perf_counter()
    no_theta_model = hssm.HSSM(
        data=data,
        model="angle",
        include=regressions[:1],  # v only; a gets the global formula
        global_formula="y ~ 1 + (1 | participant_id)",
        noncentered=False,
        p_outlier=0,
    )
    no_theta_idata = no_theta_model.sample(
        sampler="numpyro",
        chains=N_CHAINS,
        tune=N_TUNE,
        draws=N_DRAWS,
        random_seed=RANDOM_SEED,
    )
    TIMINGS["angle without theta power fit (s)"] = round(time.perf_counter() - _start)
    diagnose(no_theta_idata)
    return (no_theta_idata,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Listing: model comparison
    """)
    return


@app.cell
def _(angle_idata, az, ddm_idata, no_theta_idata):
    comparison = az.compare(
        {
            "angle": angle_idata,
            "angle without theta power": no_theta_idata,
            "DDM": ddm_idata,
        }
    )
    comparison
    return (comparison,)


@app.cell
def _(FIG_DIR, az, comparison, plt):
    az.plot_compare(comparison)
    _fig = plt.gcf()
    _fig.savefig(FIG_DIR / "worked_example_a_compare.png", dpi=300, bbox_inches="tight")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What this example shows

    The analysis ran from the data to a checked model with the same calls
    a real dataset needs. Each step had an explicit check: the predictive
    check sent us from the DDM to the angle model, the convergence criteria
    told us whether the sampler had done its job, and model comparison
    told us that theta power earns its place in the boundary. Because the
    responses were simulated with the do-operator, we could also check the
    answers themselves: the estimates recover the values that generated
    the data, and model comparison ranks the generating model first.

    One dataset is one test. That the published `angle` network
    recovers its parameters across its training range is shown separately,
    in the section "Computational performance".
    """)
    return


@app.cell
def _(
    FIG_DIR,
    TIMINGS,
    angle_idata,
    comparison,
    ddm_idata,
    diagnose,
    no_theta_idata,
    pd,
    recovery,
):
    # Not a listing: everything the text quotes, in one file.
    _diagnostics = pd.DataFrame(
        {
            "DDM": diagnose(ddm_idata),
            "angle": diagnose(angle_idata),
            "angle without theta power": diagnose(no_theta_idata),
        }
    ).T
    (FIG_DIR / "worked_example_a_results.txt").write_text(
        f"convergence\n{_diagnostics.to_string()}\n\n"
        f"recovery\n{recovery.to_string()}\n\n"
        f"comparison\n{comparison.to_string()}\n\n{TIMINGS}\n"
    )
    {"timings": TIMINGS}
    return


if __name__ == "__main__":
    app.run()
