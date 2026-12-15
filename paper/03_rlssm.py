"""HSSM paper, section "RL-SSMs": simulate bandit data, build and fit an RLSSM.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168). Every
code cell headed "Listing N" is the paper's listing verbatim. One unprinted
cell simulates the example data (``data``) that Listing 6 fits; the other
cells only display results or draw and save the paper's Figure 5
(``rlssm_ppc.png``) into ``paper/figures/``. Figure 4 (``rlssm.png``) is a
schematic and is not produced by code.

Run from the repository root::

    python paper/03_rlssm.py        # run every cell
    marimo edit paper/03_rlssm.py   # explore interactively

The data simulation and the posterior predictive draws are seeded. Sampling
is not seeded, exactly as printed, so summary values differ from the paper in
the last digit between runs.
"""

# ruff: noqa: B018, D401, E501, PLR1711  (generated marimo notebook)
# ruff: noqa: I001  (Listing 6's imports keep the paper's order; hssm is first-party only here)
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
    import numpy as np
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.stats import gaussian_kde

    FIG_DIR = mo.notebook_dir() / "figures"
    FIG_DIR.mkdir(exist_ok=True)
    return FIG_DIR, Line2D, gaussian_kde, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Jointly modeling across- and within-trial decision dynamics: RL-SSMs

    RL-SSMs combine an across-trial learning process with a within-trial
    sequential sampling model. In the simplest version, the trial-wise values
    learned by reinforcement learning set the drift rate of the decision
    process, so the model describes the joint distribution of choices and
    response times on every trial. HSSM builds these models with the `RLSSM`
    class. Figure 4 of the paper (`graphics/rlssm.png`) is a schematic of this
    architecture.

    ## Example: a two-armed bandit with three reward contrasts

    On each trial a participant chooses one of two options, each giving a
    binary reward. Three conditions differ in how far apart the reward
    probabilities are: AB (0.90/0.10), CD (0.75/0.25) and EF (0.60/0.40). In
    each condition the agent keeps its own value estimates and updates them
    with the delta rule

    $$Q(a_i)_{t+1} = Q(a_i)_t + \alpha \cdot (r_t - Q(a_i)_t).$$

    The choice rule is the angle DDM, with a drift rate proportional to the
    value difference, $v_t = s \cdot (Q(a_1)_t - Q(a_2)_t)$, where $a_1$ is
    the option on the upper boundary (response 1) and $a_2$ the option on the
    lower boundary (response -1).

    ### Simulating the example data (not printed in the paper)

    The data are simulated with the `ssms.rl` preset `2AB_RW_Angle`
    (Rescorla-Wagner learner, angle decision process), the same model
    Listing 6 then fits. Each condition swaps in its own Bernoulli reward
    probabilities. In this preset the high-reward option is response -1,
    the lower boundary.

    The learner keeps one pair of Q-values per `participant_id` and resets
    them when a new `participant_id` starts. Each participant x condition
    block therefore gets its own `participant_id`, which gives every condition
    independent value estimates. The simulator generates no lapse trials, so
    Listing 6 fits the model without a lapse component (`p_outlier=None`).
    """)
    return


@app.cell
def _():
    import pandas as pd
    import ssms.rl

    # Simulate 20 participants x 50 trials in each reward-contrast condition.
    # As in the preset, response -1 (lower boundary) is the high-reward option.
    preset = ssms.rl.preset.get("2AB_RW_Angle")  # RW learner + angle DDM
    true_params = dict(rl_alpha=0.1, scaler=2.5, a=1.5, z=0.5, t=0.4, theta=0.35)
    conditions = {"AB": 0.9, "CD": 0.75, "EF": 0.6}  # P(reward), better option
    blocks = []
    for k, (condition, p) in enumerate(conditions.items()):
        preset.task_environment = ssms.rl.env.Bandit.bernoulli([p, 1 - p], [-1, 1])
        block = ssms.rl.Simulator(preset).simulate(
            true_params, n_trials=50, n_participants=20, random_state=k
        )
        block["participant_id"] += 20 * k  # fresh Q-values in every condition
        blocks.append(block.assign(condition=condition))
    data = pd.concat(blocks, ignore_index=True)
    return conditions, data, pd, true_params


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Listing 6: build the model

    The angle decision process is fit with HSSM's `angle` network. From HSSM
    0.6.0 this is the network trained on drift rates in (-6, 6), which
    recovers the boundary `a` and the collapse angle `theta` at this sample
    size; the network that earlier releases loaded under this name biased
    both upward. The assignment in the listing restates the preset's own
    decision process.
    """)
    return


@app.cell
def _(data):
    from hssm.rl import RLSSM, RLSSMConfig
    from ssms import rl

    # Build the RLSSM configuration, fitting the angle decision
    # process with the angle network
    ssms_model = rl.preset.get("2AB_RW_Angle")
    ssms_model.decision_process = "angle"
    rlssm_config = RLSSMConfig.from_ssms_model(ssms_model)

    # Initialize the RLSSM model with the data and configuration;
    # the simulated data have no lapses, so we fit without a lapse component
    model = RLSSM(data=data, model_config=rlssm_config, p_outlier=None)
    return model, rl, rlssm_config


@app.cell
def _(data, model):
    print(data)
    print()
    print(model)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Listing 7: fit with the `numpyro` backend and summarise the posterior

    The `.sample()` call runs NUTS with HSSM's default settings (four chains
    of 1000 draws after 1000 tuning steps).
    """)
    return


@app.cell
def _(model):
    import arviz as az

    trace = model.sample(sampler="numpyro")
    az.summary(trace, round_to=3)
    return az, trace


@app.cell
def _(FIG_DIR, az, trace):
    # Writes the paper's output block for Listing 7 next to the figures.
    (FIG_DIR / "listing7_output.txt").write_text(
        az.summary(trace, round_to=3).to_string() + "\n"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The values used to simulate the data next to the posterior means:
    """)
    return


@app.cell
def _(pd, trace, true_params):
    pd.DataFrame(
        {
            "true (simulation)": true_params,
            "posterior mean": {
                _p: round(float(trace.posterior[_p].mean()), 3) for _p in true_params
            },
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure 5: posterior predictive checks for the RLSSM

    HSSM has no native RLSSM posterior predictive plot, so this follows the
    HSSM RLSSM tutorials (`rlssm_basic`, `rlssm_advanced`): draw complete
    parameter sets from the posterior and re-simulate the data with the
    `ssms.rl` simulator in `mode="ppc"`. This mode replays each block's
    observed choices and feedback to update the Q-values, so the learning
    trajectory follows the observed history, and draws a fresh choice and
    response time on every trial.
    """)
    return


@app.cell
def _(data, np, pd, rl, rlssm_config, trace):
    N_PPC_DATASETS = 50
    _posterior = trace.posterior
    if hasattr(_posterior, "to_dataset"):
        _posterior = _posterior.to_dataset()  # DataTree node -> xarray Dataset
    _posterior = _posterior.stack(sample=("chain", "draw"))
    _draw_ids = np.random.default_rng(1).choice(
        _posterior.sizes["sample"], size=N_PPC_DATASETS, replace=False
    )
    _observed = data[["participant_id", "trial_id", "rt", "response", "feedback"]]

    _frames = []
    for _k, _draw in enumerate(_draw_ids):
        _theta = {
            _p: float(_posterior[_p].isel(sample=int(_draw)))
            for _p in rlssm_config.list_params
        }
        _sim = rl.Simulator(rl.preset.get("2AB_RW_Angle")).simulate(
            theta=_theta, mode="ppc", observed_data=_observed, random_state=100 + _k
        )
        _sim["ppc_dataset"] = _k
        _frames.append(_sim)
    ppc_data = pd.concat(_frames, ignore_index=True)
    ppc_data["condition"] = ppc_data["participant_id"].map(
        data.groupby("participant_id")["condition"].first()
    )
    print(f"posterior predictive data sets: {N_PPC_DATASETS} | rows: {len(ppc_data)}")
    return (ppc_data,)


@app.cell
def _(FIG_DIR, Line2D, conditions, data, gaussian_kde, np, plt, ppc_data):
    _colors = {"AB": "#4C72B0", "CD": "#DD8452", "EF": "#55A868"}
    _titles = {
        "AB": "AB (high contrast)",
        "CD": "CD (medium contrast)",
        "EF": "EF (low contrast)",
    }
    _bin_size = 5

    def _valid(df):
        """Drop simulator sentinel rows (non-finite or non-positive RTs)."""
        return df[np.isfinite(df["rt"]) & (df["rt"] > 0)]

    def _accuracy_curve(df, by=()):
        """P(choose the high-reward option, response -1) per bin of trials."""
        d = _valid(df).copy()
        d["chose_high"] = (d["response"] == -1).astype(float)
        d["trial_bin"] = (d["trial_id"] // _bin_size) * _bin_size + _bin_size / 2
        return d.groupby([*by, "trial_bin"])["chose_high"].mean()

    def _signed_rt(df):
        """RT signed by boundary: response -1 (lower, high-reward) negative."""
        d = _valid(df)
        return np.where(d["response"] == 1, d["rt"], -d["rt"]).astype(float)

    _limit = 1.1 * np.quantile(
        np.abs(np.concatenate([_signed_rt(data), _signed_rt(ppc_data)])), 0.999
    )
    _grid = np.linspace(-_limit, _limit, 800)
    _n_trials = int(data["trial_id"].max()) + 1

    with plt.style.context("seaborn-v0_8-whitegrid"):
        fig_ppc = plt.figure(figsize=(12, 6.6))
        _gs = fig_ppc.add_gridspec(2, 3, hspace=0.45, wspace=0.06)
        _ax_top = fig_ppc.add_subplot(_gs[0, :])
        _ax_bottom = [fig_ppc.add_subplot(_gs[1, 0])]
        _ax_bottom += [
            fig_ppc.add_subplot(_gs[1, _j], sharey=_ax_bottom[0]) for _j in (1, 2)
        ]

        # Top: binned choice accuracy, data vs posterior predictive.
        _lowest = 0.5
        for _label in conditions:
            _color = _colors[_label]
            _observed = _accuracy_curve(data[data["condition"] == _label])
            _predicted = _accuracy_curve(
                ppc_data[ppc_data["condition"] == _label], by=("ppc_dataset",)
            ).unstack("ppc_dataset")
            _ax_top.plot(
                _predicted.index, _predicted.values, color=_color, lw=0.8, alpha=0.15
            )
            _ax_top.plot(
                _predicted.index, _predicted.mean(axis=1), color=_color, lw=2.5, ls="--"
            )
            _ax_top.plot(
                _observed.index, _observed.values, color=_color, lw=2, marker="o"
            )
            _lowest = min(_lowest, float(np.nanmin(_predicted.values)))
        _ax_top.axhline(0.5, color="0.5", lw=0.8, ls=":")
        _ax_top.set_xlim(0, _n_trials)
        _ax_top.set_ylim(min(0.45, _lowest - 0.02), 1.0)
        _ax_top.set_xlabel("Trial within condition (bins of 5)", fontsize=12)
        _ax_top.set_ylabel("P(choose high-reward option)", fontsize=12)
        _ax_top.legend(
            handles=[
                Line2D([], [], color="0.4", lw=2, marker="o", label="data (simulated)"),
                Line2D(
                    [], [], color="0.4", lw=2.5, ls="--", label="posterior predictive"
                ),
                *[
                    Line2D([], [], color=_colors[_c], lw=2.5, label=_titles[_c])
                    for _c in conditions
                ],
            ],
            ncol=5,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),  # one row above the panel
            frameon=False,
        )

        # Bottom: signed RT densities per condition. The predictive density is
        # the mean of one KDE per predictive data set, so both curves are
        # smoothed at the same sample size.
        for _ax, _label in zip(_ax_bottom, conditions):
            _color = _colors[_label]
            _density_data = gaussian_kde(_signed_rt(data[data["condition"] == _label]))(
                _grid
            )
            _density_ppc = np.mean(
                [
                    gaussian_kde(_signed_rt(_d))(_grid)
                    for _, _d in ppc_data[ppc_data["condition"] == _label].groupby(
                        "ppc_dataset"
                    )
                ],
                axis=0,
            )
            _ax.plot(_grid, _density_data, color=_color, lw=1.6)
            _ax.plot(_grid, _density_ppc, color=_color, ls="--", lw=1.6)
            _ax.axvline(0, color="0.6", lw=0.8)
            _ax.set_title(_titles[_label], fontsize=12)
            _ax.set_xlim(-_limit, _limit)
            _ax.set_ylim(bottom=0)
        for _ax in _ax_bottom[1:]:
            _ax.tick_params(labelleft=False)
        _ax_bottom[0].set_ylabel("Density", fontsize=12)
        _ax_bottom[1].set_xlabel(
            "Signed RT (s); high-reward choices (lower boundary) negative",
            fontsize=12,
        )
        _ax_bottom[2].legend(
            handles=[
                Line2D([], [], color="0.4", lw=1.6, label="data (simulated)"),
                Line2D(
                    [], [], color="0.4", lw=1.6, ls="--", label="posterior predictive"
                ),
            ],
            loc="upper right",
            frameon=False,
        )

    # Saves the paper figure graphics/rlssm_ppc.png.
    fig_ppc.savefig(FIG_DIR / "rlssm_ppc.png", dpi=200, bbox_inches="tight")
    fig_ppc
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Top: probability of choosing the high-reward option in bins of five
    trials within each condition. Solid lines with markers are the simulated
    data set that was fit, dashed lines the mean over posterior predictive data
    sets, and thin lines the individual posterior predictive data sets. Bottom:
    signed response time densities per condition (Gaussian KDE; the dashed
    curve averages one KDE per posterior predictive data set, so both curves
    are smoothed at the same sample size). Choices of the high-reward option
    end at the lower boundary (response -1) and are plotted as negative RTs.
    """)
    return


if __name__ == "__main__":
    app.run()
