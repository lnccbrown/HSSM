"""HSSM paper, "Worked examples" B: using the ecosystem for a custom model.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168). The
example takes one new model through the whole ecosystem: define and register
it in ssm-simulators, simulate it, generate training data, train a likelihood
approximation network (LAN) with LANfactory, export it to ONNX, fit it with
HSSM and check that the fit recovers the parameters that generated the data.
Every code cell headed "Listing" is printed in the paper; the listings share
their variable names, so they read as one program. The other cells display
results or draw and save the figures into ``paper/figures/``. The figures
come from the ecosystem's own plots: LANfactory's ``kde_vs_lan_likelihoods``
for the network, ArviZ's ``plot_dist`` for the posterior and HSSM's
``plot_predictive`` for the predictive check. The fit and the trained network
are kept next to the figures, so a figure can be redrawn without training.

The model is the DDM with a drift that fades over time,
``v * exp(-decay_rate * t)``: one parameter more than the DDM, the DDM at
``decay_rate = 0``, and without a closed-form likelihood.

Run from the repository root::

    python paper/09_worked_example_custom_model.py            # toy scale, about 6 minutes
    FULL_RUN=1 python paper/09_worked_example_custom_model.py  # paper scale, see below
    marimo edit paper/09_worked_example_custom_model.py        # explore interactively

The default run trains on notebook 07's toy scale, enough to show the path
and fast enough for CI. ``FULL_RUN=1`` generates twenty times more parameter
sets with ten times more simulations each and trains three times as many
epochs; on an 18-core laptop CPU it takes about two hours, most of it
simulation. Either way the network is a demonstration network: a network
meant for research use is trained on more data.

ssm-simulators simulates in worker processes started with ``spawn``, which
re-import the calling script. Run as a script, this file is safe: marimo's
cells only run under its own ``if __name__ == "__main__":`` guard. The same
listings pasted into a plain Python script need that guard around everything
below the imports. Every file the listings write goes to a temporary folder,
removed at exit. Training data and network training are not seeded, so
results differ slightly between runs.
"""

# ruff: noqa: B018, D401, E501, PLR1711  (generated marimo notebook)
import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import logging
    import os
    import tempfile
    import time
    import warnings
    from pathlib import Path

    logging.getLogger("pytensor").setLevel(logging.ERROR)
    logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)
    # bambi deprecation noise that HSSM still triggers on every model build
    warnings.filterwarnings("ignore", category=FutureWarning)

    import arviz as az
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    FULL_RUN = os.environ.get("FULL_RUN", "0") == "1"
    RANDOM_SEED = 20261108

    # Training scale. Default: notebook 07's toy scale (CI). FULL_RUN: the
    # scale behind the paper's figures, on a laptop CPU.
    SCALE = (
        {"N_FILES": 100, "N_PARAMETER_SETS": 2000, "N_SIMULATIONS": 20_000,
         "N_SAMPLES_PER_PARAM": 500, "N_EPOCHS": 30, "BATCH_SIZE": 5000,
         "N_TRIALS": 500, "N_DRAWS": 2000, "N_CHAINS": 4}
        if FULL_RUN
        else {"N_FILES": 10, "N_PARAMETER_SETS": 1000, "N_SIMULATIONS": 2000,
              "N_SAMPLES_PER_PARAM": 200, "N_EPOCHS": 10, "BATCH_SIZE": 1000,
              "N_TRIALS": 500, "N_DRAWS": 500, "N_CHAINS": 2}
    )  # fmt: skip
    N_FILES = SCALE["N_FILES"]
    N_PARAMETER_SETS = SCALE["N_PARAMETER_SETS"]
    N_SIMULATIONS = SCALE["N_SIMULATIONS"]
    N_SAMPLES_PER_PARAM = SCALE["N_SAMPLES_PER_PARAM"]
    N_EPOCHS = SCALE["N_EPOCHS"]
    BATCH_SIZE = SCALE["BATCH_SIZE"]
    N_TRIALS = SCALE["N_TRIALS"]
    N_DRAWS = SCALE["N_DRAWS"]
    N_CHAINS = SCALE["N_CHAINS"]

    FIG_DIR = mo.notebook_dir() / "figures"
    FIG_DIR.mkdir(exist_ok=True)
    # The listings use relative paths (data/, networks/). Work in a scratch
    # folder so they stay out of the repository; this cell runs first.
    WORK_TMP = tempfile.TemporaryDirectory(prefix="hssm_paper_09_")
    os.chdir(WORK_TMP.name)
    TIMINGS = {}
    return (
        BATCH_SIZE,
        FIG_DIR,
        FULL_RUN,
        N_CHAINS,
        N_DRAWS,
        N_EPOCHS,
        N_FILES,
        N_PARAMETER_SETS,
        N_SAMPLES_PER_PARAM,
        N_SIMULATIONS,
        N_TRIALS,
        Path,
        RANDOM_SEED,
        SCALE,
        TIMINGS,
        WORK_TMP,
        az,
        mo,
        np,
        pd,
        plt,
        time,
    )


@app.cell(hide_code=True)
def _(FULL_RUN, SCALE, mo):
    mo.md(rf"""
    # Worked example B: using the ecosystem for a custom model

    You have a model that ssm-simulators can simulate but for which no
    likelihood can be written down, and `franklab/HSSM` has no network for
    it. This notebook walks through the whole path, from the model's
    definition to a checked HSSM fit:

    1. define and register the model in ssm-simulators;
    2. simulate it;
    3. generate LAN training data for it;
    4. train a LAN with LANfactory and export it to ONNX;
    5. build an HSSM model from the ONNX file;
    6. fit simulated data with known parameters and check recovery and
       posterior predictions.

    The network trained here is a demonstration network: small enough to
    train on a laptop, on far less data than the networks on
    `franklab/HSSM`. The example shows the route and the checks; a network
    meant for research use is trained on more data, usually on a cluster
    with LANfactory's command-line tools.

    Run mode: **{"FULL_RUN (paper scale)" if FULL_RUN else "default (toy scale)"}**,
    `{SCALE}`.

    ## 1. Define and register the model

    The model is the DDM with a drift that fades over time,
    $v(t) = v\,e^{{-k t}}$ with $k$ = `decay_rate`: evidence arrives at rate
    $v$ at first and dries up later, so slow responses are close to chance.
    At `decay_rate = 0` it is the DDM. A drift is a plain Python function of
    time and its parameters; registering it under a name makes it available
    to model configurations. The configuration starts from the DDM's, and
    `param_bounds` sets the range in which the network will be trained, and
    therefore the range in which HSSM may later use it.

    ### Listing: define and register the model
    """)
    return


@app.cell
def _(np):
    from ssms.config import ModelConfigBuilder, register_drift, register_model_config

    # User defined custom drift function
    def decaying_drift(t, v, decay_rate):
        return v * np.exp(-decay_rate * t)

    # Register the drift function so it can be used by name
    register_drift("decaying_drift", decaying_drift, params=["v", "decay_rate"])

    # Register a corresponding full model
    ddm_decay_config = ModelConfigBuilder.from_model(
        "ddm",
        name="ddm_decay",
        params=["v", "a", "z", "t", "decay_rate"],
        param_bounds=[[-2.5, 0.5, 0.3, 0.1, 0.0], [2.5, 2.0, 0.7, 0.8, 2.0]],
    )
    ddm_decay_config = ModelConfigBuilder.add_drift(ddm_decay_config, "decaying_drift")
    register_model_config("ddm_decay", ddm_decay_config)
    return ModelConfigBuilder, ddm_decay_config, decaying_drift


@app.cell
def _(ModelConfigBuilder, ddm_decay_config):
    {
        "valid": ModelConfigBuilder.validate_config(ddm_decay_config),
        "params": ddm_decay_config["params"],
        "drift": ddm_decay_config["drift_name"],
        "simulator": ddm_decay_config["simulator"].__name__,
        "param_bounds_dict": ddm_decay_config["param_bounds_dict"],
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Simulate the model

    `Simulator` now finds `ddm_decay` by name. We simulate it with a constant
    drift (`decay_rate = 0`, the DDM) and with a drift that halves every
    0.35 seconds (`decay_rate = 2`).

    ### Listing: simulate two decay rates
    """)
    return


@app.cell
def _(RANDOM_SEED):
    from ssms import Simulator

    sim_out = {
        decay_rate: Simulator("ddm_decay").simulate(
            theta={"v": 1.0, "a": 1.2, "z": 0.5, "t": 0.3, "decay_rate": decay_rate},
            n_samples=5000,
            random_state=RANDOM_SEED,
        )
        for decay_rate in (0.0, 2.0)
    }
    return (sim_out,)


@app.cell
def _(np, sim_out):
    {
        f"decay_rate = {_k:g}": {
            "mean rt (s)": round(float(np.mean(_out["rts"])), 3),
            "P(upper)": round(float(np.mean(_out["choices"] == 1)), 3),
        }
        for _k, _out in sim_out.items()
    }
    return


@app.cell(hide_code=True)
def _(TIMINGS, mo, time):
    TIMINGS["_start"] = time.perf_counter()  # stopwatch for the next listing
    mo.md(r"""
    The fading drift makes responses slower and less accurate: once the
    drift has dried up, the process wanders until it reaches a boundary by
    chance.

    ## 3. Generate training data

    The training data pipeline of ssm-simulators (the ssm-simulators
    section, Listing 14) takes the registered name. Each parameter set is
    simulated `N_SIMULATIONS` times; a kernel density estimate (KDE) of those
    simulations labels `N_SAMPLES_PER_PARAM` (rt, choice) points with their
    log-likelihood. Each call writes one file of `N_PARAMETER_SETS`
    parameter sets, drawn uniformly from `param_bounds`; repeated calls draw
    new sets. `displace_t` builds each KDE on decision times, the response
    times minus the non-decision time `t`. Response times start abruptly at
    `t`, and a KDE of the raw times smooths that edge, which biases the
    labels, by an amount that depends on the parameters.

    ### Listing: training data for `ddm_decay`
    """)
    return


@app.cell
def _(N_FILES, N_PARAMETER_SETS, N_SAMPLES_PER_PARAM, N_SIMULATIONS):
    from ssms.config.generator_config.data_generator_config import get_lan_kde_config
    from ssms.dataset_generators.lan_mlp import TrainingDataGenerator

    datagen_config = get_lan_kde_config(model="ddm_decay")
    datagen_config["pipeline"]["n_parameter_sets"] = N_PARAMETER_SETS
    datagen_config["simulator"]["n_samples"] = N_SIMULATIONS
    datagen_config["training"]["n_samples_per_param"] = N_SAMPLES_PER_PARAM
    datagen_config["estimator"]["displace_t"] = True
    datagen_config["output"]["folder"] = "data/ddm_decay"

    my_dataset_generator = TrainingDataGenerator(config=datagen_config)
    for _ in range(N_FILES):
        my_dataset_generator.generate_data_training(save=True)
    return (datagen_config,)


@app.cell
def _(Path, TIMINGS, datagen_config, np, time):
    import pickle

    TIMINGS["training data (s)"] = round(time.perf_counter() - TIMINGS.pop("_start"))

    _files = sorted(Path(datagen_config["output"]["folder"]).glob("*.pickle"))
    with _files[0].open("rb") as _f:
        _first = pickle.load(_f)
    {
        "files": len(_files),
        "parameter sets": len(_files) * _first["theta"].shape[0],
        "training rows": len(_files) * _first["lan_data"].shape[0],
        "lan_data columns": _first["model_config"]["params"] + ["rt", "choice"],
        "label range": np.round(
            [_first["lan_labels"].min(), _first["lan_labels"].max()], 2
        ).tolist(),
        "seconds": TIMINGS["training data (s)"],
    }
    return


@app.cell(hide_code=True)
def _(TIMINGS, mo, time):
    TIMINGS["_start"] = time.perf_counter()  # stopwatch for the next listing
    mo.md(r"""
    ## 4. Train the network and export it to ONNX

    LANfactory's Python API does what the `torchtrain` and `transform-onnx`
    commands of the LANfactory section do: it splits the files into
    training and validation sets, builds a small feedforward network, and
    trains it to predict the KDE log-likelihoods. LANfactory's default LAN
    has two hidden layers of 100 `tanh` units; we add a third, without
    which the networks of this example were visibly less accurate. Next to
    the trained weights, the trainer writes the network as an ONNX file,
    the format HSSM reads.

    ### Listing: train and export
    """)
    return


@app.cell
def _(BATCH_SIZE, N_EPOCHS, Path, datagen_config):
    import lanfactory

    train_dl, valid_dl, input_dim = lanfactory.trainers.make_train_valid_dataloaders(
        file_ids=sorted(Path(datagen_config["output"]["folder"]).glob("*.pickle")),
        batch_size=BATCH_SIZE,
    )
    network_config = lanfactory.config.network_configs.network_config_mlp | {
        "layer_sizes": [100, 100, 100, 1],
        "activations": ["tanh", "tanh", "tanh", "linear"],
    }
    trainer = lanfactory.trainers.ModelTrainerTorchMLP(
        model=lanfactory.trainers.TorchMLPFactory(
            network_config=network_config, input_dim=input_dim
        ),
        train_config=lanfactory.config.network_configs.train_config_mlp
        | {"n_epochs": N_EPOCHS},
        train_dl=train_dl,
        valid_dl=valid_dl,
    )
    trainer.train_and_evaluate(output_folder="networks", output_file_id="ddm_decay")
    onnx_path = Path("networks/ddm_decay_lan_runid_model.onnx")
    return input_dim, network_config, onnx_path


@app.cell
def _(Path, TIMINGS, input_dim, onnx_path, pd, time):
    import onnx
    from lanfactory.onnx.contract import assert_single_trial_contract

    TIMINGS["network training (s)"] = round(time.perf_counter() - TIMINGS.pop("_start"))

    # HSSM's contract for ONNX likelihoods: one trial in, concrete input shape.
    assert_single_trial_contract(str(onnx_path))
    _graph = onnx.load(onnx_path).graph
    _history = pd.read_csv(
        next(Path("networks").glob("ddm_decay_lan_*_training_history.csv"))
    )
    {
        "network folder": sorted(_p.name for _p in Path("networks").iterdir()),
        "ONNX input shape": [
            _d.dim_value for _d in _graph.input[0].type.tensor_type.shape.dim
        ],
        "input_dim (5 parameters, rt, choice)": input_dim,
        "validation loss, first and last epoch": _history["val_loss"]
        .iloc[[0, -1]]
        .round(4)
        .tolist(),
        "seconds": TIMINGS["network training (s)"],
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Before fitting anything, look at what the network learned. Without an
    exact likelihood the reference is the simulator itself. LANfactory's
    `kde_vs_lan_likelihoods` draws the network's likelihood ("MLP") over
    kernel density estimates of repeated simulations ("KDE"), here for the
    two parameter sets of Section 2: `decay_rate = 0` on the left,
    `decay_rate = 2` on the right.
    """)
    return


@app.cell
def _(FIG_DIR, input_dim, mo, network_config, pd, plt):
    from lanfactory.network_inspectors import (
        PlotConfig,
        get_torch_mlp,
        kde_vs_lan_likelihoods,
    )

    # Figure: LANfactory's check of a network against simulations, saved as
    # graphics/worked_example_b_model.png. The panel titles, the file name
    # and the resolution are options of PlotConfig from LANfactory 0.11.0.
    _figure = kde_vs_lan_likelihoods(
        parameter_df=pd.DataFrame(
            [
                {"v": 1.0, "a": 1.2, "z": 0.5, "t": 0.3, "decay_rate": _k}
                for _k in (0.0, 2.0)
            ]
        ),
        model="ddm_decay",
        torch_mlp_predict=get_torch_mlp(
            "networks/ddm_decay_lan_runid_train_state_dict.pt",
            network_config,
            input_dim,
        ),
        n_samples=5000,
        n_reps=10,
        plot=PlotConfig(
            cols=2,
            figsize=(14, 6),
            layout="constrained",
            title=None,
            panel_titles=["decay_rate = 0 (the DDM)", "decay_rate = 2"],
            save=True,
            show=False,
            save_dir=str(FIG_DIR),
            filename="worked_example_b_model.png",
            dpi=300,
        ),
    )
    plt.close(_figure)
    mo.image(src=str(FIG_DIR / "worked_example_b_model.png"))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Build an HSSM model from the ONNX file

    We simulate a data set with known parameters and build the HSSM model.
    The decay rate is the parameter the data constrain least: within one
    condition, a strong drift that fades fast and a weaker drift that fades
    slowly predict similar data. The design therefore has two instructions,
    accuracy (a wide boundary) and speed (a narrow one), that share
    everything else, the drift and its decay rate included: fast responses
    show the drift before it has faded, slow ones after. The model gives
    `a` one value per instruction, `a ~ 0 + instruction`.

    Because `ddm_decay` is registered in ssm-simulators, HSSM reads the
    parameter names, their bounds (the training ranges, outside of which
    the network's output means nothing) and the response values from the
    registered configuration, and its predictive sampling simulates from
    the model by name. The ONNX file is the likelihood;
    `loglik_kind="approx_differentiable"` tells HSSM that it has gradients.
    Without priors, HSSM puts a uniform prior on each parameter over its
    bounds; a regression coefficient instead gets a narrow normal prior
    around 0, so we give the two boundaries the uniform prior over `a`'s
    bounds.
    `p_outlier=0` turns off the lapse component that HSSM adds by default,
    because the simulated data have no lapses.

    ### Listing: data and HSSM model
    """)
    return


@app.cell
def _(N_TRIALS, RANDOM_SEED, np, onnx_path):
    import hssm

    true_a = {"accuracy": 1.6, "speed": 0.8}
    true_theta = {"v": 1.5, "z": 0.5, "t": 0.3, "decay_rate": 1.0}
    obs_data = hssm.simulate_data(
        model="ddm_decay",
        theta=true_theta | {"a": np.repeat(list(true_a.values()), N_TRIALS)},
        size=1,
        random_state=RANDOM_SEED,
    ).assign(instruction=np.repeat(list(true_a), N_TRIALS))
    ddm_decay_model = hssm.HSSM(
        data=obs_data,
        model="ddm_decay",
        loglik=onnx_path,
        loglik_kind="approx_differentiable",
        include=[
            hssm.Param(
                "a",
                formula="a ~ 0 + instruction",
                prior={"instruction": hssm.Prior("Uniform", lower=0.5, upper=2.0)},
            )
        ],
        p_outlier=0,
    )
    return ddm_decay_model, hssm, true_a, true_theta


@app.cell
def _(ddm_decay_model):
    ddm_decay_model
    return


@app.cell(hide_code=True)
def _(TIMINGS, mo, time):
    TIMINGS["_start"] = time.perf_counter()  # stopwatch for the next listing
    mo.md(r"""
    ## 6. Fit and check

    Recovery is the acceptance test of the whole chain. The sampler has to
    converge (no divergent transitions, $\hat{R} \le 1.01$, enough
    effective draws), and the posterior has to sit on the values that
    generated the data. A network that is inaccurate somewhere in its
    training range shows up here as a posterior that misses the truth or
    is too narrow. The posterior predictive check closes the loop: HSSM
    simulates new data sets from posterior draws with the `ddm_decay`
    simulator and draws them over the observed response times.

    ### Listing: fit and check
    """)
    return


@app.cell
def _(N_CHAINS, N_DRAWS, RANDOM_SEED, az, ddm_decay_model, hssm, true_a, true_theta):
    idata = ddm_decay_model.sample(
        draws=N_DRAWS, tune=N_DRAWS, chains=N_CHAINS, random_seed=RANDOM_SEED
    )
    recovery = az.summary(idata, var_names=["a_instruction", *true_theta])
    recovery.insert(0, "true", [*true_a.values(), *true_theta.values()])
    recovery["covered"] = recovery["true"].between(
        recovery["eti89_lb"], recovery["eti89_ub"]
    )
    n_divergent = int(idata["sample_stats"]["diverging"].sum())
    hssm.plotting.plot_predictive(
        ddm_decay_model, col="instruction", x_range=(-6, 6), title=None
    )
    return idata, n_divergent, recovery


@app.cell
def _(
    FIG_DIR,
    TIMINGS,
    ddm_decay_model,
    hssm,
    idata,
    mo,
    n_divergent,
    plt,
    recovery,
    time,
):
    import shutil as _shutil

    TIMINGS["sampling and check (s)"] = round(
        time.perf_counter() - TIMINGS.pop("_start")
    )
    # Keep the fit and the network next to the figures: the work folder is
    # removed at exit, and without them a figure cannot be redrawn without
    # training a new network.
    idata.to_netcdf(FIG_DIR / "worked_example_b_idata.nc")
    _shutil.copytree(
        "networks", FIG_DIR / "worked_example_b_network", dirs_exist_ok=True
    )
    # Saves the listing's plot. The listing's call stored its posterior
    # predictive draws in the model's traces; this call reuses them.
    _ax = hssm.plotting.plot_predictive(
        ddm_decay_model, col="instruction", x_range=(-6, 6), title=None
    )
    getattr(_ax, "figure", plt.gcf()).savefig(
        FIG_DIR / "worked_example_b_ppc.png", dpi=300, bbox_inches="tight"
    )
    plt.close("all")
    _converged = n_divergent == 0 and recovery["r_hat"].max() <= 1.01
    (FIG_DIR / "worked_example_b_recovery.txt").write_text(
        recovery.to_string() + f"\n\ndivergent transitions: {n_divergent}\n{TIMINGS}\n"
    )
    mo.vstack(
        [
            mo.md(
                f"**{'Converged' if _converged else 'Not converged'}**: "
                f"{n_divergent} divergent transitions, max $\\hat{{R}}$ "
                f"{recovery['r_hat'].max():.3f}, min bulk ESS "
                f"{recovery['ess_bulk'].min():.0f}. "
                f"**{int(recovery['covered'].sum())} of {len(recovery)}** true "
                f"values inside their 89% equal-tailed intervals."
            ),
            recovery,
            {"timings": TIMINGS},
        ]
    )
    return


@app.cell
def _(FIG_DIR, az, idata, true_a, true_theta):
    import xarray as xr

    # Figure: ArviZ's posterior plot (density, mean and 89% interval) for the
    # rows of the recovery table, with the generating values as dashed lines.
    # Only ArviZ's own options are used: one row of panels, a filled density,
    # and "a" in place of "a_instruction" in the panel titles.
    _truth = xr.Dataset(
        {"a_instruction": ("a_instruction_dim", list(true_a.values())), **true_theta},
        coords={"a_instruction_dim": list(true_a)},
    )
    _pc = az.plot_dist(
        idata,
        var_names=["a_instruction", *true_theta],
        col_wrap=6,
        figure_kwargs={"figsize": (14, 3.2)},
        labeller=az.labels.MapLabeller(var_name_map={"a_instruction": "a"}),
        visuals={"face": {"alpha": 0.25}},
    )
    az.add_lines(_pc, _truth, visuals={"ref_line": {"color": "C3"}})
    _pc.savefig(
        FIG_DIR / "worked_example_b_posterior.png", dpi=300, bbox_inches="tight"
    )
    _pc.get_viz("figure")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What this example shows, and where to be careful

    The chain works end to end for a model the ecosystem has never seen:
    the name `ddm_decay` and one configuration carry the model from the
    simulator to the training data, from the training data to the network,
    and from the network's training range to HSSM's bounds and predictive
    sampling.

    A model defined ad hoc has had none of the testing behind the networks
    on `franklab/HSSM`, so its network has to be checked before it is
    trusted. Three choices mattered here. Each was found through a failed
    recovery; the training loss and the predictive check looked fine
    throughout.

    - **The design.** With two drift levels, the decay rate traded off
      against the drift. Two boundary settings separate them.
    - **The training labels.** KDEs of raw response times biased the labels
      toward strong, fast-fading drifts. `displace_t` removes most of that.
    - **The network.** LANfactory's default two hidden layers were too
      small for this likelihood. A third layer was needed.

    The default run trains a toy network in a few minutes; its recovery is
    often off. `FULL_RUN=1` trains on 200,000 parameter sets. Training is
    not seeded, so networks differ between runs, and how much that matters
    grows with the size of the data set: a network's error adds up over
    trials, while the posterior narrows only with their square root. With
    500 trials per instruction, four networks trained at full scale all
    recovered the six values; with 1000, two of them left one or two values
    just outside their intervals. One data set also tests the network at
    one point of its training range only, and with six parameters even an
    exact likelihood leaves a generating value just outside its 89% interval
    in about half of all data sets. A network meant for research use is
    trained on more data, on a cluster with LANfactory's command-line tools,
    and checked over many data sets drawn from its training range.
    """)
    return


if __name__ == "__main__":
    app.run()
