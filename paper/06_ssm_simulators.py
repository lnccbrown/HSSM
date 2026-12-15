"""HSSM paper, section "ssm-simulators": simulation and training data generation.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168). Every
code cell headed "Listing N" is the paper's listing verbatim; the other cells
only display results. Listing 15 is a YAML file and a shell command, so its
cell holds both as strings, and the next cell writes the file and runs the
command. The section's figures are schematics, so this notebook writes nothing
to ``paper/figures/``.

Run from the repository root::

    python paper/06_ssm_simulators.py        # run every cell, about 30 s
    marimo edit paper/06_ssm_simulators.py   # explore interactively

The listings use paths relative to the working directory (``data/lan_mlp/``,
``./my_config.yaml``, ``./my_output_folder``). The first cell therefore moves
the process into a temporary folder that is removed at exit. Simulations are
not seeded, exactly as printed, so the generated data differ between runs.
"""

# ruff: noqa: B018, D401, E501, PLR1711  (generated marimo notebook)
import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import shlex
    import shutil
    import subprocess
    import sys
    import tempfile
    import textwrap
    from pathlib import Path

    import marimo as mo
    import numpy as np

    # Work in a scratch folder so the listings' relative paths stay out of the
    # repository. This cell is first in the file, so marimo runs it first.
    WORK_TMP = tempfile.TemporaryDirectory(prefix="hssm_paper_06_")
    WORK_DIR = Path(WORK_TMP.name)
    os.chdir(WORK_DIR)

    # The `generate` console script installed next to this interpreter.
    _bin_dir = str(Path(sys.executable).parent)
    GENERATE = shutil.which("generate", path=_bin_dir) or "generate"
    return GENERATE, WORK_DIR, WORK_TMP, mo, np, shlex, subprocess, textwrap


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ssm-simulators: simulation and training data generation

    This notebook accompanies the *ssm-simulators* section of the HSSM
    ecosystem paper. ssm-simulators is the simulation layer of the ecosystem:
    it provides forward simulators for sequential sampling models, and a
    pipeline that turns simulations into training data for likelihood
    approximation networks.

    The section's architecture figure (`fig:ssms-mermaid`) and its figure
    supplement are drawings, not code output.

    ## Core functions

    1. **Simulation.** The `Simulator` class gives access to the registered
       models.
    2. **Training data generation.** `TrainingDataGenerator` runs a pipeline
       built from an *Estimator* and a *Training Data Strategy*. An Estimator
       provides likelihood values for a parameter set, for example a kernel
       density estimate (KDE) built from simulations. A Training Data Strategy
       chooses the $(rt, c)$ pairs at which the Estimator is evaluated.

    ## Example: Basic simulation

    ### Listing 13: simulate the angle model with `Simulator`
    """)
    return


@app.cell
def _():
    from ssms import Simulator

    # Create a simulator for the angle DDM
    angle_sim = Simulator("angle")

    # Run a simulation with named parameters
    sim_out = angle_sim.simulate(
        theta={"v": 0, "a": 1, "z": 0.5, "t": 0.5, "theta": 0.2}, n_samples=1000
    )
    return angle_sim, sim_out


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `simulate()` is a method of the `angle_sim` object. Its result, `sim_out`,
    is a dictionary with three keys: `"rts"` and `"choices"` hold the
    simulated data, `"metadata"` describes the simulator call.
    """)
    return


@app.cell
def _(np, sim_out):
    {
        "keys": list(sim_out),
        "rts shape": sim_out["rts"].shape,
        "choices": np.unique(sim_out["choices"]).tolist(),
        "mean rt": round(float(np.mean(sim_out["rts"])), 3),
        "metadata keys": list(sim_out["metadata"]),
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A vector for any parameter sets the number of trials, and `n_samples`
    becomes the number of samples per trial:
    """)
    return


@app.cell
def _(angle_sim, np):
    _v = np.array([0.0, 0.5, 1.0])
    _vector_out = angle_sim.simulate(
        theta={"v": _v, "a": 1, "z": 0.5, "t": 0.5, "theta": 0.2}, n_samples=1000
    )
    {"rts shape (n_samples, n_trials, 1)": _vector_out["rts"].shape}
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Example: Training data generation

    ### Listing 14: training data for the angle model with `get_lan_kde_config` and `TrainingDataGenerator`

    `generate_data_training()` simulates in parallel worker processes, which
    ssm-simulators starts with the `spawn` method: each worker re-imports the
    script that started the run. The listing is a notebook cell, like every
    listing in the paper. Pasted into a plain Python script, it needs the
    usual `if __name__ == "__main__":` guard around everything below the
    imports; without it, every worker starts the run again and the script
    never finishes.
    """)
    return


@app.cell
def _():
    from ssms.config.generator_config.data_generator_config import get_lan_kde_config
    from ssms.dataset_generators.lan_mlp import TrainingDataGenerator

    # Get default config for lan kde pipeline
    datagen_config = get_lan_kde_config(model="angle")

    # Instantiate class
    my_dataset_generator = TrainingDataGenerator(config=datagen_config)

    # Generate training data
    training_data = my_dataset_generator.generate_data_training()
    return datagen_config, training_data


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The defaults draw 1000 parameter sets and use every core. The result is a
    dictionary; `lan_data` holds the network inputs (the model parameters
    followed by `rt` and `choice`) and `lan_labels` the KDE log-likelihoods.
    The constructor creates the output folder named in the configuration
    (`data/lan_mlp/`); `generate_data_training(save=True)` would also write
    the dictionary there as a pickle file.
    """)
    return


@app.cell
def _(WORK_DIR, datagen_config, training_data):
    _folder = WORK_DIR / datagen_config["output"]["folder"]
    {
        "parameter sets": training_data["theta"].shape[0],
        "samples per parameter set": datagen_config["training"]["n_samples_per_param"],
        "lan_data columns": training_data["model_config"]["params"] + ["rt", "choice"],
        "lan_data shape": training_data["lan_data"].shape,
        "lan_labels shape": training_data["lan_labels"].shape,
        "output folder": datagen_config["output"]["folder"],
        "files in output folder": sorted(_p.name for _p in _folder.iterdir()),
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Example: Training data generation via the command line

    ### Listing 15: a YAML configuration (`my_config.yaml`) and the `generate` command that reads it

    The configuration is the package's default (`ssms/cli/config_data_generation.yaml`)
    with the model set to `angle`. The cell holds the file and the command as
    text; the next cell writes the file and runs the command.
    """)
    return


@app.cell
def _(textwrap):
    my_config_yaml = textwrap.dedent("""\
        MODEL: 'angle'
        GENERATOR_APPROACH: 'lan'

        PIPELINE:
          N_PARAMETER_SETS: 100
          N_SUBRUNS: 20

        SIMULATOR:
          N_SAMPLES: 2000
          DELTA_T: 0.001

        TRAINING:
          N_SAMPLES_PER_PARAM: 200

        ESTIMATOR:
          TYPE: 'kde'
        """)

    cli_command = "generate --config-path ./my_config.yaml --output ./my_output_folder --n-files 10"
    return cli_command, my_config_yaml


@app.cell
def _(GENERATE, WORK_DIR, cli_command, my_config_yaml, shlex, subprocess):
    # Write my_config.yaml and run the command from the folder that holds it,
    # with the `generate` script of this environment.
    (WORK_DIR / "my_config.yaml").write_text(my_config_yaml)
    _argv = [GENERATE, *shlex.split(cli_command)[1:]]
    cli_run = subprocess.run(
        _argv, cwd=WORK_DIR, capture_output=True, text=True, check=False
    )
    if cli_run.returncode != 0:
        raise RuntimeError(f"generate failed:\n{cli_run.stderr}")
    return (cli_run,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The command writes one pickle file per `--n-files`, each with
    `N_PARAMETER_SETS` parameter sets, under
    `<output>/data/training_data/<approach>/training_data_n_samples_<N>_dt_<dt>/<model>/`.
    """)
    return


@app.cell
def _(WORK_DIR, cli_run):
    _output = WORK_DIR / "my_output_folder"
    _files = sorted(_output.rglob("*.pickle"))
    {
        "exit code": cli_run.returncode,
        "files written": len(_files),
        "folder": str(_files[0].parent.relative_to(WORK_DIR)),
    }
    return


if __name__ == "__main__":
    app.run()
