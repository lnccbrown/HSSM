"""HSSM paper, section "LANfactory": CLI training workflow and model card.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168). The
section prints a shell listing and a YAML model card, not Python. The two
cells headed "Listing" hold their text verbatim, as the strings
``cli_listing`` and ``model_card_yaml``. The notebook runs the CLI listing
with bash, with the model card in the network folder, and then fits the
network it trained with HSSM. The upload at the end of the CLI listing is
printed with ``--dry-run``: it lists what it would publish and uploads nothing.

Everything runs at toy scale on the DDM: a small network trained briefly on
little data, which shows the path, not a production likelihood. Every file
the listings write goes to a fresh temporary directory (honours ``TMPDIR``),
removed when the process exits; nothing is written into the repository.

Run from the repository root::

    python paper/07_lanfactory.py        # run every cell, about 4 minutes
    marimo edit paper/07_lanfactory.py   # explore interactively

The command-line tools expose no seed for simulation noise, file shuffling
or weight initialisation, so the toy network, and the posterior fitted with
it, vary slightly between runs. On macOS keep ``TMPDIR`` short (the default
is fine): ``torchtrain``'s DataLoader worker talks to its parent over a Unix
socket created in ``TMPDIR`` and hangs silently when the path is longer than
the 104-byte socket limit.
"""

# ruff: noqa: B018, D401, E501, PLR1711  (generated marimo notebook)
import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import atexit
    import importlib.metadata
    import logging
    import os
    import shutil
    import subprocess
    import sys
    import tempfile
    import textwrap
    import warnings
    from pathlib import Path

    logging.getLogger("pytensor").setLevel(logging.ERROR)
    logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)
    # bambi deprecation noise that HSSM still triggers on every model build
    warnings.filterwarnings("ignore", category=FutureWarning)

    import arviz as az
    import marimo as mo
    import onnx
    import pandas as pd
    from lanfactory.hf import generate_readme, load_model_card_yaml

    import hssm

    RANDOM_SEED = 20261017

    # Toy scale: production networks train on far more data, on a cluster.
    N_FILES = 10
    N_PARAMETER_SETS = 1000
    N_EPOCHS = 5

    WORK_DIR = Path(tempfile.mkdtemp(prefix="hssm_paper_07_lanfactory_"))
    atexit.register(shutil.rmtree, WORK_DIR, ignore_errors=True)
    # The command-line tools are installed next to this interpreter.
    CLI_ENV = {
        **os.environ,
        "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
    }

    {
        package: importlib.metadata.version(package)
        for package in ("hssm", "ssm-simulators", "lanfactory", "torch")
    }
    return (
        CLI_ENV,
        N_EPOCHS,
        N_FILES,
        N_PARAMETER_SETS,
        RANDOM_SEED,
        WORK_DIR,
        az,
        generate_readme,
        hssm,
        load_model_card_yaml,
        mo,
        onnx,
        pd,
        shutil,
        subprocess,
        textwrap,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # LANfactory: train a likelihood network, convert it, publish it

    This notebook accompanies the LANfactory section of the HSSM ecosystem
    paper. A likelihood approximation network (LAN) stands in for a
    likelihood that cannot be written down. `ssm-simulators` simulates many
    trials for many parameter sets and labels `(rt, choice)` points with the
    log of a kernel density estimate (KDE) of those simulations. LANfactory
    trains a small feedforward network to map (parameters, `rt`, `choice`)
    to that log-likelihood, exports it to ONNX and uploads it to
    HuggingFace. HSSM then evaluates the network for every trial and uses
    the sum, with its gradient, as the model's log-likelihood (by default
    after mixing each trial's likelihood with a small lapse component,
    `p_outlier`).

    The section shows the LANfactory part of this path as three shell
    commands and a model card. Here the path runs end to end at toy scale on
    the DDM and ends in an HSSM fit with the freshly trained network.

    ## Input: training data from `ssm-simulators`

    The ssm-simulators section generates training data with its `generate`
    command. We run it once with a small DDM configuration, so that the
    LANfactory commands below have real input. `PARAMETER_SAMPLER_INDEX_OFFSET`
    fixes the parameter sets.
    """)
    return


@app.cell
def _(CLI_ENV, N_FILES, N_PARAMETER_SETS, RANDOM_SEED, WORK_DIR, subprocess, textwrap):
    (WORK_DIR / "my_data_config.yaml").write_text(
        textwrap.dedent(f"""\
            MODEL: 'ddm'
            GENERATOR_APPROACH: 'lan'
            PIPELINE:
              N_PARAMETER_SETS: {N_PARAMETER_SETS}
              N_SUBRUNS: 10
              PARAMETER_SAMPLER_INDEX_OFFSET: {RANDOM_SEED}
            SIMULATOR:
              N_SAMPLES: 2000
              DELTA_T: 0.001
            TRAINING:
              N_SAMPLES_PER_PARAM: 200
            ESTIMATOR:
              TYPE: 'kde'
            """)
    )
    _generate = subprocess.run(
        ["generate", "--config-path", "./my_data_config.yaml", "--output", "."]
        + ["--n-files", str(N_FILES)],
        cwd=WORK_DIR,
        env=CLI_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    if _generate.returncode != 0:
        raise RuntimeError(f"generate failed:\n{_generate.stderr[-4000:]}")
    training_files = sorted(WORK_DIR.glob("data/training_data/lan/*/ddm/*.pickle"))
    {
        "training data folder": str(training_files[0].parent.relative_to(WORK_DIR)),
        "files": len(training_files),
    }
    return (training_files,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Training configuration

    The paper does not print `my_config.yaml`. This toy version is adapted
    from the default that ships with the CLI
    (`lanfactory/cli/config_network_training_lan.yaml`): one architecture
    instead of a sweep over six, and a few epochs instead of 20.
    `TRAINING_DATA_FOLDER` has to be in the file even though the command
    line sets the folder; without it `torchtrain` stops with a `KeyError`.
    """)
    return


@app.cell
def _(N_EPOCHS, WORK_DIR, mo, textwrap, training_files):
    my_config_yaml = textwrap.dedent(f"""\
        NETWORK_TYPE: "lan"
        CPU_BATCH_SIZE: 1000
        GPU_BATCH_SIZE: 50000
        GENERATOR_APPROACH: "lan"
        OPTIMIZER_: "adam"
        N_EPOCHS: {N_EPOCHS}
        TRAINING_DATA_FOLDER: "./{training_files[0].parent.relative_to(WORK_DIR)}"
        MODEL: "ddm"
        SHUFFLE: True
        LAYER_SIZES: [[100, 100, 100, 1]]
        ACTIVATIONS: [['tanh', 'tanh', 'tanh']]
        WEIGHT_DECAY: 0.0
        TRAIN_VAL_SPLIT: 0.9
        N_TRAINING_FILES: 10000
        LABELS_LOWER_BOUND: np.log(1e-7)
        LEARNING_RATE: 0.001
        LR_SCHEDULER: 'reduce_on_plateau'
        LR_SCHEDULER_PARAMS:
          factor: 0.1
          patience: 2
          threshold: 0.001
          min_lr: 0.00000001
        """)
    (WORK_DIR / "my_config.yaml").write_text(my_config_yaml)
    mo.md(f"`my_config.yaml`\n\n```yaml\n{my_config_yaml}```")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The CLI workflow

    ### Listing: train, convert to ONNX, upload (`lst:LANFactory-cli`)

    `torchtrain` names every file it writes with a fresh run id, so the
    conversion step finds its two inputs by pattern. A DDM network takes one
    trial at a time: 4 parameters plus `rt` and `choice`, hence
    `--input-shape 6`.

    The listing is printed for LANfactory 0.11. LANfactory 0.12 replaced
    `torchtrain` and `jaxtrain` with one command, `train --backend torch`
    (or `--backend jax`), which takes the options used here. With a newer
    LANfactory, the cell that runs the listing calls the training step under
    its new name; nothing else changes.
    """)
    return


@app.cell
def _():
    cli_listing = r"""# Network Training (for JAX: jaxtrain, then transform-jax-onnx)
torchtrain \
    --config-path ./my_config.yaml \
    --training-data-folder ./data/training_data/lan/training_data_n_samples_2000_dt_0.001/ddm \
    --networks-path-base ./networks

# Generate onnx file
transform-onnx \
    --network-config-file ./networks/lan/ddm/*_network_config.pickle \
    --state-dict-file ./networks/lan/ddm/*_train_state_dict.pt \
    --input-shape 6 \
    --output-onnx-file ./networks/lan/ddm/model.onnx

# Upload to HuggingFace
upload-hf \
    --model-folder ./networks/lan/ddm \
    --network-type lan \
    --model-name ddm \
    --dry-run
"""
    return (cli_listing,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Listing: the model card (`lst:LANFactory-model-card`)

    `upload-hf` reads `model_card.yaml` from the network folder and turns it
    into the model's README on HuggingFace, filling in architecture and
    training details from the files next to it. LANfactory reads the HSSM
    example from a top-level `usage_example` field. Without a card,
    `upload-hf` writes a minimal one (`--require-model-card` makes the card
    mandatory instead).
    """)
    return


@app.cell
def _():
    model_card_yaml = """tags:
  - lan
  - ssm
  - ddm
  - hssm

library_name: onnx

title: |
    LAN Model for DDM

description: |
  LAN trained on DDM (Drift Diffusion Model) simulations.

usage_example: |
  import hssm
  model = hssm.HSSM(
      data=my_data,
      model="ddm",
      loglik_kind="approx_differentiable"
  )
"""
    return (model_card_yaml,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Running both listings

    The model card goes into the network folder first, where a user puts it
    before uploading. Then bash runs the CLI listing as printed, from the
    folder that holds `my_config.yaml` and the training data. The printed
    `upload-hf` carries `--dry-run`, so it reports what it would publish to
    `franklab/HSSM` and uploads nothing.
    """)
    return


@app.cell
def _(
    CLI_ENV,
    WORK_DIR,
    cli_listing,
    model_card_yaml,
    shutil,
    subprocess,
    training_files,
):
    network_dir = WORK_DIR / "networks" / "lan" / "ddm"
    network_dir.mkdir(parents=True, exist_ok=True)
    (network_dir / "model_card.yaml").write_text(model_card_yaml)

    assert training_files, "no training data"
    # Never upload from this notebook: the printed listing must stay a dry run.
    assert "--dry-run" in cli_listing, "the CLI listing would upload for real"
    # LANfactory 0.12 removed `torchtrain`: run the same step under its new name.
    _listing = cli_listing
    if shutil.which("torchtrain", path=CLI_ENV["PATH"]) is None:
        _listing = cli_listing.replace("torchtrain \\", "train --backend torch \\")
        assert _listing != cli_listing
    cli_run = subprocess.run(
        ["bash", "-e", "-c", _listing],
        cwd=WORK_DIR,
        env=CLI_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    if cli_run.returncode != 0:
        print(cli_run.stdout[-2000:], cli_run.stderr[-4000:], sep="\n")
        raise RuntimeError(f"the CLI listing exited with code {cli_run.returncode}")
    # Validation loss per epoch, then everything upload-hf printed.
    _stdout = cli_run.stdout
    print(
        *(line for line in _stdout.splitlines() if "validation_loss" in line), sep="\n"
    )
    print(_stdout[_stdout.index("Upload destination") :])
    return (network_dir,)


@app.cell
def _(network_dir, onnx):
    _graph = onnx.load(network_dir / "model.onnx").graph
    {
        "network folder": sorted(path.name for path in network_dir.iterdir()),
        "model.onnx input shape": [
            dim.dim_value for dim in _graph.input[0].type.tensor_type.shape.dim
        ],
        "model.onnx operators": [node.op_type for node in _graph.node],
    }
    return


@app.cell
def _(generate_readme, load_model_card_yaml, mo, network_dir):
    # The README that upload-hf would publish, rendered locally by LANfactory.
    card = load_model_card_yaml(network_dir)
    mo.md(f"````markdown\n{generate_readme(card, model_name='ddm')}\n````")
    return (card,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## From ONNX file to HSSM

    The card's usage example runs as written once `my_data` exists; HSSM then
    downloads the published `ddm.onnx` from `franklab/HSSM`. Passing
    `loglik=<path to model.onnx>` makes HSSM use the toy network trained
    above instead. We simulate data at known parameter values and fit them
    three times: with the DDM's exact likelihood as a reference, with the
    published network and with the toy network.
    """)
    return


@app.cell
def _(RANDOM_SEED, card, hssm):
    TRUE_THETA = {"v": 0.8, "a": 1.5, "z": 0.5, "t": 0.3}
    my_data = hssm.simulate_data(
        model="ddm", theta=TRUE_THETA, size=500, random_state=RANDOM_SEED
    )

    # The model card's usage example, executed as written.
    _namespace = {"my_data": my_data}
    exec(card.usage_example, _namespace)
    published_model = _namespace["model"]
    published_model
    return TRUE_THETA, my_data, published_model


@app.cell
def _(hssm, my_data, network_dir):
    toy_model = hssm.HSSM(
        data=my_data,
        model="ddm",
        loglik=str(network_dir / "model.onnx"),
        loglik_kind="approx_differentiable",
    )
    toy_model
    return (toy_model,)


@app.cell
def _(RANDOM_SEED, TRUE_THETA, az, hssm, my_data, pd, published_model, toy_model):
    # Reference: the same data under the DDM's exact (analytical) likelihood.
    _fits = {
        "exact": hssm.HSSM(data=my_data, model="ddm"),
        "published LAN": published_model,
        "toy LAN": toy_model,
    }
    _summaries = {
        name: az.summary(
            model.sample(
                draws=500, tune=500, chains=2, cores=1, random_seed=RANDOM_SEED
            ),
            var_names=list(TRUE_THETA),
            round_to=3,
        )
        for name, model in _fits.items()
    }
    comparison = pd.DataFrame({"true": TRUE_THETA})
    for _name, _summary in _summaries.items():
        comparison[f"{_name} mean"] = _summary["mean"]
        comparison[f"{_name} sd"] = _summary["sd"]
    comparison["max r_hat"] = pd.concat(
        [_summary["r_hat"] for _summary in _summaries.values()], axis=1
    ).max(axis=1)
    comparison
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Where a posterior differs from the exact one, the difference is the
    approximation error of the network. The published `ddm.onnx`, trained on
    far more simulations, should match the exact posterior closely; the toy
    network, trained for about a minute on 9,000 parameter sets, need not.
    A network is only valid inside the parameter ranges it was trained on,
    and its accuracy should be checked in this way, against the exact
    likelihood where one exists or against simulations, before it is used.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Changes from the first version of the paper

    - Training-data folder: `generate` writes
      `data/training_data/lan/training_data_n_samples_<N>_dt_<dt>/ddm`; the
      printed path left out the middle level.
    - `transform-onnx`: `--input-shape 6` (DDM: 4 parameters, `rt`,
      `choice`) instead of 7, with which the weights do not load; input
      files found by pattern, because their names carry the run id.
    - Upload: the command is `upload-hf` and uploads a whole network folder;
      `upload-huggingface` and its three flags do not exist. Besides the
      folder `lan/ddm/`, it publishes the network at the repository root as
      `ddm.onnx`, the file HSSM downloads, and records it in `manifest.json`.
      The listing prints `--dry-run`: `franklab/HSSM` already holds a
      `ddm.onnx`, so a real upload there is refused without
      `--overwrite-root`.
    - JAX: the first comment named `jaxtrain` as a drop-in replacement, but
      its weights need `transform-jax-onnx`; `transform-onnx` reads PyTorch
      state dicts only.
    - Model card: `usage_example:` instead of a `usage:` block, which
      LANfactory ignored.
    """)
    return


if __name__ == "__main__":
    app.run()
