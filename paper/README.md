# HSSM paper: companion notebooks

Executable companions to the HSSM ecosystem paper, *HSSM: A Widely Applicable
Toolbox for Hierarchical Bayesian Neurocognitive Modeling* (eLife Reviewed
Preprint [112168](https://elifesciences.org/reviewed-preprints/112168)).
Each marimo notebook covers one section of the paper: its code listings, and
every figure of that section that is produced by code. The paper itself is not
in this folder.

| Notebook | Paper section | Listings | Figures regenerated |
|---|---|---|---|
| `01_minimal_workflow.py` | HSSM: loading data, model listing, minimal workflow | 1-4 | `hssm_simple_graph`, `hssm_minimal_trace_plot` |
| `02_regressions.py` | Specifying regressions | 5 | `hssm_regression_graph` |
| `03_rlssm.py` | RL-SSMs | 6-7 | `rlssm_ppc` |
| `04_native_plots.py` | Native plots | 8-10 | `hssm_plot_predictive`, `hssm_plot_quantile_simple`, `qp_plots_angle_vs_ddm`, `hssm_plot_cartoon`, `model_cartoon_anatomy_simple` |
| `05_low_level_api.py` | Low-level API, exiting the ecosystem | 11-12 | none |
| `06_ssm_simulators.py` | ssm-simulators | 13-15 | none |
| `07_lanfactory.py` | LANfactory | 16-17 | none |
| `08_worked_example_data_analysis.py` | Worked examples, A: a complete analysis with a built-in model | 18-24 | `worked_example_a_qp`, `worked_example_a_recovery`, `worked_example_a_participants`, `worked_example_a_ppc`, `worked_example_a_compare` |
| `09_worked_example_custom_model.py` | Worked examples, B: a custom model through all three packages | 25-30 | `worked_example_b_model`, `worked_example_b_posterior`, `worked_example_b_ppc` |
| `10_circular_diffusion.py` | Worked examples, C: beyond discrete choice options (circular diffusion; needs HSSM 0.6.0 or later) | 31 | `circular_diffusion_predictive` |
| `benchmark/` (see [Benchmarks](#benchmarks)) | Computational performance | 32 (its settings are the ones `bench.py` runs with; no notebook cell) | `fit_times`, `logp_sweep` |

Schematic figures (ecosystem overviews, architecture diagrams, model drawings)
are not code and are not in this folder.

Where a notebook's code differs from the listing printed in version 1 of the
preprint, a note below the cell says how ("Changed from the v1 listing").

## Running

Run from the repository root. The `notebook` dependency group provides
everything the notebooks need (marimo, LANfactory, zeus-mcmc, graphviz).

```bash
uv run --group notebook python paper/01_minimal_workflow.py       # run it
uv run --group notebook marimo edit paper/01_minimal_workflow.py  # explore
```

Every cell headed "Listing" holds the code of a listing as printed. Notebooks
01 to 07 and 10 run it at the printed size: most finish in a few minutes, 02
(regressions) and 04 (plots) each fit a hierarchical model and take about 10
to 15 minutes on a laptop CPU. In the two long worked examples, the numbers
that set the run time are named constants (chains and draws in 08; size of the
training data, epochs, chains and draws in 09). By default both run at a small
scale in about 5 minutes each; `FULL_RUN=1` sets the printed values (about 30
minutes for 08, about two hours for 09; details in each notebook's docstring).

Figures are written to `paper/figures/`, which is not tracked. The model-graph
cells also need the Graphviz `dot` program on the system path.

## Running in Google Colab

`colab/` holds a Jupyter version of every notebook. Its first cell installs
the releases the paper describes (HSSM 0.7.0, ssm-simulators 0.17.1 and, where
needed, LANfactory 0.12.0), so nothing has to be set up.
Colab ships TensorFlow, which the notebooks do not use; after the first cell
pip may report a dependency conflict between it and `h5py`. The message can
be ignored.

| Notebook | Colab |
|---|---|
| `01_minimal_workflow` | [open](https://colab.research.google.com/github/lnccbrown/HSSM/blob/main/paper/colab/01_minimal_workflow.ipynb) |
| `02_regressions` | [open](https://colab.research.google.com/github/lnccbrown/HSSM/blob/main/paper/colab/02_regressions.ipynb) |
| `03_rlssm` | [open](https://colab.research.google.com/github/lnccbrown/HSSM/blob/main/paper/colab/03_rlssm.ipynb) |
| `04_native_plots` | [open](https://colab.research.google.com/github/lnccbrown/HSSM/blob/main/paper/colab/04_native_plots.ipynb) |
| `05_low_level_api` | [open](https://colab.research.google.com/github/lnccbrown/HSSM/blob/main/paper/colab/05_low_level_api.ipynb) |
| `06_ssm_simulators` | [open](https://colab.research.google.com/github/lnccbrown/HSSM/blob/main/paper/colab/06_ssm_simulators.ipynb) |
| `07_lanfactory` | [open](https://colab.research.google.com/github/lnccbrown/HSSM/blob/main/paper/colab/07_lanfactory.ipynb) |
| `08_worked_example_data_analysis` | [open](https://colab.research.google.com/github/lnccbrown/HSSM/blob/main/paper/colab/08_worked_example_data_analysis.ipynb) |
| `09_worked_example_custom_model` | [open](https://colab.research.google.com/github/lnccbrown/HSSM/blob/main/paper/colab/09_worked_example_custom_model.ipynb) |
| `10_circular_diffusion` | [open](https://colab.research.google.com/github/lnccbrown/HSSM/blob/main/paper/colab/10_circular_diffusion.ipynb) |

The Jupyter versions are generated from the marimo notebooks with
`uv run --group notebook python paper/colab/export.py`; edit the `.py` files,
not the `.ipynb` files.

## Benchmarks

`benchmark/` holds what the section "Computational Performance" is made from.

| File | What it is |
|---|---|
| `bench.py` | The benchmark script. It times complete fits (`--mode fit`) and single evaluations of the log density and its gradient (`--mode logp`), and writes one JSON record per run, with the hardware and the package versions it ran on. |
| `records.jsonl` | The 369 records behind the figures and numbers of that section, one per line: HSSM 0.6.0, on two CPU types and two GPU types of one cluster. The path of the benchmark directory on the cluster is replaced by a placeholder; otherwise the records are as the script wrote them. |
| `fit_times.py`, `logp_sweep.py` | marimo notebooks that draw the two figures of the section from `records.jsonl`. |

```bash
uv run --group notebook python paper/benchmark/fit_times.py    # redraw a figure
cd paper/benchmark
uv run python bench.py --model angle --sampler numpyro --n-trials 1000   # time a fit here
```

`bench.py --help` lists the options, and its docstring describes the three
models and their data. A run caches its simulated data in `benchmark/data/` and
writes its record into `benchmark/results/`; neither is tracked.

## Keeping the notebooks running

This folder follows `main`. The `Check notebooks` workflow has a job that runs
every notebook here, and it is part of the weekly drift run, so a change in
HSSM that breaks a listing is noticed. A notebook that has to change is edited
here, and its Colab version is generated again.

## Reproducing the published version

The paper's listings were run with HSSM 0.7.0,
ssm-simulators 0.17.1 and LANfactory 0.12.0. The Colab versions install exactly
these releases. To do the same locally, install them and the notebook tools
instead of this checkout, then run the notebooks with plain `python`:

```bash
pip install "hssm==0.7.0" "ssm-simulators==0.17.1" "lanfactory==0.12.0" marimo zeus-mcmc graphviz
python paper/01_minimal_workflow.py
```

The notebooks were added to `main` in the state that matches the paper. If one
has changed since, `git log paper/` has the earlier version.
