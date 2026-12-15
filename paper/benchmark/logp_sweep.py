"""HSSM paper, computational performance: cost of one likelihood evaluation.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168),
section "Computational Performance". Draws the figure of single evaluations of
the log density and its gradient (``logp_sweep.png``, saved into
``paper/figures/``) from the records in ``records.jsonl``, which ``bench.py``
wrote.

Run from the repository root::

    python paper/benchmark/logp_sweep.py        # run every cell, a few seconds
    marimo edit paper/benchmark/logp_sweep.py   # explore interactively
"""

# ruff: noqa: B018, D401, E501, PLR1711  (generated marimo notebook)
import marimo

__generated_with = "0.23.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from collections import defaultdict

    import marimo as mo
    import matplotlib.pyplot as plt

    FIG_DIR = mo.notebook_dir().parent / "figures"
    FIG_DIR.mkdir(exist_ok=True)
    return FIG_DIR, defaultdict, json, mo, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # logp + gradient sweep

    One log density + gradient evaluation at one parameter vector, N = 100 to 10⁶ trials.
    Colour is the machine, line style the backend: JAX (what NumPyro calls per leapfrog
    step) and, on the CPU, the PyTensor graph that PyMC's NUTS calls.

    Drawn from the `logp` records in `records.jsonl` (HSSM 0.6.0).

    Edit the **style** cell to restyle; the figure is rewritten to
    `paper/figures/logp_sweep.png` on every run.
    """)
    return


@app.cell
def _(defaultdict, json, mo):
    # {(label, model, floatx): {n_obs: timings}} for the logp records.
    RECORDS = "records.jsonl"  # one bench.py record per line

    data = defaultdict(dict)
    for _line in (mo.notebook_dir() / RECORDS).read_text().splitlines():
        _r = json.loads(_line)
        if _r["mode"] != "logp":
            continue
        _key = (_r["label"], _r["model"], _r["floatx"])
        assert _r["n_obs"] not in data[_key], (
            f"duplicate record {_key}, N = {_r['n_obs']}"
        )
        data[_key][_r["n_obs"]] = _r["timings"]
    print(f"logp_sweep: {sum(len(v) for v in data.values())} records from {RECORDS}")
    return (data,)


@app.cell
def _():
    # Style. Machines not listed here (Cascade Lake) are not drawn.
    # The marker repeats the identity that the colour gives.
    MACHINES = {
        "oscar-genoa": ("Genoa CPU, 4 cores", "#eb6834", "s"),
        "oscar-rtxpro6000": ("RTX PRO 6000", "#1baf7a", "^"),
        "oscar-h100": ("H100", "#2a78d6", "D"),
    }
    CPUS = ("oscar-genoa",)
    MODELS = {
        "ddm": "DDM (analytical)",
        "angle": "angle (LAN)",
        "rlssm": "RLSSM (RW + LAN)",
    }
    BACKENDS = {
        "jax_logp_grad": ("-", "JAX"),
        "pytensor_logp_grad": ("--", "PyTensor (PyMC NUTS)"),
    }
    FLOATS = ("float32", "float64")
    INK, MUTED, GRID = "#2b2b29", "#6b6a64", "#e5e4df"
    # Drawn at print size: eLife fullwidth is 18.8 cm (7.4 in), so these are the printed points.
    FIGSIZE, LW, MS, DPI = (7.4, 4.6), 1.2, 3.5, 300
    FS = {"tick": 7, "label": 8, "title": 8.5, "legend": 7.5}
    return (
        BACKENDS,
        CPUS,
        DPI,
        FIGSIZE,
        FLOATS,
        FS,
        GRID,
        INK,
        LW,
        MACHINES,
        MODELS,
        MS,
        MUTED,
    )


@app.cell
def _(
    BACKENDS,
    DPI,
    FIG_DIR,
    FIGSIZE,
    FLOATS,
    FS,
    GRID,
    INK,
    LW,
    MACHINES,
    MODELS,
    MS,
    MUTED,
    data,
    plt,
):
    fig, _axes = plt.subplots(
        len(FLOATS), len(MODELS), figsize=FIGSIZE, sharex=True, sharey=True
    )
    for _row, _fx in enumerate(FLOATS):
        for _col, _model in enumerate(MODELS):
            _ax = _axes[_row, _col]
            for _label, (_, _color, _marker) in MACHINES.items():
                _pts = data.get((_label, _model, _fx), {})
                for _key, (_ls, _) in BACKENDS.items():
                    _ns = [n for n in sorted(_pts) if _key in _pts[n]]
                    if _ns:
                        _ax.plot(
                            _ns,
                            [_pts[n][_key]["median_s"] * 1e3 for n in _ns],
                            ls=_ls,
                            lw=LW,
                            color=_color,
                            marker=_marker,
                            ms=MS,
                            mfc=_color if _ls == "-" else "white",
                            mew=0.8,
                            zorder=3,
                        )
            _ax.set(xscale="log", yscale="log")
            _ax.set_title(
                f"{MODELS[_model]}, {_fx}", fontsize=FS["title"], color=INK, loc="left"
            )
            _ax.grid(True, which="major", color=GRID, lw=0.5)
            _ax.tick_params(which="both", colors=MUTED, labelsize=FS["tick"])
            _ax.tick_params(which="minor", length=2)
            for _s in ("top", "right"):
                _ax.spines[_s].set_visible(False)
            for _s in ("left", "bottom"):
                _ax.spines[_s].set_color(GRID)
            if _row == len(FLOATS) - 1:
                _ax.set_xlabel("trials N", fontsize=FS["label"], color=INK)
    _handles = [
        plt.Line2D([], [], color=c, lw=LW, marker=m, ms=MS)
        for _, c, m in MACHINES.values()
    ]
    _labels = [n for n, _, _ in MACHINES.values()]
    for _key, (_ls, _name) in BACKENDS.items():
        _handles.append(
            plt.Line2D(
                [],
                [],
                color=MUTED,
                lw=LW,
                ls=_ls,
                marker="o",
                ms=MS,
                mfc=MUTED if _ls == "-" else "white",
            )
        )
        _labels.append(_name if _key == "jax_logp_grad" else f"CPU, {_name}")
    fig.legend(
        _handles,
        _labels,
        loc="upper center",
        ncol=len(_labels),
        frameon=False,
        fontsize=FS["legend"],
    )
    # One label for both rows: a per-row label is taller than a row at print size.
    fig.supylabel(
        "logp + gradient, one evaluation (ms)", fontsize=FS["label"], color=INK
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "logp_sweep.png", dpi=DPI)
    fig
    return


@app.cell
def _(BACKENDS, CPUS, MACHINES, data, mo):
    # Per GPU: the smallest N from which it beats the CPU at every larger N (fastest CPU
    # backend), and the CPU / GPU time ratio by N.
    _rows = []
    for (_label, _model, _fx), _pts in sorted(data.items()):
        if _label not in MACHINES or _label in CPUS:
            continue
        _cpu = {}
        for _c in CPUS:
            for _n, _t in data.get((_c, _model, _fx), {}).items():
                _v = min(_t[k]["median_s"] for k in BACKENDS if k in _t)
                _cpu[_n] = min(_cpu.get(_n, _v), _v)
        _ratio = {
            n: _cpu[n] / _pts[n]["jax_logp_grad"]["median_s"]
            for n in sorted(_pts)
            if n in _cpu
        }
        _ns = sorted(_ratio)
        _wins = [n for i, n in enumerate(_ns) if all(_ratio[m] > 1 for m in _ns[i:])]
        _rows.append(
            {
                "gpu": _label,
                "model": _model,
                "float": _fx,
                "crossover_N": _wins[0] if _wins else None,
                **{f"N={n:g}": round(v, 2) for n, v in _ratio.items()},
            }
        )
    crossover = _rows
    mo.ui.table(
        crossover, selection=None, label="CPU / GPU time ratio (>1: GPU faster)"
    )
    return (crossover,)


if __name__ == "__main__":
    app.run()
