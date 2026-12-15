"""HSSM paper, computational performance: fit times.

Companion to the HSSM ecosystem paper (eLife Reviewed Preprint 112168),
section "Computational Performance". Draws the figure of complete fits
(``fit_times.png``, saved into ``paper/figures/``) and the table behind it from
the records in ``records.jsonl``, which ``bench.py`` wrote.

Run from the repository root::

    python paper/benchmark/fit_times.py        # run every cell, a few seconds
    marimo edit paper/benchmark/fit_times.py   # explore interactively
"""

# ruff: noqa: B018, D401, E501, PLR1711  (generated marimo notebook)
import marimo

__generated_with = "0.23.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from statistics import median

    import marimo as mo
    import matplotlib.pyplot as plt

    FIG_DIR = mo.notebook_dir().parent / "figures"
    FIG_DIR.mkdir(exist_ok=True)
    return FIG_DIR, json, median, mo, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Fit wall-clock

    One full fit per point: 4 chains x (1000 tune + 1000 draws) on N = 100, 1000 and 10⁴
    simulated trials, 3 repeats that differ only in the sampler seed. The line is the median
    of the 3 fits, the thin vertical bar their min-max. Colour is the machine, line style the
    sampler: NumPyro (parallel chains on the CPU, vectorized on a GPU) and, on the CPU,
    PyMC NUTS (4 processes). The DDM is fitted at float64, the network models at float32.

    Drawn from the fits of the grid in `records.jsonl` (HSSM 0.6.0). The fits on the printed
    data and the double-precision fits of the two network models are in the records but are
    not drawn. Cascade Lake is not drawn either; it is in the table below the figure.

    Edit the **style** cell to restyle; the figure is rewritten to `paper/figures/fit_times.png`
    on every run.
    """)
    return


@app.cell
def _(json, mo):
    # {(label, model, sampler, floatx): {n_obs: [fit, ...]}} for the fits of the grid.
    # Every fit that is not drawn is counted in `left_out` under its reason and printed.
    RECORDS = "records.jsonl"  # one bench.py record per line
    AS_FITTED = {
        "ddm": "float64",
        "angle": "float32",
        "rlssm": "float32",
    }  # precision of the grid

    def _why_not(r):
        if r["n_trials_requested"] is None:
            return "fit on the printed data"
        if r["floatx"] != AS_FITTED[r["model"]]:
            return "float64 fit of a network model"
        return None

    fits, left_out = {}, {}
    for _line in (mo.notebook_dir() / RECORDS).read_text().splitlines():
        _r = json.loads(_line)
        if _r["mode"] != "fit":
            continue
        _why = _why_not(_r)
        if _why:
            left_out[_why] = left_out.get(_why, 0) + 1
            continue
        _wall = _r["timing_s"]["sample_wall"]
        fits.setdefault(
            (_r["label"], _r["model"], _r["sampler"], _r["floatx"]), {}
        ).setdefault(_r["n_obs"], []).append(
            {
                "repeat": _r["repeat"],
                "wall": _wall,
                "ess_s": _r["ess_bulk_min"] / _wall,
                "rhat": _r["r_hat_max"],
                "div": _r["divergences"],
            }
        )
    print(
        f"fit_times: {sum(len(f) for v in fits.values() for f in v.values())} grid fits from {RECORDS}; left out: "
        + ("; ".join(f"{n} x {w}" for w, n in sorted(left_out.items())) or "none")
    )
    return (fits,)


@app.cell
def _():
    # Style. Machines not in MACHINES (Cascade Lake) are not drawn;
    # TABLE_MACHINES sets the table's machines, their names and their order.
    # The marker repeats the identity that the colour gives.
    MACHINES = {
        "oscar-genoa": ("Genoa CPU, 4 cores", "#eb6834", "s"),
        "oscar-rtxpro6000": ("RTX PRO 6000", "#1baf7a", "^"),
        "oscar-h100": ("H100", "#2a78d6", "D"),
    }
    MODELS = {
        "ddm": "DDM (analytical)",
        "angle": "angle (LAN)",
        "rlssm": "RLSSM (RW + LAN)",
    }
    SAMPLERS = {"numpyro": ("-", "NumPyro"), "pymc": ("--", "PyMC NUTS")}
    INK, MUTED, GRID = "#2b2b29", "#6b6a64", "#e5e4df"
    # Drawn at print size: eLife fullwidth is 18.8 cm (7.4 in), so these are the printed points.
    FIGSIZE, LW, MS, DPI = (7.4, 2.9), 1.2, 3.5, 300
    FS = {"tick": 7, "label": 8, "title": 8.5, "legend": 7.5}
    RANGE_LW, RANGE_ALPHA = 0.9, 0.45  # the min-max bar of the 3 repeats
    TABLE_MACHINES = {
        "oscar-cascade48": "Cascade Lake CPU",
        "oscar-genoa": "Genoa CPU",
        "oscar-rtxpro6000": "RTX PRO 6000",
        "oscar-h100": "H100",
    }
    return (
        DPI,
        FIGSIZE,
        FS,
        GRID,
        INK,
        LW,
        MACHINES,
        MODELS,
        MS,
        MUTED,
        RANGE_ALPHA,
        RANGE_LW,
        SAMPLERS,
        TABLE_MACHINES,
    )


@app.cell
def _(
    DPI,
    FIG_DIR,
    FIGSIZE,
    FS,
    GRID,
    INK,
    LW,
    MACHINES,
    MODELS,
    MS,
    MUTED,
    RANGE_ALPHA,
    RANGE_LW,
    SAMPLERS,
    fits,
    median,
    plt,
):
    fig, _axes = plt.subplots(1, len(MODELS), figsize=FIGSIZE, sharex=True, sharey=True)
    for _col, (_ax, _model) in enumerate(zip(_axes, MODELS)):
        _fxs = sorted({k[3] for k in fits if k[1] == _model})  # the precision as fitted
        for _label, (_, _color, _marker) in MACHINES.items():
            for _sampler, (_ls, _) in SAMPLERS.items():
                for _fx in _fxs:
                    _pts = fits.get((_label, _model, _sampler, _fx), {})
                    _ns = sorted(_pts)
                    if not _ns:
                        continue
                    _walls = [[f["wall"] for f in _pts[n]] for n in _ns]
                    _ax.vlines(
                        _ns,
                        [min(w) for w in _walls],
                        [max(w) for w in _walls],
                        colors=_color,
                        lw=RANGE_LW,
                        alpha=RANGE_ALPHA,
                        zorder=2,
                        label=f"_{_sampler}",
                    )
                    _ax.plot(
                        _ns,
                        [median(w) for w in _walls],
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
            f"{MODELS[_model]}, {' / '.join(_fxs)}",
            fontsize=FS["title"],
            color=INK,
            loc="left",
        )
        _ax.grid(True, which="major", color=GRID, lw=0.5)
        _ax.tick_params(which="both", colors=MUTED, labelsize=FS["tick"])
        _ax.tick_params(which="minor", length=2)
        for _s in ("top", "right"):
            _ax.spines[_s].set_visible(False)
        for _s in ("left", "bottom"):
            _ax.spines[_s].set_color(GRID)
        if _col == 0:
            _ax.set_ylabel("fit wall-clock (s)", fontsize=FS["label"], color=INK)
        _ax.set_xlabel("trials N", fontsize=FS["label"], color=INK)
    _handles = [
        plt.Line2D([], [], color=c, lw=LW, marker=m, ms=MS)
        for _, c, m in MACHINES.values()
    ]
    _labels = [n for n, _, _ in MACHINES.values()]
    for _key, (_ls, _name) in SAMPLERS.items():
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
        _labels.append(_name if _key == "numpyro" else f"CPU, {_name}")
    fig.legend(
        _handles,
        _labels,
        loc="upper center",
        ncol=len(_labels),
        frameon=False,
        fontsize=FS["legend"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG_DIR / "fit_times.png", dpi=DPI)
    fig
    return


@app.cell
def _(MODELS, SAMPLERS, TABLE_MACHINES, fits, median, mo):
    # One row per machine x sampler x model x N, over all four machines. Wall-clock: median and
    # min-max of the fits. ESS/s: the minimum bulk ESS over all parameters divided by the fit's
    # wall-clock, median of the fits. R-hat: max over parameters and fits. Divergences: summed
    # over the fits.
    _morder = {m: i for i, m in enumerate(TABLE_MACHINES)}
    _sorder = {s: i for i, s in enumerate(SAMPLERS)}
    _rows = []
    for _model in MODELS:
        _keys = sorted(
            (k for k in fits if k[1] == _model and k[0] in TABLE_MACHINES),
            key=lambda k: (_morder[k[0]], _sorder[k[2]], k[3]),
        )
        for _n in sorted({n for k in _keys for n in fits[k]}):
            for _k in (k for k in _keys if _n in fits[k]):
                _f = fits[_k][_n]
                _w = [f["wall"] for f in _f]
                _rows.append(
                    {
                        "model": _model,
                        "floatx": _k[3],
                        "N": _n,
                        "machine": TABLE_MACHINES[_k[0]],
                        "sampler": SAMPLERS[_k[2]][1],
                        "fits": len(_f),
                        "wall_median_s": median(_w),
                        "wall_min_s": min(_w),
                        "wall_max_s": max(_w),
                        "min_bulk_ess_per_s": median(f["ess_s"] for f in _f),
                        "max_rhat": max(f["rhat"] for f in _f),
                        "divergences": sum(f["div"] for f in _f),
                    }
                )
    fit_table = _rows
    mo.ui.table(
        fit_table, selection=None, label="Fits by machine, sampler, model and N"
    )
    return (fit_table,)


if __name__ == "__main__":
    app.run()
