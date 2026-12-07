"""Collect the spike's fit reports into one Markdown summary (results/SUMMARY.md).

uv run python spike/hierarchical_rsssm/summarize.py
"""

from __future__ import annotations

import json

import common as C


def _fmt(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "NO"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def main() -> None:
    """Write results/SUMMARY.md from every results/*_seed*.json report."""
    reports = []
    for p in sorted(C.RESULTS.glob("*_seed*.json")):
        if p.name.startswith("truth_"):
            continue
        reports.append(json.loads(p.read_text()))

    lines = ["# Spike results", ""]
    lines += [
        "## Run and gates",
        "",
        "| fit | sample min | div | depth | group R-hat max | group ESS bulk/tail min "
        "| person ESS min | person R-hat max | person >1.02 | a flips | gates failed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in reports:
        g = r["gates"]
        failed = [k for k, ok in g["pass"].items() if not ok]
        lines.append(
            f"| {r['tag']} | {r['minutes_sample']:.1f} | {g['divergences']} "
            f"| {_fmt(g['mean_tree_depth'], 1)} | {_fmt(g['group']['max_rhat'])} "
            f"| {_fmt(g['group']['min_ess_bulk'], 0)}"
            f"/{_fmt(g['group']['min_ess_tail'], 0)} "
            f"| {_fmt(g['person']['min_ess'], 0)} | {_fmt(g['person']['max_rhat'])} "
            f"| {g['person']['frac_rhat_gt_1.02']:.1%} | {g['label_flips_a'] or '–'} "
            f"| {', '.join(failed) or 'none'} |"
        )
    lines += [
        "",
        "## Recovery: person-level RMSE of posterior means (90% coverage)",
        "",
        "| fit | v | a | z | t | P stay | v gap RMSE, small-gap people |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in reports:
        rc = r["recovery"]

        def cell(nm, rc=rc):
            return f"{rc[nm]['rmse']:.3f} ({rc[nm]['coverage90']:.0%})"

        lines.append(
            f"| {r['tag']} | {cell('v')} | {cell('a')} | {cell('z')} | {cell('t')} "
            f"| {cell('p_stay')} | {rc['v']['gap_rmse_small_gap_people']:.3f} |"
        )
    lines += [
        "",
        "## Population values outside their 90% interval",
        "",
        "| fit | missed (true; posterior mean [5%, 95%]) |",
        "| --- | --- |",
    ]
    for r in reports:
        miss = [
            f"{k} ({v['true']}; {v['mean']} [{v['q05']}, {v['q95']}])"
            for k, v in r["group_recovery"].items()
            if not v["covered"]
        ]
        lines.append(f"| {r['tag']} | {'; '.join(miss) or 'none'} |")
    lines += [
        "",
        "## Soft floor on t",
        "",
        "| fit | trials faster than true t | max(t draw) − fastest RT | "
        "share of draws with some RT below t |",
        "| --- | --- | --- | --- |",
    ]
    for r in reports:
        tv = r["t_vs_min_rt"]
        lines.append(
            f"| {r['tag']} | {r['truth_summary']['n_trials_faster_than_t']} "
            f"| {tv['max_t_draw_minus_min_rt']:.3f} "
            f"| {tv['frac_draws_with_some_rt_below_t']:.1%} |"
        )
    (C.RESULTS / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
