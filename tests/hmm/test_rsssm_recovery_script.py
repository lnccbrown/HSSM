"""Fast tests for ``scripts/rsssm_recovery.py`` on synthetic reports (#957).

The script's fits take minutes; these tests build gate reports from synthetic
posteriors, write them as the script does and check how ``--summarize`` judges
them, how the script names its outputs and which options it rejects.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pytest
import xarray as xr

from hssm.hmm._recovery import (
    TARGET_SAMPLING,
    TARGET_SIZE,
    RecoveryPopulation,
    gate_report,
    judged_nodes,
    simulate_rsssm_population,
)
from scripts import rsssm_recovery as script

from .conftest import draws_around, fit_like

N, T = 10, 20


@pytest.fixture(scope="module")
def truths():
    return {seed: simulate_rsssm_population(seed, N, T)[1] for seed in (1, 2, 3)}


def test_script_defaults_are_the_librarys():
    """The script re-types the library's settings and must keep them.

    Importing ``hssm.hmm._recovery`` starts JAX, which must wait until
    ``_set_host_devices`` has run, so the script cannot import them at the top.
    """
    assert TARGET_SIZE.items() <= script.DATA_SETTINGS.items()
    assert TARGET_SAMPLING.items() <= script.FIT_SETTINGS.items()
    assert script._DEFAULT_STAY_LOGIT_SD == RecoveryPopulation().stay_logit_sd


def _fit(truth, rng, pooling="none", divergences=0, n_chains=4, n_draws=400):
    values = {"v": truth.v, "a": truth.a, "z": truth.z, "t": truth.t}
    if pooling == "full":
        values = {k: v[0] for k, v in values.items()}
    values["P"] = truth.P[0]
    draws = {
        name: draws_around(value, 0.02, rng, n_chains, n_draws)
        for name, value in values.items()
    }
    return fit_like(draws, divergences, n_chains, n_draws)


def _write(tmp_path, truth, seed, *, pooling="none", divergences=0, name=None):
    rng = np.random.default_rng(seed)
    fit = _fit(truth, rng, pooling, divergences)
    group, person = judged_nodes(pooling, fit["posterior"].to_dataset())
    probs = np.broadcast_to(truth.regimes, (4, N, T)).astype(float)
    report = gate_report(
        fit, truth, group_vars=group, person_vars=person, regime_probs=probs
    )
    out = {
        "status": "complete",
        "tag": f"{pooling}_default_seed{seed}",
        "seed": seed,
        "data_sha256": f"hash{seed}",
        "minutes_sample_with_compile": 1.0,
        "truth": {k: v for k, v in truth.to_dict().items() if k != "regimes"},
        "report": report,
    }
    path = tmp_path / (name or f"rsssm_recovery_{out['tag']}.json")
    script._write_json(path, out)
    return path


def test_summarize_counts_the_seeds_that_pass(tmp_path, truths):
    paths = [_write(tmp_path, truths[s], s, divergences=int(s == 2)) for s in (1, 2, 3)]
    text = script.summarize(paths)
    first = text.splitlines()[0]
    assert first.startswith("Gate: FAIL (per-seed gates pass on 2 of 3 seeds;")
    assert "fail: divergences" in text
    # v is ordered, so the v-sign columns are gone; a's remain.
    assert "a: chains disagree" in text and "v: chains disagree" not in text


def test_summarize_gates_only_blocks_fitted_per_person(tmp_path, truths):
    """Under full pooling every block is global: reported, not gated."""
    pop_truths = {
        s: simulate_rsssm_population(
            s, N, T, script._population(_args(population="identical"))
        )[1]
        for s in (1, 2, 3)
    }
    paths = [_write(tmp_path, pop_truths[s], s, pooling="full") for s in (1, 2, 3)]
    text = script.summarize(paths)
    assert "recovery over the seeds is not gated" in text.splitlines()[0]
    assert "| v (not gated) |" in text and "| t (not gated) |" in text
    assert "Blocks kept global" in text


def test_baselines_are_paired_by_seed_and_must_match(tmp_path, truths):
    (tmp_path / "rep").mkdir()
    (tmp_path / "base").mkdir()
    reps = [_write(tmp_path / "rep", truths[s], s) for s in (1, 2, 3)]
    bases = [_write(tmp_path / "base", truths[s], s) for s in (3, 1, 2)]
    text = script.summarize(reps, bases)
    assert "RMSE ratio, geometric mean" in text
    with pytest.raises(ValueError, match="seeds"):
        script.summarize(reps, bases[:2])
    other = json.loads(bases[0].read_text())
    other["data_sha256"] = "other data"
    bases[0].write_text(json.dumps(other))
    with pytest.raises(ValueError, match="other data"):
        script.summarize(reps, bases)


def test_a_seed_given_twice_is_refused(tmp_path, truths):
    paths = [_write(tmp_path, truths[s], s) for s in (1, 2, 3)]
    rerun = _write(tmp_path, truths[3], 3, name="rsssm_recovery_seed3_2000.json")
    with pytest.raises(ValueError, match="Seed 3 appears twice"):
        script.summarize([*paths, rerun])


def test_an_unfinished_report_is_refused(tmp_path, truths):
    path = _write(tmp_path, truths[1], 1)
    partial = json.loads(path.read_text())
    del partial["report"]
    partial["status"] = "sampled"
    path.write_text(json.dumps(partial))
    with pytest.raises(ValueError, match="no gate report"):
        script.summarize([path])


def test_balanced_accuracy_table_marks_people_and_skips_missing_paths(tmp_path, truths):
    paths = [_write(tmp_path, truths[s], s) for s in (1, 2)]
    no_paths = json.loads(paths[1].read_text())
    no_paths["report"]["regime_paths"] = None
    paths[1].write_text(json.dumps(no_paths))
    table = script.balanced_accuracy_table(paths)
    assert "seed 1 c0" in table and "seed 2 c0" not in table
    assert "left out: 2" in table
    small = truths[1].small_gap_people[0]
    assert f"| {small} | " in table and "*" in table


def _args(**changes):
    values = {
        **script.DATA_SETTINGS,
        **script.FIT_SETTINGS,
        "suffix": "",
    }
    values.update(changes)
    return argparse.Namespace(**values)


def test_report_names_hold_the_settings_that_differ():
    assert script._tag(_args(), 1) == "none_default_seed1"
    assert script._tag(_args(stay_logit_sd=0.5), 1) == "none_default_seed1"
    tag = script._tag(_args(stay_logit_sd=1.0, p_outlier=0.05, draws=2000), 3)
    assert tag == "none_default_stay1_lapse0.05_d2000_seed3"


def test_options_that_do_not_apply_are_refused():
    with pytest.raises(ValueError, match="identical"):
        script._population(_args(population="identical", stay_logit_sd=1.0))
    with pytest.raises(ValueError, match="identical"):
        script._population(_args(population="identical", n_small_gap=2))
    pop = script._population(_args(stay_logit_sd=1.0, n_small_gap=2))
    assert pop.stay_logit_sd == 1.0 and pop.n_small_gap == 2
    assert script._population(_args()).stay_logit_sd == 0.5


def test_lapses_are_fitted_with_rsssm_fixed_mixture():
    info = script._model_info(_args(p_outlier=0.05))
    assert info["p_outlier"] == [0.05, 0.05]
    assert script._model_info(_args())["p_outlier"] is None


def test_pi0_is_judged_at_group_level_when_estimated():
    params = {p: ("n", [0.0]) for p in ("v", "a", "z", "t")}
    post = xr.Dataset({"P": ("x", [0.0]), "pi0": ("y", [0.5]), **params})
    assert judged_nodes("none", post) == (["P", "pi0"], ["v", "a", "z", "t"])
    assert judged_nodes("none", post.drop_vars("pi0"))[0] == ["P"]
    assert judged_nodes("full", post)[1] == []


def _draws(name, *shape):
    """A posterior variable of the given shape after (chain, draw) = (1, 1)."""
    dims = ("chain", "draw", *(f"{name}_dim_{i}" for i in range(len(shape))))
    return dims, np.zeros((1, 1, *shape))


def test_per_person_P_and_its_pi0_are_judged_per_person():
    """With one P per person, P and a pi0 per person are person-level nodes."""
    post = xr.Dataset(
        {
            "P": _draws("P", 3, 2, 2),
            "pi0": _draws("pi0", 3, 2),
            "switch_logit_mu": _draws("mu", 2, 1),
            "switch_logit_sigma": _draws("sigma", 2),
            **{p: _draws(p, 3) for p in ("v", "a", "z", "t")},
        }
    )
    population = ["switch_logit_mu", "switch_logit_sigma"]
    params = ["v", "a", "z", "t"]
    assert judged_nodes("none", post) == (population, [*params, "P", "pi0"])
    assert judged_nodes("full", post) == (population + params, ["P", "pi0"])
    assert judged_nodes("partial", post, ["v", "a"]) == (
        population + ["z", "t"],
        ["v", "a", "P", "pi0"],
    )
    # A single pi0 (an estimated Dirichlet) stays at the group level.
    one_pi0 = post.assign(pi0=_draws("pi0_one", 2))
    assert judged_nodes("none", one_pi0) == (population + ["pi0"], [*params, "P"])


def test_device_count_follows_chains_unless_set(monkeypatch):
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    script._set_host_devices(["--chains", "3"])
    assert os.environ["XLA_FLAGS"] == "--xla_force_host_platform_device_count=3"
    monkeypatch.setenv("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
    script._set_host_devices(["--chains", "3"])
    assert os.environ["XLA_FLAGS"] == "--xla_force_host_platform_device_count=8"


def test_data_hash_tells_data_apart():
    data, _ = simulate_rsssm_population(1, 2, 10)
    assert script.data_hash(data) == script.data_hash(data.copy())
    moved = data.copy()
    moved.loc[0, "rt"] += 1e-9
    assert script.data_hash(moved) != script.data_hash(data)
