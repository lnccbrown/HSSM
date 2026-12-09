"""RLSSM with the analytical DDM as decision process (`decision_process_loglik_kind`).

Runs in float64 (the module fixture), unlike the float32-pinned test_rlssm.py; the
float32 test switches precision locally.
"""

from copy import deepcopy
from unittest import mock

import cloudpickle
import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from ssms import rl

import hssm
import hssm.modelconfig as mc_module
from hssm.likelihoods.analytical import ddm_bounds, logp_ddm
from hssm.rl import registry
from tests.helpers.rl import (
    RW_DDM_TRUTH,
    analytical_model,
    isolate_registries,
    precision,
)


@pytest.fixture(scope="module", autouse=True)
def _float64_precision_guard():
    """Pin float64 for this module and restore prior precision settings."""
    with precision("float64"):
        yield


@pytest.fixture(autouse=True)
def isolated_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate global registries and start every test with an empty logp cache."""
    isolate_registries(monkeypatch)


@pytest.fixture(scope="module")
def data():
    """Two-armed bandit trials from ssms's 2AB_RW_DDM preset (responses -1/1)."""
    return rl.Simulator(rl.preset.get("2AB_RW_DDM")).simulate(
        theta=RW_DDM_TRUTH, n_trials=60, n_participants=3, random_state=11
    )


def _reference_rows(data, rl_alpha, scaler, a, z, t):
    """Row-wise logp: a NumPy Rescorla-Wagner learner plus PyTensor `logp_ddm`.

    A parameter is a scalar or holds one value per row.
    """
    n = len(data)
    rl_alpha, scaler, a, z, t = (
        np.full(n, x, dtype=float) for x in (rl_alpha, scaler, a, z, t)
    )
    drifts = []
    for _, trials in data.groupby("participant_id", sort=False):
        q = np.array([0.5, 0.5])
        for response, reward in zip(trials["response"], trials["feedback"]):
            row = len(drifts)
            drifts.append((q[1] - q[0]) * scaler[row])
            arm = int(response > 0)
            q[arm] += rl_alpha[row] * (reward - q[arm])
    obs = pt.matrix("obs", dtype="float64")
    params = [pt.vector(name, dtype="float64") for name in "vazt"]
    logp = pytensor.function([obs, *params], logp_ddm(obs, *params))
    return logp(data[["rt", "response"]].to_numpy(), np.array(drifts), a, z, t)


def _reference_logp(data, **point):
    """Sum of the reference logp over rows."""
    return _reference_rows(data, **point).sum()


def _observed_logp(model, with_grad=False):
    """Compile the observed log-likelihood as a function of the named parameters."""
    pymc_model = model.pymc_model
    inputs = [pymc_model[name] for name in RW_DDM_TRUTH]
    obs = pymc_model.observed_RVs[0]
    logp = pm.logp(obs, pymc_model.rvs_to_values[obs]).sum()
    outputs = [logp, *pt.grad(logp, inputs)] if with_grad else logp
    fn = pm.compile(inputs=inputs, outputs=outputs, on_unused_input="ignore")
    return lambda point: fn(*(np.asarray(point[name]) for name in RW_DDM_TRUTH))


def test_analytical_kind_never_loads_onnx(data):
    """The analytical decision process builds without touching the LAN."""
    onnx = mock.patch.object(
        registry,
        "make_jax_matrix_logp_funcs_from_onnx",
        side_effect=AssertionError("the analytical path loaded an ONNX network"),
    )
    with onnx:
        analytical_model(data)
        hssm.rl.get_rlssm_model_config(
            "2AB_RW_DDM", decision_process_loglik_kind="analytical"
        )

    assert list(registry._SSM_LOGP_CACHE) == [("ddm", "analytical")]


@pytest.mark.parametrize(
    "point",
    [
        RW_DDM_TRUTH,
        {**RW_DDM_TRUTH, "rl_alpha": 0.6, "a": 0.9},
        {**RW_DDM_TRUTH, "scaler": 6.0, "z": 0.3},
    ],
)
def test_observed_logp_matches_reference(data, point):
    """The model's likelihood is the RW learner composed with `logp_ddm`."""
    logp = _observed_logp(analytical_model(data))(point)

    np.testing.assert_allclose(logp, _reference_logp(data, **point), rtol=0, atol=1e-9)


@pytest.mark.parametrize("free", ["scaler", "rl_alpha"])
def test_fixed_vectors_enter_the_likelihood(data, free):
    """Each row is scored with its own values of the parameters fixed to vectors.

    Every parameter but `free` (a model needs one estimated parameter) takes a
    different value on every trial, and each row must match the NumPy learner.
    The likelihood used to receive Bambi's ``0.0`` placeholder on every row.
    """
    rng = np.random.default_rng(5)
    ranges = {
        "rl_alpha": (0.05, 0.9),
        "scaler": (1.0, 5.0),
        "a": (1.0, 1.6),
        "z": (0.4, 0.6),
        "t": (0.05, 0.25),
    }
    fixed = {
        name: rng.uniform(*ranges[name], len(data))
        for name in RW_DDM_TRUTH
        if name != free
    }

    pymc_model = analytical_model(data, **fixed).pymc_model
    obs = pymc_model.observed_RVs[0]
    rowwise_logp = pm.compile(
        inputs=[pymc_model[free]], outputs=pm.logp(obs, pymc_model.rvs_to_values[obs])
    )

    np.testing.assert_allclose(
        rowwise_logp(np.asarray(RW_DDM_TRUTH[free])),
        _reference_rows(data, **fixed, **{free: RW_DDM_TRUTH[free]}),
        rtol=0,
        atol=1e-9,
    )


def test_gradient_matches_finite_differences(data):
    """The model's gradient (through the RL Op's VJP) matches central differences."""
    logp_and_grad = _observed_logp(analytical_model(data), with_grad=True)
    _, *grad = logp_and_grad(RW_DDM_TRUTH)

    h = 1e-6
    for name, analytic in zip(RW_DDM_TRUTH, grad):
        up = logp_and_grad({**RW_DDM_TRUTH, name: RW_DDM_TRUTH[name] + h})[0]
        down = logp_and_grad({**RW_DDM_TRUTH, name: RW_DDM_TRUTH[name] - h})[0]
        np.testing.assert_allclose(analytic, (up - down) / (2 * h), rtol=1e-4)


def test_lan_and_analytical_coexist(data):
    """Building one kind neither replaces nor changes the other, in either order."""
    point = {**RW_DDM_TRUTH, "scaler": 2.0}
    lan_before = _observed_logp(hssm.rl.RLSSM(data, p_outlier=None))(point)
    analytical = _observed_logp(analytical_model(data))(point)
    lan_after = _observed_logp(hssm.rl.RLSSM(data, p_outlier=None))(point)

    assert set(registry._SSM_LOGP_CACHE) == {
        ("ddm", "approx_differentiable"),
        ("ddm", "analytical"),
    }
    assert lan_after == lan_before
    assert analytical != lan_before
    np.testing.assert_allclose(analytical, _reference_logp(data, **point), atol=1e-9)


def test_kind_survives_the_model_build(data):
    """The kind reaches the model's config; the model still defaults to numpyro."""
    model = analytical_model(data)

    assert model.model_config.decision_process_loglik_kind == "analytical"
    # base.sample() picks numpyro for an approx_differentiable model with a JAX
    # backend; the assembled RL Op is both, whatever the decision likelihood.
    assert model.loglik_kind == "approx_differentiable"
    assert model.model_config.backend == "jax"


def test_save_load_keeps_the_analytical_likelihood(data):
    """A pickled model rebuilds the analytical decision process, not the LAN."""
    model = analytical_model(data)
    expected = _observed_logp(model)(RW_DDM_TRUTH)
    pickled = cloudpickle.dumps(model)
    registry._SSM_LOGP_CACHE.clear()  # as in a fresh process

    restored = cloudpickle.loads(pickled)

    assert restored.model_config.decision_process_loglik_kind == "analytical"
    np.testing.assert_allclose(
        _observed_logp(restored)(RW_DDM_TRUTH), expected, atol=1e-12
    )


@pytest.mark.parametrize(
    ("model", "kind", "match"),
    [
        ("2AB_RW_Angle", "analytical", "has no analytical likelihood"),
        ("2AB_RW_DDM", "blackbox", "declares no `jax_loglik`"),
        ("2AB_RW_DDM", "bogus", "must be one of"),
    ],
)
def test_unusable_kinds_raise(model, kind, match):
    """A kind the decision process cannot provide in JAX is rejected up front."""
    with pytest.raises(ValueError, match=match):
        hssm.rl.get_rlssm_model_config(model, decision_process_loglik_kind=kind)


def test_kind_must_agree_with_model_config(data):
    """A conflicting kind next to model_config raises; an equal one is accepted."""
    config = hssm.rl.get_rlssm_model_config(
        "2AB_RW_DDM", decision_process_loglik_kind="analytical"
    )

    with pytest.raises(ValueError, match="conflicts with model_config"):
        hssm.rl.RLSSM(
            data,
            model_config=config,
            decision_process_loglik_kind="approx_differentiable",
        )
    hssm.rl.RLSSM(data, model_config=config, decision_process_loglik_kind="analytical")


def _register_rw_ddm(**kwargs):
    """Register an HSSM-side RW + ddm RLSSM."""
    hssm.rl.register_rlssm_model(
        name="rw_ddm",
        decision_process="ddm",
        learning_process={"v": registry._compute_v_annotated},
        learning_process_params=["rl_alpha", "scaler"],
        learning_process_bounds={"rl_alpha": (0.0, 1.0), "scaler": (0.0, 10.0)},
        learning_process_params_default=[0.2, 1.5],
        extra_fields=["feedback"],
        **kwargs,
    )


def _patch_ddm_entry(monkeypatch, kind, **extra):
    """Add *extra* keys to the ddm modelconfig's *kind* likelihood entry."""
    real = mc_module.get_default_model_config

    def patched(name):
        config = deepcopy(real(name))
        if name == "ddm":
            config["likelihoods"][kind].update(extra)
        return config

    monkeypatch.setattr(mc_module, "get_default_model_config", patched)


def test_custom_model_takes_bounds_from_the_analytical_entry():
    """A registered RLSSM on the analytical ddm uses its bounds and finite defaults."""
    _register_rw_ddm(decision_process_loglik_kind="analytical")

    config = hssm.rl.get_rlssm_model_config("rw_ddm")

    assert config.decision_process_loglik_kind == "analytical"
    assert {p: config.bounds[p] for p in "azt"} == {p: ddm_bounds[p] for p in "azt"}
    # RL defaults, then a, z, t: 1 above a lower-only bound, else the midpoint.
    assert config.params_default == [0.2, 1.5, 1.0, 0.5, 1.0]
    assert list(registry._SSM_LOGP_CACHE) == [("ddm", "analytical")]


def test_custom_model_kind_can_be_chosen_per_call():
    """A per-call kind overrides the registered one without changing the entry."""
    _register_rw_ddm()

    config = hssm.rl.get_rlssm_model_config(
        "rw_ddm", decision_process_loglik_kind="analytical"
    )

    assert config.decision_process_loglik_kind == "analytical"
    assert list(registry._SSM_LOGP_CACHE) == [("ddm", "analytical")]
    entry = registry._RLSSM_REGISTRY["rw_ddm"]
    assert entry.decision_process_loglik_kind == "approx_differentiable"


def test_decision_process_override_keeps_the_kind():
    """Overriding the decision process resolves it with the entry's kind."""
    _register_rw_ddm(decision_process_loglik_kind="analytical")

    config = hssm.rl.get_rlssm_model_config("rw_ddm", decision_process="ddm")

    assert {p: config.bounds[p] for p in "azt"} == {p: ddm_bounds[p] for p in "azt"}


def test_preset_keeps_the_ssms_bounds_under_analytical():
    """Presets keep ssms's parameter box and defaults whatever the kind."""
    assembled = rl.preset.get("2AB_RW_DDM").assemble(backend="jax")

    config = hssm.rl.get_rlssm_model_config(
        "2AB_RW_DDM", decision_process_loglik_kind="analytical"
    )

    assert config.bounds == dict(assembled.bounds)
    assert list(config.params_default) == list(assembled.params_default)


def test_ndt_edge_shift_comes_from_the_selected_kind(monkeypatch):
    """The support-edge declaration is read from the chosen likelihood entry."""
    shift = {"param": "a", "scale": 0.1}
    _patch_ddm_entry(monkeypatch, "analytical", ndt_edge_shift=shift)

    config = hssm.rl.RLSSMConfig.from_ssms_model(
        "2AB_RW_DDM", decision_process_loglik_kind="analytical"
    )

    assert config.ndt_edge_shift == shift


def test_entry_with_extra_fields_is_rejected(monkeypatch):
    """A decision process cannot be given the extra data columns it would need."""
    _patch_ddm_entry(monkeypatch, "analytical", extra_fields=["x"])

    with pytest.raises(ValueError, match="extra_fields"):
        hssm.rl.get_rlssm_model_config(
            "2AB_RW_DDM", decision_process_loglik_kind="analytical"
        )


def test_custom_paths_reject_unknown_kinds():
    """Registration and per-call overrides only accept HSSM's likelihood kinds."""
    with pytest.raises(ValueError, match="must be one of"):
        _register_rw_ddm(decision_process_loglik_kind="bogus")
    _register_rw_ddm()
    with pytest.raises(ValueError, match="must be one of"):
        hssm.rl.get_rlssm_model_config("rw_ddm", decision_process_loglik_kind="bogus")


def test_float32_gradients_are_finite(data):
    """In float32, the gradient is finite, including where t exceeds some rts."""
    rng = np.random.default_rng(12)
    with precision("float32"):
        logp_and_grad = _observed_logp(analytical_model(data), with_grad=True)
        for _ in range(50):
            point = {
                "rl_alpha": rng.uniform(0.05, 0.95),
                "scaler": rng.uniform(0.5, 8.0),
                "a": rng.uniform(0.5, 2.0),
                "z": rng.uniform(0.2, 0.8),
                "t": rng.uniform(0.0, 1.2 * data["rt"].min() + 0.2),
            }
            values = logp_and_grad({k: np.float32(v) for k, v in point.items()})
            assert all(np.all(np.isfinite(v)) for v in values)
