"""Configuration and shared fixtures for the HSSM test suite."""

import gc
import logging
import os
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import arviz as az
import jax
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime
import pandas as pd
import pytest
import xarray as xr
from ssms.basic_simulators.simulator import simulator
from ssms.config import ModelConfigBuilder, get_model_registry, register_model_config

import hssm

_memory_logger = logging.getLogger("hssm.tests.memory")

MIB = 1024 * 1024
_PSUTIL_AVAILABLE = True

FIXTURES = Path(__file__).parent / "fixtures"
# The participants the end-to-end cartoon tests keep (see the cartoon fixtures).
CARTOON_PARTICIPANTS = [0, 1]


@pytest.fixture(autouse=True)
def _slow_test_memory(request):
    """Reclaim backend memory after each slow test and optionally log RSS.

    Slow tests repeatedly build PyMC models and sample with the JAX, numpyro and
    pytensor backends, which allocate native memory (compiled functions, device
    buffers) that Python allocators never see. Without releasing it between tests
    a serial run grows RSS until the process is OOM-killed. Gated on the ``slow``
    marker so the fast suite is unaffected, and applies wherever the slow test
    lives (not just ``tests/slow/``).

    Figures are the exception: they are closed after every test, slow or not. A
    figure left open stays the current axes for the next test on the same worker,
    and a plot call without ``ax`` then draws on it.

    Reclamation and RSS logging live in one fixture on purpose: two separate
    autouse fixtures have no guaranteed teardown order, so the logged RSS could
    be sampled either before or after cleanup. Here the sequence is explicit:
    end-of-test RSS (the leak-hunting signal) is sampled first, then cleanup
    runs, then post-cleanup RSS is sampled to show how much was freed. RSS
    logging is opt-in via ``HSSM_TEST_RSS_LOG`` because JAX and pytensor allocate
    outside the Python heap, which allocation-only profilers miss. The lines are
    INFO, so also pass ``--log-cli-level=INFO`` (CI's slow step does).
    """
    global _PSUTIL_AVAILABLE

    is_slow = request.node.get_closest_marker("slow") is not None
    log_rss = is_slow and os.environ.get("HSSM_TEST_RSS_LOG", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    process = None
    rss_before = 0
    if log_rss and _PSUTIL_AVAILABLE:
        try:
            import psutil

            process = psutil.Process()
            rss_before = process.memory_info().rss
        except ImportError:
            _PSUTIL_AVAILABLE = False
            _memory_logger.warning("psutil not installed; skipping RSS logging.")

    yield

    if not is_slow:
        plt.close("all")
        return

    # Sample RSS at end of test (before reclaiming). This is a point-in-time
    # reading, not a peak — the process may have used more RSS earlier.
    rss_end = process.memory_info().rss if process is not None else None

    plt.close("all")
    jax.clear_caches()
    gc.collect()

    if process is None:
        return

    rss_post_cleanup = process.memory_info().rss
    _memory_logger.info(
        "RSS %s: start=%.1f MiB end=%.1f MiB post_cleanup=%.1f MiB "
        "(test delta=%+.1f MiB, freed=%+.1f MiB)",
        request.node.nodeid,
        rss_before / MIB,
        rss_end / MIB,
        rss_post_cleanup / MIB,
        (rss_end - rss_before) / MIB,
        (rss_end - rss_post_cleanup) / MIB,
    )


@pytest.fixture(scope="module")
def data_ddm():
    """Return DDM simulation data."""
    v_true, a_true, z_true, t_true = [0.5, 1.5, 0.5, 0.5]
    obs_ddm = simulator([v_true, a_true, z_true, t_true], model="ddm", n_samples=100)
    obs_ddm = np.column_stack([obs_ddm["rts"][:, 0], obs_ddm["choices"][:, 0]])
    data = pd.DataFrame(obs_ddm, columns=["rt", "response"])

    return data


@pytest.fixture(scope="module")
def data_angle():
    """Return Angle simulation data."""
    v_true, a_true, z_true, t_true, theta_true = [0.5, 1.5, 0.5, 0.5, 0.3]
    obs_angle = simulator(
        [v_true, a_true, z_true, t_true, theta_true], model="angle", n_samples=100
    )
    obs_angle = np.column_stack([obs_angle["rts"][:, 0], obs_angle["choices"][:, 0]])
    data = pd.DataFrame(obs_angle, columns=["rt", "response"])
    return data


@pytest.fixture(scope="module")
def data_ddm_reg():
    """Return DDM simulation data with regression."""
    # Generate some fake simulation data
    rng = np.random.default_rng(seed=42)
    intercept = 1.5
    x = rng.uniform(-0.5, 0.5, size=250)
    y = rng.uniform(-0.5, 0.5, size=250)

    v = intercept + 0.8 * x + 0.3 * y
    true_values = np.column_stack(
        [v, np.repeat([[1.5, 0.5, 0.5]], axis=0, repeats=250)]
    )

    dataset_reg_v = hssm.simulate_data(
        model="ddm",
        theta=true_values,
        size=1,
    )

    dataset_reg_v["x"] = x
    dataset_reg_v["y"] = y

    return dataset_reg_v


@pytest.fixture(scope="module")
def data_ddm_reg_va():
    """Return DDM simulation data with regression on v and a."""
    # Generate some fake simulation data
    rng = np.random.default_rng(seed=42)
    intercept = 1.5
    intercept_a = 1.0
    x = rng.uniform(-0.5, 0.5, size=100)
    y = rng.uniform(-0.5, 0.5, size=100)

    m = rng.uniform(-0.5, 0.5, size=100)
    n = rng.uniform(-0.5, 0.5, size=100)

    v = intercept + 0.8 * x + 0.3 * y
    a = intercept_a + 0.1 * m + 0.1 * n
    true_values = np.column_stack([v, a, np.repeat([[0.5, 0.5]], axis=0, repeats=100)])

    dataset_reg_va = hssm.simulate_data(
        model="ddm",
        theta=true_values,
        size=1,  # Generate one data point for each of the 100 sets of true values
    )

    dataset_reg_va["x"] = x
    dataset_reg_va["y"] = y
    dataset_reg_va["m"] = m
    dataset_reg_va["n"] = n

    return dataset_reg_va


@pytest.fixture
def fixture_path():
    """Return the shared test fixtures directory.

    Use this instead of deriving the path from ``__file__`` so that moving a
    test file between ``tests/`` subdirectories does not break it.
    """
    return FIXTURES


@pytest.fixture(scope="session")
def cpn_onnxruntime():
    """Return an onnxruntime oracle for the ``ddm_cpn.onnx`` fixture.

    The returned function evaluates the choice-probability network directly on
    ``(n, 5)`` rows ``[v, a, z, t, choice]`` (its contract since #1324) and
    returns the ``n`` log-probabilities, independently of HSSM's JAX/PyTensor
    wrappers, so tests can pin the input layout those wrappers build.
    """
    session = onnxruntime.InferenceSession(str(FIXTURES / "ddm_cpn.onnx"))
    name = session.get_inputs()[0].name

    def evaluate(rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.float32)
        return np.array(
            [session.run(None, {name: row[None, :]})[0].item() for row in rows]
        )

    return evaluate


@pytest.fixture
def registered_ssms_model():
    """Register a DDM copy in ssm-simulators' model registry; return its config.

    The model is registered after import, so it is in the registry but not in
    the ``ssms.config.model_config`` snapshot, like a user's own model (#1467).
    Its bounds are narrower than the DDM's so tests can tell them apart.
    """
    name = "ddm_registered_1467"
    config = ModelConfigBuilder.from_model(
        "ddm",
        name=name,
        param_bounds=[[-2.0, 0.5, 0.2, 0.1], [2.0, 2.0, 0.8, 1.5]],
    )
    register_model_config(name, config)
    yield config
    # ssms has no public way to unregister a model.
    get_model_registry()._configs.pop(name, None)


@pytest.fixture
def cav_dt():
    """Return Cavanagh idata."""
    return az.from_netcdf(FIXTURES / "cavanagh_idata.nc")


@pytest.fixture
def posterior():
    """Return posterior predictive."""
    return xr.load_dataarray(FIXTURES / "cavanagh_idata_pps.nc")


@pytest.fixture
def cavanagh_test():
    """Return Cavanagh test data."""
    return pd.read_csv(FIXTURES / "cavanagh_theta_test.csv", index_col=None)


@pytest.fixture
def basic_hssm_model():
    """Return a basic HSSM model."""
    cav_data = hssm.load_data("cavanagh_theta")
    basic_hssm_model = hssm.HSSM(
        data=cav_data,
        process_initvals=True,
        link_settings="log_logit",
        model="angle",
        include=[
            {
                "name": "v",
                "formula": "v ~ 1 + C(stim)",
            }
        ],
    )
    return basic_hssm_model


# Cartoon plot fixtures. The end-to-end cartoon tests check the pipeline (facets,
# groups, prior/posterior, uncertainty modes), not the simulations, so they run
# on two participants by two stimuli with a few trials each; the renderers are
# covered with hand-built frames in tests/unit/plotting/test_model_cartoon.py.


def _cartoon_data(data, stims, trials, by=()):
    """Keep two participants and `stims`, with `trials` per cell of `by`."""
    kept = data[data["participant_id"].isin(CARTOON_PARTICIPANTS)]
    kept = kept[kept["stim"].isin(stims)]
    cells = ["participant_id", "stim", *by]
    return kept.groupby(cells, group_keys=False).head(trials).reset_index(drop=True)


def _cartoon_posterior(path, stim_dim, stims):
    """Load a fitted posterior and keep the levels `_cartoon_data` keeps.

    `stims` are the non-reference levels of the stimulus term. The other
    groups describe the full data set, so only the posterior is kept.
    """
    posterior = az.from_netcdf(path)["posterior"].to_dataset()
    posterior = posterior.sel(
        participant_id__factor_dim=[str(p) for p in CARTOON_PARTICIPANTS],
        **{stim_dim: stims},
    )
    return xr.DataTree.from_dict({"posterior": posterior})


@pytest.fixture
def cartoon_test_data(cavanagh_test):
    """Return the Cavanagh test data cut down for cartoon plots."""
    return _cartoon_data(cavanagh_test, ["LL", "WL"], trials=10, by=["dbs"])


@pytest.fixture
def cav_model_cartoon(cartoon_test_data):
    """Return a Cavanagh model for cartoon plots."""
    cav_model = hssm.HSSM(
        model="ddm",
        data=cartoon_test_data,
        include=[
            {
                "name": "v",
                "prior": {
                    "Intercept": {"name": "Normal", "mu": 0.0, "sigma": 1.5},
                },
                "formula": "v ~ 1 + stim",
                "link": "identity",
            },
            {
                "name": "a",
                "prior": {
                    "Intercept": {"name": "Normal", "mu": 1.5, "sigma": 0.5},
                },
                "formula": "a ~ 1 + (1|participant_id)",
                "link": "identity",
            },
        ],
        p_outlier=0.00,
    )

    cav_model._inference_obj = _cartoon_posterior(
        FIXTURES / "idata_cavanagh_cartoon.nc", "v_stim_dim", ["WL"]
    )
    return cav_model


@pytest.fixture
def intercept_only_ddm_cartoon(cartoon_test_data):
    """Intercept-only DDM model (no regression covariates).

    This covers the case where Bambi >= 0.17 returns scalar deterministics
    with shape (1,) instead of (n_obs,), which previously caused a
    dimensionality error in attach_trialwise_params_to_df.
    """
    model = hssm.HSSM(
        model="ddm",
        data=cartoon_test_data,
        p_outlier=0.00,
    )

    # Attach a minimal mock posterior so plot_model_cartoon can proceed
    # without requiring actual MCMC sampling.
    posterior = xr.Dataset(
        {
            "v_Intercept": (["chain", "draw"], np.array([[0.5, 0.6]])),
            "a_Intercept": (["chain", "draw"], np.array([[1.4, 1.5]])),
            "z_Intercept": (["chain", "draw"], np.array([[0.5, 0.5]])),
            "t_Intercept": (["chain", "draw"], np.array([[0.3, 0.3]])),
        },
        coords={"chain": [0], "draw": [0, 1]},
    )
    model._inference_obj = xr.DataTree.from_dict({"posterior": posterior})
    return model


@pytest.fixture
def minimal_posterior_datatree():
    """Return a factory for compact posterior DataTrees."""

    def _make(
        include_posterior_predictive=False,
        posterior_var="v",
        posterior_values=None,
    ):
        posterior_values = (
            np.array([[0.4, 0.6]]) if posterior_values is None else posterior_values
        )
        groups = {
            "posterior": xr.Dataset(
                {posterior_var: (("chain", "draw"), posterior_values)},
                coords={"chain": [0], "draw": [0, 1]},
            )
        }
        if include_posterior_predictive:
            groups["posterior_predictive"] = xr.Dataset(
                {"prediction": (("chain", "draw"), np.array([[-1.0, -1.0]]))},
                coords={"chain": [0], "draw": [0, 1]},
            )
        return xr.DataTree.from_dict(groups)

    return _make


@pytest.fixture
def race_model_cartoon():
    """Return a race model for cartoon plots."""
    race_data = _cartoon_data(
        pd.read_csv(FIXTURES / "data_race.csv"), ["high", "low"], trials=20
    )
    race_model = hssm.HSSM(
        model="race_no_bias_angle_4",
        data=race_data,
        include=[
            {
                "name": "v0",
                "prior": {
                    "Intercept": {"name": "Normal", "mu": 0.0, "sigma": 1.5},
                },
                "formula": "v0 ~ 1 + stim",
                "link": "identity",
            },
            {
                "name": "a",
                "prior": {
                    "Intercept": {"name": "Normal", "mu": 1.5, "sigma": 0.5},
                },
                "formula": "a ~ 1 + (1|participant_id)",
                "link": "identity",
            },
        ],
        p_outlier=0.00,
    )
    race_model._inference_obj = _cartoon_posterior(
        FIXTURES / "test_idata_race.nc", "v0_stim_dim", ["low"]
    )
    return race_model


# Only useful if running tests serially
def pytest_collection_modifyitems(config, items):
    """Reorder tests so fast tests run before slow tests."""
    slow_tests = [item for item in items if "slow" in item.keywords]
    fast_tests = [item for item in items if "slow" not in item.keywords]

    # Reorder items so fast tests run first, then slow tests
    items[:] = fast_tests + slow_tests


def _block_hf_hub_download(mp: pytest.MonkeyPatch, when: str) -> None:
    """Make HSSM's Hugging Face Hub download raise instead of using the network."""

    def _blocked(*args, **kwargs):
        raise RuntimeError(
            f"Hugging Face Hub download of {kwargs.get('filename')!r} {when}; "
            "load the local copy from tests/fixtures instead (see #1061)."
        )

    mp.setattr("hssm.distribution_utils.onnx_utils.model.hf_hub_download", _blocked)


@pytest.hookimpl(wrapper=True)
def pytest_collection():
    """Block Hugging Face Hub downloads while test modules are imported.

    pytest-timeout only times test execution, so a download that stalls during
    collection hangs the CI job until the workflow timeout (#1061).
    """
    with pytest.MonkeyPatch.context() as mp:
        _block_hf_hub_download(mp, "during test collection")
        return (yield)


@pytest.fixture
def no_hf_hub_download(monkeypatch):
    """Fail the test if it downloads from the Hugging Face Hub."""
    _block_hf_hub_download(monkeypatch, "in a test that must use local fixtures")
