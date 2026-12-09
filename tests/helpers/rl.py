"""Models, data and setup shared by the RL unit and integration tests."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytensor
import pytest
from ssms import rl
from ssms.rl.env import Bandit
from ssms.rl.learning import RescorlaWagnerRaceDrifts

import hssm
from hssm.rl import RLSSMConfig, registry
from hssm.rl.likelihoods.two_armed_bandit import compute_v_subject_wise
from hssm.utils import annotate_function

RLDM_DATA = Path(__file__).parents[1] / "fixtures" / "rldm_data.npy"

# Generating parameters for the 2AB_RW_DDM preset with the analytical likelihood.
RW_DDM_TRUTH = {"rl_alpha": 0.3, "scaler": 3.0, "a": 1.2, "z": 0.5, "t": 0.3}

# Generating parameters for the Rescorla-Wagner + LBA bandit from `rw_lba`.
RW_LBA_TRUTH = {"rl_alpha": 0.3, "scaler": 3.0, "A": 0.3, "b": 0.6}

# Annotate the RL learning function: maps
#   (rl_alpha, scaler, response, feedback) -> v
compute_v_annotated = annotate_function(
    inputs=["rl_alpha", "scaler", "response", "feedback"],
    outputs=["v"],
)(compute_v_subject_wise)


@annotate_function(
    inputs=["v", "a", "z", "t", "theta", "rt", "response"],
    outputs=["logp"],
    computed={"v": compute_v_annotated},
)
def dummy_ssm_logp(lan_matrix: jnp.ndarray) -> jnp.ndarray:
    """Return per-trial log-probabilities (column-sum); structural tests only."""
    # Return 1D (N,) — PyTensor declares the Op output as pt.vector(), so
    # gradients arrive as (N,). A (N,1) return causes a VJP shape mismatch.
    return jnp.sum(lan_matrix, axis=1)


@contextmanager
def precision(dtype):
    """Switch PyTensor and JAX to ``dtype``, then restore the previous settings."""
    prev_floatx = pytensor.config.floatX
    prev_jax_x64 = jax.config.read("jax_enable_x64")
    hssm.set_floatX(dtype)
    try:
        yield
    finally:
        hssm.set_floatX(prev_floatx)
        jax.config.update("jax_enable_x64", prev_jax_x64)


def isolate_registries(
    monkeypatch: pytest.MonkeyPatch, *, keep_logp_cache: bool = False
) -> None:
    """Give the test private copies of the RL registries.

    The logp cache starts empty unless ``keep_logp_cache`` is set, in which case
    the test gets a copy of the current one.
    """
    monkeypatch.setattr(registry, "_SSM_REGISTRY", deepcopy(registry._SSM_REGISTRY))
    monkeypatch.setattr(registry, "_RLSSM_REGISTRY", deepcopy(registry._RLSSM_REGISTRY))
    monkeypatch.setattr(
        registry,
        "_SSM_LOGP_CACHE",
        dict(registry._SSM_LOGP_CACHE) if keep_logp_cache else {},
    )


def load_rldm_data() -> pd.DataFrame:
    """Load the RLDM fixture dataset (balanced panel)."""
    raw = np.load(RLDM_DATA, allow_pickle=True).item()
    return pd.DataFrame(raw["data"])


def make_rlssm_config() -> RLSSMConfig:
    """Minimal but valid RLSSMConfig for the RLDM fixture dataset."""
    return RLSSMConfig(
        model_name="rldm_test",
        loglik_kind="approx_differentiable",
        decision_process="angle",
        decision_process_loglik_kind="approx_differentiable",
        learning_process_kind="blackbox",
        list_params=["rl_alpha", "scaler", "a", "theta", "t", "z"],
        params_default=[0.1, 1.0, 1.0, 0.0, 0.3, 0.5],
        bounds={
            "rl_alpha": (0.0, 1.0),
            "scaler": (0.0, 10.0),
            "a": (0.1, 3.0),
            "theta": (-0.1, 0.1),
            "t": (0.001, 1.0),
            "z": (0.1, 0.9),
        },
        learning_process={"v": compute_v_annotated},
        response=["rt", "response"],
        choices=[0, 1],
        extra_fields=["feedback"],
        ssm_logp_func=dummy_ssm_logp,
    )


def analytical_model(data, **kwargs):
    """Build the 2AB_RW_DDM RLSSM with the analytical decision likelihood."""
    return hssm.rl.RLSSM(
        data,
        model="2AB_RW_DDM",
        decision_process_loglik_kind="analytical",
        p_outlier=None,
        **kwargs,
    )


def rw_lba(n: int) -> rl.ModelConfig:
    """Return an n-armed Bernoulli bandit with an RW learner and an n-choice LBA."""
    return rl.ModelConfig(
        model_name=f"{n}AB_RW_LBA{n}",
        description=f"{n}-armed bandit, Rescorla-Wagner learner, LBA{n}.",
        decision_process=f"lba{n}",
        learning_process=RescorlaWagnerRaceDrifts(n_actions=n, initial_q=0.5),
        task_environment=Bandit.bernoulli(
            probabilities=list(np.linspace(0.8, 0.2, n)),
            response_labels=list(range(n)),
        ),
    )


def simulate_rw_lba(n, n_trials, n_participants, seed):
    """Simulate the `rw_lba` bandit at `RW_LBA_TRUTH`."""
    return rl.Simulator(rw_lba(n)).simulate(
        theta=RW_LBA_TRUTH,
        n_trials=n_trials,
        n_participants=n_participants,
        random_state=seed,
    )


def rw_lba_model(n, data, **kwargs):
    """Build the RLSSM for `rw_lba` with the analytical LBA likelihood."""
    config = hssm.rl.RLSSMConfig.from_ssms_model(
        rw_lba(n), decision_process_loglik_kind="analytical"
    )
    return hssm.rl.RLSSM(data, model_config=config, p_outlier=None, **kwargs)
