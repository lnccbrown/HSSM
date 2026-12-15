"""Simulates data with basic ssm_simulators."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from ssms.basic_simulators.simulator import simulator
from ssms.config import get_model_registry
from ssms.hssm_support import decorate_atomic_simulator

from .modelconfig import get_default_model_config, list_models


@decorate_atomic_simulator("circular_diffusion", choices=[], obs_dim=2)
def _sample_circular_diffusion(theta, random_state, n_replicas):
    """Draw uncensored RT/angle pairs for the model's predictive distribution."""
    from ssms.basic_simulators.circular_diffusion import sample_circular_diffusion

    return sample_circular_diffusion(theta, random_state, n_replicas)


def ssms_model_name(model: str) -> str:
    """Return the name of the `ssm_simulators` model that simulates `model`.

    A built-in HSSM model can name the simulator that reads the parameters as its
    likelihood does (`rv` in the config of its default likelihood), where that
    is not the `ssm_simulators` model of the same name: `full_ddm` names
    `full_ddm_rv`. Any other name is returned unchanged.
    """
    if model in list_models():
        likelihoods = get_default_model_config(model)["likelihoods"]
        rv = next(iter(likelihoods.values())).get("rv")
        if isinstance(rv, str):
            return rv
    return model


def simulate_data(
    model: str,
    theta: dict[str, ArrayLike] | list[float] | np.ndarray,
    size: int,
    random_state: int | None = None,
    output_df: bool = True,
    **kwargs,
) -> np.ndarray | pd.DataFrame:
    """Sample simulated data from specified distributions.

    Parameters
    ----------
    model
        A model name that must be known to `ssm_simulators`: one of its built-in
        models or a model registered with `ssms.config.register_model_config`.
        `ssms.config.get_model_registry().list_models()` lists them. A built-in
        HSSM model whose config names another simulator is simulated with that
        one: `full_ddm` with `ssm_simulators`' `full_ddm_rv`, which reads `sz` and
        `st` as the likelihoods of `full_ddm` do.
    theta
        Parameters of the process. Can be supplied as dictionary with parameter names as
        key and np.array or float as values. Can also be supplied as a list or 1D-array,
        however in this case the order of parameters is important and must match
        specifications [here](https://github.com/AlexanderFengler/
        ssm-simulators/blob/e09eb2528d885c7b3340516597849fff4d9a5bf8/ssms/config/config.py#L6).
        Parameters can be specificed 'trial-wise', by supplying 1D arrays of shape
        `size` to the dictionary, or by supplying a 2D array
        of shape `(size, n_parameters)` dicrectly.
    size
        The size of the data to be simulated. If `theta` is a 2D ArrayLike, this
        parameter indicates the size of data to be simulated for each trial.
    random_state : optional
        A random seed for reproducibility.
    output_df : optional
        If True, outputs a DataFrame with column names "rt", "response". Otherwise a
        2-column numpy array, by default True.
    kwargs : optional
        Other arguments passed to ssms.basic_simulators.simulator.

    Returns
    -------
    np.ndarray | pd.DataFrame
        An array or DataFrame with simulated data.
    """
    model = ssms_model_name(model)

    # The registry, not the `ssms.config.model_config` snapshot taken at import,
    # also knows models registered with `register_model_config`.
    registry = get_model_registry()
    if not registry.has_model(model):
        raise ValueError(f"model must be one of {registry.list_models()}.")

    # The analytical Poisson-race likelihood assumes exact race finishing times.
    # ssms defaults to smooth_unif=True; override to False unless the caller
    # explicitly requests otherwise.
    if model == "poisson_race" and "smooth_unif" not in kwargs:
        kwargs["smooth_unif"] = False

    if model == "circular_diffusion" and isinstance(theta, dict):
        # HSSM names the Cartesian components v_x/v_y; ssms uses vx/vy.
        theta = theta.copy()
        for public, internal in (("v_x", "vx"), ("v_y", "vy")):
            if public in theta:
                if internal in theta:
                    raise ValueError(
                        f"Specify only one of {public!r} and {internal!r}."
                    )
                theta[internal] = theta.pop(public)

    sims = simulator(
        theta,
        model=model,
        n_samples=size,
        random_state=random_state,
        **kwargs,
    )

    rts = np.squeeze(sims["rts"]).reshape(-1)
    responses = np.squeeze(sims["choices"]).reshape(-1)

    sims_array = np.column_stack([rts, responses])

    if output_df:
        return pd.DataFrame(sims_array, columns=["rt", "response"])

    return sims_array
