import numpy as np  # noqa: D100

from .._types import DefaultConfig
from ..likelihoods.analytical import (
    ddm_sdv_bounds,
)
from ..likelihoods.blackbox import logp_full_ddm


def get_full_ddm_config() -> DefaultConfig:
    """
    Get the default configuration for the Full Drift Diffusion Model (FDDM).

    The seven-parameter DDM with trial-to-trial variability in drift (``sv``),
    starting point (``sz``) and non-decision time (``st``). It has two
    likelihoods:

    - ``blackbox`` (the default): HDDM's numerical integration (``hddm_wfpt``).
      It has no gradient, so the model samples with a slice sampler.
    - ``approx_differentiable``: a likelihood approximation network
      (``full_ddm_lan.onnx``), so the model samples with NUTS. Its parameter
      bounds are the network's training box, which is the ``full_ddm_lan``
      config in ``ssm-simulators``.

    The variability parameters mean the same under both likelihoods and in the
    simulator (``cssm.full_ddm_rv``):

    - ``sz`` is the HALF-width of the uniform starting-point kernel as a
      fraction of the boundary separation (``z ± sz``). HDDM reads ``sz`` as
      the full width (``z ± sz/2``), so ``sz_hddm = 2 * sz``.
    - ``st`` is the HALF-width of the uniform non-decision-time kernel
      (``t ± st``), so the support starts at ``t - st``. HDDM reads ``st`` as
      the full width (``t ± st/2``), so ``st_hddm = 2 * st``.
    - ``sv`` is the standard deviation of the Normal drift kernel, as in
      ``ddm_sdv`` and HDDM.

    ``logp_full_ddm`` applies the two factors of 2 in front of ``hddm_wfpt``.
    Up to HSSM 0.6.0 the blackbox likelihood read ``sz`` and ``st`` as HDDM's
    full widths.

    The two likelihoods differ where the non-decision-time kernel reaches below
    zero (``st > t``): ``hddm_wfpt`` assigns no density there, while the
    network's training box includes such values (``t`` from 0.25, ``st`` up to
    0.35) and the network returns finite values for them.

    ``sz`` is not well recovered from a design with one task condition: there
    its posterior stays close to the prior, so fix it or treat it as a
    nuisance parameter. It is reasonably recovered when several difficulty
    conditions share ``z`` and ``sz`` and only ``v`` varies with difficulty,
    as in Ratcliff and Rouder's (1998) design (squared correlation of estimate
    with truth 0.90 over 20 simulated datasets with the network likelihood;
    see the network's model card). Boehm et al. (2018) describe the general
    difficulty of estimating the across-trial variability parameters. Under
    the network likelihood ``sv`` is bounded below at 0.3, the floor of the
    training box: below it ``sv`` is not identifiable at ordinary trial
    counts.

    Returns
    -------
    DefaultConfig
        A dictionary containing the default configuration settings for the FDDM,
        including response variables, model parameters, choices, description,
        and likelihood specifications.
    """
    return {
        "response": ["rt", "response"],
        "list_params": ["v", "a", "z", "t", "sz", "sv", "st"],
        "choices": [-1, 1],
        "description": "The full Drift Diffusion Model (DDM)",
        "likelihoods": {
            # Listed first, so it is the default (see Config.from_defaults).
            "blackbox": {
                "loglik": logp_full_ddm,
                "backend": None,
                "bounds": ddm_sdv_bounds | {"sz": (0, np.inf), "st": (0, np.inf)},
                "default_priors": {
                    "t": {
                        "name": "HalfNormal",
                        "sigma": 2.0,
                    },
                },
                "extra_fields": None,
                # logp_full_ddm reads st as the half-width; the support starts
                # at t - st.
                "ndt_edge_shift": {"param": "st", "scale": 1.0},
                # ssms' "full_ddm_rv" (cssm.full_ddm_rv) reads sz and st as this
                # likelihood does. Its "full_ddm" (cssm.full_ddm) reads sz in
                # evidence units.
                "rv": "full_ddm_rv",
            },
            "approx_differentiable": {
                "loglik": "full_ddm_lan.onnx",
                "backend": "jax",
                "default_priors": {},
                # These are the LAN's training box, not modelling choices: the
                # network is only defined on the region it was trained on, and
                # HSSM uses these bounds to keep sampling inside it. ``sv``
                # starts at 0.3 and ``st`` reaches 0.35 for that reason alone;
                # the blackbox likelihood is unbounded there.
                "bounds": {
                    "v": (-3.0, 3.0),
                    "a": (0.3, 2.5),
                    "z": (0.3, 0.7),
                    "t": (0.25, 2.25),
                    "sz": (1e-3, 0.2),
                    "sv": (0.3, 2.5),
                    "st": (1e-3, 0.35),
                },
                "extra_fields": None,
                # ssms draws the non-decision time as t + U(-st, st): st is the
                # half-width, so the support starts at t - st.
                "ndt_edge_shift": {"param": "st", "scale": 1.0},
                # The ssms model the network was trained on: cssm.full_ddm_rv on
                # the box above.
                "rv": "full_ddm_lan",
            },
        },
    }
