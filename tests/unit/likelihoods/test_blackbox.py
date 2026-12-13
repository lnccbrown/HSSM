"""The blackbox likelihoods wrap hddm_wfpt and translate HSSM's conventions."""

import numpy as np

from hssm.likelihoods.blackbox import logp_ddm_bbox, logp_full_ddm

# v, a, z, t, sz, sv, st
FULL_DDM = dict(v=1.0, a=1.2, z=0.5, t=0.5, sz=0.2, sv=0.5, st=0.2)


def _grid_data() -> np.ndarray:
    """Response times from below t - st to well above t, for both responses.

    The grid steps over the edge at t - st = 0.3 without a point on it.
    """
    rt = np.tile(np.linspace(0.225, 2.025, 37), 2)
    response = np.repeat([-1.0, 1.0], 37)
    return np.column_stack([rt, response])


def test_blackbox_likelihoods_accept_keyword_parameters():
    """hddm_to_hssm passes keyword parameters on by name (#1564)."""
    data = _grid_data()

    np.testing.assert_array_equal(
        logp_full_ddm(data, **FULL_DDM), logp_full_ddm(data, *FULL_DDM.values())
    )
    np.testing.assert_array_equal(
        logp_ddm_bbox(data, 1.0, 1.2, z=0.5, t=0.5),
        logp_ddm_bbox(data, 1.0, 1.2, 0.5, 0.5),
    )
