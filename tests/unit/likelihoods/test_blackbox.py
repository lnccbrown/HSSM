"""The blackbox likelihoods wrap hddm_wfpt and translate HSSM's conventions."""

import numpy as np
from hddm_wfpt import wfpt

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


def _hddm_full_ddm(data: np.ndarray, sz: float, st: float) -> np.ndarray:
    """Call hddm_wfpt directly, with its own (full-width) sz and st."""
    size = len(data)
    theta = {
        name: np.full(size, value)
        for name, value in (FULL_DDM | {"sz": sz, "st": st}).items()
    }
    theta["a"] = theta["a"] * 2  # hddm_wfpt's a is the boundary separation
    logp = wfpt.wiener_logp_array(x=data[:, 0] * data[:, 1], err=1e-8, **theta)
    return np.where(np.isfinite(logp), logp, -66.1)


def test_full_ddm_reads_sz_and_st_as_half_widths():
    """logp_full_ddm at (sz, st) is hddm_wfpt at (2 * sz, 2 * st) (#1564)."""
    data = _grid_data()
    logp = logp_full_ddm(data, *FULL_DDM.values())

    np.testing.assert_array_equal(
        logp, _hddm_full_ddm(data, sz=2 * FULL_DDM["sz"], st=2 * FULL_DDM["st"])
    )
    # The values passed through unchanged give another likelihood, so the two
    # readings cannot be confused on this grid.
    assert not np.allclose(
        logp, _hddm_full_ddm(data, sz=FULL_DDM["sz"], st=FULL_DDM["st"])
    )

    # The support starts at t - st: 0.3 here.
    below_edge = data[:, 0] <= FULL_DDM["t"] - FULL_DDM["st"]
    assert below_edge.any()
    assert np.all(logp[below_edge] == -66.1)
    assert np.all(logp[~below_edge] > -66.1)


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
