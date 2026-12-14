"""Helpers shared by unit and integration tests."""

from bambi.backend.pymc.utils import LocScaleTransform


def noncentered_rvs(pymc_model) -> set[str]:
    """Names of the free RVs bambi samples non-centered.

    bambi samples a non-centered group term through a ``LocScaleTransform`` on
    the term's own RV, not through a separate ``*_offset`` RV.
    """
    return {
        rv.name
        for rv, transform in pymc_model.rvs_to_transforms.items()
        if isinstance(transform, LocScaleTransform)
    }
