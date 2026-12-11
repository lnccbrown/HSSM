"""Regime plots per participant: ``RSSSM.plot_participant_regimes`` (#957, PR 10).

The plots render one panel per participant under partial pooling, no pooling
with a transition matrix per participant, and full pooling, titled with each
participant's own posterior means.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest
import xarray as xr

import hssm
from hssm.hmm import LogisticNormalTransitions, PartialPooling

from .conftest import make_panel

matplotlib.use("Agg")

pytestmark = pytest.mark.usefixtures("pin_float64")

N_PEOPLE, T_EACH, K = 3, 25, 2
LEAD = (2, 4)  # chains, draws


@pytest.fixture(scope="module")
def panel():
    """Three participants of DDM data, labelled 10, 11 and 12."""
    data = make_panel(N_PEOPLE, T_EACH, seed=3)
    data["participant_id"] += 10
    return data


@pytest.fixture(autouse=True)
def _close_figures():
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


def _posterior(person, switching=("v",), per_person_P=False, seed=0):
    """Return a hand-built posterior, ``person`` parameters per participant."""
    rng = np.random.default_rng(seed)
    low_high = {"v": (-0.5, 1.5), "a": (0.8, 1.3), "z": (0.4, 0.6), "t": (0.05, 0.15)}
    data = {}
    for name in ("v", "a", "z", "t"):
        regime = (K,) if name in switching else ()
        lead = LEAD + ((N_PEOPLE,) if name in person else ())
        x = rng.uniform(*low_high[name], size=lead + regime)
        if name == "v":
            x = np.sort(x, axis=-1)
        dims = ("chain", "draw") + (("p",) if name in person else ())
        dims += (f"{name}_dim",) if regime else ()
        data[name] = (dims, x)
    P_lead = LEAD + ((N_PEOPLE,) if per_person_P else ())
    stay = rng.uniform(0.8, 0.95, size=P_lead + (K,))
    P = np.stack([stay, 1 - stay], axis=-1)
    P[..., 1, :] = P[..., 1, ::-1].copy()
    P_dims = ("chain", "draw") + (("p",) if per_person_P else ()) + ("P0", "P1")
    data["P"] = (P_dims, P)
    return xr.DataTree.from_dict({"posterior": xr.Dataset(data)})


def _titles(fig):
    return [ax.get_title(loc="left") for ax in fig.axes if ax.get_visible()]


def test_partial_pooling_draws_one_titled_panel_per_participant(panel):
    """Every participant gets a panel with the means of their pooled values."""
    pooled = ("v", "a", "z", "t")
    model = hssm.RSSSM(
        data=panel,
        model="ddm",
        K=K,
        switching_params=["v", "a"],
        pooling=PartialPooling(params=pooled),
    )
    idata = _posterior(pooled, switching=("v", "a"))
    truth = np.zeros((N_PEOPLE, T_EACH), dtype=int)
    truth[:, T_EACH // 2 :] = 1
    fig = model.plot_participant_regimes(
        idata=idata, true_regimes=truth, n_draws=4, seed=1
    )
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert len(axes) == N_PEOPLE
    assert all(len(ax.collections) == K and len(ax.get_lines()) == 1 for ax in axes)
    titles = _titles(fig)
    v_mean = idata["posterior"]["v"].values.mean(axis=(0, 1))
    for n, title in enumerate(titles):
        assert title.startswith(f"participant {10 + n}: v (")
        assert f"{v_mean[n, 1]:.2f}" in title
        assert "z " in title and "t " in title and "P(stay)" not in title


def test_per_person_transitions_show_each_participants_stay(panel):
    """With one P per participant, the titles add each P(stay) per regime."""
    model = hssm.RSSSM(
        data=panel,
        model="ddm",
        K=K,
        switching_params=["v"],
        pooling="none",
        transition_prior=LogisticNormalTransitions(),
    )
    idata = _posterior(("v", "a", "z", "t"), per_person_P=True)
    regimes = model.infer_regimes(idata, n_draws=4, seed=2)
    fig = model.plot_participant_regimes(regimes, participants=[2, 0], idata=idata)
    titles = _titles(fig)
    stay = np.diagonal(
        idata["posterior"]["P"].values.mean(axis=(0, 1)), axis1=-2, axis2=-1
    )
    assert [t.split(":")[0] for t in titles] == ["participant 12", "participant 10"]
    assert f"P(stay) ({stay[2, 0]:.2f}, {stay[2, 1]:.2f})" in titles[0]


def test_full_pooling_names_the_participant_only(panel):
    """Without per-participant parameters the titles name the participant."""
    model = hssm.RSSSM(
        data=panel, model="ddm", K=K, switching_params=["v"], pooling="full"
    )
    idata = _posterior(())
    fig = model.plot_participant_regimes(idata=idata, n_draws=4, seed=3, ncols=2)
    assert _titles(fig) == [f"participant {10 + n}" for n in range(N_PEOPLE)]
    assert len(fig.axes) == 4 and not fig.axes[-1].get_visible()


def test_bad_participants_raise(panel):
    """Indices outside 0..N-1, an empty selection and ncols < 1 raise."""
    model = hssm.RSSSM(
        data=panel, model="ddm", K=K, switching_params=["v"], pooling="full"
    )
    regimes = model.infer_regimes(_posterior(()), n_draws=4, seed=3)
    with pytest.raises(ValueError, match="from 0 to 2"):
        model.plot_participant_regimes(regimes, participants=[3])
    with pytest.raises(ValueError, match="empty"):
        model.plot_participant_regimes(regimes, participants=[])
    with pytest.raises(ValueError, match="ncols"):
        model.plot_participant_regimes(regimes, ncols=0)
