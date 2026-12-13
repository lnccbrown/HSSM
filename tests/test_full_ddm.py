"""`full_ddm` is one model with two likelihood kinds (#1564).

The network tests download `full_ddm_lan.onnx` from the Hugging Face Hub when
the model is built.
"""

import warnings

import numpy as np
import pymc as pm
import pytest

import hssm
from hssm.distribution_utils import make_distribution_for_supported_model
from hssm.likelihoods.blackbox import logp_full_ddm

# The parameters of the reproduction in #1564; they lie in the network's
# training box.
THETA = dict(v=3.0, a=0.3, z=0.5, t=0.5, sz=1e-3, sv=0.3, st=0.2)


@pytest.fixture(scope="module")
def data_full_ddm():
    return hssm.simulate_data("full_ddm", theta=THETA, size=50, random_state=1)


def test_full_ddm_alone_is_the_blackbox_likelihood(data_full_ddm):
    model = hssm.HSSM(data=data_full_ddm, model="full_ddm")

    assert model.loglik_kind == "blackbox"
    assert model.params["sv"].bounds == (0.0, np.inf)


def test_full_ddm_builds_the_network_likelihood_by_kind(data_full_ddm):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = hssm.HSSM(
            data=data_full_ddm, model="full_ddm", loglik_kind="approx_differentiable"
        )

    assert not [w for w in caught if "model name" in str(w.message)]
    assert model.loglik_kind == "approx_differentiable"
    assert model.model_config.loglik == "full_ddm_lan.onnx"
    # The bounds are the network's training box.
    assert model.params["sv"].bounds == (0.3, 2.5)


def test_full_ddm_lan_is_a_deprecated_name_for_the_network_likelihood(data_full_ddm):
    """`model="full_ddm_lan"` warns and builds `full_ddm` with its network."""
    with pytest.warns(FutureWarning, match="'full_ddm_lan' is deprecated"):
        model = hssm.HSSM(data=data_full_ddm, model="full_ddm_lan")

    assert model.model_name == "full_ddm"
    assert model.loglik_kind == "approx_differentiable"
    assert model.model_config.loglik == "full_ddm_lan.onnx"
    # A saved model is rebuilt from these arguments, without the old name.
    assert model._init_args["model"] == "full_ddm"
    assert model._init_args["loglik_kind"] == "approx_differentiable"


@pytest.mark.parametrize("loglik_kind", ["blackbox", "approx_differentiable"])
def test_full_ddm_predictive_draws_have_density_under_the_likelihood(
    data_full_ddm, loglik_kind
):
    """Whichever likelihood is fitted, the simulator reads sz and st as it does."""
    model = hssm.HSSM(
        data=data_full_ddm, model="full_ddm", loglik_kind=loglik_kind, p_outlier=None
    )
    draws = np.asarray(
        pm.draw(model.model_distribution.dist(**THETA, size=2000), random_seed=1),
        dtype=np.float64,
    )

    # Response times reach below t - st / 2, where the full-width reading ends.
    assert draws[:, 0].min() < THETA["t"] - THETA["st"] / 2
    assert np.all(logp_full_ddm(draws, **THETA) > -66)


def test_distribution_factory_resolves_the_deprecated_name():
    """`make_distribution_for_supported_model` accepts the old name, as HSSM does."""
    with pytest.warns(FutureWarning, match="'full_ddm_lan' is deprecated"):
        make_distribution_for_supported_model(
            "full_ddm_lan", loglik_kind="approx_differentiable"
        )


def test_distribution_factory_defaults_to_the_models_kind(monkeypatch):
    """Without a kind the factory takes the model's default one, as HSSM does."""
    from hssm.distribution_utils import dist

    kinds = []
    real = dist.make_likelihood_callable

    def spy(*args, **kwargs):
        kinds.append(kwargs["loglik_kind"])
        return real(*args, **kwargs)

    monkeypatch.setattr(dist, "make_likelihood_callable", spy)
    make_distribution_for_supported_model("full_ddm")
    make_distribution_for_supported_model("ddm")
    with pytest.warns(FutureWarning, match="'full_ddm_lan' is deprecated") as record:
        make_distribution_for_supported_model("full_ddm_lan")
    assert kinds == ["blackbox", "analytical", "approx_differentiable"]
    assert len([w for w in record if issubclass(w.category, FutureWarning)]) == 1
