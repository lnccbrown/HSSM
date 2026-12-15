import numpy as np
import pytensor.tensor as pt
import pytest
from ssms.config import model_config as ssms_model_config

import hssm
from hssm.config import Config
from hssm.distribution_utils import dist as dist_module
from hssm.distribution_utils.dist import LOGP_LB, make_distribution_for_supported_model
from hssm.likelihoods.analytical import lba4_bounds, logp_lba4
from hssm.likelihoods.blackbox import logp_full_ddm
from hssm.modelconfig import get_default_model_config
from hssm.modelconfig._softmax_inv_temperature_config import (
    softmax_inv_temperature_config,
)


def test_get_ddm_sdv_config():
    ddm_sdv_model_config = get_default_model_config("ddm_sdv")
    assert ddm_sdv_model_config["response"] == ["rt", "response"]
    assert ddm_sdv_model_config["choices"] == [-1, 1]
    assert ddm_sdv_model_config["list_params"] == ["v", "a", "z", "t", "sv"]

    likelihoods = ddm_sdv_model_config["likelihoods"]
    lk_analytical = likelihoods["analytical"]
    assert lk_analytical["bounds"] == {
        "v": (-float("inf"), float("inf")),
        "a": (0.0, float("inf")),
        "z": (0.0, 1.0),
        "t": (0.0, float("inf")),
        "sv": (0.0, float("inf")),
    }

    assert lk_analytical["default_priors"] == {
        "t": {"name": "HalfNormal", "sigma": 2.0}
    }


def test_get_levy_config():
    levy_model_config = get_default_model_config("levy")
    assert levy_model_config["response"] == ["rt", "response"]
    assert levy_model_config["choices"] == [-1, 1]
    assert levy_model_config["list_params"] == ["v", "a", "z", "alpha", "t"]

    likelihoods = levy_model_config["likelihoods"]
    lk_approx_differentiable = likelihoods["approx_differentiable"]
    assert lk_approx_differentiable["bounds"] == {
        "v": (-3.0, 3.0),
        "a": (0.3, 3.0),
        "z": (0.1, 0.9),
        "alpha": (1.0, 2.0),
        "t": (1e-3, 2.0),
    }


def test_get_weibull_config():
    weibull_model_config = get_default_model_config("weibull")
    assert weibull_model_config["response"] == ["rt", "response"]
    assert weibull_model_config["choices"] == [-1, 1]
    assert weibull_model_config["list_params"] == ["v", "a", "z", "t", "alpha", "beta"]

    likelihood = weibull_model_config["likelihoods"]["approx_differentiable"]
    likelihood["loglik"] == "weibull.onnx"
    assert likelihood["bounds"] == {
        "v": (-2.5, 2.5),
        "a": (0.3, 2.5),
        "z": (0.2, 0.8),
        "t": (1e-3, 2.0),
        "alpha": (0.31, 4.99),
        "beta": (0.31, 6.99),
    }


def test_get_ddm_seq2_no_bias_config():
    ddm_seq2_no_bias_model_config = get_default_model_config("ddm_seq2_no_bias")
    assert ddm_seq2_no_bias_model_config["response"] == ["rt", "response"]
    assert ddm_seq2_no_bias_model_config["choices"] == [0, 1, 2, 3]
    assert ddm_seq2_no_bias_model_config["list_params"] == [
        "vh",
        "vl1",
        "vl2",
        "a",
        "t",
    ]

    likelihood = ddm_seq2_no_bias_model_config["likelihoods"]["approx_differentiable"]
    assert likelihood["loglik"] == "ddm_seq2_no_bias.onnx"
    assert likelihood["bounds"] == {
        "vh": (-4.0, 4.0),
        "vl1": (-4.0, 4.0),
        "vl2": (-4.0, 4.0),
        "a": (0.3, 2.5),
        "t": (0.0, 2.0),
    }


def test_get_ornstein_config():
    ornstein_model_config = get_default_model_config("ornstein")
    assert ornstein_model_config["response"] == ["rt", "response"]
    assert ornstein_model_config["choices"] == [-1, 1]
    assert ornstein_model_config["list_params"] == ["v", "a", "z", "g", "t"]

    likelihood = ornstein_model_config["likelihoods"]["approx_differentiable"]
    likelihood["loglik"] == "ornstein.onnx"
    assert likelihood["bounds"] == {
        "v": (-2.0, 2.0),
        "a": (0.3, 3.0),
        "z": (0.1, 0.9),
        "g": (-1.0, 1.0),
        "t": (1e-3, 2.0),
    }


def test_get_lba4_config():
    lba4_model_config = get_default_model_config("lba4")
    assert lba4_model_config["response"] == ["rt", "response"]
    assert lba4_model_config["choices"] == [0, 1, 2, 3]
    assert lba4_model_config["list_params"] == ["A", "b", "v0", "v1", "v2", "v3"]
    assert lba4_model_config["description"] == (
        "Linear Ballistic Accumulator 4 Choices (LBA4)"
    )

    likelihood = lba4_model_config["likelihoods"]["analytical"]
    assert likelihood["loglik"] is logp_lba4
    assert likelihood["backend"] == "jax"
    assert likelihood["default_priors"] == {
        "A": {"name": "HalfNormal", "sigma": 2.0, "initval": 0.5}
    }
    assert likelihood["bounds"] == lba4_bounds
    assert likelihood["extra_fields"] is None


def test_get_gamma_drift_angle_config():
    config = get_default_model_config("gamma_drift_angle")
    assert config["response"] == ["rt", "response"]
    assert config["choices"] == [-1, 1]
    # `theta` sits at index 4, not appended after `c`. This is the ONNX input
    # column order; getting it wrong evaluates the wrong likelihood silently.
    assert config["list_params"] == [
        "v",
        "a",
        "z",
        "t",
        "theta",
        "k",
        "scale",
        "c",
    ]

    likelihood = config["likelihoods"]["approx_differentiable"]
    assert likelihood["loglik"] == "gamma_drift_angle.onnx"
    assert likelihood["backend"] == "jax"
    assert likelihood["bounds"] == {
        "v": (-3.0, 3.0),
        "a": (0.3, 3.0),
        "z": (0.1, 0.9),
        "t": (0.001, 2.0),
        "theta": (-0.1, 1.3),
        "k": (2.0, 10.0),
        "scale": (0.01, 1.0),
        "c": (-3.0, 3.0),
    }


@pytest.mark.parametrize(
    "model", ["gamma_drift", "gamma_drift_angle", "angle", "full_ddm"]
)
def test_config_matches_ssms_registry(model):
    """The declared box must be the box the network was trained on.

    HSSM feeds parameters to the ONNX in `list_params` order, so a wrong order
    or a wrong bound does not raise -- it silently evaluates a different
    likelihood. ssm-simulators is the authority for both, since the training
    data was drawn from its registry.
    """
    import ssms

    config = get_default_model_config(model)
    likelihood = config["likelihoods"]["approx_differentiable"]
    # The ssms model the network was trained on: `rv` where the config names
    # one (full_ddm names full_ddm_lan), else the model of the same name.
    ssms_config = ssms.config.model_config[likelihood.get("rv", model)]

    assert config["list_params"] == list(ssms_config["params"])
    assert config["choices"] == list(ssms_config["choices"])

    lower, upper = ssms_config["param_bounds"]
    assert likelihood["bounds"] == {
        param: (low, high)
        for param, low, high in zip(ssms_config["params"], lower, upper)
    }


def test_angle_uses_the_wider_range_network():
    """`angle` is the network trained on `v` in (-6, 6), not the 2023 `angle.onnx`."""
    likelihood = get_default_model_config("angle")["likelihoods"][
        "approx_differentiable"
    ]
    assert likelihood["loglik"] == "angle_extended.onnx"
    assert likelihood["bounds"]["v"] == (-6.0, 6.0)


def test_angle_extended_is_a_deprecated_name_for_angle():
    assert "angle_extended" not in hssm.list_models()
    with pytest.warns(FutureWarning, match="'angle_extended' is deprecated"):
        config = get_default_model_config("angle_extended")
    assert config == get_default_model_config("angle")


@pytest.mark.parametrize("loglik_kind", [None, "approx_differentiable"])
def test_config_from_defaults_resolves_the_deprecated_angle_name(loglik_kind):
    with pytest.warns(FutureWarning, match="'angle_extended' is deprecated"):
        config = Config.from_defaults("angle_extended", loglik_kind)
    assert config.model_name == "angle"
    assert config.loglik == "angle_extended.onnx"


def test_list_models_starts_with_the_ddm_family():
    """`full_ddm` is listed once; a paper prints this head of the list."""
    assert hssm.list_models()[:6] == (
        "ddm",
        "ddm_sdv",
        "ddm_st",
        "ddm_normal_st",
        "full_ddm",
        "angle",
    )
    assert "full_ddm_lan" not in hssm.list_models()


def test_full_ddm_lan_is_a_deprecated_name_for_full_ddm():
    with pytest.warns(FutureWarning, match="'full_ddm_lan' is deprecated"):
        config = get_default_model_config("full_ddm_lan")
    assert config == get_default_model_config("full_ddm")


def test_full_ddm_default_likelihood_is_blackbox():
    """Both kinds are configured; without `loglik_kind` the blackbox one is used."""
    assert Config.from_defaults("full_ddm", None).loglik_kind == "blackbox"

    config = Config.from_defaults("full_ddm", "approx_differentiable")
    assert config.loglik == "full_ddm_lan.onnx"


def test_config_from_defaults_resolves_the_deprecated_full_ddm_lan_name():
    """The old name stood for the network likelihood, so it selects that kind."""
    replacement = "model='full_ddm', loglik_kind='approx_differentiable'"
    with pytest.warns(FutureWarning, match=replacement):
        config = Config.from_defaults("full_ddm_lan", None)
    assert config.model_name == "full_ddm"
    assert config.loglik_kind == "approx_differentiable"
    assert config.loglik == "full_ddm_lan.onnx"

    # A kind the caller names is kept.
    with pytest.warns(FutureWarning, match="'full_ddm_lan' is deprecated"):
        config = Config.from_defaults("full_ddm_lan", "blackbox")
    assert config.loglik_kind == "blackbox"


@pytest.mark.parametrize("model", hssm.list_models())
def test_load_all_supported_model_configs(model):
    assert isinstance(get_default_model_config(model), dict)


def test_hssm_list_models_matches_supported_models():
    with pytest.deprecated_call(
        match=r"HSSM\.supported_models is deprecated.*Use hssm\.list_models\(\) instead\."
    ):
        supported_models = hssm.HSSM.supported_models

    assert hssm.list_models() == supported_models


def test_get_default_model_config_invalid():
    with pytest.raises(ValueError):
        get_default_model_config("invalid_model")


def test_softmax_inv_temperature_default():
    """Test softmax_inv_temperature with default n_choices=2."""
    config = softmax_inv_temperature_config()

    assert config["response"] == ["response"]
    assert config["choices"] == [-1, 1]
    assert config["list_params"] == ["beta", "logit1"]
    assert config["description"] == (
        "The Softmax Inv. Temperature Model with 2 choices. "
        "The likelihood identifies only the products of beta and the logits, "
        "so beta should generally be fixed in choice-only fits."
    )

    likelihoods = config["likelihoods"]
    lk_analytical = likelihoods["analytical"]

    assert lk_analytical["backend"] is None
    assert lk_analytical["extra_fields"] is None

    # Test bounds
    assert lk_analytical["bounds"]["beta"] == (0.0, np.inf)
    assert lk_analytical["bounds"]["logit1"] == (-np.inf, np.inf)

    # Test default priors
    assert lk_analytical["default_priors"]["beta"] == {
        "name": "Gamma",
        "alpha": 2.0,
        "beta": 0.5,
    }
    assert lk_analytical["default_priors"]["logit1"] == {
        "name": "Normal",
        "mu": 0.0,
        "sigma": 1.0,
    }


def test_softmax_inv_temperature_3_choices():
    """Test softmax_inv_temperature with n_choices=3."""
    config = softmax_inv_temperature_config(n_choices=3)

    assert config["response"] == ["response"]
    assert config["choices"] == [0, 1, 2]
    assert config["list_params"] == ["beta", "logit1", "logit2"]
    assert config["description"] == (
        "The Softmax Inv. Temperature Model with 3 choices. "
        "The likelihood identifies only the products of beta and the logits, "
        "so beta should generally be fixed in choice-only fits."
    )
    likelihoods = config["likelihoods"]
    lk_analytical = likelihoods["analytical"]

    # Test bounds
    assert lk_analytical["bounds"]["beta"] == (0.0, np.inf)
    assert lk_analytical["bounds"]["logit1"] == (-np.inf, np.inf)
    assert lk_analytical["bounds"]["logit2"] == (-np.inf, np.inf)

    # Test default priors
    assert lk_analytical["default_priors"]["beta"] == {
        "name": "Gamma",
        "alpha": 2.0,
        "beta": 0.5,
    }
    assert lk_analytical["default_priors"]["logit1"] == {
        "name": "Normal",
        "mu": 0.0,
        "sigma": 1.0,
    }
    assert lk_analytical["default_priors"]["logit2"] == {
        "name": "Normal",
        "mu": 0.0,
        "sigma": 1.0,
    }


def test_get_full_ddm_config():
    config = get_default_model_config("full_ddm")
    assert config["response"] == ["rt", "response"]
    assert config["choices"] == [-1, 1]
    assert config["list_params"] == ["v", "a", "z", "t", "sz", "sv", "st"]

    # blackbox comes first: the first kind listed is the default
    assert list(config["likelihoods"]) == ["blackbox", "approx_differentiable"]

    lk_blackbox = config["likelihoods"]["blackbox"]
    assert lk_blackbox["loglik"] is logp_full_ddm
    assert lk_blackbox["bounds"]["sz"] == (0, np.inf)
    assert lk_blackbox["bounds"]["st"] == (0, np.inf)
    # cssm.full_ddm_rv reads sz and st as both likelihoods do
    assert lk_blackbox["rv"] == "full_ddm_rv"

    lk = config["likelihoods"]["approx_differentiable"]
    assert lk["loglik"] == "full_ddm_lan.onnx"
    assert lk["backend"] == "jax"
    # the ssms model the network was trained on
    assert lk["rv"] == "full_ddm_lan"

    # the bounds are the LAN's training box, so they are pinned in full: a
    # widening samples the network outside the region it was trained on
    assert lk["bounds"] == {
        "v": (-3.0, 3.0),
        "a": (0.3, 2.5),
        "z": (0.3, 0.7),
        "t": (0.25, 2.25),
        "sz": (1e-3, 0.2),
        "sv": (0.3, 2.5),
        "st": (1e-3, 0.35),
    }

    assert lk["default_priors"] == {}
    assert lk["extra_fields"] is None


@pytest.mark.parametrize("loglik_kind", ["blackbox", "approx_differentiable"])
def test_full_ddm_declares_support_edge_at_t_minus_st(loglik_kind):
    """Both likelihoods read st as the half-width, so the edge is t - st.

    The simulator draws ndt as t + U(-st, st). The network was trained on it,
    and the blackbox wrapper passes 2 * st to hddm_wfpt, which reads the full
    width.
    """
    likelihood = get_default_model_config("full_ddm")["likelihoods"][loglik_kind]
    assert likelihood["ndt_edge_shift"] == {"param": "st", "scale": 1.0}

    config = Config.from_defaults("full_ddm", loglik_kind)
    assert config.ndt_edge_shift == {"param": "st", "scale": 1.0}


def test_get_ddm_st_config():
    ddm_st_model_config = get_default_model_config("ddm_st")
    assert ddm_st_model_config["response"] == ["rt", "response"]
    assert ddm_st_model_config["choices"] == [-1, 1]
    assert ddm_st_model_config["list_params"] == ["v", "a", "z", "t", "st"]

    likelihoods = ddm_st_model_config["likelihoods"]
    lk_approx_differentiable = likelihoods["approx_differentiable"]
    assert lk_approx_differentiable["loglik"] == "ddm_st.onnx"
    assert lk_approx_differentiable["backend"] == "jax"

    # the bounds are the LAN's training box, so they are pinned in full: a
    # silent widening samples the network outside the region it was trained on
    assert lk_approx_differentiable["bounds"] == {
        "v": (-3.0, 3.0),
        "a": (0.3, 2.5),
        "z": (0.3, 0.7),
        "t": (0.25, 2.25),
        "st": (1e-3, 0.35),
    }

    assert lk_approx_differentiable["default_priors"] == {}
    assert lk_approx_differentiable["extra_fields"] is None

    # The model shares its name with the ssm-simulators simulator, so the
    # simulator resolves from the model name and no ``rv`` override is needed.
    assert "rv" not in lk_approx_differentiable
    assert "ddm_st" in ssms_model_config


def test_ddm_st_declares_support_edge_at_t_minus_st():
    """The registry entry places the support edge at t - st, and Config carries it.

    ssms draws the non-decision time as ``t + U(-st, st)``, so the fastest
    admissible response time is ``t - st``. Without the declaration the guard
    floors ``(t - st, t]``, the band this kernel puts real density on (#1292).
    """
    likelihood = get_default_model_config("ddm_st")["likelihoods"][
        "approx_differentiable"
    ]
    assert likelihood["ndt_edge_shift"] == {"param": "st", "scale": 1.0}

    config = Config.from_defaults("ddm_st", "approx_differentiable")
    assert config.ndt_edge_shift == {"param": "st", "scale": 1.0}


def test_ddm_st_logp_floors_at_t_minus_st(monkeypatch):
    """The declaration reaches the compiled logp: the floor sits at t - st, not t.

    The ONNX loader is swapped for a flat stand-in that scores every response
    0.0, so the support guard's floor is the only thing that can change a value.
    """

    def flat_likelihood(**kwargs):
        return lambda data, *params: pt.zeros(data.shape[0])

    monkeypatch.setattr(dist_module, "make_likelihood_callable", flat_likelihood)
    Dist = make_distribution_for_supported_model(
        "ddm_st", loglik_kind="approx_differentiable"
    )

    # t = 0.5 and st = 0.1 put the edge at 0.4: the first two response times sit
    # on or below it, the last two above it. 0.45 is still below t, so a floor
    # left at t would wrongly bite there.
    rt = np.array([0.35, 0.40, 0.45, 0.6])
    data = np.column_stack([rt, np.ones_like(rt)])
    # v, a, z, t, st
    result = np.asarray(Dist.logp(data, 0.5, 0.5, 0.5, 0.5, 0.1).eval())
    # allclose, not equal: under floatX float32 the floor is float32(LOGP_LB).
    np.testing.assert_allclose(result, [LOGP_LB, LOGP_LB, 0.0, 0.0], rtol=1e-6)


def test_get_ddm_normal_st_config():
    config = get_default_model_config("ddm_normal_st")
    assert config["response"] == ["rt", "response"]
    assert config["choices"] == [-1, 1]
    assert config["list_params"] == ["v", "a", "z", "t", "st"]

    lk = config["likelihoods"]["approx_differentiable"]
    assert lk["loglik"] == "ddm_normal_st.onnx"
    assert lk["backend"] == "jax"

    # the bounds are the LAN's training box, so they are pinned in full: a
    # silent widening samples the network outside the region it was trained on
    assert lk["bounds"] == {
        "v": (-3.0, 3.0),
        "a": (0.3, 2.5),
        "z": (0.3, 0.7),
        "t": (0.25, 2.25),
        "st": (1e-3, 0.35),
    }

    assert lk["default_priors"] == {}
    assert lk["extra_fields"] is None


def test_ddm_normal_st_declares_support_edge_at_t_minus_3st():
    """The registry entry places the support edge at t - 3 * st, and Config carries it.

    The ``Normal(t, st)`` kernel is unbounded, so the edge is a practical one about
    three kernel SDs below ``t``. Without the declaration the guard floors
    ``(t - 3 * st, t]``, where this kernel puts nearly half its mass (#1292).
    """
    likelihood = get_default_model_config("ddm_normal_st")["likelihoods"][
        "approx_differentiable"
    ]
    assert likelihood["ndt_edge_shift"] == {"param": "st", "scale": 3.0}

    config = Config.from_defaults("ddm_normal_st", "approx_differentiable")
    assert config.ndt_edge_shift == {"param": "st", "scale": 3.0}


def test_ddm_normal_st_logp_floors_at_t_minus_3st(monkeypatch):
    """The declaration reaches the compiled logp: the floor sits at t - 3 * st, not t.

    The ONNX loader is swapped for a flat stand-in that scores every response
    0.0, so the support guard's floor is the only thing that can change a value.
    """

    def flat_likelihood(**kwargs):
        return lambda data, *params: pt.zeros(data.shape[0])

    monkeypatch.setattr(dist_module, "make_likelihood_callable", flat_likelihood)
    Dist = make_distribution_for_supported_model(
        "ddm_normal_st", loglik_kind="approx_differentiable"
    )

    # t = 0.5 and st = 0.125 put the edge at 0.125 (exact in binary): the first
    # two response times sit on or below it, the last two above it. 0.35 is
    # below t - st and 0.45 below t, so a floor left at either would bite there.
    rt = np.array([0.10, 0.125, 0.35, 0.45])
    data = np.column_stack([rt, np.ones_like(rt)])
    # v, a, z, t, st
    result = np.asarray(Dist.logp(data, 0.5, 0.5, 0.5, 0.5, 0.125).eval())
    # allclose, not equal: under floatX float32 the floor is float32(LOGP_LB).
    np.testing.assert_allclose(result, [LOGP_LB, LOGP_LB, 0.0, 0.0], rtol=1e-6)


def test_softmax_inv_temperature_4_is_registered():
    """The 4-choice softmax model is available by name."""
    config = get_default_model_config("softmax_inv_temperature_4")

    assert config == softmax_inv_temperature_config(n_choices=4)
    assert config["list_params"] == ["beta", "logit1", "logit2", "logit3"]
    assert config["choices"] == [0, 1, 2, 3]
