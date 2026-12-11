"""Write the data and the numpyro reference of the RSSSM nutpie slow test (#957).

``tests/hmm/test_rsssm_nutpie.py`` compares a short nutpie fit of the tutorial
model with a long numpyro fit of the same model on the same data. This script
writes both files it reads, in ``tests/fixtures``:

- ``rsssm_tutorial_250.csv``, only with ``--write-data``: 250 trials simulated
  with seed 42 by the tests' ``simulate_hmm_ddm_data``. The committed file was
  written with ssm-simulators 0.17.1 and NumPy 2.4.6.
- ``rsssm_tutorial_250_numpyro_reference.json``: numpyro's posterior on that
  data, 4 chains x (1,000 tuning + 5,000 draws) with seed 42; the means, SDs and
  their MCSEs from the test's ``posterior_summary``, R-hat, ESS, the data's
  SHA-256 and the package versions.

Run from the repository root (about 2 minutes on 4 CPUs)::

    uv run python scripts/make_rsssm_nutpie_reference.py

With the same package versions on the same machine it rewrites the reference
byte for byte; elsewhere its numbers move within their MCSEs.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import hssm  # noqa: E402
from tests.hmm.conftest import (  # noqa: E402
    TUTORIAL_P,
    TUTORIAL_PI0,
    TUTORIAL_TRUE_PARAMS,
    simulate_hmm_ddm_data,
)
from tests.hmm.test_rsssm_nutpie import (  # noqa: E402
    NUMPYRO_REFERENCE,
    TUTORIAL_FIT_DATA,
    data_sha256,
    load_tutorial_fit_data,
    posterior_summary,
    tutorial_fit_model,
)

N_TRIALS = 250
DATA_SEED = 42
SAMPLER_SETTINGS = {
    "nuts_sampler": "numpyro",
    "chains": 4,
    "tune": 1000,
    "draws": 5000,
    "target_accept": 0.9,
    "random_seed": 42,
}
STATS = ("mean", "sd", "mcse_mean", "mcse_sd", "ess_bulk", "ess_tail", "r_hat")
PACKAGES = ("pymc", "pytensor", "numpyro", "jax", "arviz", "numpy", "ssm-simulators")


def write_data() -> None:
    """Simulate the 250-trial tutorial dataset and write it as CSV."""
    data, _ = simulate_hmm_ddm_data(
        N_TRIALS, TUTORIAL_TRUE_PARAMS, TUTORIAL_P, TUTORIAL_PI0, seed=DATA_SEED
    )
    df = pd.DataFrame(data, columns=["rt", "response"])
    # Nine significant digits read back to the same float32 values.
    df.to_csv(TUTORIAL_FIT_DATA, index=False, float_format="%.9g")
    if data_sha256(load_tutorial_fit_data()) != data_sha256(df):
        raise RuntimeError(f"{TUTORIAL_FIT_DATA} does not read back exactly.")


def write_reference() -> None:
    """Fit the tutorial model with numpyro and write its posterior summary."""
    hssm.set_floatX("float64", update_jax=True)
    df = load_tutorial_fit_data()
    idata = tutorial_fit_model(df).sample(progressbar=False, **SAMPLER_SETTINGS)
    divergences = int(idata.sample_stats["diverging"].values.sum())
    summary = posterior_summary(idata)
    if divergences or (summary["r_hat"] > 1.01).any():
        raise RuntimeError(
            f"The reference fit did not converge: {divergences} divergences,\n"
            f"{summary['r_hat']}"
        )
    reference = {
        "about": (
            "numpyro's posterior of the tutorial RSSSM on the data file, the "
            "reference of tests/hmm/test_rsssm_nutpie.py (#957)."
        ),
        "command": "uv run python scripts/make_rsssm_nutpie_reference.py",
        "data": {
            "file": str(TUTORIAL_FIT_DATA.relative_to(ROOT)),
            "sha256": data_sha256(df),
        },
        "sampler": SAMPLER_SETTINGS,
        "versions": {name: importlib.metadata.version(name) for name in PACKAGES},
        "divergences": divergences,
        "summary": {
            name: {stat: float(summary.loc[name, stat]) for stat in STATS}
            for name in summary.index
        },
    }
    NUMPYRO_REFERENCE.write_text(json.dumps(reference, indent=2) + "\n")


def main() -> None:
    """Write the data (with ``--write-data``) and the reference."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write-data",
        action="store_true",
        help=f"simulate {TUTORIAL_FIT_DATA.name} again before fitting",
    )
    args = parser.parse_args()
    if args.write_data:
        write_data()
    write_reference()


if __name__ == "__main__":
    main()
