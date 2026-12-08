"""Recovery tooling for regime-switching SSMs (private; issue #957).

A seeded simulator of the population the hierarchical RSSSM release is judged
on, and the gate numbers its recovery runs report (``design/hssm_hmm.md``
§11.3–11.4). It is shared by the RSSSM slow tests, the target-size recovery
script (``scripts/rsssm_recovery.py``) and later recovery runs; it lives in the
package rather than under ``tests/`` so that scripts and notebooks can import
it too.

Private: the names here may change without notice and are not part of HSSM's
public API.
"""

from .gates import (
    GATE_THRESHOLDS,
    convergence_report,
    gate_report,
    label_flips,
    person_draws,
    recovery_report,
)
from .simulator import (
    LAPSE_UPPER,
    SLOW_TEST_SAMPLING,
    SLOW_TEST_SIZE,
    TARGET_SAMPLING,
    TARGET_SIZE,
    K,
    RecoveryPopulation,
    RecoveryTruth,
    count_of,
    simulate_regime_paths,
    simulate_rsssm_population,
)

__all__ = [
    "GATE_THRESHOLDS",
    "K",
    "LAPSE_UPPER",
    "SLOW_TEST_SAMPLING",
    "SLOW_TEST_SIZE",
    "TARGET_SAMPLING",
    "TARGET_SIZE",
    "RecoveryPopulation",
    "RecoveryTruth",
    "convergence_report",
    "count_of",
    "gate_report",
    "label_flips",
    "person_draws",
    "recovery_report",
    "simulate_regime_paths",
    "simulate_rsssm_population",
]
