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
    POPULATION_NODES,
    balanced_accuracy,
    chain_shift_intervals,
    convergence_report,
    coverage_threshold,
    flips_against_truth,
    gate_report,
    judge_gates,
    judged_nodes,
    person_draws,
    pooled_recovery_gate,
    posterior_summary,
    recovery_report,
    regime_path_flips,
    seed_verdict,
    shift_flips_between_chains,
)
from .simulator import (
    DDM_DELTA_T,
    DDM_MAX_T,
    LAPSE_UPPER,
    SLOW_TEST_SAMPLING,
    SLOW_TEST_SIZE,
    SMALL_GAP_SHARE,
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
    "DDM_DELTA_T",
    "DDM_MAX_T",
    "GATE_THRESHOLDS",
    "K",
    "LAPSE_UPPER",
    "POPULATION_NODES",
    "SLOW_TEST_SAMPLING",
    "SLOW_TEST_SIZE",
    "SMALL_GAP_SHARE",
    "TARGET_SAMPLING",
    "TARGET_SIZE",
    "RecoveryPopulation",
    "RecoveryTruth",
    "balanced_accuracy",
    "chain_shift_intervals",
    "convergence_report",
    "count_of",
    "coverage_threshold",
    "flips_against_truth",
    "gate_report",
    "judge_gates",
    "judged_nodes",
    "person_draws",
    "pooled_recovery_gate",
    "posterior_summary",
    "recovery_report",
    "regime_path_flips",
    "seed_verdict",
    "shift_flips_between_chains",
    "simulate_regime_paths",
    "simulate_rsssm_population",
]
