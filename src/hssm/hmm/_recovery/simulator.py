"""Seeded simulator of the RSSSM recovery population (design §11.4).

Every person ``n`` has their own DDM parameters and their own two-regime Markov
chain. Regime 0 is the low-drift regime and regime 1 the high-drift one for
everybody, which is how ``RSSSM``'s default ascending anchor on ``v`` labels the
regimes. On the link scales (identity for v, log for a and t, logit for z and
the stay probabilities):

- ``v(n, 0) ~ N(mu_v0, sd_v0)`` and ``v(n, 1) = v(n, 0) + gap(n)`` with
  ``log gap(n) ~ N(mu_log_gap, sd_log_gap)``, except for the ``n_small_gap``
  *small-gap people* (by default 20% of N, rounded: 4 at N = 20, 1 at N = 6),
  whose gap is set to ``small_gap``;
- ``log a(n, k) = b(n) -/+ d(n) / 2`` with baseline ``b(n) ~ N(mu_log_a,
  sd_log_a)`` and shift ``d(n) ~ N(mu_shift, sd_shift)``. The default shift is
  positive for nearly everyone; :meth:`RecoveryPopulation.mixed_sign` draws
  ``d ~ N(0.15, 0.3)``, negative for about a third of the people, and a mean and
  spread of 0 make a the same in both regimes;
- ``logit z(n) ~ N(mu_logit_z, sd_logit_z)`` and ``log t(n) ~ N(mu_log_t,
  sd_log_t)``, the same in both regimes;
- ``logit P(n)[k, k] ~ N(stay_logit_mean[k], stay_logit_sd)``; a spread of 0
  gives every person the same P;
- the first regime is uniform, like ``RSSSM``'s default initial distribution;
- optional lapses: with probability ``p_outlier`` a trial's RT is replaced by a
  Uniform(0, 20) draw and its response by a uniform random choice. The RT
  matches the fixed Uniform(0, 20) lapse of ``RSSSM``'s ``p_outlier`` mixture;
  the response does not quite: RSSSM's lapse term has no 1/n_choices factor on
  the response (issue #1323), so on lapse data its mixture weighs a lapse twice
  as heavily as this simulator draws it.

The trials come from ssm-simulators' Euler scheme with step ``DDM_DELTA_T`` =
1e-4 s: at its default of 1 ms the scheme inflates a by about 0.018 against the
analytical likelihood (0.58 sqrt(dt)), at 1e-4 by about 0.006. Walks are cut at
``DDM_MAX_T`` = 100 s; a trial still running there raises, rather than coming
back as an ordinary response.

The defaults are the target population of the spike (math note §8.1) at
N = 20; the spike had 4 small-gap people at any N, where here the count scales
with N.

Random streams, all spawned from ``seed``:

- each block of true values (v(n, 0), the log gap, the small-gap set, b, d, z,
  t, the stay logits) has its own stream, so an option that sets one block
  leaves the others' values unchanged (the mixed-sign population has the same
  people apart from a's shift; ``n_trials`` leaves every person's parameters
  unchanged), and the first ``m`` people's continuous draws do not depend on
  ``n_participants``. The small-gap set is drawn for the given N and count: it
  changes with either, and the sets for two counts need not be nested;
- the regime paths and the lapses are drawn for all people together, from
  their own streams: they stay the same while P, N and T stay the same;
- the DDM trials use one ssm-simulators seed per person, so a person's trials
  change only with their own parameters or regime path, and their first T'
  trials do not depend on T (given the same regime path).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from ...simulator import simulate_data

#: Number of regimes of the recovery population.
K = 2
#: Upper bound of the Uniform(0, LAPSE_UPPER) lapse RTs, as in RSSSM's lapse.
LAPSE_UPPER = 20.0
#: Step of ssm-simulators' Euler scheme for the DDM trials, in seconds.
DDM_DELTA_T = 1e-4
#: Longest DDM walk ssm-simulators runs, in seconds; a trial reaching it raises.
DDM_MAX_T = 100.0

#: Size of the target-size recovery runs (design §11.2).
TARGET_SIZE: dict[str, int] = {"n_participants": 20, "n_trials": 300}
#: Size of the pytest slow tests (design §11.2, math note §8.10).
SLOW_TEST_SIZE: dict[str, int] = {"n_participants": 6, "n_trials": 150}
#: Sampling budget of the target-size recovery runs.
TARGET_SAMPLING: dict[str, int] = {"chains": 4, "draws": 1000, "tune": 1000}
#: Sampling budget of the pytest slow tests.
SLOW_TEST_SAMPLING: dict[str, int] = {"chains": 2, "draws": 500, "tune": 500}
#: Default share of small-gap people.
SMALL_GAP_SHARE = 0.2

# One random stream per block (see the module docstring). Append new streams at
# the end: inserting one would change the draws of every block after it.
_STREAMS = (
    "v0",
    "log_gap",
    "small_gap_people",
    "log_a_baseline",
    "log_a_shift",
    "negative_shift_people",  # unused; kept so the later streams keep their draws
    "logit_z",
    "log_t",
    "stay_logit",
    "regimes",
    "ddm",
    "lapses",
)

_MEANS = (
    "mu_v0",
    "mu_log_gap",
    "mu_log_a",
    "mu_shift",
    "mu_logit_z",
    "mu_log_t",
)

_SPREADS = (
    "sd_v0",
    "sd_log_gap",
    "sd_log_a",
    "sd_shift",
    "sd_logit_z",
    "sd_log_t",
    "stay_logit_sd",
)


@dataclass(frozen=True)
class RecoveryPopulation:
    """Population values of the recovery simulator, on the link scales.

    The defaults are the *default population* (design §11.4). Every block's
    mean and spread can be set, e.g. ``RecoveryPopulation(sd_logit_z=0.0)``
    gives everyone the same z and ``RecoveryPopulation(mu_shift=0.0,
    sd_shift=0.0)`` the same a in both regimes. Use :meth:`identical` for a
    population where everyone is the same, :meth:`mixed_sign` for a shifts of
    both signs, ``stay_logit_sd=0.0`` for one global P (0.5 by default, 1.0 for
    more spread in the switching rates), ``n_small_gap`` for the number of
    small-gap people, and ``p_outlier=0.05`` for lapses.
    """

    mu_v0: float = 0.5
    sd_v0: float = 0.3
    mu_log_gap: float = math.log(1.5)
    sd_log_gap: float = 0.3
    small_gap: float = 0.3
    n_small_gap: int | None = None
    mu_log_a: float = math.log(1.4)
    sd_log_a: float = 0.15
    mu_shift: float = 0.3
    sd_shift: float = 0.15
    mu_logit_z: float = 0.1
    sd_logit_z: float = 0.2
    mu_log_t: float = math.log(0.3)
    sd_log_t: float = 0.2
    stay_logit_mean: tuple[float, float] = (2.2, 2.9)
    stay_logit_sd: float = 0.5
    p_outlier: float = 0.0

    def __post_init__(self) -> None:
        """Validate the population values and store them as Python numbers."""
        for name in _MEANS:
            value = getattr(self, name)
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}.")
            object.__setattr__(self, name, float(value))
        for name in _SPREADS:
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and >= 0, got {value}.")
            object.__setattr__(self, name, float(value))
        if self.n_small_gap is not None:
            if not _is_int(self.n_small_gap) or self.n_small_gap < 0:
                raise ValueError(
                    f"n_small_gap must be None or an integer >= 0, got "
                    f"{self.n_small_gap!r}."
                )
            object.__setattr__(self, "n_small_gap", int(self.n_small_gap))
        if not (np.isfinite(self.small_gap) and self.small_gap > 0):
            raise ValueError(f"small_gap must be finite and > 0, got {self.small_gap}.")
        object.__setattr__(self, "small_gap", float(self.small_gap))
        if not 0.0 <= self.p_outlier < 1.0:
            raise ValueError(f"p_outlier must be in [0, 1), got {self.p_outlier}.")
        object.__setattr__(self, "p_outlier", float(self.p_outlier))
        stay = np.asarray(self.stay_logit_mean, dtype=float)
        if stay.shape != (K,):
            raise ValueError(
                f"stay_logit_mean must have K={K} entries, got "
                f"{self.stay_logit_mean!r}."
            )
        if not np.all(np.isfinite(stay)):
            raise ValueError(f"stay_logit_mean must be finite, got {stay.tolist()}.")
        object.__setattr__(self, "stay_logit_mean", tuple(float(x) for x in stay))

    @classmethod
    def identical(cls, **changes: Any) -> RecoveryPopulation:
        """Return a population where everyone is the same (all spreads 0).

        No small-gap people, so every person has the population means and one
        global P. This is the only population on which full pooling is judged.
        """
        values: dict[str, Any] = dict.fromkeys(_SPREADS, 0.0)
        values.update(n_small_gap=0)
        values.update(changes)
        return cls(**values)

    @classmethod
    def mixed_sign(cls, **changes: Any) -> RecoveryPopulation:
        """Return the mixed-sign population: a's shift ``d ~ N(0.15, 0.3)``.

        About a third of the people have the larger a in the low-drift regime.
        Everything else is the default population.
        """
        values: dict[str, Any] = {"mu_shift": 0.15, "sd_shift": 0.3}
        values.update(changes)
        return cls(**values)

    def small_gap_count(self, n_participants: int) -> int:
        """Return the number of small-gap people among ``n_participants``."""
        if self.n_small_gap is None:
            return count_of(SMALL_GAP_SHARE, n_participants)
        return int(self.n_small_gap)


@dataclass(frozen=True, eq=False)
class RecoveryTruth:
    """The true values behind one simulated data set.

    Arrays are indexed by person (in ``participant_id`` order), then regime or
    trial. ``regimes`` and ``lapses`` are ``(N, T)``.
    """

    seed: int
    population: RecoveryPopulation
    v: np.ndarray
    a: np.ndarray
    z: np.ndarray
    t: np.ndarray
    log_a_baseline: np.ndarray
    log_a_shift: np.ndarray
    p_stay: np.ndarray
    regimes: np.ndarray
    lapses: np.ndarray
    small_gap_people: tuple[int, ...] = field(default=())

    @property
    def negative_shift_people(self) -> tuple[int, ...]:
        """People whose a is larger in the low-drift regime (``d(n) < 0``)."""
        return tuple(int(n) for n in np.flatnonzero(self.log_a_shift < 0))

    @property
    def n_participants(self) -> int:
        """Number of people N."""
        return int(self.v.shape[0])

    @property
    def n_trials(self) -> int:
        """Number of trials T per person."""
        return int(self.regimes.shape[1])

    @property
    def v_gap(self) -> np.ndarray:
        """Each person's drift gap ``v(n, 1) - v(n, 0)``, shape ``(N,)``."""
        return self.v[:, 1] - self.v[:, 0]

    @property
    def P(self) -> np.ndarray:
        """Each person's transition matrix, shape ``(N, K, K)``."""
        return _transition_matrices(self.p_stay)

    def to_dict(self) -> dict[str, Any]:
        """Return the truth as JSON-ready Python values."""
        return {
            "seed": int(self.seed),
            "n_participants": self.n_participants,
            "n_trials": self.n_trials,
            "population": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in asdict(self.population).items()
            },
            "small_gap_people": list(self.small_gap_people),
            "negative_shift_people": list(self.negative_shift_people),
            "v": self.v.tolist(),
            "v_gap": self.v_gap.tolist(),
            "a": self.a.tolist(),
            "log_a_baseline": self.log_a_baseline.tolist(),
            "log_a_shift": self.log_a_shift.tolist(),
            "z": self.z.tolist(),
            "t": self.t.tolist(),
            "p_stay": self.p_stay.tolist(),
            "regimes": self.regimes.tolist(),
            "n_lapses": int(self.lapses.sum()),
        }


def _is_int(x: Any) -> bool:
    """Whether ``x`` is an integer (not a bool or a float)."""
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def count_of(fraction: float, n: int) -> int:
    """Return ``fraction`` of ``n`` people, rounded half up (0.2 of 6 is 1)."""
    return int(math.floor(fraction * n + 0.5))


def _transition_matrices(p_stay: np.ndarray) -> np.ndarray:
    """Return the ``(N, 2, 2)`` transition matrices for stay probabilities."""
    p_stay = np.asarray(p_stay, dtype=float)
    return np.stack(
        [
            np.stack([p_stay[:, 0], 1.0 - p_stay[:, 0]], axis=1),
            np.stack([1.0 - p_stay[:, 1], p_stay[:, 1]], axis=1),
        ],
        axis=1,
    )


def simulate_regime_paths(
    P: np.ndarray,
    n_trials: int,
    rng: np.random.Generator,
    pi0: np.ndarray | None = None,
) -> np.ndarray:
    """Draw one regime path per person from their Markov chain.

    Parameters
    ----------
    P
        Transition matrices, shape ``(N, K, K)``; row ``j`` of ``P[n]`` is the
        distribution of the next regime after regime ``j``.
    n_trials
        Length T of each path.
    rng
        Random generator.
    pi0
        Distribution of the first regime, shape ``(K,)``; uniform by default.

    Returns
    -------
    np.ndarray
        Integer regimes, shape ``(N, T)``.
    """
    P = np.asarray(P, dtype=float)
    N, n_regimes = int(P.shape[0]), int(P.shape[-1])
    if P.shape != (N, n_regimes, n_regimes):
        raise ValueError(f"P must have shape (N, K, K), got {P.shape}.")
    if not np.allclose(P.sum(axis=-1), 1.0) or np.any(P < 0):
        raise ValueError("Every row of P must be a probability vector.")
    if pi0 is None:
        pi0 = np.full(n_regimes, 1.0 / n_regimes)
    cum0 = np.cumsum(pi0)
    cumP = np.cumsum(P, axis=-1)
    people = np.arange(N)

    def pick(cum: np.ndarray, u: np.ndarray) -> np.ndarray:
        # Inverse CDF; the min() guards a last cumulative sum just below 1.
        return np.minimum((u[:, None] >= cum).sum(axis=-1), n_regimes - 1)

    regimes = np.empty((N, n_trials), dtype=int)
    regimes[:, 0] = pick(np.broadcast_to(cum0, (N, n_regimes)), rng.random(N))
    u = rng.random((N, n_trials - 1))
    for i in range(1, n_trials):
        regimes[:, i] = pick(cumP[people, regimes[:, i - 1]], u[:, i - 1])
    return regimes


def _check_ddm_trials(rt: np.ndarray, t: np.ndarray) -> None:
    """Raise when a DDM trial has no response or was cut at ``DDM_MAX_T``.

    ssm-simulators returns a walk still running at ``max_t`` as an ordinary
    response (the side of the start point it is on); its decision time lands
    just under ``max_t``, off by the drift of its float32 clock (about 0.7 s
    at 100 s and a 1e-4 step), hence the 1 s margin.
    """
    if np.any(rt < 0):
        raise RuntimeError(
            "The DDM simulator returned trials without a response; this should "
            "not happen for the recovery population."
        )
    capped = (rt - np.asarray(t, dtype=float)[:, None]) >= DDM_MAX_T - 1.0
    if np.any(capped):
        people = sorted({int(n) for n in np.argwhere(capped)[:, 0]})
        raise RuntimeError(
            f"{int(capped.sum())} DDM trial(s) of people {people} ran to the "
            f"simulator's limit of {DDM_MAX_T} s without a response."
        )


def _choose_people(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    """Return ``k`` distinct people out of ``n``, in increasing order."""
    return np.sort(rng.choice(n, size=k, replace=False))


def simulate_rsssm_population(
    seed: int,
    n_participants: int = TARGET_SIZE["n_participants"],
    n_trials: int = TARGET_SIZE["n_trials"],
    population: RecoveryPopulation | None = None,
) -> tuple[pd.DataFrame, RecoveryTruth]:
    """Simulate one regime-switching DDM data set from the recovery population.

    Parameters
    ----------
    seed
        Seed of every random draw; the same seed gives the same data.
    n_participants
        Number of people N (20 at target size, 6 in the slow tests).
    n_trials
        Number of trials T per person (300 at target size, 150 in the slow
        tests).
    population
        Population values; the target population by default.

    Returns
    -------
    data
        Long-format data with columns ``participant_id``, ``trial``, ``rt`` and
        ``response`` (-1 or 1), sorted by person and trial, ready for
        ``hssm.RSSSM(data, model="ddm", K=2, ...)``.
    truth
        The true values (:class:`RecoveryTruth`).
    """
    if not _is_int(seed) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")
    if not _is_int(n_participants) or n_participants < 1:
        raise ValueError(
            f"n_participants must be an integer >= 1, got {n_participants!r}."
        )
    if not _is_int(n_trials) or n_trials < 2:
        raise ValueError(f"n_trials must be an integer >= 2, got {n_trials!r}.")
    pop = population if population is not None else RecoveryPopulation()
    N, T = int(n_participants), int(n_trials)
    rng = {
        name: np.random.default_rng(child)
        for name, child in zip(
            _STREAMS, np.random.SeedSequence(int(seed)).spawn(len(_STREAMS))
        )
    }

    # v: ascending in the regime, through a positive gap.
    v0 = pop.mu_v0 + pop.sd_v0 * rng["v0"].standard_normal(N)
    gap = np.exp(pop.mu_log_gap + pop.sd_log_gap * rng["log_gap"].standard_normal(N))
    n_small = pop.small_gap_count(N)
    if n_small > N:
        raise ValueError(f"n_small_gap={n_small} exceeds the number of people ({N}).")
    small = _choose_people(rng["small_gap_people"], N, n_small)
    gap[small] = pop.small_gap
    v = np.stack([v0, v0 + gap], axis=1)

    # a: baseline plus a centred shift, log a(n, k) = b(n) -/+ d(n) / 2.
    b = pop.mu_log_a + pop.sd_log_a * rng["log_a_baseline"].standard_normal(N)
    d = pop.mu_shift + pop.sd_shift * rng["log_a_shift"].standard_normal(N)
    a = np.exp(np.stack([b - d / 2, b + d / 2], axis=1))

    z = expit(pop.mu_logit_z + pop.sd_logit_z * rng["logit_z"].standard_normal(N))
    t = np.exp(pop.mu_log_t + pop.sd_log_t * rng["log_t"].standard_normal(N))

    stay_logit = np.asarray(pop.stay_logit_mean, dtype=float)[None, :] + (
        pop.stay_logit_sd * rng["stay_logit"].standard_normal((N, K))
    )
    p_stay = expit(stay_logit)
    regimes = simulate_regime_paths(_transition_matrices(p_stay), T, rng["regimes"])

    # DDM trials: one simulator call and one seed per person.
    ddm_seeds = rng["ddm"].integers(2**31 - 1, size=N)
    rt, response = np.empty((N, T)), np.empty((N, T))
    for n in range(N):
        sims = np.asarray(
            simulate_data(
                model="ddm",
                theta={
                    "v": v[n, regimes[n]],
                    "a": a[n, regimes[n]],
                    "z": np.full(T, z[n]),
                    "t": np.full(T, t[n]),
                },
                size=1,
                random_state=int(ddm_seeds[n]),
                output_df=False,
                delta_t=DDM_DELTA_T,
                max_t=DDM_MAX_T,
            )
        )
        rt[n], response[n] = sims[:, 0], sims[:, 1]
    _check_ddm_trials(rt, t)

    # Lapses: drawn for every trial so the stream does not depend on p_outlier.
    lapse_u = rng["lapses"].random((N, T))
    lapse_rt = rng["lapses"].uniform(0.0, LAPSE_UPPER, (N, T))
    lapse_response = rng["lapses"].choice([-1.0, 1.0], size=(N, T))
    lapses = lapse_u < pop.p_outlier
    rt = np.where(lapses, lapse_rt, rt)
    response = np.where(lapses, lapse_response, response)

    data = pd.DataFrame(
        {
            "participant_id": np.repeat(np.arange(N), T),
            "trial": np.tile(np.arange(T), N),
            "rt": rt.ravel(),
            "response": response.ravel(),
        }
    )
    truth = RecoveryTruth(
        seed=int(seed),
        population=pop,
        v=v,
        a=a,
        z=z,
        t=t,
        log_a_baseline=b,
        log_a_shift=d,
        p_stay=p_stay,
        regimes=regimes,
        lapses=lapses,
        small_gap_people=tuple(int(n) for n in small),
    )
    return data, truth
