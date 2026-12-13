# Hierarchical regime-switching SSMs: the science and the math

**Issue:** [#957](https://github.com/lnccbrown/HSSM/issues/957)
**Status:** design for the hierarchical (partial-pooling) release; the 0.6.0 model it extends has shipped
**Companions:** [hssm_hmm.md](./hssm_hmm.md) (the rigorous design of `RSSSM`; its [§11](./hssm_hmm.md#11-hierarchical-release-plan-partial-pooling) is the PR-by-PR plan for this release); [hssm_hmm_overview.md](./hssm_hmm_overview.md) (summary for applied users)

A hierarchical regime-switching SSM gives each participant their own regime parameters, and their own switching rates, drawn from a population distribution fitted in the same model. The likelihood stays the forward algorithm that ships in HSSM 0.6.0. The new math is in the priors, in keeping regime labels consistent across people, and in the sampler.

This note covers RSSSM as it ships (§2), the hierarchical extension (§3 to §7), the spike that fitted the full target model (§8), and the design decisions taken from it (§9). Later pull requests implement it step by step, following [hssm_hmm.md §11](./hssm_hmm.md#11-hierarchical-release-plan-partial-pooling).

**Sources.**

- Code: HSSM `main` at `ff5c48a`. `src/hssm/hmm/` there is the 0.6.0 code (tag `v0.6.0`, `1e44cd0`) plus the themed `_draw_regime_recovery` helper from #1553. Line numbers below refer to `ff5c48a`.
- The spike: branch `957-spike-hierarchical-rsssm`, commit [`4f9a988`](https://github.com/lnccbrown/HSSM/tree/4f9a9883b547207a99f8b8ee99c3cfb773fc0b64/spike/hierarchical_rsssm): `README.md`, `results/SUMMARY.md` and one JSON report per fit. It is throwaway code and is not for merging. Fit results (timings, gate numbers, recovery, the simulated populations) are copied from those JSON reports; the software versions and the machine from `README.md`; the priors, the lapse model and the starting values from `common.py`; the gate statistics (ESS as the smaller of bulk and tail, the flip count) from `diagnostics.py`.
- An earlier prototype (May 2026) that pooled v alone. It is not in the repository, so its findings are quoted as reported.

Points marked ⚠ unverified are reasoning or measurements that no run in the sources above has checked.

---

## 1. The science

Regimes make non-stationary behaviour measurable: lapses that come in runs, and switches between strategies. The [design overview](./hssm_hmm_overview.md) names both as the driving uses.

- **Lapses cluster.** "When someone zones out they do so for a stretch, not for one isolated trial." HSSM's iid `p_outlier` mixture treats each trial on its own. The Markov chain measures how often people enter the lapse state and how long they stay.
- **Strategies switch.** People move between speed and accuracy emphasis, or between response strategies, within one session.
- **Questions sit at two levels.** Population: what is the drift in the engaged state, and do patients lapse more often or for longer than controls? Individual: how lapse-prone is this person, and does it track a questionnaire score?
- **A hierarchy answers both in one fit.** People with little data borrow strength from the group. In an HMM data is thin by nature: a regime is informed only by the trials spent in it, and switching only by the few switches a person makes.

---

## 2. What ships in HSSM 0.6.0

RSSSM in HSSM 0.6.0 sums the hidden regimes out with the forward algorithm, and pools people either fully or not at all. Its [API page](../docs/api/rsssm.md) marks it experimental.

### 2.1 Generative model

Participants are n = 1, …, N, trials t = 1, …, Tₙ and regimes k = 0, …, K − 1. Each trial yₙₜ = (rt, response) has density f(y | θ), from an analytical likelihood or a LAN.

```math
s_{n,1} \sim \mathrm{Cat}(\pi_0), \qquad
s_{n,t} \mid s_{n,t-1} = j \;\sim\; \mathrm{Cat}\big(P_{j,\cdot}\big), \qquad
y_{n,t} \mid s_{n,t} = k \;\sim\; f(\cdot \mid \theta_k)
```

θₖ holds two kinds of parameters. Switching parameters take one value per regime, for example vₖ. Shared parameters take the same value in every regime, for example a, z and t. A third mode fixes a parameter per regime (a length-K vector).

### 2.2 Likelihood: the forward algorithm

NUTS handles only continuous parameters, so the regimes are summed out exactly:

```math
p(y_n \mid \theta, P, \pi_0) = \sum_{s_1, \dots, s_T} \pi_0(s_1)\, f(y_1 \mid \theta_{s_1}) \prod_{t=2}^{T} P_{s_{t-1}, s_t}\, f(y_t \mid \theta_{s_t})
```

The sum has K^T paths. The forward recursion computes it in O(T × K²):

```math
\begin{aligned}
\alpha_1(k) &= \pi_0(k)\, f(y_1 \mid \theta_k) \\
\alpha_t(k) &= \Big[ \sum_{j} \alpha_{t-1}(j)\, P_{jk} \Big]\, f(y_t \mid \theta_k), \qquad t = 2, \dots, T \\
p(y_n \mid \theta, P, \pi_0) &= \sum_{k} \alpha_T(k)
\end{aligned}
```

- **Scaled in code.** [`forward.py`](../src/hssm/hmm/likelihoods/forward.py) renormalises αₜ at every trial. The normalisers cₜ are the one-step-ahead predictive densities, so the log-likelihood is their sum (below).
- **Per-trial log-likelihood.** The log cₜ terms are what `compute_log_likelihood` hands to `arviz.loo`. [`ffbs.py`](../src/hssm/hmm/ffbs.py) computes them as δₜ = log Zₜ − log Zₜ₋₁ from an unscaled NumPy filter, which is the same quantity.
- **Batched.** All participants advance in one `pytensor.scan` with an (N, K) state. Padded trials get emission log-density 0, which leaves the marginal unchanged because the rows of P sum to 1.
- **One potential.** The model adds the sum over participants as a single `pm.Potential("hmm_loglik")`. Check 1 (§11) shows that the recursion equals the brute-force sum over all 2⁸ paths.

```math
c_t = p(y_t \mid y_1, \dots, y_{t-1}), \qquad \log p(y_n \mid \theta, P, \pi_0) = \sum_{t=1}^{T} \log c_t
```

### 2.3 What 0.6.0 assumes about people

| Mode | Emission parameters | P and π₀ |
| --- | --- | --- |
| Full pooling (default) | one θₖ for everybody | global |
| No pooling (`pooling="none"`) | θₙₖ per person, same fixed prior, unrelated across people | global |

Each row of P has a Dirichlet prior with 20 on the diagonal and 2 elsewhere ([`StickyDirichlet`](../src/hssm/hmm/specs.py)). At K = 2 that is a prior-mean stay probability of 20/22 ≈ 0.91 (check 5). π₀ is uniform and fixed by default; a global Dirichlet π₀ is opt-in.

Neither mode is what a lab usually wants. Full pooling erases individual differences. No pooling gives no population estimate, and an unvisited regime "falls back to a prior-driven value" ([hssm_hmm.md](./hssm_hmm.md), TL;DR table).

### 2.4 Labels and regime recovery

Relabelling the regimes leaves the likelihood unchanged, so the posterior holds K! copies of every solution. One anchor switching parameter, v by default, gets PyMC's ordered transform (`Ordered.backward`, PyMC 6.4.0):

```math
x_0 = u_0, \qquad x_k = x_{k-1} + e^{u_k}, \quad k = 1, \dots, K-1
```

Regime 0 is therefore the lowest-v regime. A descending anchor is the negation of an ascending one (`_make_descending_anchor`, [`rsssm.py`](../src/hssm/hmm/rsssm.py) line 1029). Under no pooling the transform acts on the last axis of the (N, K) anchor, so every person's row is ordered.

After sampling, `infer_regimes` runs forward-filter backward-sample on each selected posterior draw. It draws the last regime from the final α, then works backwards:

```math
s_T \sim \mathrm{Cat}\big(\alpha_T(\cdot)\big), \qquad p(s_t = k \mid s_{t+1}, y) \propto \alpha_t(k)\, P_{k, s_{t+1}}
```

### 2.5 Where the code does it (`ff5c48a`)

| What | Where |
| --- | --- |
| Model graph | `RSSSM._build_pymc_model`, [`rsssm.py`](../src/hssm/hmm/rsssm.py) line 777: `P` (K, K) Dirichlet, `log_pi0` (K,), then one call to the L3 builder |
| Per-parameter RVs | `_make_param` (line 844), `_make_switching_rv` (line 1004), `_make_descending_anchor` (line 1029) |
| Sampler default | `RSSSM.sample(nuts_sampler="numpyro")`, line 1168 |
| Emission | `build_log_emission`, [`builder.py`](../src/hssm/hmm/likelihoods/builder.py): one pooling mode, `"full"` or `"none"`, for all parameters |
| Forward pass | `forward_log_marginal(log_emission_lik (N, T, K), log_P (K, K), log_pi0 (K,), mask (N, T))`, [`forward.py`](../src/hssm/hmm/likelihoods/forward.py) |
| FFBS and per-trial log-likelihood | [`ffbs.py`](../src/hssm/hmm/ffbs.py): NumPy loops over chains × draws × people × trials, with a global `log_P` (K, K) |
| Pooling specs | `PoolingSpec = Union[FullPooling, NoPooling]`, [`specs.py`](../src/hssm/hmm/specs.py) line 224 |

---

## 3. Adding hierarchies

The hierarchy lives entirely in the prior. Given their own parameters people stay independent, so each person's likelihood is the same forward marginal. With population parameters φ and person-level parameters θₙ and P⁽ⁿ⁾:

```math
p\big(\phi, \{\theta_n, P^{(n)}\}, y\big) = p(\phi) \prod_{n=1}^{N} p\big(\theta_n, P^{(n)} \mid \phi\big)\; \underbrace{p\big(y_n \mid \theta_n, P^{(n)}, \pi_0^{(n)}\big)}_{\text{forward algorithm}}
```

**Diagram 1: population, person, hidden regimes, trials.**

```mermaid
flowchart TD
    PHI["<b>Population level (new)</b><br/>means μ and spreads σ of: v₀, log v-gap,<br/>log a baseline, a shift, logit z, log t, stay logits"]
    subgraph PERSON["Person n = 1, …, N"]
        direction TB
        TH["<b>θₙ</b>: v(n, k) ordered in k,<br/>a(n, k), z(n), t(n)"]
        PN["<b>P⁽ⁿ⁾</b>: K × K switching rates<br/>(or one global P)"]
        PI0["<b>π₀</b>: uniform, or stationary for P⁽ⁿ⁾"]
        subgraph REG["Hidden regimes: summed out by the forward algorithm"]
            direction LR
            S1["s(n, 1)"] --> S2["s(n, 2)"] --> SD["…"] --> ST["s(n, Tₙ)"]
        end
        subgraph TRI["Trials: observed (rt, response)"]
            direction LR
            Y1["y(n, 1)"] ~~~ Y2["y(n, 2)"] ~~~ YD["…"] ~~~ YT["y(n, Tₙ)"]
        end
        PI0 --> REG
        PN -- "transitions" --> REG
        REG -- "regime k picks θ(n, k)" --> TRI
        TH -- "f(y | θ(n, k))" --> TRI
    end
    PHI --> TH
    PHI --> PN

    classDef new stroke:#c2185b,stroke-width:3px
    class PHI new
```

Read it top down. The person box is today's model, run once per participant. The hierarchy adds the population level above it and a transition matrix per person.

The no-pooling path already evaluates emissions with per-person tensors of shape (N, K) and (N,). Three things are new:

- the population nodes those tensors are built from (§3.1, §3.2);
- per-person transition matrices: the forward step takes log P with shape (N, K, K) instead of (K, K), a broadcast inside the same batched scan (§3.3, §4);
- regime labels kept consistent across people (§5).

### 3.1 Regime-specific SSM parameters

Each parameter m gets a link gₘ onto the real line: identity for v, log for a and t, logit for z and `p_outlier`. In non-centred form, with standard-normal offsets ε (written ε, not z, to avoid a clash with the DDM's z):

```math
\begin{aligned}
\text{switching:} \quad & g_m\big(\theta^{m}_{n,k}\big) = \mu^{m}_{k} + \sigma^{m}_{k}\, \varepsilon^{m}_{n,k} \\
\text{shared:} \quad & g_m\big(\theta^{m}_{n}\big) = \mu^{m} + \sigma^{m}\, \varepsilon^{m}_{n} \\
& \varepsilon \sim \mathcal{N}(0, 1)
\end{aligned}
```

μ is the population mean and σ the spread between people. Partial pooling is a precision-weighted compromise. Suppose person n's trials in regime k alone give an estimate θ̂ₙₖ with precision λₙₖ. The population prior Normal(μₖ, σₖ²) pulls it toward μₖ:

```math
\mathbb{E}\big[\theta_{n,k} \mid \cdot\,\big] \approx \frac{\lambda_{n,k}\, \hat\theta_{n,k} + \sigma_k^{-2}\, \mu_k}{\lambda_{n,k} + \sigma_k^{-2}}, \qquad \lambda_{n,k} \text{ grows with } \sum_{t} p\big(s_{n,t} = k \mid y_n\big)
```

The sum is the expected number of trials person n spends in regime k. A person who rarely lapses therefore gets a lapse-regime estimate pulled toward the population, the case no pooling handles worst.

HSSM's own HDDM-style group priors ([`prior.py`](../src/hssm/prior.py), `HDDM_SETTINGS_GROUP`) are only a partial starting point. HSSM uses them under identity links only (under log and logit links it uses link-scale Normal priors), and their HalfNormal(2.0) spread for v is far looser than the HalfNormal(1.0) that let the prototype's degenerate mode in (§6). §3.2 gives the defaults the spike settled.

### 3.2 The release's parameterisation

The target model has v and a switching by regime, and v, a, z and t pooled across people. Each block is non-centred; Diagram 3 (§4) shows the shapes.

**v: each person ordered by construction.** The hierarchy sits on the increments that PyMC's ordered transform already uses (§5 explains why). Each gap is a draw from N(μ_g, σ_g) truncated at zero, reached from a standard-normal offset through the truncated normal's quantile function:

```math
\begin{aligned}
v_{n,0} &= \mu_v + \sigma_v\, \varepsilon^{v}_{n} \\
v_{n,k} &= v_{n,k-1} + g_{n,k}, \qquad g_{n,k} = \mu_{g,k} - \sigma_{g,k}\, \Phi^{-1}\!\Big( \Phi\big(\mu_{g,k} / \sigma_{g,k}\big)\, \Phi\big(-\varepsilon^{g}_{n,k}\big) \Big), \qquad k = 1, \dots, K-1
\end{aligned}
```

- The map from the offset to the gap is increasing and one-to-one onto (0, ∞). The gap tends to 0 only as the offset tends to −∞, so a person's regimes can come as close as their data say, with no floor. When μ_g/σ_g is large the gap is close to μ_g + σ_g ε. The code writes the map with `erfc` and `erfcinv`, which stay accurate for large offsets.
- Why this distribution, and the ones it replaced, is §9, decision 12. `PartialPooling(gap=...)` still offers positive gaps from a log-normal, exp(μ_g + σ_g ε), a half-normal, σ_g |ε|, or a softplus of a normal.
- Each gap gets its own population (μ_g, σ_g); at K = 2 there is one gap. μ_g is the location of the untruncated normal, positive under its default prior, and not the gaps' mean.
- The per-regime population means of v are derived quantities, exposed as Deterministics: μ_v for regime 0, and at K = 2 μ_v plus the gap's population mean for regime 1. For the truncated gap that mean is μ_g + σ_g φ(μ_g/σ_g)/Φ(μ_g/σ_g). It is exp(μ_g + σ_g²/2) for a log-normal gap and σ_g√(2/π) for a half-normal gap with scale σ_g; a softplus-normal gap has no closed form, so it is computed by Gauss–Hermite quadrature.
- A descending order negates the ascending construction, as `_make_descending_anchor` does today.
- Cost: a person whose data show no gap still pulls the population's gap mean and spread, since every person contributes a positive gap.

**a: baseline plus a centred, signed shift.** At K = 2:

```math
\log a_{n,k} = b_n + c_k\, s\, d_n, \qquad c = \big(-\tfrac{1}{2}, +\tfrac{1}{2}\big), \qquad b_n = \mu_b + \sigma_b\, \varepsilon^{b}_{n}, \qquad d_n = \mu_d + \sigma_d\, \varepsilon^{d}_{n}
```

- The shift d is signed: a person's a may rise or fall with v. v alone labels the regimes, since each person is ordered on v (§5). s ∈ {+1, −1} (`shift_direction`) only sets the sign convention of μ_d.
- With a positive gap distribution (`gap="lognormal"`, `"halfnormal"` or `"softplus"`) d is a positive magnitude from that distribution, d_n = exp(μ_d + σ_d ε) for the log-normal, and every person's shift has the sign s: the spike's same-sign shift (§8.6). There s is not estimated: estimating it would bring back the second mode that same-sign shifts remove (§5). On a population whose true shifts have both signs, same-sign shifts mislabel people (§9, decision 11).
- d = 0 gives every regime a = exp(b), the "a pooled, same in every regime" model of PR 4. A signed d reaches it at μ_d = 0 and ε = 0. A log-normal d never does, so parity tests set it through its link (μ_d = −50) or call the person-level construction with d = 0 directly.
- Pooling a switching a with K > 2 raises `NotImplementedError`: how a centred shift generalises beyond K = 2 is open.

**z and t: pooled per person, the same in every regime.**

```math
\operatorname{logit} z_n = \mu_z + \sigma_z\, \varepsilon^{z}_{n}, \qquad \log t_n = \mu_t + \sigma_t\, \varepsilon^{t}_{n}
```

t has a soft floor and no hard bound at the fastest RT. HSSM's analytical DDM clamps the first-passage density at exp(`LOGP_LB`) = exp(−66.1) and gives a trial faster than t the log-density −66.1 ([`analytical.py`](../src/hssm/likelihoods/analytical.py)). As t nears a trial's RT, that trial's log-density falls smoothly and steeply over the last few hundredths of a second (for rt = 0.4 s at v = 0.5, a = 1.4, z = 0.5: −15 at 0.05 s before the RT, −43 at 0.02 s) to a plateau near −66 to −68, and is −66.1 past the RT (check 17): there is no step of 66 nats at t = RT, only one of a few nats. Without lapses a trial faster than t therefore costs about 65–70 nats and adds no gradient; with `p_outlier`, the lapse absorbs it. Each person's t starts at 0.025, as in no pooling (`INITVAL_SETTINGS`).

**p_outlier** is not pooled. RSSSM accepts it fixed per regime (a length-K vector) or switching (listed in `switching_params`); a scalar or a single prior shared by all regimes raises `NotImplementedError` (the global iid form, rejected by [hssm_hmm.md decision 10.1.9](./hssm_hmm.md#101-decisions)). Under partial pooling only the fixed vector is allowed: `p_outlier` in `switching_params` raises ([hssm_hmm.md §11.2](./hssm_hmm.md#112-rules-for-every-pr)), and no PR of this release lifts that. The spike's lapse fits used the rejected global form (§8.1).

**Default priors** (the spike's, except those of v's gap and P's spread). The prior predictive check of §8.8 covers them all except the gap's: it used the spike's log-normal gap, and P's spread at HalfNormal(0.25), (0.5) and (1). The population means of a, z and t are HSSM's HDDM group means (`HDDM_MU`) moment-matched onto the link scale (check 9); the spreads are HalfNormal on the link scale.

| Block | Population mean | Spread between people |
| --- | --- | --- |
| v (regime 0) | μ_v ~ N(0, 2) | σ_v ~ HalfNormal(0.4) |
| v gap (truncated normal) | μ_g ~ LogNormal(0, 1) | σ_g ~ HalfNormal(1) |
| log a baseline b | μ_b ~ N(0.294, 0.472), from Gamma(mean 1.5, sd 0.75) | σ_b ~ HalfNormal(0.3) |
| shift d of log a (signed) | μ_d ~ N(0, 0.5) | σ_d ~ HalfNormal(0.3) |
| logit z | μ_z ~ N(0, 0.458), from Beta(10, 10) | σ_z ~ HalfNormal(0.5) |
| log t | μ_t ~ N(−1.956, 0.833), from Gamma(mean 0.2, sd 0.2) | σ_t ~ HalfNormal(0.5) |
| stay logits (K = 2) | m_k ~ N(2.303, 1), 2.303 = log(20/2) | τ_k ~ HalfNormal(1) |

- The exact moment match for logit z gives a spread of 0.459; the spike used 0.458.
- μ_g's LogNormal(0, 1) is the log-normal gap's N(0, 1) prior on the log of the median gap, moved onto the location. With σ_g ~ HalfNormal(1) it puts the population's mean gap at a median of 1.37, with 90% of its mass between 0.41 and 5.19.
- The signed shift's prior is that of the pooled-normal shift the spike fitted (§8.6); §8.8's prior predictive check used it. Under a positive gap distribution the shift's prior is the spike's same-sign one: μ_d ~ N(−1.5, 1) and σ_d ~ HalfNormal(0.5) on the log magnitude for the log-normal. The log-normal gap keeps μ_g ~ N(0, 1) and σ_g ~ HalfNormal(0.4).
- τ_k's HalfNormal(1) replaced the spike's HalfNormal(0.5), which pulled people's stay probabilities together at a true logit spread of 1.0 (§9, decision 23).
- HSSM's link-scale defaults for a group intercept, mean N(0, 0.25) and spread Weibull(1.5, 0.3), also give plausible data for a and z (§8.8). But they hold a's population mean within 0.61–1.63 (95%, check 9).
- Starting values: every spread at 0.1 (the prototype's lesson against the degenerate mode), t's population mean at log 0.025, and the offsets, μ_v and μ_g jittered.

### 3.3 Switching rates: a transition matrix per person

The only data about P⁽ⁿ⁾ are the switches person n makes. At a stay probability of 0.9 that is about 30 in 300 trials, all hidden. So pooling matters most here, and the geometry is hardest.

**Chosen: logistic-normal.** Take each row's stay entry as the reference and model the switch logits:

```math
P^{(n)}_{j,\cdot} = \operatorname{softmax}\big(\ell^{(n)}_{j,\cdot}\big), \qquad \ell^{(n)}_{j,j} = 0, \qquad \ell^{(n)}_{j,k} = \eta_{jk} + \tau_j\, \varepsilon^{P}_{n,j,k} \quad (k \neq j)
```

At K = 2 it reduces to each person's persistence in regime k, with an expected dwell time of 1/(1 − Pₖₖ) trials. In the stay-logit form the spike fitted, m_k = −η_k:

```math
\ell_{n,k} = \operatorname{logit} P^{(n)}_{kk} = m_k + \tau_k\, \varepsilon^{P}_{n,k}, \qquad \log P^{(n)}_{kk} = -\operatorname{softplus}\big(-\ell_{n,k}\big), \quad \log P^{(n)}_{k,1-k} = -\operatorname{softplus}\big(\ell_{n,k}\big)
```

- **Sampler-friendly.** It is non-centred and unconstrained, which suits NUTS.
- **Same centre as 0.6.0's default.** Centring the switch logits at η = log(2/20) ≈ −2.30 reproduces the 0.6.0 sticky prior's mean matrix at the centre, for any K (check 7); the two priors still differ. At K = 2 the sticky stay probability is Beta(20, 2), with mean 0.909 and median 0.921. The logistic-normal's median stays at 0.909 for any spread, while its mean drops: with m fixed at 2.303 it falls from 0.909 to 0.901 at a logit spread of 0.5 and to 0.877 at 1.0. Under the default m_k ~ N(2.303, 1) the mean is already 0.877 at zero spread, and 0.853 with the default τ_k ~ HalfNormal(1) (0.870 with the spike's HalfNormal(0.5); check 8).
- **Ready for covariates.** Adding βⱼₖ · xₙₜ to the logits gives covariate-driven switching (fatigue, reward, condition). P then varies by trial and enters the scan as a (T, N, K, K) sequence. That is outside this release.
- **Evidence.** In the spike (seed 1, true logit spread 0.5) a per-person P recovered stay probabilities with RMSE 0.030 and 95% coverage, against 0.035 and 37.5% for a global P (§8.7). In the release runs at a true logit spread of 1.0 (3 seeds, §9 decision 23) the default model had an RMSE of 0.105 and covered 98 of 120 stay probabilities, against 0.123 and 41 of 120 for a global P with no pooling.

**Rejected: a Dirichlet hierarchy.** Each person's row would be a Dirichlet draw around a population mean row, with a concentration κⱼ measuring how alike people are:

```math
P^{(n)}_{j,\cdot} \sim \mathrm{Dirichlet}\big(\kappa_j\, m_j\big), \qquad m_j \sim \mathrm{Dirichlet}(\text{sticky}), \qquad \kappa_j > 0
```

It is the closest generalisation of 0.6.0's prior and easy to read, but it has no simple non-centred form. With about 30 hidden switches per person, (κ, P⁽ⁿ⁾) forms the funnel the prototype hit for v, and small κ pushes rows toward the simplex corners, where log P diverges. ⚠ unverified: not fitted.

A cheaper variant of either: one random effect per person and row (how sticky regime j is for that person) instead of one per off-diagonal entry. The two coincide at K = 2.

### 3.4 Starting state

Only each person's first trial informs their π₀, so a per-person estimate is hopeless. Keep it global, or, with per-person P⁽ⁿ⁾, use the chain's stationary distribution (check 4):

```math
\pi P^{(n)} = \pi; \qquad K = 2: \quad \pi = \frac{\big(1 - P_{11},\; 1 - P_{00}\big)}{2 - P_{00} - P_{11}}
```

That adds no parameters but assumes the session starts in equilibrium; a warm-up phase breaks it. It is opt-in (`initial_distribution="stationary"`, PR 9); uniform stays the default.

---

## 4. The computation, before and after

From the emission onward the computation keeps its shapes. The hierarchy adds tensors at the top, and the transition matrix gains a person axis. N is the number of people, T the trials per person after padding, K the regimes, and M = N × T the rows. The shapes below are those of the code at `ff5c48a`.

**Diagram 2: HSSM 0.6.0, full pooling.**

```mermaid
flowchart TD
    subgraph FREE["Free parameters (full pooling)"]
        direction LR
        V["v: Normal prior,<br/>ordered transform<br/><b>(K,)</b>"]
        SH["a, z, t: shared<br/><b>()</b> each"]
        P["P: sticky Dirichlet<br/>per row<br/><b>(K, K)</b>"]
        PI["π₀: fixed uniform<br/><b>(K,)</b>"]
    end
    DATA[("rt, response<br/><b>(M, 2)</b>, M = N·T")]
    MASK[("mask<br/><b>(N, T)</b>")]
    PK["regime k: v[k], a, z, t<br/>scalars <b>()</b>"]
    EMIT["SSM logp, once per regime<br/><b>(M,)</b> × K, stacked <b>(M, K)</b>"]
    LE["log_e <b>(N, T, K)</b><br/>0 at padded trials"]
    LP["log_P <b>(K, K)</b>"]
    LPI["log_pi0 <b>(K,)</b>"]
    INIT["α₀ = log_pi0 + log_e[:, 0]<br/><b>(N, K)</b>, normalised;<br/>log_c₀ <b>(N,)</b>"]
    SEQ["scan over trials:<br/>log_e[:, 1:] as <b>(T−1, N, K)</b>"]
    STEP["step t: logsumexp over j of<br/>α <b>(N, K, 1)</b> + log_P <b>(1, K, K)</b><br/>→ <b>(N, K)</b>, + log_e[:, t] <b>(N, K)</b>;<br/>normaliser log_c_t <b>(N,)</b>"]
    SUM["log Z = log_c₀ + Σ log_c_t <b>(N,)</b><br/>summed over people <b>()</b>"]
    POT(["pm.Potential hmm_loglik <b>()</b>"])

    V --> PK
    SH --> PK
    PK --> EMIT
    DATA --> EMIT
    EMIT --> LE
    MASK --> LE
    P --> LP
    PI --> LPI
    LE --> INIT
    LPI --> INIT
    LE --> SEQ
    INIT --> STEP
    SEQ --> STEP
    LP --> STEP
    STEP --> SUM --> POT
```

- With `pooling="none"`, v is (N, K) (each row ordered), a, z and t are (N,), and `build_log_emission` repeats each person's value over their T trials to (M,). No population level ties them together.
- With a LAN on `backend="jax"`, each per-regime value is broadcast to a per-row (M,) vector for the JAX `vmap` (`broadcast_params`).
- An estimable π₀ (`DirichletInitialDistribution`) is a (K,) Dirichlet RV in place of the fixed vector.

**Diagram 3: the hierarchical model.** Thick solid borders mark new nodes, dashed borders changed ones. It is drawn at K = 2; for K > 2 the stay logits become switch logits with means η of shape (K, K − 1) and offsets of shape (N, K, K − 1) (§3.3).

```mermaid
flowchart TD
    subgraph POP["NEW: population nodes"]
        direction LR
        MV["v: μ_v, σ_v;<br/>log gap: μ_g, σ_g<br/><b>()</b> each"]
        MA["a: μ_b, σ_b;<br/>shift: μ_d, σ_d<br/><b>()</b> each"]
        MZT["z: μ_z, σ_z;<br/>t: μ_t, σ_t<br/><b>()</b> each"]
        MS["stay logits:<br/>m <b>(K,)</b>, τ <b>(K,)</b>"]
    end
    EPS["NEW: offsets ε ~ N(0, 1)<br/><b>(N,)</b> per block;<br/><b>(N, K)</b> for stay logits"]
    subgraph PERS["NEW: person-level values (non-centred)"]
        direction LR
        PV["v(n, 0) = μ_v + σ_v ε<br/>v(n, 1) = v(n, 0) + exp(μ_g + σ_g ε)<br/><b>(N, K)</b>, ordered per person"]
        PA["log a(n, k) = b(n) ∓ s·d(n)/2<br/>b = μ_b + σ_b ε, d = exp(μ_d + σ_d ε)<br/><b>(N, K)</b>"]
        PZT["logit z = μ_z + σ_z ε <b>(N,)</b><br/>log t = μ_t + σ_t ε <b>(N,)</b>"]
        PS["stay logit m_k + τ_k ε <b>(N, K)</b><br/>→ log_P <b>(N, K, K)</b>"]
    end
    DATA[("rt, response<br/><b>(M, 2)</b>, M = N·T")]
    MASK[("mask<br/><b>(N, T)</b>")]
    PK["CHANGED: regime k: v[:, k], a[:, k], z, t<br/><b>(N,)</b> each, repeated to <b>(M,)</b><br/>(the no-pooling path today)"]
    EMIT["SSM logp, once per regime<br/><b>(M,)</b> × K, stacked <b>(M, K)</b>"]
    LE["log_e <b>(N, T, K)</b><br/>0 at padded trials"]
    LPI["CHANGED: log_pi0 <b>(K,)</b>,<br/>or <b>(N, K)</b> stationary"]
    INIT["α₀ = log_pi0 + log_e[:, 0]<br/><b>(N, K)</b>, normalised;<br/>log_c₀ <b>(N,)</b>"]
    SEQ["scan over trials:<br/>log_e[:, 1:] as <b>(T−1, N, K)</b>"]
    STEP["CHANGED: step t: logsumexp over j of<br/>α <b>(N, K, 1)</b> + log_P <b>(N, K, K)</b><br/>or <b>(1, K, K)</b> for a global P<br/>→ <b>(N, K)</b>, + log_e[:, t];<br/>normaliser log_c_t <b>(N,)</b>"]
    SUM["log Z = log_c₀ + Σ log_c_t <b>(N,)</b><br/>summed over people <b>()</b>"]
    POT(["pm.Potential hmm_loglik <b>()</b>"])

    MV --> PV
    MA --> PA
    MZT --> PZT
    MS --> PS
    EPS --> PERS
    PV --> PK
    PA --> PK
    PZT --> PK
    PK --> EMIT
    DATA --> EMIT
    EMIT --> LE
    MASK --> LE
    PS --> STEP
    PS -. "stationary start (PR 9)" .-> LPI
    LE --> INIT
    LPI --> INIT
    LE --> SEQ
    INIT --> STEP
    SEQ --> STEP
    STEP --> SUM --> POT

    classDef new stroke:#c2185b,stroke-width:3px
    classDef changed stroke:#e65100,stroke-width:3px,stroke-dasharray:6 3
    class POP,PERS,EPS,MV,MA,MZT,MS,PV,PA,PZT,PS new
    class PK,LPI,STEP changed
```

- The new work sits in the three blocks at the top. Below them only the shape of log_P (and, opt-in, of log_pi0) changes; the emission, the mask and the scan keep their shapes.
- Emissions take per-parameter shapes: under partial pooling some parameters may stay global while others are per person (PR 3 pools v first), so the builder resolves each parameter's shape on its own instead of one pooling mode for all.
- A global P goes through the same code as (1, K, K), broadcast inside the step, so full and no pooling keep their numbers (the parity rule in [hssm_hmm.md §11.2](./hssm_hmm.md#112-rules-for-every-pr)).
- `s` in log a is the shift's direction option (§3.2), with regime 0 taking −s·d/2.

---

## 5. Labels across people

Ordering only the group means fixes the global labels, not each person's. The prototype ordered μ_v alone.

With per-person P⁽ⁿ⁾, relabelling one person's regimes leaves their likelihood exactly unchanged (check 2a: difference 0.0). Only the hierarchical prior breaks the tie. For one switching parameter and a person at the group means, the prior odds of the swapped labelling are (check 3):

```math
\frac{p(\text{swapped labels})}{p(\text{correct labels})} = \exp\!\left( -\left( \frac{\mu_1 - \mu_0}{\sigma} \right)^{2} \right)
```

The odds are 1.4 × 10⁻¹¹ when the gap between regimes is 5 spreads, and 0.11 when it is 1.5 spreads.

With one shared P, its asymmetry breaks the symmetry: 15.6 log-units for one simulated person with diagonals 0.95 and 0.80 (check 2b). Fitted matrices are often nearly symmetric, though; the prototype fitted P₀₀ = 0.912 and P₁₁ = 0.913.

When it bites, people flip labels within or between chains. Person-level R-hat fails, σ inflates, and the group means drift together. ⚠ unverified: the prototype's σ_v came out at 0.58 against a true 0.3 with N = 5; its report blames small N, but label flips give the same symptom.

**The fix: order every person by construction** (§3.2). Every person is then ordered on v, the group means follow, and the gap between regimes gets its own population distribution. The cost is one assumption: the anchor orders the regimes the same way for everyone. That is usually what defines them, as in "the lapse regime is the low-drift one".

**A second switching parameter can still flip.** Ordering on v labels a person only as well as their v gap allows. In the spike, two people on seed 4 had a v gap of 0.3 and two of the three largest a shifts (person 9: a = 0.99 vs 1.77; person 19: 1.03 vs 2.00), with nearly symmetric stay probabilities (0.94 and 0.95). Under a pooled normal shift d, the labelling with a's shift reversed was a second mode, and their chains disagreed on which regime has the larger a (R-hat up to 1.74). Lapses are not the cause: the same two people (9 and 19) flip with and without them (the lapse data keep every person's parameters but draw new trials). A same-sign shift (§3.2) gives the reversed mode no prior support; with it seed 4 converged (§8.6). Every true shift on seed 4 was positive, so that run says nothing about people whose true shift opposes the assumed direction.

**Same-sign shifts can still mislabel a person.** Under a same-sign shift a(n, 1) − a(n, 0) has sign s in every draw, and v is ordered by construction, so neither sign can show a flip. A person whose true shift opposes s and whose v gap is small can instead be fitted with the regimes swapped, v's gap collapsing to satisfy the ordering. Every chain can land in that mode, so R-hat does not flag it. ⚠ unverified: a one-person maximum-likelihood toy (T = 300, v gap 0.3, true shift −0.85) preferred the swapped labelling by about 20 nats, with the recovered regime path's balanced accuracy near 0.04; no fit of the hierarchical model has checked it.

**Counting flips (simulated data).** A flip is judged against the simulated truth, on the regime path. For each person and chain, FFBS gives each trial's posterior probability of regime 1; threshold it at 0.5 and compute the balanced accuracy (the mean of the two regimes' hit rates) against the simulated path. A person is flipped in a chain when that accuracy is below 0.4. A person whose regimes cannot be told apart scores near 0.5, so the margin keeps them out. ⚠ unverified: how often such a person falls below 0.4 by chance; PR 1 reports every person's per-chain balanced accuracy. Chains that disagree remain a convergence symptom, caught by person-level R-hat. The spike counted flips with an earlier rule (two chains whose 90% intervals for a(n, 1) − a(n, 0) exclude zero on opposite sides), which cannot fire under a same-sign shift.

---

## 6. Geometry and sampling

The sampler was the binding constraint in the prototype: numpyro stalled at 20 people, while nutpie converged up to 100.

- **Funnels.** Hierarchies create funnels between σ and the person-level values, and non-centred forms are the usual fix. A centred form can sample better for a person with a lot of data in a regime, and in an HMM that amount varies widely.
- **Scale degeneracy.** A low μ_v with a runaway σ_v fits the same person-level values. A HalfNormal(0.4) prior on σ_v and starting values with a small σ tamed it in the prototype; HalfNormal(1.0) let the degenerate mode in.
- **numpyro against nutpie (prototype).** numpyro "handles the pooled funnel only up to ~N=10; by N=20 a chain freezes in the degenerate basin". nutpie "converges cleanly with the same prior": max R-hat ≤ 1.01 for N from 10 to 100, and 5.7 min at N = 100. That prototype pooled v only, ordered the group means only, kept a, z, t and P global, used T = 120, and computed R-hat on group-level parameters only.
- **nutpie on the full target model (spike, §8).** N = 20, T = 300, K = 2, 4 chains × 1,000 draws: no divergences in any of the 14 target-size fits, 33–50 leapfrog steps per draw (35–50 for the target model), 14–22 min of sampling on 4 CPUs (31 min for the pooled-normal lapse fit on seed 4, which did not converge), 14–51 s to compile. The spike used nutpie's default numba backend.
- **Today's default.** `RSSSM.sample()` uses `nuts_sampler="numpyro"` ([`rsssm.py`](../src/hssm/hmm/rsssm.py) line 1168). nutpie is not an HSSM dependency: in HSSM's environment `import nutpie` raises `ModuleNotFoundError`, and no CI job installs it. nutpie 0.16.11 (2026-06-30) requires `arviz>=0.23,<2.0`, and PyMC 6.4 requires nutpie ≥ 0.16.10 (`NUTPIE_MIN_VERSION`).
- **LAN emissions under nutpie.** HSSM's JAX-backed LAN op (`LANLogpOp`, `backend="jax"`) registers only a JAX implementation, so under the default Numba linker it already runs in object mode under PyMC's own NUTS, and it would under nutpie's numba backend too. ⚠ unverified: its speed and correctness under nutpie. The options are nutpie's JAX backend or a NotImplementedError (PRs 2 and 3). A LAN on `backend="pytensor"` compiles to PyTensor ops and is not affected.
- **Cost per gradient.** It stays that of no pooling: O(N × T × K²) for the forward pass plus N × T × K emission evaluations. The hierarchy adds O(N × K) prior terms. Wall time grows through harder geometry (more leapfrog steps), not through cost per step.

---

## 7. Checking and comparing hierarchical fits

Regime recovery works unchanged. Predicting a new person needs a different unit to leave out.

- **Regime recovery.** `infer_regimes` runs forward-filter backward-sample per person, with that person's θₙ and P⁽ⁿ⁾ (PR 7 gives FFBS a per-person P).
- **Per-trial log-likelihood.** `compute_log_likelihood` predicts a known person's next trial (per-trial LOO). Today it loops in NumPy over chains × draws × people × trials. `_forward_filter` takes 25 ms per person and draw at T = 300 on the machine used for this note (an earlier measurement on another machine found 10.7 ms). Over 4,000 draws that is 80,000 filters at N = 20 and 400,000 at N = 100: roughly 14–33 min and 70–170 min. PR 7 computes the per-trial terms from the forward scan's own step normalisers, compiled and batched over people and draws. ⚠ unverified: batching across people alone took N = 20 from 14 min to under 1 min in one measurement.
- **Leave-one-participant-out.** Predicting a new person calls for leaving out one participant at a time, with that person's parameters integrated out. Scored instead by log p(yₙ | θₙ, P⁽ⁿ⁾), which conditions on the person's own parameters, PSIS fails at 300 trials per person: in a toy with an exact posterior, 15 of 20 people have Pareto k̂ > 0.7, against 0 of 20 with the parameters integrated out (check 11; the count varies with the seed, but most people exceed 0.7). [Vehtari's CV FAQ](https://users.aalto.fi/~ave/CV-FAQ.html#hierarchical): "Leave-one-group-out (LOGO) cross-validation usually doesn’t work with PSIS approach, unless the group specific parameters are integrated out." K-fold by participant needs the same integral over each person's parameters. This release leaves it out.
- **Predictions for a new person.** Draw φ, then a new person's θ and P, then a regime path, then SSM trials. RSSSM has no posterior-predictive routine yet ([hssm_hmm.md §6.3](./hssm_hmm.md#63-inherited-behavior)).
- **Choosing K** stays delicate ([hssm_hmm.md §1.3](./hssm_hmm.md#13-explicit-out-of-scope-for-v1)).

---

## 8. The spike: the full target model at N = 20

A throwaway script fitted the full target model once, before any production code, to settle the defaults and the gates. Code and results: branch `957-spike-hierarchical-rsssm`, commit [`4f9a988`](https://github.com/lnccbrown/HSSM/tree/4f9a9883b547207a99f8b8ee99c3cfb773fc0b64/spike/hierarchical_rsssm).

### 8.1 Setup

- **Model** (`common.build_model`): v ordered per person through log-gaps; a as baseline plus a centred shift, b and d pooled; z and t pooled on logit and log links; logistic-normal per-person stay logits; uniform π₀. The emission calls HSSM's `logp_ddm` directly (so t keeps its soft floor), bypassing `make_distribution`. The likelihood is the spike's own copy of HSSM's scaled forward recursion (`common.forward_per_person`), generalised to `log_P` of shape (N, K, K); HSSM's `forward_log_marginal` takes only (K, K). It is a hand-built `pm.Model`, not the `RSSSM` class.
- **Variants:** a as independent offsets per regime; one global shift d; same-sign pooled shifts d(n) = exp(μ_d + σ_d ε); a global sticky-Dirichlet P; 0.6.0-style no pooling (independent per-person priors, global P, v ordered per person); a hand-built lapse mixture with a Uniform(0, 20) lapse density and one `p_outlier ~ Beta(1, 15)` shared by all regimes and people. That shared, inferred `p_outlier` is the global iid form RSSSM rejects (§3.2); the lapse fits ran on seed 4 only, with the pooled-normal and the global shift.
- **Data** (`common.simulate`, ssm-simulators' DDM): N = 20, T = 300, K = 2. Population values on the link scales:
  - v(n, 0) ~ N(0.5, 0.3); log gap ~ N(log 1.5, 0.3), except 4 people per seed whose gap is set to 0.3;
  - log a baseline ~ N(log 1.4, 0.15); shift d ~ N(0.3, 0.15), log a(n, k) = b ∓ d/2;
  - logit z ~ N(0.1, 0.2); log t ~ N(log 0.3, 0.2);
  - stay logits ~ N((2.2, 2.9), 0.5); first regime uniform;
  - lapse data: `p_outlier` = 0.05, RT ~ Uniform(0, 20) and a random response (319 of 6,000 trials, 5.3%, on seed 4).
- **Sampling:** nutpie 0.16.11 (numba backend), 4 chains × 1,000 draws after 1,000 tuning steps; PyMC 6.4, PyTensor 3.3.8, ArviZ 1.3, HSSM at `ff5c48a`. Starts: spreads at 0.1, t at 0.025; offsets, μ_v and μ_g jittered.
- **Machine:** 4 CPUs. The first fit ran alone; later fits shared the CPUs with low-priority work, so their wall times are upper bounds. Leapfrog steps per draw are the load-free cost.
- **Fits:** 15 (14 at target size, one at the slow-test size), plus a prior predictive check.

### 8.2 Run and gates

The last column applies the convergence gates as recalibrated ([hssm_hmm.md §11.3](./hssm_hmm.md#113-gate-numbers)): no divergences; group R-hat ≤ 1.02 and bulk and tail ESS ≥ 400; person bulk and tail ESS ≥ 400, R-hat ≤ 1.05 and at most 5% of values above 1.02. Flips are the spike's count (§5: chains confident about opposite signs of a(n, 1) − a(n, 0)), not §11.3's count against the simulated regime path, which the spike did not compute. The recovery gate is judged in §8.3–8.4. "Person values" are v, a, z, t and the stay probabilities (P(stay) only where P is per person); "person ESS min" is the smallest of bulk and tail ESS over them.

| fit | seed | sampling (min) | compile (s) | leapfrog steps per draw | divergences | group R-hat max | group ESS min, bulk / tail | person ESS min | person R-hat max | person values > 1.02 | people flipping a | convergence gates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| target (pooled normal d) | 1 | 18.3 | 51 | 35 | 0 | 1.014 | 635 / 847 | 1161 | 1.007 | 0.0% | none | pass |
| target (pooled normal d) | 2 | 20.2 | 14 | 50 | 0 | 1.015 | 665 / 958 | 631 | 1.007 | 0.0% | none | pass |
| target (pooled normal d) | 3 | 21.6 | 33 | 44 | 0 | 1.008 | 530 / 914 | 1096 | 1.004 | 0.0% | none | pass |
| target (pooled normal d) | 4 | 19.4 | 28 | 44 | 0 | 1.710 | 6 / 15 | 6 | 1.741 | 22.5% | 9, 19 | fail: group, person, a flips |
| target (pooled normal d), lapses | 4 | 30.7 | 34 | 41 | 0 | 1.362 | 9 / 30 | 6 | 1.737 | 15.6% | 9, 19 | fail: group, person, a flips |
| same-sign d | 1 | 14.0 | 27 | 35 | 0 | 1.009 | 611 / 826 | 1141 | 1.004 | 0.0% | none | pass |
| same-sign d | 4 | 16.2 | 29 | 42 | 0 | 1.007 | 608 / 946 | 1272 | 1.004 | 0.0% | none | pass |
| one global d | 1 | 14.1 | 33 | 33 | 0 | 1.007 | 597 / 604 | 783 | 1.005 | 0.0% | none | pass |
| one global d, lapses | 4 | 16.0 | 32 | 38 | 0 | 1.006 | 425 / 646 | 831 | 1.004 | 0.0% | none | pass |
| independent a offsets | 1 | 15.8 | 34 | 34 | 0 | 1.014 | 423 / 363 | 769 | 1.004 | 0.0% | none | fail: group |
| target (pooled normal d), global P | 1 | 16.1 | 34 | 37 | 0 | 1.009 | 608 / 902 | 2214 | 1.003 | 0.0% | none | pass |
| no pooling | 1 | 18.3 | 42 | 40 | 0 | 1.001 | 5760 / 3468 | 1359 | 1.005 | 0.0% | none | pass |
| no pooling | 2 | 17.0 | 27 | 40 | 0 | 1.001 | 4849 / 3563 | 1144 | 1.004 | 0.0% | none | pass |
| no pooling | 3 | 14.7 | 31 | 33 | 0 | 1.000 | 5767 / 3299 | 205 | 1.015 | 0.0% | none | fail: person |
| target (pooled normal d) | 5 (slow-test size) | 1.5 | 39 | 41 | 2 | 1.027 | 74 / 46 | 46 | 1.031 | 10.4% | none | fail: divergences, group, person |

- **Divergences:** none in any of the 14 target-size fits. The slow-test-size fit had 2.
- **Run time:** 14–22 min of sampling per target-size fit, including the converged lapse fit (one global d, 16.0 min); the pooled-normal lapse fit, which did not converge, took 31 min. 14–51 s to compile, 33–50 leapfrog steps per draw (35–50 for the target model).
- **The weakest group node** in every converged target fit (seeds 1–3) was μ_g, the mean log v gap: bulk ESS 530–665, R-hat ≤ 1.015. It was not the only node under 1,000: τ₁ (728) and σ_z (930) on seed 1, μ_b (823) and τ₁ (924) on seed 2, μ_t (705) and μ_v (832) on seed 3. The reports list only the three lowest-ESS group nodes per fit, so others may also have been under 1,000. Every group node passed 400.
- **Person level:** every converged partial-pooling fit passed the person-level gates. No pooling on seed 3 did not: its minimum person-level ESS was 205.
- **Independent a offsets** failed the recalibrated group gate on tail ESS: σ_a for regime 1 had bulk ESS 423 and tail ESS 363.

### 8.3 Recovery: person-level RMSE of posterior means (90% coverage)

Coverage is over 40 values for v, a and P(stay) (20 people × 2 regimes) and 20 for z and t, so one value moves it by 2.5 or 5 points (at the slow-test size, N = 6, over 12 and 6 values: 8.3 or 16.7 points). The last column is the RMSE of the v gap over the 4 small-gap people.

| fit | seed | v | a | z | t | P(stay) | v gap, small-gap people |
| --- | --- | --- | --- | --- | --- | --- | --- |
| target (pooled normal d) | 1 | 0.198 (77.5%) | 0.108 (87.5%) | 0.026 (85%) | 0.028 (100%) | 0.030 (95%) | 0.464 |
| target (pooled normal d) | 2 | 0.181 (92.5%) | 0.116 (90%) | 0.020 (100%) | 0.036 (85%) | 0.047 (92.5%) | 0.343 |
| target (pooled normal d) | 3 | 0.145 (92.5%) | 0.115 (87.5%) | 0.020 (100%) | 0.027 (100%) | 0.029 (87.5%) | 0.307 |
| target (pooled normal d) | 4 | 0.176 (92.5%) | 0.151 (90%) | 0.033 (85%) | 0.029 (85%) | 0.032 (85%) | 0.230 |
| target (pooled normal d), lapses | 4 | 0.265 (90%) | 0.213 (80%) | 0.036 (85%) | 0.037 (80%) | 0.033 (92.5%) | 0.138 |
| same-sign d | 1 | 0.208 (77.5%) | 0.112 (80%) | 0.027 (85%) | 0.028 (95%) | 0.030 (95%) | 0.489 |
| same-sign d | 4 | 0.168 (87.5%) | 0.125 (90%) | 0.036 (80%) | 0.028 (85%) | 0.033 (85%) | 0.309 |
| one global d | 1 | 0.225 (77.5%) | 0.153 (72.5%) | 0.030 (90%) | 0.033 (90%) | 0.029 (100%) | 0.595 |
| one global d, lapses | 4 | 0.238 (87.5%) | 0.176 (70%) | 0.032 (85%) | 0.037 (80%) | 0.033 (92.5%) | 0.206 |
| independent a offsets | 1 | 0.188 (82.5%) | 0.114 (82.5%) | 0.027 (85%) | 0.027 (95%) | 0.029 (97.5%) | 0.443 |
| target (pooled normal d), global P | 1 | 0.215 (75%) | 0.125 (85%) | 0.027 (90%) | 0.028 (95%) | 0.035 (37.5%) | 0.370 |
| no pooling | 1 | 0.257 (82.5%) | 0.153 (82.5%) | 0.035 (85%) | 0.032 (100%) | 0.036 (37.5%) | 0.300 |
| no pooling | 2 | 0.272 (82.5%) | 0.179 (82.5%) | 0.032 (95%) | 0.041 (90%) | 0.041 (30%) | 0.135 |
| no pooling | 3 | 0.135 (92.5%) | 0.135 (87.5%) | 0.026 (100%) | 0.031 (100%) | 0.033 (32.5%) | 0.137 |
| target (pooled normal d) | 5 (slow-test size) | 0.283 (75%) | 0.111 (91.7%) | 0.032 (83.3%) | 0.022 (100%) | 0.071 (100%) | 0.275 |

### 8.4 Pooling against no pooling (seeds 1–3)

- Pooled RMSE was lower in 13 of 15 block comparisons. v lost on seed 3 (0.145 vs 0.135) and P on seed 2 (0.047 vs 0.041).
- Pooled 90% coverage was ≥ 85% in every block except v on seed 1 (77.5%, 9 of 40 values outside). ⚠ unverified: that the small-gap people's pulled-up gaps cause it. The reports do not record which values missed; the four small-gap people hold only 8 of the 40 v values, and seed 1 also had the worst small-gap recovery (gap RMSE 0.46) and the population's gap mean and spread outside their 90% intervals.
- No pooling's own coverage was 82.5% for v and a on seeds 1 and 2, below 85%; on seed 3 it covered but missed the person ESS gate (§8.2). Its P is global, so its P(stay) coverage against per-person truth (30–37.5%) measures the model, not the sampler.
- One value decides 82.5% against 85% in a block of 40: a block whose true coverage is 90% covers 33 or fewer of 40 values 10% of the time, and a 20-value block falls below 85% 13% of the time. Judged per seed and per block, a calibrated fit would pass all five blocks on all 3 seeds only 16.5% of the time (check 12).
- **Against the recovery gate as recalibrated** ([hssm_hmm.md §11.3](./hssm_hmm.md#113-gate-numbers): coverage counted over the 3 seeds, RMSE as a geometric mean of the per-seed ratios to no pooling, within 1.10):
  - The target fit (seeds 1–3) passes every block: coverage v 105/120, a 106/120, P(stay) 110/120, z 57/60, t 57/60 (thresholds 100/120 and 48/60, check 13); RMSE ratios v 0.82, a 0.73, z 0.71, t 0.87, P(stay) 0.94 (check 14). Its convergence gates pass on all 3 seeds.
  - The same-sign fit ran on seeds 1 and 4 only, and no pooling only on seeds 1–3, so it cannot be judged in full. Counted over its 2 seeds it covers v 66/80, a 68/80, P(stay) 72/80, z 33/40 and t 36/40, all above the 2-seed thresholds (65/80, 31/40); its seed-1 RMSE ratios are 0.73–0.88. Both seeds pass the convergence gates.
  - No pooling, judged as Gate 1 ([hssm_hmm.md §11.5](./hssm_hmm.md#pr-1--baseline-for-v--a)), covers v 103/120, a 101/120, z 56/60 and t 58/60, all passing, but seed 3 fails the person ESS gate. This is the spike's stand-in. Today's no pooling, on the PR 1 simulator, fails Gate 1 (§9, decision 22).

### 8.5 Small v gaps

On seeds 1–3, the four small-gap people's gaps were recovered worse with pooling than without: RMSE 0.31–0.46 pooled against 0.135–0.30 with no pooling. The pooled log-normal gap pulls these 0.3 gaps up toward the population: their posterior means were 0.47–0.90. No gap below 0.3 was simulated. PR 3 compares a positive gap with mass near zero (§3.2).

### 8.6 How a switches, and the prior on its shift

- **Baseline plus shift beats independent offsets** (seed 1): a's RMSE 0.108 (coverage 87.5%) against 0.114 (82.5%), and the independent offsets' spread mixed worst (bulk ESS 423, tail 363). The simulator draws a as baseline plus shift, which favours this form.
- **The shift's prior:**

  | d(n) prior | seed 1: a's RMSE (coverage) | seed 4 |
  | --- | --- | --- |
  | pooled normal | 0.108 (87.5%) | did not converge: R-hat 1.74; chains disagree on a's shift for people 9 and 19 (with and without lapses) |
  | one global d | 0.153 (72.5%) | converged with lapses; a 0.176 (70%) |
  | same-sign pooled (log-normal magnitudes) | 0.112 (80%) | converged (group R-hat 1.007, person 1.004); a 0.125 (90%); every true shift positive |

- The flips come from people whose v gap is small and whose a shift is large (§5). One global d removes the second mode but biases a for everyone else. Same-sign pooled shifts remove it at a cost: they assume one direction of shift for everyone, and a's seed-1 coverage falls to 80% (from 87.5%). ⚠ unverified: that the log-normal magnitudes pulling small shifts up cause the drop; two of the three smallest true shifts on seed 1 belong to small-gap people. On seed 4 the same-sign fit also had z's coverage at 80%.
- None of these runs tests the same-sign shift on people whose true shift opposes s: seeds 1 and 4 had none, seeds 2 and 3 had one and two. The PR 1 simulator's mixed-sign option is for that test (§5).

### 8.7 Per-person switching rates (seed 1, true logit spread 0.5)

- Stay-probability RMSE 0.030 with a per-person P against 0.035 for a global P; 90% coverage 95% against 37.5%.
- v and a improve with it too: 0.198 vs 0.215, and 0.108 vs 0.125.
- A logit spread of 1.0 was not run (PR 8).

### 8.8 Prior predictive check

150 population draws × 5 people × 100 trials per prior set, simulated with ssm-simulators (`prior_predictive.py`). It used the pooled-normal shift prior (μ_d ~ N(0, 0.5), σ_d ~ HalfNormal(0.3)).

| Prior set | RT median | RT 5–95% | RTs > 5 s | RTs < 0.15 s | P(stay) median, mean |
| --- | --- | --- | --- | --- | --- |
| HDDM group means on the link scale (the defaults, §3.2) | 0.80 s | 0.18–4.4 s | 4.0% | 3.0% | 0.91, 0.87 |
| HSSM link-scale defaults for a and z | 0.62 s | 0.165–2.96 s | 1.8% | 3.8% | 0.91, 0.87 |

Both give plausible data; the HSSM link-scale defaults hold a's population mean within 0.61–1.63 (check 9). For the stay logits, m ~ N(2.303, 1) with τ ~ HalfNormal(0.25, 0.5 or 1.0) gives a median stay probability of 0.91 and a mean of 0.875, 0.870 or 0.853.

### 8.9 t's soft floor and lapses

- Divergences do not test the floor. Carrying t past one trial's RT costs about 65–70 nats (check 17), far below the energy error of 1,000 at which PyMC and nutpie flag a divergence, so such a step is rejected, not flagged. (The 14 target-size fits had no divergences; the slow-test-size fit had 2, §8.2.)
- Without lapses, no draw of t in any fit exceeded anyone's fastest RT; the closest any draw came was 0.018 s below it (0.021 s under partial pooling).
- The lapse fits used one `p_outlier` shared by all regimes and people (§8.1), the form RSSSM rejects. With lapses, every draw put some person's t above their fastest RT, by up to 0.25 s, and `p_outlier` absorbed those trials. The data had 3 lapse trials faster than the true t.
- In the converged lapse fit (one global d, seed 4), `p_outlier` came out at 0.079 (90%: 0.072–0.087) against 0.05, with 5.3% lapses realised; the pooled-normal lapse fit gave 0.080 (0.072–0.087). The cause is not established; HSSM's lapse term omits a 1/n_choices factor on the response (#1323).

### 8.10 Slow-test size

A fit at N = 6, T = 150, 2 chains × (500 tuning + 500 draws) took 39 s to compile and 1.5 min to sample, about 2.2 min in all. At that size it had 2 divergences and minimum ESS of 74 (group, bulk), 46 (group, tail) and 46 (person), so tests of that size can check recovery only loosely: at least half of each block's values inside their 90% intervals ([hssm_hmm.md §11.2](./hssm_hmm.md#112-rules-for-every-pr), check 15). The gate numbers come from target-size runs. The spike's simulator placed 4 small-gap people at any N, so 4 of the 6 people had small gaps in that fit.

---

## 9. Design decisions

Each decision with the evidence behind it. [hssm_hmm.md §11](./hssm_hmm.md#11-hierarchical-release-plan-partial-pooling) turns them into PRs.

1. **v and a switch by regime; v, a, z and t are pooled.** a is added in gated steps (PRs 1, 4 and 5), so a failure points at its cause.
2. **nutpie, as an optional extra, is the default sampler under partial pooling.** The prototype stalled under numpyro at N = 20, nutpie converged up to N = 100, and the spike's 14 target-size fits had no divergences (§6). `sample()` raises ImportError naming `hssm[nutpie]` when nutpie is missing; an explicit `nuts_sampler="numpyro"` runs with a warning; full and no pooling keep numpyro.
3. **Each person is ordered by construction, on v** (§3.2, §5). Ordering only the group means leaves individual people free to swap labels, and with a per-person P each person's likelihood is exactly symmetric under a swap (check 2a).
4. **Per-person switching rates are logistic-normal** (§3.3). It is non-centred, suits NUTS and extends to covariate-driven switching. A Dirichlet hierarchy is centred and forms a funnel with about 30 hidden switches per person. The spike recovered per-person stay probabilities (§8.7).
5. **z and t are pooled per person, not switching.** They are weakly identified per regime.
6. **`p_outlier` is not pooled, and under partial pooling it is only a fixed length-K vector** (§3.2). Switching `p_outlier` raises under partial pooling and a shared one is rejected, as in 0.6.0. The v + a target does not need an inferred one; PR 6 tests lapses with a fixed vector.
7. **Partial pooling names the parameters it pools,** e.g. `PartialPooling(params=("v",))`, so a call keeps its meaning as later PRs widen the set.
8. **Existing fits keep their numbers.** A global P goes through the new code as (1, K, K). Parity is bit-for-bit only against 0.6.0's forward pass with a global P; structurally different comparisons use tolerances (rtol 1e-12 in float64). Fixed-seed draws are not compared across structures, since a 1e-14 change in a gradient re-routes NUTS.
9. **t keeps its soft floor, with no hard bound at the fastest RT.** Without lapses, no draw of t in any spike fit reached anyone's fastest RT (closest 0.018 s below); with lapses, the lapse absorbs trials faster than t, a mechanism that holds for any `p_outlier` > 0, fixed or inferred (§8.9). Divergence counts are no evidence either way: crossing the floor costs about 65–70 nats per trial, below the divergence threshold of 1,000.
10. **a switches as baseline plus a centred shift** (§8.6): lower RMSE and better mixing than independent offsets on seed 1.
11. **a's shift is pooled and signed** (§3.2). The spike chose same-sign shifts: under its pooled normal shift, chains disagreed on a's labels for 2 people on one seed of 4, while same-sign shifts converged there (group R-hat 1.007, person 1.004), on a seed whose true shifts were all positive (§8.6). On the mixed-sign population (seed 1, z and t the same for everyone), same-sign log-normal shifts mislabelled small-gap people 0 and 4 in every chain and covered 23 of 40 values of a; 8 people's shifts came out with the wrong sign. With v's gap truncated (decision 12), v alone labels each person, and the shift can take either sign. On the same data the signed shift had no divergences, covered 32 of 40 values of a (RMSE 0.119 against 0.213) and gave no shift the wrong sign. But it labelled small-gap people 0 and 4, whose true shifts are negative, the swapped way in some chains (person 0 in 2 chains of 4, person 4 in 1), so the chains disagree (person R-hat 1.53). A person whose regimes barely differ in v has nothing in their own data to fix the labels; same-sign shifts fix them by assumption, wrongly for these two people. Same-sign shifts remain available with the positive gap distributions.
12. **v's gap is a normal truncated at zero** (§3.2). PR 3's plan compared the log-normal gap with positive gaps that have mass near zero, because on seeds 1–3 the log-normal pulled the 0.3 gaps up (§8.5). The choice was made instead on the full model with a per-person P (decision 23). There the log-normal gap had divergences on every seed, at the tip of an L-shaped posterior in a person's two values of v, where one regime is barely used. Three alternatives were fitted on seeds 1–3 at a stay-logit spread of 1.0:
    - **A signed normal gap**, which orders the population and not each person: no divergences, but on seeds 1 and 2 a person's v swapped order while their a and P did not, and person-level ESS fell below 400.
    - **The same with symmetric labels:** 4 and 111 divergences on seeds 2 and 3.
    - **A folded normal gap**, |μ_g + σ_g ε|: seeds 1 and 2 passed, but on seed 3 one chain held a person in the mirror image μ_g + σ_g ε < 0, which pulled μ_g and σ_g (R-hat 1.23, ESS 13).

    The truncated normal has one offset per gap and one gap per offset, so it has no mirror image, and no floor near 0. It had no divergences on any seed (decision 23). The log-normal, half-normal and softplus gaps remain options.
13. **The default priors are those of §3.2.** The prior predictive check (§8.8) covers all of them except the truncated gap's.
14. **The group-level gate is R-hat ≤ 1.02 and bulk and tail ESS ≥ 400** at 4 × 1,000 draws, recalibrated from R-hat ≤ 1.01 and ESS ≥ 1,000. Every converged target fit missed 1,000 (μ_g at 530–665, and other nodes as low as 705, §8.2) while passing 400 and R-hat ≤ 1.015. It applies to every population node and to every parameter a model keeps global (P under a global P, and a, z or t while they are not yet pooled).
15. **Person-level gates allow for R-hat's noise.** With 4 chains, rank-normalised R-hat on chains that have converged exceeds 1 by about 4/ESS (about C/ESS with C chains): at a median ESS of 400, a third of 160 person-level values exceed 1.01 and the largest is about 1.03 (check 10). So "≤ 1.01 for every person" fails nearly every converged run; the gate is bulk and tail ESS ≥ 400 for every value, max R-hat ≤ 1.05, and at most 5% of values above 1.02. Such a run at a median ESS of 400 already fails the ESS gate (its smallest ESS is 247); runs that pass it have a median ESS near 580 or more, and in check 10b they had at most 1.2% of values above 1.02, none near 5%. So the 5% rule fails only runs whose chains disagree.
16. **The stationary starting state is opt-in** (§3.4).
17. **No leave-one-participant-out in this release** (§7).
18. **Slow tests stay at the spike's slow-test size and check recovery loosely:** at least half of each block's values inside their 90% intervals, a regression bound on RMSE, and R-hat < 1.1 ([hssm_hmm.md §11.2](./hssm_hmm.md#112-rules-for-every-pr)). A fit whose intervals cover 90% fails that coverage check 0.3% of the time, and 1.4% at 85% coverage; a block at 25% coverage, as with swapped regimes, fails it 83–95% of the time (check 15). All new RSSSM slow tests together take ≤ 15 min, split into per-PR allowances (§8.10, check 15).
19. **Recovery is judged over seeds, not per seed** ([hssm_hmm.md §11.3](./hssm_hmm.md#113-gate-numbers)). Coverage is counted over the 3 seeds; a block passes when its count is at least the 1st percentile of Binomial(n, 0.90): 100 of 120 values, 48 of 60 (check 13). RMSE passes when the geometric mean over the 3 seeds of the ratio to no pooling on the same data is at most 1.10; with the spike's seed-to-seed spread, a block truly 10% better than no pooling fails 1.3% of the time and one truly 20% worse passes 17% of the time (check 14). The convergence gates must pass on every seed; a seed that fails only on ESS is first rerun once with 2,000 draws per chain. A recovery failure is confirmed on 2 more seeds, judged over all 5, before any fallback fires, and a fallback model is judged by the same gate. Judged per seed and per block, as before, a calibrated fit passes all three seeds 16.5% of the time (check 12), and the spike's target fit would have failed on every seed; under this rule it passes (§8.4).
20. **Each PR is judged on a population its model can describe, and only on the blocks it models per person** ([hssm_hmm.md §11.3](./hssm_hmm.md#113-gate-numbers)). A block kept global cannot match 20 different true values: on the PR 1 population, one value per block (per regime for a) has an RMSE floor of 0.049 for z, 0.062 for t and 0.245 for a (0.243 for one a per person in both regimes; check 16), against no pooling's 0.026–0.035, 0.031–0.041 and 0.135–0.179 (§8.3). Global blocks also bias v. ⚠ unverified: fitting each person's v with a, z and t held at population values gave a v RMSE of about 0.3 in a calculation with known regimes, against no pooling's 0.135–0.272; no fit has checked it. So PRs 3–5 run on populations whose spreads are 0 for the blocks they keep global, against no pooling on the same data.
21. **Label flips are counted against the simulated regime path** (§5), because under a same-sign shift and per-person ordering on v neither a's nor v's sign can show one.
22. **Gate 1 failed; it is proposed as a reported baseline** (PR 1, #1560). ⚠ Not decided: a maintainer accepts or rejects this. Today's no pooling at target size, on 5 seeds at the simulator's Δt = 1e-4 s:
    - Seeds 1 and 4 pass every per-seed gate. Seed 2 fails on 2 divergences only.
    - Seed 3: small-gap person 19 is labelled the swapped way in all 4 chains (balanced accuracy 0.18–0.21), with 16 divergences.
    - Seed 5: two chains are stuck in a minor swapped mode for small-gap person 5 (a's R-hat 1.65; P's R-hat 1.048).
    - Coverage over the 5 seeds: v 173/200, a 167/200, z 87/100, t 85/100. a misses its threshold of 170.
    - No threshold change passes seeds 3 and 5 without switching off the flip gate. Their flipped chains score 0.16–0.21. No person who is near chance fell below 0.4 in 400 person-chains, so the 0.4 margin stays.
    - There are two mechanisms:
      - **The global P favours the swap.** Seed 3 person 19's own stay probabilities are ordered against the population's. Their swapped share of the posterior is 0.87 at the population P and 0.17 at their own P. PR 8's per-person P addresses this.
      - **The labels are ambiguous.** Seed 2 person 19's swapped share is 0.55 at either P. A pooled shift for a addresses this: with the population's own prior on the shift, no small-gap person keeps more than 0.002 of the mass in a swapped mode.
    - Longer sampling does not help. Fitted alone with P pinned at the population P, at 4 × (2,000 + 2,000), seed 3 person 19 stays swapped in 3 of 4 chains.
    - The proposal: Gate 1 is reported, not passed, and PR 3 depends on PR 1's simulator and these numbers, not on a pass.
      - Its RMSEs remain the baseline for the RMSE ratios of PRs 6 and 8. PRs 3–5 fit their own baselines (decision 20).
      - Gates 2 and 3 are unchanged, flips included.
      - The review also suggested counting flips in Gates 2 and 3 only among people the model can identify. That is not adopted here.
23. **Gate 3 at a stay-logit spread of 1.0 misses two thresholds; the release model is proposed with both documented** (#957). ⚠ Not decided: a maintainer accepts or rejects this. The release model is `PartialPooling(params=("v", "a", "z", "t"))` with the truncated gap and signed shift (decisions 11 and 12), and `LogisticNormalTransitions()` with τ_k ~ HalfNormal(1). It was fitted on the default population at a stay-logit spread of 1.0, against no pooling with a global P on the same data, at 4 × (1,000 + 1,000):

    | seed | divergences | group R-hat max | group ESS min, bulk / tail | person ESS min, bulk / tail | person R-hat max | flips | per-seed gates |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | 1 | 0 | 1.004 | 437 / 377 | 1087 / 686 | 1.004 | none | fail: group tail ESS |
    | 2 | 0 | 1.011 | 498 / 576 | 833 / 812 | 1.005 | none | pass |
    | 3 | 0 | 1.004 | 765 / 905 | 842 / 996 | 1.005 | none | pass |

    - **Recovery over the 3 seeds.** Coverage: v 108/120, a 108/120, z 52/60, t 57/60 and P(stay) 98/120, against thresholds of 100 and 48. RMSE ratio to no pooling (geometric mean): v 0.62, a 0.61, z 0.68, t 0.72 and P(stay) 0.87, so P(stay) passes Gate 3's ratio below 1.
    - **Miss 1: seed 1's group tail ESS**, 377 against 400. It is the lower tail of μ_g, which is a location and not reported. The population's mean gap, the reported quantity, had a bulk and tail ESS of 951 and 1,286 and was recovered (1.196 against a true 1.214).
    - **Miss 2: P(stay)'s coverage**, 98 against 100. The 99% intervals cover 119 of 120. Every model with a per-person P missed this threshold, no pooling included (95–98 of 120).
    - **The model it replaces.** The log-normal gap with same-sign shifts and τ_k ~ HalfNormal(0.5) passed no seed (17, 2 and 13 divergences) and covered 95 values of P(stay). τ_k's prior changed because HalfNormal(0.5) pulled people's stay probabilities together. On seed 3 HalfNormal(1) raised P(stay)'s coverage from 31 to 32 of 40 and lowered its RMSE from 0.112 to 0.098 (folded gap), and HalfNormal(0.25) lowered its coverage to 26 (log-normal gap).
    - **At a stay-logit spread of 0.5** only the replaced model was fitted: divergences on seeds 1 and 3 (1 and 9), and coverage of a 99/120 and of P(stay) 98/120.
    - **With one shared P.** The same pooling with the default sticky Dirichlet P, fitted on seeds 1–3 of the default population (stay-logit spread 0.5) at 4 × (1,000 + 1,000), passes every per-seed gate on all three seeds: 0 divergences, group R-hat at most 1.010, group ESS at least 509 / 423 (bulk / tail, seed 3), person ESS at least 646 / 494 and no flips. Coverage over the seeds: v 107/120, a 103/120, z 50/60 and t 54/60, against thresholds of 100 and 48. One P cannot match 20 people's stay probabilities, so P(stay) is reported, not gated: its 90% intervals cover 38 of 120 true values.

**Outside this release:** switching t or z; pooling `p_outlier`, or inferring it (switching) under partial pooling; group-level regressions (where bambi re-enters, [hssm_hmm.md §8](./hssm_hmm.md#8-extensibility-where-v2v3-features-plug-in)); covariate-driven switching; a Dirichlet transition hierarchy; leave-one-participant-out with each person's parameters integrated out (it needs PR 7's batched filter and should be validated against exact refits with a k̂ threshold).

---

## 10. Established and open

| Item | Status | Evidence |
| --- | --- | --- |
| Partial pooling of v, with a, z, t and P global, matches a hand-written reference | Reported (prototype; not reproducible here) | N = 5: max group-level difference 0.0000 |
| The ordered transform is needed; a soft barrier fails under pooling | Reported (prototype; not reproducible here) | Soft barrier: R-hat 1.83, chains in swapped modes |
| nutpie is needed beyond about 10 people | Reported (prototype); nutpie's half also in the spike | Prototype: numpyro stuck at N = 20, nutpie fine up to N = 100. Spike (nutpie only; numpyro not run): 14 target-size fits at N = 20, no divergences |
| Regime recovery is unaffected by pooling | Reported (prototype; not reproducible here) | FFBS accuracy 0.79 to 0.88 per person |
| Pooling a, z and t; a as baseline plus shift | Established (spike) | §8.3, §8.6 |
| Per-person label ordering on v | Established (spike) | Ordered by construction. Chains can still disagree on a's labels under a pooled normal shift, and a same-sign shift can mislabel a person whose true shift opposes it (§5) |
| Per-person transition matrices | Established at logit spreads of 0.5 (spike, one seed) and 1.0 (3 seeds), with one miss | §8.7; §9, decision 23: P(stay) covers 98 of 120 values against 100 |
| Sampler default for hierarchical fits | Decided | nutpie under partial pooling (decision 2) |
| Small v gaps | Decided | A truncated-normal gap, with no floor near 0 (§9, decision 12). Gaps below 0.3 were not simulated |
| How a's shift generalises to K > 2 | Open | Pooling a switching a with K > 2 raises `NotImplementedError` |
| Shifts of a with both signs | Decided, with a known limit | §9, decision 11: same-sign shifts mislabel people on the mixed-sign population, so the default shift is signed; chains can still disagree on the labels of a small-gap person whose shift has the minority sign |
| `p_outlier` high under the lapse mixture | Open | 0.079 against 0.05, for one inferred `p_outlier` shared by all regimes and people (one global d, seed 4; §8.9), a form RSSSM rejects. No PR here infers `p_outlier` under partial pooling |
| LAN emissions in hierarchical models | Decided | `NotImplementedError` in this release, under partial pooling and with `LogisticNormalTransitions` |
| Results on the `RSSSM` class itself | Established | The release's recovery runs fit the `RSSSM` class (§9, decisions 11, 12 and 23) |
| Gate 1: today's no pooling at target size | Failed (PR 1); reported baseline proposed, not decided | §9, decision 22: seeds 3 and 5 hold swapped labels for one small-gap person each; a covers 167/200 against 170 |

---

## 11. Numerical checks

Eighteen checks back the numbers above, and all pass. Checks 1–4 use Gaussian stand-in emissions, because the facts about labels and the forward algorithm do not depend on the emission family.

| Check | What it shows |
| --- | --- |
| 1 | The forward recursion equals the brute-force sum over all 2⁸ paths |
| 2a, 2b | Relabelling one person changes nothing with their own P, and 15.6 log-units with a shared asymmetric P |
| 3 | The prior odds of a per-person label swap equal exp(−(gap/σ)²) |
| 4 | The K = 2 stationary-distribution formula matches the eigenvector |
| 5 | The sticky prior's mean stay probability is 0.909 at K = 2 and 0.833 at K = 3 |
| 6 | A Normal(2.3, 1) prior on logit P(stay) has median 0.909 |
| 7 | Switch logits at log(2/20) match, at zero spread, the sticky prior's mean for K = 2, 3 and 4 |
| 8 | At K = 2, with m fixed, the mean stay probability falls from 0.909 to 0.877 as the logit spread grows to 1.0; the sticky prior's median is 0.921; under the default m prior the mean is 0.877 at zero spread |
| 9 | The default population-mean priors are HDDM's group means moment-matched onto the link scale; HSSM's N(0, 0.25) on log a keeps a's mean within 0.61–1.63 |
| 10 | On converged chains (4 chains) at ESS ≈ 400, R-hat − 1 averages about 4/ESS and a third of 160 values exceed 1.01 |
| 10b | Check 10's run fails the ESS gate; runs that pass bulk and tail ESS ≥ 400 for all 160 values have at most 1.2% of values above 1.02 |
| 11 | PSIS leave-one-person-out fails when each person is scored conditional on their own parameter, and works with it integrated out |
| 12 | Judged per seed, a true 90% coverage falls below 85% 10% of the time at 40 values and 13% at 20; all 5 blocks pass on 3 seeds 16.5% of the time |
| 13 | Coverage pooled over seeds: pass thresholds at a 1% false-failure rate (100/120, 48/60, and for 5 or 2 seeds), and the spike fits' counts against them |
| 14 | The RMSE tolerance of 1.10 on the geometric mean of 3 seeds: false-failure and pass rates, and the spike fits' ratios |
| 15 | The slow-test coverage check's false-failure rate and power, and the slow-test time allowances |
| 16 | RMSE floor of one value per block on the PR 1 simulator's default population |
| 17 | One trial's log-density in HSSM's analytical DDM as t approaches its RT |

Output of `uv run python checks.py` (HSSM's environment: NumPy 2.4.6, SciPy 1.18.1, ArviZ 1.3.0), run on 2026-12-08:

```text
1. forward=-12.413356838578  brute-force=-12.413356838578
2a. per-person P, labels swapped:    L=-463.090925  L_swap=-463.090925  diff=0.0e+00
2b. shared asymmetric P, swapped:   L=-463.090925  L_swap=-478.693401  diff=15.60
3. gap/sigma=5.0: log prior ratio swapped/unswapped=-25.00 (formula -(gap/sigma)^2=-25.00); odds=1.4e-11
3. gap/sigma=1.5: log prior ratio swapped/unswapped=-2.25 (formula -(gap/sigma)^2=-2.25); odds=0.11
4. stationary eig=[0.8 0.2]  formula=[0.8 0.2]
5. K=2: prior-mean P(stay)=0.909, dwell at that mean 1/(1-p)=11.0 trials
5. K=3: prior-mean P(stay)=0.833, dwell at that mean 1/(1-p)=6.0 trials
6. median P(stay)=expit(2.3)=0.909; 90% interval [0.658, 0.981]
7. K=2: softmax P(stay)=0.9091  sticky Dirichlet mean=0.9091  (eta=-2.303)
7. K=3: softmax P(stay)=0.8333  sticky Dirichlet mean=0.8333  (eta=-2.303)
7. K=4: softmax P(stay)=0.7692  sticky Dirichlet mean=0.7692  (eta=-2.303)
8. stay-logit spread 0.0: mean P(stay)=0.909
8. stay-logit spread 0.5: mean P(stay)=0.901
8. stay-logit spread 1.0: mean P(stay)=0.877
8. sticky Beta(20, 2) P(stay): mean=0.909  median=0.921
8. default m ~ N(2.303, 1), tau ~ HalfNormal(0.0): mean P(stay)=0.877  median=0.909
8. default m ~ N(2.303, 1), tau ~ HalfNormal(0.5): mean P(stay)=0.870  median=0.909
8. default m ~ N(2.303, 1), tau ~ HalfNormal(1.0): mean P(stay)=0.853  median=0.909
9. log a ~ N(0.294, 0.472); logit z ~ N(0.000, 0.459); log t ~ N(-1.956, 0.833)
9. HSSM link-scale N(0, 0.25) on log a: 95% of population means in [0.61, 1.63]
10. median ESS=411: mean(R-hat - 1)=0.0092 (4/ESS=0.0097); share > 1.01=34%, share > 1.02=4.4%, max=1.028
10b. check 10's run: smallest bulk ESS=247, so it fails ESS >= 400
10b. median ESS=579: 16 of 60 runs pass bulk and tail ESS >= 400; share > 1.02 in those runs: max 1.2%; 0 above 5%
11. conditioned on theta_n: 15 of 20 people with k-hat > 0.7
11. theta_n integrated out: 0 of 20 people with k-hat > 0.7
12. per seed, P(< 85%)=0.100 at 40 values, 0.133 at 20; all 5 blocks pass on one seed 0.549, on 3 seeds 0.165
13. n=120: pass at >= 100 covered; false failure 0.0079; fails a true 80% block 0.79 of the time
13. n=60: pass at >= 48 covered; false failure 0.0057; fails a true 80% block 0.42 of the time
13. n=200: pass at >= 170 covered; false failure 0.0095; fails a true 80% block 0.96 of the time
13. n=100: pass at >= 82 covered; false failure 0.0046; fails a true 80% block 0.64 of the time
13. n=80: pass at >= 65 covered; false failure 0.0053; fails a true 80% block 0.54 of the time
13. n=40: pass at >= 31 covered; false failure 0.0051; fails a true 80% block 0.27 of the time
13. 3 seeds, 5 blocks (v, a, P: 120; z, t: 60): any block fails 0.035
13. target, seeds 1-3: v 105/120 pass, a 106/120 pass, z 57/60 pass, t 57/60 pass, P 110/120 pass
13. no pooling, seeds 1-3: v 103/120 pass, a 101/120 pass, z 56/60 pass, t 58/60 pass
13. same-sign, seeds 1 and 4: v 66/80 pass, a 68/80 pass, z 33/40 pass, t 36/40 pass, P 72/80 pass
14. seed-to-seed SD of log RMSE ratio=0.156; SE of a 3-seed mean=0.090
14. true ratio 0.90: fails the 1.10 tolerance 0.013 of the time
14. true ratio 0.95: fails the 1.10 tolerance 0.052 of the time
14. true ratio 1.00: fails the 1.10 tolerance 0.145 of the time
14. true ratio 1.20: fails the 1.10 tolerance 0.833 of the time
14. spike target, seeds 1-3, geometric-mean ratio: v 0.82, a 0.73, z 0.71, t 0.87, P 0.94
14. spike same-sign, seed 1 only: v 0.81, a 0.73, z 0.77, t 0.88, P 0.83
15. intervals covering 90%: a fit fails 0.0027 of the time
15. intervals covering 85%: a fit fails 0.0137 of the time
15. intervals covering 80%: a fit fails 0.0449 of the time
15. a block at 25% coverage fails 0.95 (12 values), 0.83 (6 values)
15. one target-model fit at slow-test size: 2.17 min; allowances sum to 15.0 min
16. one value per block: z 0.049, t 0.062, a per regime 0.245; a per person, same in both regimes 0.243
17. v=0.5, a=1.4, z=0.5: log-density at RT - t = 0.15, 0.05, 0.02, 0.01, 0.001, -0.001 s: -3.6, -15.0, -43.0, -67.5, -67.5, -66.1
17. v=1.5, a=1.0, z=0.6: log-density at RT - t = 0.15, 0.05, 0.02, 0.01, 0.001, -0.001 s: 0.6, -1.9, -10.1, -25.0, -66.3, -66.1
```

The script, `checks.py`:

```python
"""Numerical checks behind the hierarchical-RSSSM math note.

Run from an HSSM checkout with ``uv run python checks.py``. Checks 1-9 and 12-16
compute with NumPy and SciPy only; checks 10 and 11 use arviz_stats, and check 17
HSSM's analytical DDM likelihood. The script imports all of them at the top. HSSM
gets ArviZ and arviz_stats through PyMC, not as direct dependencies.
"""

import itertools
import warnings

import arviz as az
import arviz_stats as azs
import numpy as np
import pytensor
import pytensor.tensor as pt
from scipy.special import digamma, expit, logsumexp, polygamma
from scipy.stats import beta, binom, norm

from hssm.likelihoods.analytical import logp_ddm

rng = np.random.default_rng(0)


def forward(log_e, log_P, log_pi0):
    """Scaled forward algorithm, same recursion as hssm/hmm/likelihoods/forward.py."""
    a = log_pi0 + log_e[0]
    c = logsumexp(a)
    a = a - c
    total = c
    for t in range(1, len(log_e)):
        a = logsumexp(a[:, None] + log_P, axis=0) + log_e[t]
        c = logsumexp(a)
        a = a - c
        total += c
    return total


def simulate(T, mu, P, pi0):
    """Draw a 2-regime path and Normal(mu_k, 1) stand-in emissions."""
    s = [rng.choice(2, p=pi0)]
    for _ in range(T - 1):
        s.append(rng.choice(2, p=P[s[-1]]))
    s = np.array(s)
    return rng.normal(np.asarray(mu)[s], 1.0), s


def emis(y, mu):
    """Stand-in emission: Normal(y; mu_k, 1), shape (T, K)."""
    return norm.logpdf(y[:, None], loc=np.asarray(mu)[None, :], scale=1.0)


pi0 = np.array([0.5, 0.5])
P = np.array([[0.95, 0.05], [0.20, 0.80]])  # asymmetric person-level P
mu = [0.0, 1.5]

# 1. forward algorithm == brute-force sum over all K^T regime paths
y8, _ = simulate(8, mu, P, pi0)
le = emis(y8, mu)
brute = logsumexp(
    [
        np.log(pi0[p[0]])
        + sum(np.log(P[p[t - 1], p[t]]) for t in range(1, 8))
        + sum(le[t, p[t]] for t in range(8))
        for p in itertools.product(range(2), repeat=8)
    ]
)
print(
    f"1. forward={forward(le, np.log(P), np.log(pi0)):.12f}  brute-force={brute:.12f}"
)

# 2. label swap for ONE person
y, _ = simulate(300, mu, P, pi0)
swap = [1, 0]
L = forward(emis(y, mu), np.log(P), np.log(pi0))
L_own_P = forward(emis(y, [mu[1], mu[0]]), np.log(P[np.ix_(swap, swap)]), np.log(pi0))
L_glob_P = forward(emis(y, [mu[1], mu[0]]), np.log(P), np.log(pi0))
print(
    f"2a. per-person P, labels swapped:    L={L:.6f}  L_swap={L_own_P:.6f}  "
    f"diff={L - L_own_P:.1e}"
)
print(
    f"2b. shared asymmetric P, swapped:   L={L:.6f}  L_swap={L_glob_P:.6f}  "
    f"diff={L - L_glob_P:.2f}"
)

# 3. prior penalty of a per-person swap under v_nk ~ Normal(mu_k, sigma),
#    person at the group means
for sigma in (0.3, 1.0):
    pen = (
        norm.logpdf(mu[1], mu[0], sigma)
        + norm.logpdf(mu[0], mu[1], sigma)
        - norm.logpdf(mu[0], mu[0], sigma)
        - norm.logpdf(mu[1], mu[1], sigma)
    )
    r = (mu[1] - mu[0]) / sigma
    print(
        f"3. gap/sigma={r:.1f}: log prior ratio swapped/unswapped={pen:.2f} "
        f"(formula -(gap/sigma)^2={-(r**2):.2f}); odds={np.exp(pen):.2g}"
    )

# 4. stationary distribution of a 2-state chain
w, V = np.linalg.eig(P.T)
stat = np.real(V[:, np.argmin(abs(w - 1))])
stat /= stat.sum()
p00, p11 = P[0, 0], P[1, 1]
formula = [(1 - p11) / (2 - p00 - p11), (1 - p00) / (2 - p00 - p11)]
print(f"4. stationary eig={stat.round(6)}  formula={np.round(formula, 6)}")

# 5. sticky Dirichlet default (diag 20, offdiag 2): prior-mean stay probability
for K in (2, 3):
    m = 20 / (20 + 2 * (K - 1))
    print(
        f"5. K={K}: prior-mean P(stay)={m:.3f}, "
        f"dwell at that mean 1/(1-p)={1 / (1 - m):.1f} trials"
    )

# 6. logistic-normal persistence prior: logit P(stay) ~ Normal(2.3, 1)
print(
    f"6. median P(stay)=expit(2.3)={expit(2.3):.3f}; 90% interval "
    f"[{expit(2.3 - 1.645):.3f}, {expit(2.3 + 1.645):.3f}]"
)

# 7. switch logits centred at log(offdiag/diag) = log(2/20) reproduce the sticky
#    prior's mean row (stay logit = 0 is the reference)
eta = np.log(2 / 20)
for K in (2, 3, 4):
    row = np.exp(np.r_[0.0, np.full(K - 1, eta)])
    row /= row.sum()
    print(
        f"7. K={K}: softmax P(stay)={row[0]:.4f}  "
        f"sticky Dirichlet mean={20 / (20 + 2 * (K - 1)):.4f}  (eta={eta:.3f})"
    )

# 8. K = 2: mean stay probability E[expit(-eta + tau * eps)] at stay-logit
#    spread tau (Gauss-Hermite quadrature); tau = 0 is the sticky prior's mean
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(80)
for tau in (0.0, 0.5, 1.0):
    mean_stay = np.sum(gh_w * expit(-eta + tau * gh_x)) / np.sum(gh_w)
    print(f"8. stay-logit spread {tau:.1f}: mean P(stay)={mean_stay:.3f}")
print(
    f"8. sticky Beta(20, 2) P(stay): mean={beta.mean(20, 2):.3f}  "
    f"median={beta.median(20, 2):.3f}"
)
#    with the default m ~ N(-eta, 1) and tau ~ HalfNormal(s): logit P(stay) is
#    N(-eta, 1 + tau^2) given tau = s|x| (s = 0 means tau = 0); the median stays
#    expit(-eta)
w2 = gh_w[:, None] * gh_w[None, :] / np.sum(gh_w) ** 2
for s in (0.0, 0.5, 1.0):
    sd = np.sqrt(1.0 + (s * gh_x[:, None]) ** 2)
    mean_def = np.sum(w2 * expit(-eta + sd * gh_x[None, :]))
    print(
        f"8. default m ~ N(2.303, 1), tau ~ HalfNormal({s}): mean P(stay)="
        f"{mean_def:.3f}  median={expit(-eta):.3f}"
    )

# 9. default population-mean priors: HDDM's group means (hssm/prior.py HDDM_MU)
#    moment-matched onto the link scale, and HSSM's Normal(0, 0.25) on log a


def lognormal_from_mean_sd(mean, sd):
    """Normal(m, s) on the log scale with the given natural-scale mean and sd."""
    s2 = np.log1p((sd / mean) ** 2)
    return np.log(mean) - s2 / 2, np.sqrt(s2)


m_a, s_a = lognormal_from_mean_sd(1.5, 0.75)  # a ~ Gamma(mean 1.5, sd 0.75)
m_t, s_t = lognormal_from_mean_sd(0.2, 0.2)  # t ~ Gamma(mean 0.2, sd 0.2)
# z ~ Beta(10, 10): logit z has mean digamma(10) - digamma(10) and
# variance 2 * trigamma(10)
m_z = digamma(10) - digamma(10)
s_z = np.sqrt(2 * polygamma(1, 10))
lo, hi = np.exp(-1.96 * 0.25), np.exp(1.96 * 0.25)
print(
    f"9. log a ~ N({m_a:.3f}, {s_a:.3f}); logit z ~ N({m_z:.3f}, {s_z:.3f}); "
    f"log t ~ N({m_t:.3f}, {s_t:.3f})"
)
print(
    f"9. HSSM link-scale N(0, 0.25) on log a: 95% of population means in "
    f"[{lo:.2f}, {hi:.2f}]"
)

# 10. rank-normalised R-hat on chains that have converged (AR(1), 4 x 1,000
#     draws, 160 person-level values at an ESS near the person-level gate of 400)
C, D, n_values, phi = 4, 1000, 160, 0.82
x = np.empty((n_values, C, D))
x[..., 0] = rng.standard_normal((n_values, C))
innov = rng.standard_normal((n_values, C, D)) * np.sqrt(1 - phi**2)
for i in range(1, D):
    x[..., i] = phi * x[..., i - 1] + innov[..., i]
rhat = np.array([float(azs.rhat(x[j])) for j in range(n_values)])
ess = np.array([float(azs.ess(x[j])) for j in range(n_values)])
print(
    f"10. median ESS={np.median(ess):.0f}: mean(R-hat - 1)={np.mean(rhat - 1):.4f} "
    f"(4/ESS={4 / np.median(ess):.4f}); share > 1.01={np.mean(rhat > 1.01):.0%}, "
    f"share > 1.02={np.mean(rhat > 1.02):.1%}, max={rhat.max():.3f}"
)

# 10b. The same at the person-level ESS gate: phi = 0.75 puts each run's smallest
#      bulk/tail ESS of 160 values near 400. A run that passes bulk and tail
#      ESS >= 400 for every value has few values above R-hat 1.02 (the gate allows 5%).
rng10 = np.random.default_rng(10)
phi, n_runs = 0.75, 60
passed, shares, med = [], [], []
for _ in range(n_runs):
    x = np.empty((n_values, C, D))
    x[..., 0] = rng10.standard_normal((n_values, C))
    innov = rng10.standard_normal((n_values, C, D)) * np.sqrt(1 - phi**2)
    for i in range(1, D):
        x[..., i] = phi * x[..., i - 1] + innov[..., i]
    rh = np.asarray(azs.rhat(x, chain_axis=1, draw_axis=2))
    bulk = np.asarray(azs.ess(x, chain_axis=1, draw_axis=2))
    tail = np.asarray(azs.ess(x, method="tail", prob=0.89, chain_axis=1, draw_axis=2))
    passed.append(np.minimum(bulk, tail).min() >= 400)
    shares.append(np.mean(rh > 1.02))
    med.append(np.median(bulk))
passed, shares = np.array(passed), np.array(shares)
print(f"10b. check 10's run: smallest bulk ESS={ess.min():.0f}, so it fails ESS >= 400")
print(
    f"10b. median ESS={np.median(med):.0f}: {passed.sum()} of {n_runs} runs pass bulk "
    f"and tail ESS >= 400; share > 1.02 in those runs: max {shares[passed].max():.1%}; "
    f"{int(np.sum(shares[passed] > 0.05))} above 5%"
)

# 11. leave-one-person-out by PSIS, toy with an exact posterior: y_nt ~ N(theta_n, 1),
#     theta_n ~ N(mu, 0.3^2), mu ~ N(0, 1); N = 20 people, T = 300 trials, 4 x 1,000
#     draws. Score each person by log p(y_n | theta_n) (conditioned on their own
#     parameter) or by log p(y_n | mu) (theta_n integrated out).
N, T, tau = 20, 300, 0.3
ybar_true = 0.5 + tau * rng.standard_normal(N)
yy = ybar_true[:, None] + rng.standard_normal((N, T))
ybar = yy.mean(axis=1)
ss = ((yy - ybar[:, None]) ** 2).sum(axis=1)
v_n = tau**2 + 1 / T  # ybar_n | mu ~ N(mu, tau^2 + 1/T)
v_mu = 1 / (1 + N / v_n)
mu_draws = v_mu * ybar.sum() / v_n + np.sqrt(v_mu) * rng.standard_normal((C, D))
prec = T + 1 / tau**2
theta = (T * ybar + mu_draws[..., None] / tau**2) / prec
theta = theta + rng.standard_normal((C, D, N)) / np.sqrt(prec)
const = -0.5 * T * np.log(2 * np.pi) - 0.5 * ss
ll_cond = const - 0.5 * T * (theta - ybar) ** 2
ll_int = (
    const
    - 0.5 * np.log(1 + T * tau**2)
    - 0.5 * T * (ybar - mu_draws[..., None]) ** 2 / (1 + T * tau**2)
)
for label, ll in (
    ("conditioned on theta_n", ll_cond),
    ("theta_n integrated out", ll_int),
):
    dt = az.from_dict(
        {"posterior": {"mu": mu_draws}, "log_likelihood": {"y": ll}},
        dims={"y": ["person"]},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k_hat = np.asarray(azs.loo(dt, pointwise=True).pareto_k)
    print(f"11. {label}: {int((k_hat > 0.7).sum())} of {N} people with k-hat > 0.7")

# 12. noise in a per-seed 85% coverage gate (the rule hssm_hmm.md §11.3 replaced):
#     a block of 40 values (20 people x 2 regimes) needs 34 covered, one of 20
#     needs 17; true coverage 90%, values treated as independent
p40, p20 = binom.cdf(33, 40, 0.9), binom.cdf(16, 20, 0.9)
p_seed = (1 - p40) ** 3 * (1 - p20) ** 2
print(
    f"12. per seed, P(< 85%)={p40:.3f} at 40 values, {p20:.3f} at 20; all 5 blocks "
    f"pass on one seed {p_seed:.3f}, on 3 seeds {p_seed**3:.3f}"
)

# 13. coverage pooled over seeds: a block passes when its covered count is at least
#     the 1st percentile of Binomial(n, 0.90), so a calibrated block fails at most 1%
#     of the time. Spike counts are the coverages of §8.3 times 40 or 20.


def min_covered(n):
    """Smallest covered count that passes, out of n values."""
    return int(binom.ppf(0.01, n, 0.9))


for n in (120, 60, 200, 100, 80, 40):
    k = min_covered(n)
    print(
        f"13. n={n}: pass at >= {k} covered; false failure "
        f"{binom.cdf(k - 1, n, 0.9):.4f}; fails a true 80% block "
        f"{binom.cdf(k - 1, n, 0.8):.2f} of the time"
    )
f5 = (
    1
    - (1 - binom.cdf(min_covered(120) - 1, 120, 0.9)) ** 3
    * (1 - binom.cdf(min_covered(60) - 1, 60, 0.9)) ** 2
)
print(f"13. 3 seeds, 5 blocks (v, a, P: 120; z, t: 60): any block fails {f5:.3f}")
# covered counts per seed (v, a, z, t, P(stay)); no pooling's global P is not gated
blocks, per_seed = ("v", "a", "z", "t", "P"), np.array([40, 40, 20, 20, 40])
spike_cov = {
    "target, seeds 1-3": (
        [(31, 35, 17, 20, 38), (37, 36, 20, 17, 37), (37, 35, 20, 20, 35)],
        5,
    ),
    "no pooling, seeds 1-3": (
        [(33, 33, 17, 20, 15), (33, 33, 19, 18, 12), (37, 35, 20, 20, 13)],
        4,
    ),
    "same-sign, seeds 1 and 4": ([(31, 32, 17, 19, 38), (35, 36, 16, 17, 34)], 5),
}
for fit, (seeds, n_gated) in spike_cov.items():
    cov, ns = np.sum(seeds, axis=0), per_seed * len(seeds)
    res = [
        f"{b} {c}/{n} {'pass' if c >= min_covered(n) else 'FAIL'}"
        for b, c, n in list(zip(blocks, cov, ns))[:n_gated]
    ]
    print(f"13. {fit}: " + ", ".join(res))

# 14. RMSE against no pooling: the geometric mean over 3 seeds of a block's RMSE
#     ratio (model / no pooling, same data) must be <= 1.10. The seed-to-seed spread
#     of the log ratio comes from the spike's target fit against no pooling (§8.3).
rmse_target = [
    (0.198, 0.181, 0.145), (0.108, 0.116, 0.115), (0.026, 0.020, 0.020),
    (0.028, 0.036, 0.027), (0.030, 0.047, 0.029),
]  # fmt: skip
rmse_nopool = [
    (0.257, 0.272, 0.135), (0.153, 0.179, 0.135), (0.035, 0.032, 0.026),
    (0.032, 0.041, 0.031), (0.036, 0.041, 0.033),
]  # fmt: skip
lr = np.log(np.array(rmse_target) / np.array(rmse_nopool))
sd_lr = np.sqrt(np.mean(np.var(lr, axis=1, ddof=1)))
se3 = sd_lr / np.sqrt(3)
print(
    f"14. seed-to-seed SD of log RMSE ratio={sd_lr:.3f}; SE of a 3-seed mean={se3:.3f}"
)
for r in (0.90, 0.95, 1.00, 1.20):
    p_fail = norm.sf((np.log(1.10) - np.log(r)) / se3)
    print(f"14. true ratio {r:.2f}: fails the 1.10 tolerance {p_fail:.3f} of the time")
gm = np.exp(lr.mean(axis=1))
print(
    "14. spike target, seeds 1-3, geometric-mean ratio: "
    + ", ".join(f"{b} {g:.2f}" for b, g in zip(("v", "a", "z", "t", "P"), gm))
)
same_sign_s1 = np.array([0.208, 0.112, 0.027, 0.028, 0.030])
r1 = same_sign_s1 / np.array(rmse_nopool)[:, 0]
print(
    "14. spike same-sign, seed 1 only: "
    + ", ".join(f"{b} {g:.2f}" for b, g in zip(("v", "a", "z", "t", "P"), r1))
)

# 15. slow tests (N = 6): a block passes when at least half its values lie inside
#     their 90% intervals; v, a and P(stay) have 12 values, z and t have 6
for p in (0.90, 0.85, 0.80):
    per_fit = 1 - np.prod(
        [1 - binom.cdf((n + 1) // 2 - 1, n, p) for n in (12, 12, 12, 6, 6)]
    )
    print(f"15. intervals covering {p:.0%}: a fit fails {per_fit:.4f} of the time")
print(
    f"15. a block at 25% coverage fails {binom.cdf(5, 12, 0.25):.2f} (12 values), "
    f"{binom.cdf(2, 6, 0.25):.2f} (6 values)"
)
fit_min = 39.4 / 60 + 1.51  # the spike's slow-test fit: compile + sampling
allowance = {1: 2.0, 2: 1.5, 3: 2.0, 4: 2.0, 5: 2.5, 6: 2.5, 8: 2.5}
print(
    f"15. one target-model fit at slow-test size: {fit_min:.2f} min; "
    f"allowances sum to {sum(allowance.values()):.1f} min"
)

# 16. RMSE floor of one value per block on the default population of the PR 1
#     simulator (hssm_hmm.md §11.4), natural scale: the best single value is the
#     mean, so the floor is the spread of the true values
rng16 = np.random.default_rng(16)
n_people = 200_000
b = np.log(1.4) + 0.15 * rng16.standard_normal(n_people)
d = 0.3 + 0.15 * rng16.standard_normal(n_people)
a_true = np.exp(np.stack([b - d / 2, b + d / 2], axis=1))
z_true = expit(0.1 + 0.2 * rng16.standard_normal(n_people))
t_true = np.exp(np.log(0.3) + 0.2 * rng16.standard_normal(n_people))
a_regime = np.sqrt(np.mean(a_true.var(axis=0)))
a_person = np.sqrt(np.mean((a_true - a_true.mean(axis=1, keepdims=True)) ** 2))
print(
    f"16. one value per block: z {z_true.std():.3f}, t {t_true.std():.3f}, "
    f"a per regime {a_regime:.3f}; a per person, same in both regimes {a_person:.3f}"
)

# 17. t's soft floor in HSSM's analytical DDM: one trial's log-density (rt = 0.4 s,
#     upper response) as t approaches the RT; past it the value is LOGP_LB = -66.1
t_sym = pt.dscalar("t")
gaps = (0.15, 0.05, 0.02, 0.01, 0.001, -0.001)
for v_, a_, z_ in ((0.5, 1.4, 0.5), (1.5, 1.0, 0.6)):
    f17 = pytensor.function(
        [t_sym], logp_ddm(np.array([[0.4, 1.0]]), v_, a_, z_, t_sym).sum()
    )
    vals = ", ".join(f"{float(f17(0.4 - g)):.1f}" for g in gaps)
    print(
        f"17. v={v_}, a={a_}, z={z_}: log-density at RT - t = "
        f"{', '.join(str(g) for g in gaps)} s: {vals}"
    )
```
