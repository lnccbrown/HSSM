# Hierarchical regime-switching SSMs: the science and the math

**Issue:** [#957](https://github.com/lnccbrown/HSSM/issues/957)
**Status:** design for the hierarchical (partial-pooling) release; the 0.6.0 model it extends has shipped
**Companions:** [hssm_hmm.md](./hssm_hmm.md) (the rigorous design of `RSSSM`; its [§11](./hssm_hmm.md#11-hierarchical-release-plan-partial-pooling) is the PR-by-PR plan for this release); [hssm_hmm_overview.md](./hssm_hmm_overview.md) (summary for applied users)

A hierarchical regime-switching SSM gives each participant their own regime parameters, and their own switching rates, drawn from a population distribution fitted in the same model. The likelihood stays the forward algorithm that ships in HSSM 0.6.0. The new math is in the priors, in keeping regime labels consistent across people, and in the sampler.

This note covers RSSSM as it ships (§2), the hierarchical extension (§3 to §7), the spike that fitted the full target model (§8), and the design decisions taken from it (§9). Later pull requests implement it step by step, following [hssm_hmm.md §11](./hssm_hmm.md#11-hierarchical-release-plan-partial-pooling).

**Sources.**

- Code: HSSM `main` at `ff5c48a`. `src/hssm/hmm/` there is the 0.6.0 code (tag `v0.6.0`, `1e44cd0`) plus the themed `_draw_regime_recovery` helper from #1553. Line numbers below refer to `ff5c48a`.
- The spike: branch `957-spike-hierarchical-rsssm`, commit [`4f9a988`](https://github.com/lnccbrown/HSSM/tree/4f9a9883b547207a99f8b8ee99c3cfb773fc0b64/spike/hierarchical_rsssm): `README.md`, `results/SUMMARY.md` and one JSON report per fit. It is throwaway code and is not for merging. Every spike number below is copied from those JSON reports.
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

**v: each person ordered by construction.** The hierarchy sits on the increments that PyMC's ordered transform already uses (§5 explains why):

```math
\begin{aligned}
v_{n,0} &= \mu_v + \sigma_v\, \varepsilon^{v}_{n} \\
v_{n,k} &= v_{n,k-1} + \exp\!\big( \mu_{g,k} + \sigma_{g,k}\, \varepsilon^{g}_{n,k} \big), \qquad k = 1, \dots, K-1
\end{aligned}
```

- Each gap gets its own population distribution, here log-normal; at K = 2 there is one gap, with mean μ_g and spread σ_g. On the spike data it pulls near-zero gaps up (§8.5). PR 3 fits it against a positive gap with mass near zero (half-normal, or a softplus of a normal) and keeps whichever passes the gates.
- The per-regime population means of v are derived quantities, exposed as Deterministics: μ_v for regime 0, and at K = 2 μ_v + exp(μ_g + σ_g²/2) for regime 1 under a log-normal gap.
- A descending order negates the ascending construction, as `_make_descending_anchor` does today.
- Cost: a person whose data show no gap still pulls the population's gap mean and spread, since every person contributes a positive gap.

**a: baseline plus a centred shift, the shift on the population's side.** At K = 2:

```math
\log a_{n,k} = b_n + c_k\, s\, d_n, \qquad c = \big(-\tfrac{1}{2}, +\tfrac{1}{2}\big), \qquad b_n = \mu_b + \sigma_b\, \varepsilon^{b}_{n}, \qquad d_n = \exp\!\big(\mu_d + \sigma_d\, \varepsilon^{d}_{n}\big) \ge 0
```

- s ∈ {+1, −1} is an option for the shift's direction, as v's ordering has one. It is not estimated: estimating it would bring back the second mode that same-sign shifts remove (§5, §8.6).
- With d = 0 every regime shares a = exp(b), the "a pooled, same in every regime" model of PR 4.
- The magnitudes are log-normal here; PR 5 uses whichever positive distribution PR 3 keeps for v's gap.
- For K > 2 the centred form has shifts that sum to zero across regimes. How same-sign shifts generalise beyond K = 2 is open (PR 5).

**z and t: pooled per person, the same in every regime.**

```math
\operatorname{logit} z_n = \mu_z + \sigma_z\, \varepsilon^{z}_{n}, \qquad \log t_n = \mu_t + \sigma_t\, \varepsilon^{t}_{n}
```

t has a soft floor and no hard bound at the fastest RT. HSSM's analytical DDM gives a trial faster than t the log-density `LOGP_LB = -66.1` ([`analytical.py`](../src/hssm/likelihoods/analytical.py)), so without lapses such a trial costs about 66 nats; with `p_outlier`, the lapse absorbs it. Each person's t starts at 0.025, as in no pooling (`INITVAL_SETTINGS`).

**p_outlier** keeps today's options (shared, fixed per regime, or switching) and is not pooled.

**Default priors** (the spike's, §8.8). The population means of a, z and t are HSSM's HDDM group means (`HDDM_MU`) moment-matched onto the link scale (check 9); the spreads are HalfNormal on the link scale.

| Block | Population mean | Spread between people |
| --- | --- | --- |
| v (regime 0) | μ_v ~ N(0, 2) | σ_v ~ HalfNormal(0.4) |
| log v gap | μ_g ~ N(0, 1) | σ_g ~ HalfNormal(0.4) |
| log a baseline b | μ_b ~ N(0.294, 0.472), from Gamma(mean 1.5, sd 0.75) | σ_b ~ HalfNormal(0.3) |
| log shift magnitude d (same-sign) | μ_d ~ N(−1.5, 1) | σ_d ~ HalfNormal(0.5) |
| logit z | μ_z ~ N(0, 0.458), from Beta(10, 10) | σ_z ~ HalfNormal(0.5) |
| log t | μ_t ~ N(−1.956, 0.833), from Gamma(mean 0.2, sd 0.2) | σ_t ~ HalfNormal(0.5) |
| stay logits (K = 2) | m_k ~ N(2.303, 1), 2.303 = log(20/2) | τ_k ~ HalfNormal(0.5) |

- The exact moment match for logit z gives a spread of 0.459; the spike used 0.458.
- The shift prior is the one the spike's same-sign variant used; PR 5 confirms it. The pooled-normal shift the spike also fitted had μ_d ~ N(0, 0.5) and σ_d ~ HalfNormal(0.3) on d itself.
- HSSM's link-scale defaults for a group intercept, mean N(0, 0.25) and spread Weibull(1.5, 0.3), also give plausible data for a and z (§8.8). But they hold a's population mean within 0.61–1.63 (95%, check 9).
- Starting values: every spread at 0.1 (the prototype's lesson against the degenerate mode), t's population mean at log 0.025, and the offsets jittered.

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
- **Same defaults at zero spread.** Centring the switch logits at η = log(2/20) ≈ −2.30 matches the 0.6.0 sticky prior's mean matrix for any K (check 7), and its median at K = 2. With a spread the mean drops: at K = 2 the mean stay probability falls from 0.909 to 0.901 at a logit spread of 0.5 and to 0.877 at 1.0 (check 8).
- **Ready for covariates.** Adding βⱼₖ · xₙₜ to the logits gives covariate-driven switching (fatigue, reward, condition). P then varies by trial and enters the scan as a (T, N, K, K) sequence. That is outside this release.
- **Evidence.** In the spike (seed 1, true logit spread 0.5) a per-person P recovered stay probabilities with RMSE 0.030 and 95% coverage, against 0.035 and 37.5% for a global P (§8.7).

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

**Diagram 3: the hierarchical model.** Thick solid borders mark new nodes, dashed borders changed ones.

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

**A second switching parameter can still flip.** Ordering on v labels a person only as well as their v gap allows. In the spike, two people on seed 4 had a v gap of 0.3 and two of the three largest a shifts (person 9: a = 0.99 vs 1.77; person 19: 1.03 vs 2.00), with nearly symmetric stay probabilities (0.94 and 0.95). Under a pooled normal shift d, the labelling with a's shift reversed was a second mode, and their chains disagreed on which regime has the larger a (R-hat up to 1.74). Lapses are not the cause: the fit flips the same way with and without them. A same-sign shift (§3.2) gives the reversed mode no prior support; with it seed 4 converged with no flips (§8.6).

**Counting flips.** v's ordering already fixes the labels, so a person whose true a shift is near zero has a posterior that straddles zero, and chains that disagree on its sign there are not a flip. A person counts as flipped only when at least two chains have 90% intervals for a(n, 1) − a(n, 0) that exclude zero on opposite sides.

---

## 6. Geometry and sampling

The sampler was the binding constraint in the prototype: numpyro stalled at 20 people, while nutpie converged up to 100.

- **Funnels.** Hierarchies create funnels between σ and the person-level values, and non-centred forms are the usual fix. A centred form can sample better for a person with a lot of data in a regime, and in an HMM that amount varies widely.
- **Scale degeneracy.** A low μ_v with a runaway σ_v fits the same person-level values. A HalfNormal(0.4) prior on σ_v and starting values with a small σ tamed it in the prototype; HalfNormal(1.0) let the degenerate mode in.
- **numpyro against nutpie (prototype).** numpyro "handles the pooled funnel only up to ~N=10; by N=20 a chain freezes in the degenerate basin". nutpie "converges cleanly with the same prior": max R-hat ≤ 1.01 for N from 10 to 100, and 5.7 min at N = 100. That prototype pooled v only, ordered the group means only, kept a, z, t and P global, used T = 120, and computed R-hat on group-level parameters only.
- **nutpie on the full target model (spike, §8).** N = 20, T = 300, K = 2, 4 chains × 1,000 draws: no divergences in any of the 14 target-size fits, 33–50 leapfrog steps per draw (35–50 for the target model), 14–22 min of sampling on 4 CPUs (31 min with lapses), 14–51 s to compile. The spike used nutpie's default numba backend.
- **Today's default.** `RSSSM.sample()` uses `nuts_sampler="numpyro"` ([`rsssm.py`](../src/hssm/hmm/rsssm.py) line 1168). nutpie is not an HSSM dependency: in HSSM's environment `import nutpie` raises `ModuleNotFoundError`, and no CI job installs it. nutpie 0.16.11 (2026-06-30) requires `arviz>=0.23,<2.0`, and PyMC 6.4 requires nutpie ≥ 0.16.10 (`NUTPIE_MIN_VERSION`).
- **LAN emissions under nutpie.** HSSM's JAX-backed LAN op has no numba implementation, so under nutpie's numba backend it would run in object mode. ⚠ unverified: not tried. The options are nutpie's JAX backend or a NotImplementedError (PRs 2 and 3).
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

- **Model** (`common.build_model`): v ordered per person through log-gaps; a as baseline plus a centred shift, b and d pooled; z and t pooled on logit and log links; logistic-normal per-person stay logits; uniform π₀. The emission is HSSM's own `logp_ddm` (so t keeps its soft floor) and the likelihood is HSSM's scaled forward recursion with `log_P` of shape (N, K, K). It is a hand-built `pm.Model`, not the `RSSSM` class.
- **Variants:** a as independent offsets per regime; one global shift d; same-sign pooled shifts d(n) = exp(μ_d + σ_d ε); a global sticky-Dirichlet P; 0.6.0-style no pooling (independent per-person priors, global P, v ordered per person); HSSM's lapse mixture (`p_outlier` with a Uniform(0, 20) lapse density).
- **Data** (`common.simulate`, ssm-simulators' DDM): N = 20, T = 300, K = 2. Population values on the link scales:
  - v(n, 0) ~ N(0.5, 0.3); log gap ~ N(log 1.5, 0.3), except 4 people per seed whose gap is set to 0.3;
  - log a baseline ~ N(log 1.4, 0.15); shift d ~ N(0.3, 0.15), log a(n, k) = b ∓ d/2;
  - logit z ~ N(0.1, 0.2); log t ~ N(log 0.3, 0.2);
  - stay logits ~ N((2.2, 2.9), 0.5); first regime uniform;
  - lapse data: `p_outlier` = 0.05, RT ~ Uniform(0, 20) and a random response (319 of 6,000 trials, 5.3%, on seed 4).
- **Sampling:** nutpie 0.16.11 (numba backend), 4 chains × 1,000 draws after 1,000 tuning steps; PyMC 6.4, PyTensor 3.3.8, ArviZ 1.3, HSSM at `ff5c48a`. Starts: spreads at 0.1, t at 0.025, offsets jittered.
- **Machine:** 4 CPUs. The first fit ran alone; later fits shared the CPUs with low-priority work, so their wall times are upper bounds. Leapfrog steps per draw are the load-free cost.
- **Fits:** 15 (14 at target size, one at the slow-test size), plus a prior predictive check.

### 8.2 Run and gates

The last column applies the convergence gates as recalibrated ([hssm_hmm.md §11.3](./hssm_hmm.md#113-gate-numbers)): no divergences; group R-hat ≤ 1.02 and bulk and tail ESS ≥ 400; person ESS ≥ 400, R-hat ≤ 1.05 and at most 5% of values above 1.02; no flips in a. The recovery gate is judged in §8.3–8.4. "Person values" are v, a, z, t and the stay probabilities (P(stay) only where P is per person).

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
- **Run time:** 14–22 min of sampling per target-size fit (31 min with lapses), 14–51 s to compile, 33–50 leapfrog steps per draw (35–50 for the target model).
- **The weakest group node** in every converged target fit (seeds 1–3) was μ_g, the mean log v gap: bulk ESS 530–665, R-hat ≤ 1.015. It was not the only node under 1,000: τ₁ (728) and σ_z (930) on seed 1, μ_b (823) and τ₁ (924) on seed 2, μ_t (705) and μ_v (832) on seed 3. The reports list only the three lowest-ESS group nodes per fit, so others may also have been under 1,000. Every group node passed 400.
- **Person level:** every converged partial-pooling fit passed the person-level gates. No pooling on seed 3 did not: its minimum person-level ESS was 205.
- **Independent a offsets** failed the recalibrated group gate on tail ESS: σ_a for regime 1 had bulk ESS 423 and tail ESS 363.

### 8.3 Recovery: person-level RMSE of posterior means (90% coverage)

Coverage is over 40 values for v, a and P(stay) (20 people × 2 regimes) and 20 for z and t, so one value moves it by 2.5 or 5 points. The last column is the RMSE of the v gap over the 4 small-gap people.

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
- Pooled 90% coverage was ≥ 85% in every block except v on seed 1 (77.5%), where the four small-gap people's gaps are pulled up (§8.5).
- No pooling's own coverage was 82.5% for v and a on seeds 1 and 2, below 85%; on seed 3 it covered but missed the person ESS gate (§8.2). Its P is global, so its P(stay) coverage against per-person truth (30–37.5%) measures the model, not the sampler.
- One value decides 82.5% against 85% in a block of 40: a block whose true coverage is 90% covers 33 or fewer of 40 values 10% of the time (check 12).

### 8.5 Small v gaps

On seeds 1–3, the four small-gap people's gaps were recovered worse with pooling than without: RMSE 0.31–0.46 pooled against 0.135–0.30 with no pooling. The log-normal gap pulls near-zero gaps up toward the population. PR 3 compares a positive gap with mass near zero (§3.2).

### 8.6 How a switches, and the prior on its shift

- **Baseline plus shift beats independent offsets** (seed 1): a's RMSE 0.108 (coverage 87.5%) against 0.114 (82.5%), and the independent offsets' spread mixed worst (bulk ESS 423, tail 363). The simulator draws a as baseline plus shift, which favours this form.
- **The shift's prior:**

  | d(n) prior | seed 1: a's RMSE (coverage) | seed 4 |
  | --- | --- | --- |
  | pooled normal | 0.108 (87.5%) | did not converge: R-hat 1.74; people 9 and 19 flip a (with and without lapses) |
  | one global d | 0.153 (72.5%) | converged with lapses; a 0.176 (70%) |
  | same-sign pooled (log-normal magnitudes) | 0.112 (80%) | converged, no flips; a 0.125 (90%) |

- The flips come from people whose v gap is small and whose a shift is large (§5). One global d removes the second mode but biases a for everyone else. Same-sign pooled shifts remove it at a cost: they assume one direction of shift for everyone, and the log-normal magnitudes pull small shifts up (seed 1 coverage 80%, below 85%). On seed 4 the same-sign fit also had z's coverage at 80%.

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

- No divergences under nutpie.
- Without lapses, no draw of t exceeded anyone's fastest RT; the closest any draw came was 0.018 s below it.
- With lapses, every draw put some person's t above their fastest RT, by up to 0.25 s, and `p_outlier` absorbed those trials. The data had 3 lapse trials faster than the true t.
- `p_outlier` came out at 0.079 (90%: 0.072–0.087) against 0.05, with 5.3% lapses realised. The cause is not established; HSSM's lapse term omits a 1/n_choices factor on the response (#1323).

### 8.10 Slow-test size

A fit at N = 6, T = 150, 2 chains × (500 tuning + 500 draws) took 39 s to compile and 1.5 min to sample, about 2.2 min in all. At that size it had 2 divergences and ESS 46–74, so tests of that size can check recovery only loosely, as intervals covering the truth; the gate numbers come from target-size runs. The spike's simulator placed 4 small-gap people at any N, so 4 of the 6 people had small gaps in that fit.

---

## 9. Design decisions

Each decision with the evidence behind it. [hssm_hmm.md §11](./hssm_hmm.md#11-hierarchical-release-plan-partial-pooling) turns them into PRs.

1. **v and a switch by regime; v, a, z and t are pooled.** a is added in gated steps (PRs 1, 4 and 5), so a failure points at its cause.
2. **nutpie, as an optional extra, is the default sampler under partial pooling.** The prototype stalled under numpyro at N = 20, nutpie converged up to N = 100, and the spike's 14 target-size fits had no divergences (§6). `sample()` raises ImportError naming `hssm[nutpie]` when nutpie is missing; an explicit `nuts_sampler="numpyro"` runs with a warning; full and no pooling keep numpyro.
3. **Each person is ordered by construction, on v** (§3.2, §5). Ordering only the group means leaves individual people free to swap labels, and with a per-person P each person's likelihood is exactly symmetric under a swap (check 2a).
4. **Per-person switching rates are logistic-normal** (§3.3). It is non-centred, suits NUTS and extends to covariate-driven switching. A Dirichlet hierarchy is centred and forms a funnel with about 30 hidden switches per person. The spike recovered per-person stay probabilities (§8.7).
5. **z and t are pooled per person, not switching.** They are weakly identified per regime.
6. **`p_outlier` keeps today's options and is not pooled.** The v + a target does not need it.
7. **Partial pooling names the parameters it pools,** e.g. `PartialPooling(params=("v",))`, so a call keeps its meaning as later PRs widen the set.
8. **Existing fits keep their numbers.** A global P goes through the new code as (1, K, K). Parity is bit-for-bit only against 0.6.0's forward pass with a global P; structurally different comparisons use tolerances (rtol 1e-12 in float64). Fixed-seed draws are not compared across structures, since a 1e-14 change in a gradient re-routes NUTS.
9. **t keeps its soft floor, with no hard bound at the fastest RT.** It caused no divergences under nutpie, and with lapses the lapse absorbs trials faster than t (§8.9).
10. **a switches as baseline plus a centred shift** (§8.6): lower RMSE and better mixing than independent offsets on seed 1.
11. **a's shift is pooled, on the population's side (same sign for everyone), with a direction option** (§3.2, §8.6). The pooled normal shift let 2 people flip a's labels on one seed of 4; same-sign shifts converged there with no flips. Its cost is the assumed common direction and the pull on small shifts.
12. **v's gap distribution is chosen by PR 3:** the log-normal against a positive distribution with mass near zero (half-normal or softplus-normal), whichever passes the gates on the PR 1 simulator. The same choice then applies to a's shift magnitudes (PR 5). On seed 1 the log-normal pulled the small-gap people up and v's coverage was 77.5% (§8.5).
13. **The default priors are those of §3.2,** backed by the prior predictive check (§8.8) and the spike's fits.
14. **The group-level gate is R-hat ≤ 1.02 and bulk and tail ESS ≥ 400** at 4 × 1,000 draws, recalibrated from R-hat ≤ 1.01 and ESS ≥ 1,000. Every converged target fit missed 1,000 (μ_g at 530–665, and other nodes as low as 705, §8.2) while passing 400 and R-hat ≤ 1.015. Person-level gates are unchanged.
15. **Person-level gates allow for R-hat's noise.** On chains that have converged, rank-normalised R-hat exceeds 1 by about 4/ESS: at ESS ≈ 400, a third of 160 person-level values exceed 1.01 and the largest is about 1.03 (check 10). So "≤ 1.01 for every person" fails nearly every converged run; the gate is max R-hat ≤ 1.05 with at most 5% above 1.02, and ESS ≥ 400.
16. **The stationary starting state is opt-in** (§3.4).
17. **No leave-one-participant-out in this release** (§7).
18. **Slow tests stay at the spike's slow-test size and check recovery loosely;** all new RSSSM slow tests together take ≤ 15 min (§8.10).

**Outside this release:** switching t or z; pooling `p_outlier`; group-level regressions (where bambi re-enters, [hssm_hmm.md §8](./hssm_hmm.md#8-extensibility-where-v2v3-features-plug-in)); covariate-driven switching; a Dirichlet transition hierarchy; leave-one-participant-out with each person's parameters integrated out (it needs PR 7's batched filter and should be validated against exact refits with a k̂ threshold).

---

## 10. Established and open

| Item | Status | Evidence |
| --- | --- | --- |
| Partial pooling of v, with a, z, t and P global, matches a hand-written reference | Established (prototype) | N = 5: max group-level difference 0.0000 |
| The ordered transform is needed; a soft barrier fails under pooling | Established (prototype) | Soft barrier: R-hat 1.83, chains in swapped modes |
| nutpie is needed beyond about 10 people | Established | Prototype: numpyro stuck at N = 20, nutpie fine up to N = 100. Spike: 14 target-size fits at N = 20, no divergences |
| Regime recovery is unaffected by pooling | Established (prototype) | FFBS accuracy 0.79 to 0.88 per person |
| Pooling a, z and t; a as baseline plus shift | Established (spike) | §8.3, §8.6 |
| Per-person label ordering on v | Established (spike) | Ordered by construction; no v flips. a can still flip under a pooled normal shift (§5) |
| Per-person transition matrices | Established at a logit spread of 0.5 (spike, one seed) | §8.7. Open at 1.0 and on more seeds (PR 8) |
| Sampler default for hierarchical fits | Decided | nutpie under partial pooling (decision 2) |
| Small v gaps | Open | The log-normal gap pulls them up (§8.5); PR 3 compares a gap with mass near zero |
| How same-sign shifts generalise to K > 2 | Open | PR 5 |
| `p_outlier` high under the lapse mixture | Open | 0.079 against 0.05 (§8.9) |
| LAN emissions under partial pooling | Open | nutpie's JAX backend, or NotImplementedError (PRs 2 and 3) |
| Results on the `RSSSM` class itself | Open | The spike used a hand-built model with HSSM's emission and recursion; each PR's recovery runs settle it |

---

## 11. Numerical checks

Twelve checks back the numbers above, and all pass. Checks 1–4 use Gaussian stand-in emissions, because the facts about labels and the forward algorithm do not depend on the emission family.

| Check | What it shows |
| --- | --- |
| 1 | The forward recursion equals the brute-force sum over all 2⁸ paths |
| 2a, 2b | Relabelling one person changes nothing with their own P, and 15.6 log-units with a shared asymmetric P |
| 3 | The prior odds of a per-person label swap equal exp(−(gap/σ)²) |
| 4 | The K = 2 stationary-distribution formula matches the eigenvector |
| 5 | The sticky prior's mean stay probability is 0.909 at K = 2 and 0.833 at K = 3 |
| 6 | A Normal(2.3, 1) prior on logit P(stay) has median 0.909 |
| 7 | Switch logits at log(2/20) match, at zero spread, the sticky prior's mean for K = 2, 3 and 4 |
| 8 | At K = 2 the mean stay probability falls from 0.909 to 0.877 as the logit spread grows to 1.0 |
| 9 | The default population-mean priors are HDDM's group means moment-matched onto the link scale; HSSM's N(0, 0.25) on log a keeps a's mean within 0.61–1.63 |
| 10 | On converged chains at ESS ≈ 400, R-hat − 1 averages about 4/ESS and a third of 160 values exceed 1.01 |
| 11 | PSIS leave-one-person-out fails when each person is scored conditional on their own parameter, and works with it integrated out |
| 12 | With 40 values per block, a true 90% coverage falls below the 85% gate 10% of the time |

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
9. log a ~ N(0.294, 0.472); logit z ~ N(0.000, 0.459); log t ~ N(-1.956, 0.833)
9. HSSM link-scale N(0, 0.25) on log a: 95% of population means in [0.61, 1.63]
10. median ESS=411: mean(R-hat - 1)=0.0092 (4/ESS=0.0097); share > 1.01=34%, share > 1.02=4.4%, max=1.028
11. conditioned on theta_n: 15 of 20 people with k-hat > 0.7
11. theta_n integrated out: 0 of 20 people with k-hat > 0.7
12. P(<= 33 of 40 covered | true coverage 0.90)=0.10; of 120 (3 seeds), P(< 85%)=0.030
```

The script, `checks.py`:

```python
"""Numerical checks behind the hierarchical-RSSSM math note.

Run from an HSSM checkout with ``uv run python checks.py``. Checks 1-9 need only
NumPy and SciPy; checks 10 and 11 use ArviZ (arviz_stats), an HSSM dependency.
"""

import itertools
import warnings

import arviz as az
import arviz_stats as azs
import numpy as np
from scipy.special import digamma, expit, logsumexp, polygamma
from scipy.stats import binom, norm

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

# 12. noise in the 85% coverage gate: a block of 40 values (20 people x 2 regimes)
#     needs 34 covered; how often a block with true 90% coverage covers 33 or fewer
print(
    f"12. P(<= 33 of 40 covered | true coverage 0.90)={binom.cdf(33, 40, 0.9):.2f}; "
    f"of 120 (3 seeds), P(< 85%)={binom.cdf(101, 120, 0.9):.3f}"
)
```
