# Spike: hierarchical RSSSM with v and a switching (#957)

Throwaway. This directory is not part of the package and is not for merging. It is
the spike step of the plan "Hierarchical RSSSM release: v + a switching in twelve
stacked PRs". It fits the full target model once with nutpie to settle the plan's
open design questions before PR 0.

## What was fitted

- **Target model** (`common.build_model`, `Variant()`):
  - **v:** each person ordered by construction, `v1 = v0 + exp(mu_g + sd_g·e)`.
  - **a:** baseline plus a centred shift, `log a(n, k) = b(n) ∓ d(n)/2`, with b and d pooled.
  - **z and t:** pooled on logit and log links.
  - **Transitions:** logistic-normal per-person stay logits, `s(n, k) = m_k + tau_k·e`.
  - **Initial state:** uniform pi0.
  - **Emission:** HSSM's own `logp_ddm`, so t keeps its soft floor (−66.1 below t).
  - **Likelihood:** HSSM's scaled forward recursion, with `log_P` of shape (N, K, K).
- **Variants:** a as independent offsets per regime (`indep_a`); one global shift d (`global_d`); same-sign pooled shifts, `d(n) = exp(mu_ld + sd_ld·e)` (`pos_d`); a global sticky-Dirichlet P (`global_P`); 0.6.0-style no pooling (`nopool`: independent per-person priors, global P, v ordered per person); HSSM's lapse mixture (`--lapse`, p_outlier with a Uniform(0, 20) lapse).
- **Data** (`common.simulate`):
  - N = 20, T = 300, K = 2.
  - Population values: v0 ~ N(0.5, 0.3); log-gap ~ N(log 1.5, 0.3); 4 people per seed given a v gap of 0.3; log-a baseline ~ N(log 1.4, 0.15); shift d ~ N(0.3, 0.15); logit z ~ N(0.1, 0.2); log t ~ N(log 0.3, 0.2); stay logits ~ N((2.2, 2.9), 0.5).
  - Lapse data: p_outlier = 0.05.
- **Sampling:** nutpie 0.16.11 (numba backend), 4 chains × 1,000 draws after 1,000 tuning steps. PyMC 6.4, PyTensor 3.3.8, ArviZ 1.3, HSSM 0.6.0 (main at ff5c48a9). Starts: spreads at 0.1, t at 0.025, standard-normal offsets jittered.
- **Machine:** 4 CPUs, 15 GB. Fit 1 ran alone; later fits shared the CPUs with low-priority work, so their wall times are upper bounds. Mean leapfrog steps per draw are recorded as a load-free cost.

## Reproduce

```bash
uv sync --group dev
uv run python spike/hierarchical_rsssm/prior_predictive.py
uv run --with 'nutpie>=0.16.10,<1' python spike/hierarchical_rsssm/fit.py --seed 1 --variant target
bash spike/hierarchical_rsssm/run_all.sh target:1 target:2 target:3 nopool:1 target:4:lapse ...
uv run python spike/hierarchical_rsssm/summarize.py      # -> results/SUMMARY.md
```

Each fit writes `results/<variant>_seed<k>.json`: timings, the gate numbers, per-block recovery,
population recovery and the soft-floor check. The posterior `.nc` files stay local (gitignored).

## Results

All tables are in [`results/SUMMARY.md`](results/SUMMARY.md). The plan's Decisions and Open
questions carry what they settle; in short:

- **Divergences:** none in any fit.
- **Target model, seeds 1–3** (18–22 min each):
  - Every person-level gate passes.
  - The group gates miss on one node, `mu_g` (the mean log v gap): bulk ESS 530–665, R-hat ≤ 1.015.
- **Seed 4:** with and without lapses, the target model splits into two modes for the two people whose v gap is small (0.3) and whose a shift is large (a = 0.99 vs 1.77). Their chains disagree on which regime has the larger a (R-hat up to 1.74). So lapses are not the cause.
  - One global d removes the second mode, but it biases a for everyone else (90% coverage 70–72%).
  - **Same-sign pooled shifts** (`pos_d`) converge on seeds 1 and 4 with no flips. a's RMSE is 0.112 against 0.108 for the pooled normal d on seed 1. Coverage is 80% there, because the log-normal magnitudes pull small shifts up.
- **Slow-test size** (N = 6, T = 150, 2 chains × 500 + 500): 39 s compile plus 1.5 min sampling. At that size there are 2 divergences and ESS is 46–74, so such tests can check recovery loosely, but the gate numbers come from the target-size scripts.
- **Run time at target size:** 14–22 min per fit (31 min with lapses), 35–50 leapfrog steps per draw, and 15–50 s to compile.
- **Pooled vs no pooling:** pooling has the lower RMSE in 13 of 15 block comparisons. Its losses are v on seed 3 and P on seed 2.
- **Small v gaps:** in every seed, pooling recovers the 4 small-gap people's gaps worse than no pooling (RMSE 0.31–0.46 vs 0.14–0.30). The log-normal gap pulls near-zero gaps up.
- **a's form:** baseline plus shift beats independent offsets on a (RMSE 0.108 vs 0.114; coverage 88% vs 82%).
- **Per-person P vs a global P** (seed 1, spread 0.5): RMSE 0.030 vs 0.035; 90% coverage 95% vs 38%.
- **t's soft floor:** no divergences.
  - Without lapses, no draw of t exceeds anyone's fastest RT.
  - With lapses, t sits up to 0.25 s above the fastest RT and p_outlier absorbs those trials.
  - p_outlier comes out at 0.079 against 0.05 (cause not established).
