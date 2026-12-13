# Changelog

### 0.8.0

This version includes the following changes:

1. **RSSSM's forward pass takes a transition matrix per participant; its per-trial log-likelihood and FFBS are batched** (towards #957). Internal groundwork for hierarchical RSSSM; no option changes. `forward_log_marginal` accepts `log_P` of shape `(K, K)`, `(1, K, K)` or `(N, K, K)` and `log_pi0` of shape `(K,)`, `(1, K)` or `(N, K)`. A global P, `(K, K)` or `(1, K, K)`, is broadcast across participants inside the step, where it builds the graph 0.6.0 built, so existing fits keep their numbers: the log-density and its gradient equal 0.6.0's bit for bit, in float64 and in float32. `compute_log_likelihood` and `infer_regimes` now run the sampler's own forward scan, compiled once and batched over posterior draws and participants, instead of NumPy loops over chains, draws, participants and trials; both also accept a posterior `P` of shape `(chain, draw, 1, K, K)` or `(chain, draw, N, K, K)`. The per-trial terms are the scan's step log-normalisers. They agree with 0.6.0's within 0.6.0's own rounding, of order 1e-13 at T = 300: 0.6.0 subtracted running log-evidences, whose rounding grows with T, while the new terms are accurate to about 1e-15. For a given seed, `infer_regimes` almost surely draws the same regimes as 0.6.0; a draw could differ only where its uniform falls between the two versions' cumulative probabilities, which differ only by rounding. At N = 20 participants, T = 300 trials and 4 × 1,000 draws, `compute_log_likelihood` takes about 20 s instead of about 25 min on one CPU; most of what remains is evaluating the emission, once per draw. The filter is compiled on first use, which takes several seconds per trial count, so on a fresh compile cache a call on a few draws can be slower than in 0.6.0. Like 0.6.0's, `infer_regimes` raises a `ValueError` when a draw's likelihood is not finite (a NaN parameter value, say); the message now names the draw, participant and trial.

2. **RSSSM can start each participant in the stationary distribution: `initial_distribution="stationary"`** (towards #957). Opt-in; `"uniform"` stays the default and existing fits keep their numbers. `pi0` becomes the stationary distribution of the transition matrix, `pi0 P = pi0`, the long-run share of trials in each regime. It adds no parameters and is exposed as the deterministic `pi0`. It assumes each session starts in equilibrium; a warm-up phase in which early trials favour one regime breaks that assumption. `compute_log_likelihood`, `infer_regimes` and `plot_regime_recovery` start each draw from the stationary distribution of that draw's `P`, one per participant for a posterior `P` of shape `(chain, draw, N, K, K)`. The distribution is computed on logs by the Grassmann–Taksar–Heyman algorithm, which only adds, multiplies and divides non-negative numbers. It therefore keeps its precision when stay probabilities are close to 1: its relative error is about 1e-14 at switch probabilities of 1e-14, where solving `(Pᵀ − I) π = 0` loses about `−log10(1 − P_kk)` digits. Working on logs keeps it and its gradient finite however rare the switches, in float64 and float32; the tests run it on PyTensor's Python VM, Numba and JAX. Under `floatX = float32` the forward pass runs in float64, as with `"uniform"`. An unknown `initial_distribution` string now raises a `ValueError` naming the options; it raised a `TypeError` before. A hand-built `RSSSMConfig` accepts the shorthands `"uniform"` and `"stationary"`, and `print(model)` shows the initial distribution.

3. **RSSSM pools `v` across participants: `pooling=PartialPooling(params=("v",))`** (towards #957). Experimental, opt-in; full and no pooling keep their numbers. Each participant gets their own `v`, drawn from a population whose mean and spread are fitted in the same model (non-centred): `v(n, 0) = v_mu + v_sigma * eps`, and each later regime adds a positive gap drawn from the gap's own population (`v_gap_mu`, `v_gap_sigma`), so every participant's `v` is ordered by construction and the regime labels mean the same for everyone. `OrderByParam("v", direction="desc")` subtracts the gaps instead. `gap=` chooses the gaps' distribution. The default, `"truncated"`, is a normal `N(v_gap_mu, v_gap_sigma)` truncated at zero, reached from each participant's offset through its quantile function: each offset gives one positive gap, and a participant whose regimes barely differ in `v` can have a gap as close to zero as their data say. `"lognormal"`, `"halfnormal"` and `"softplus"` (a softplus of a normal) draw positive gaps from those distributions instead; a log-normal gap pulls such a participant towards the population's gap. The design doc gives the recovery runs behind the default (math §9, decision 12). The posterior holds each participant's `v` (`(N, K)`, as under no pooling) and the per-regime population means of `v` (`v_regime_mean`). Parameters not named in `params` stay global, as under full pooling. The default priors are those of the design doc (math §3.2: `v_mu ~ N(0, 2)`, `v_sigma ~ HalfNormal(0.4)`, and `v_gap_mu ~ LogNormal(0, 1)`, `v_gap_sigma ~ HalfNormal(1)` for the truncated gap); `PartialPooling(priors={"v_sigma": {...}})` replaces them by node name. Every spread starts at 0.1. Under partial pooling `RSSSM.sample()` defaults to `nuts_sampler="nutpie"` (`pip install 'hssm[nutpie]'`; an `ImportError` names it when it is missing), because in the prototype numpyro stalled on the hierarchy's funnels at 20 participants while nutpie converged; another sampler runs with a warning. `infer_regimes`, `compute_log_likelihood` and `plot_regime_recovery` work on these fits: the emission builder and FFBS now take a shape per parameter. Partial pooling raises `NotImplementedError` for LAN emissions, `NoOrdering`, an anchor other than `v` or `v` not switching, a switching `p_outlier` (a fixed length-K one is allowed) and a fixed value or prior for a pooled parameter.

4. **RSSSM pools `a` across participants, the same in every regime: `PartialPooling(params=("v", "a"))`** (towards #957). With `a` not in `switching_params`, each participant gets their own `a` through a log link, `log a(n) = a_mu + a_sigma * eps` (non-centred), exposed as the deterministic `a` of shape `(N,)`. The default priors are `a_mu ~ N(0.294, 0.472)`, HSSM's HDDM group mean for `a` (Gamma with mean 1.5 and SD 0.75) moment-matched onto the log scale, and `a_sigma ~ HalfNormal(0.3)`. `a` both switching and pooled is item 5.

5. **RSSSM pools `a` that switches between regimes, as a baseline plus a shift** (towards #957). With `a` in both `switching_params` and `PartialPooling(params=...)` and K = 2, each participant's boundary is `log a(n, k) = b(n) ∓ s·d(n)/2`: a baseline `b(n) = a_mu + a_sigma * eps` and a shift `d(n)` drawn from its own population (`a_shift_mu`, `a_shift_sigma`). Under the default `gap="truncated"` the shift is normal and signed, `d(n) = a_shift_mu + a_shift_sigma * eps`, so a participant's boundary can be wider or narrower in regime 1, and `v` alone labels the regimes; `PartialPooling(shift_direction=...)` only sets the sign convention of `a_shift_mu`. Under the positive gap distributions the shift is positive, from the distribution `gap=` chooses for `v`'s gaps: `shift_direction="asc"`, the default, makes `a` larger in regime 1 for every participant, and `"desc"` makes it smaller. On a population whose true shifts have both signs, same-sign shifts mislabelled participants and the signed shift recovered `a` better; with either, a participant whose regimes barely differ in `v` can be labelled either way, and with the signed shift the chains may disagree for them (math §9, decision 11). The posterior holds each participant's `a` (`(N, 2)`). The default shift priors are `a_shift_mu ~ N(0, 0.5)` and `a_shift_sigma ~ HalfNormal(0.3)` for the signed shift, and `a_shift_mu ~ N(-1.5, 1)` and `a_shift_sigma ~ HalfNormal(0.5)` on the log scale for the log-normal and softplus shifts (`a_shift_sigma ~ HalfNormal(0.5)` alone for the half-normal shift). Pooling a switching `a` with K > 2 raises `NotImplementedError`.

6. **RSSSM pools `z` and `t` across participants: `PartialPooling(params=("v", "a", "z", "t"))`** (towards #957). Each participant gets their own `z` through a logit link and their own `t` through a log link, the same in every regime: `logit z(n) = z_mu + z_sigma * eps`, `log t(n) = t_mu + t_sigma * eps`, exposed as the deterministics `z` and `t` of shape `(N,)`. The default priors are HSSM's HDDM group priors moment-matched onto the link scale: `z_mu ~ N(0, 0.458)` (from Beta(10, 10)) and `t_mu ~ N(-1.956, 0.833)` (from a Gamma with mean 0.2 and SD 0.2), with `z_sigma ~ HalfNormal(0.5)` and `t_sigma ~ HalfNormal(0.5)`. Each participant's `t` starts at 0.025, as under no pooling. `t` has no hard bound at a participant's fastest response time: a trial faster than `t` gets the analytical DDM's floor log-density (about -66), reached smoothly, and with a fixed `p_outlier=[0.05, 0.05]` the lapse absorbs it. `z` or `t` both pooled and in `switching_params` raises `NotImplementedError`.

7. **RSSSM can give each participant their own transition matrix: `transition_prior=LogisticNormalTransitions()`** (towards #957). Experimental, opt-in; the sticky Dirichlet stays the default. Each row of participant `n`'s matrix is the softmax of switch logits taken against the stay entry: `l[n, j, j] = 0` and `l[n, j, k] = switch_logit_mu[j, k'] + switch_logit_sigma[j] * eps[n, j, k']` for `k != j` (non-centred; math §3.3). At K = 2 this is each participant's stay logit, their persistence in each regime. The default priors are `switch_logit_mu ~ N(-2.303, 1)`, centred at `log(2 / 20)`, where the softmax gives the mean of the default `StickyDirichlet(20, 2)` for any K, and `switch_logit_sigma ~ HalfNormal(1)`, which leaves room for stay probabilities that differ widely between participants; `LogisticNormalTransitions(priors={...})` replaces them by node name. The posterior holds each participant's `P`, of shape `(N, K, K)`; `compute_log_likelihood`, `infer_regimes` and `plot_regime_recovery` read it, and `initial_distribution="stationary"` starts each participant from the stationary distribution of their own `P`. It works under full, no and partial pooling, for any K, and samples with nutpie by default, as partial pooling does. Like partial pooling, it raises `NotImplementedError` for LAN emissions, which no hierarchical fit has tested. `print(model)` now shows the transition matrix. A known limitation: in recovery runs with 20 participants of 300 trials, whose stay logits had a spread of 1.0, the 90% intervals of the stay probabilities covered 98 of 120 true values, slightly fewer than the 108 they promise, though more than a shared `P` (41 of 120; math §9, decision 23).

8. **`RSSSM.plot_participant_regimes()` draws each participant's regime probabilities, titled with their own estimates** (towards #957). One panel per participant (all of them, or `participants=[...]`), each drawn as `plot_regime_recovery` draws one and titled with the posterior means of that participant's own parameters: per regime for a switching parameter, and `P(stay)` per regime with `LogisticNormalTransitions`. A participant's own parameters are the pooled ones under partial pooling and every inferred one under no pooling; under full pooling the titles name the participant only. `true_regimes=` takes one sequence per participant, and `ncols=` lays the panels out in columns. It returns the figure.

9. **New tutorial: *Hierarchical regime-switching SSMs*** (towards #957). It simulates 20 participants with 300 trials each, every one with their own drift rates, boundaries, starting point, non-decision time and switching rates, and fits them with `PartialPooling(params=("v", "a", "z", "t"))` and `LogisticNormalTransitions()` on nutpie, with `v` and `a` switching. It checks the sampler, compares the population nodes and every participant's parameters with the truth, recovers each participant's regimes with `plot_participant_regimes`, and computes per-trial LOO with its caveat: the per-trial terms are one-step-ahead predictions, and leave-one-participant-out is not available. The API page documents `PartialPooling` and `LogisticNormalTransitions`.

#### Dependency changes:

1. **New optional extra `nutpie`** (`nutpie>=0.16.10,<1`, the bounds of PyMC's own `nutpie` extra) for the nutpie NUTS sampler: `sampler="nutpie"` in `HSSM.sample`, `nuts_sampler="nutpie"` in `RSSSM.sample` (towards #957). The `dev` group installs it, so the tests and notebook checks run with it. Side effect: with nutpie installed, PyMC can run a `pm.sample()` call that leaves `nuts_sampler` unset on nutpie instead of its own NUTS. It does so when NUTS samples every variable, `init="auto"` and PyTensor's linker is Numba (its default) or JAX, among other conditions (see `pymc.sample`). `HSSM.sample` and `RSSSM.sample` always pass their sampler, so their default samplers do not change (`HSSM.sample(sampler="nutpie")` now leaves `init` at `"auto"` rather than `"adapt_diag"`: nutpie ignores it, and PyMC warned on every call); the bare `pm.sample` calls in the PyMC tutorial and the scenic-route tutorial now pass `nuts_sampler="pymc"` to keep PyMC's sampler. A likelihood that runs in JAX, such as a LAN on the JAX backend, runs on nutpie's JAX backend when `sample()` also gets `backend="jax"`: `sample(sampler="nutpie", backend="jax")` for `HSSM`, `sample(nuts_sampler="nutpie", backend="jax")` for `RSSSM`. On nutpie's default Numba backend it runs in Numba's object mode, which sampled at half the speed in a 200-trial check and took longer to compile.

### 0.7.0

This version includes the following changes:

1. **Inspect a model's network: `hssm.plotting.plot_kde_vs_lan` and `plot_lan_manifold`** (closes #1505; optional extra `hssm[inspect]`). Both take an HSSM model with `loglik_kind="approx_differentiable"` and plot its ONNX network with LANfactory's network inspectors: `plot_kde_vs_lan(model, parameters)` draws the network likelihood over response time and choice against kernel density estimates of data simulated with ssm-simulators, and `plot_lan_manifold(model, vary={"v": [...]})` draws it as a 3D plotly surface while one parameter varies (two-choice models), with the other parameters from `parameters=` or the ssm-simulators defaults. The network is the one the model loads, fetched again at the HuggingFace commit recorded when the model was built, and is evaluated one trial at a time through `jax.vmap`, as in the model's likelihood, so no torch model is involved. A model whose likelihood is not an ONNX network, whose name is not an ssm-simulators model, or whose parameters or choices differ from that model's (which LANfactory uses to label the network inputs and to simulate), or a two-choice model whose choices are not -1 and 1 (the only ones LANfactory evaluates) raises `ValueError`. `plot_kde_vs_lan` returns nothing, because LANfactory closes the figure after showing or saving it (`PlotConfig(save=True)`). LANfactory is imported only when a plot is made, and without the extra the call raises an `ImportError` naming `hssm[inspect]`. A new tutorial, *Inspect a model's network*, walks through both plots.

2. **`plot_predictive` and `plot_model_cartoon` follow the HSSM design system** (towards #1551). The default colors are now the design-system `plot-predicted` (`#ae043e`) and `plot-observed` (`#1799d1`), replacing `#ec205b` and `#338fb8`; cartoons of models with more than two choices keep their per-choice colors for both layers. The observed data are now a light filled layer (a translucent fill with its outline) beneath the predictive mean, bands and draws; they used to be a line on top. The figures these functions create use IBM Plex Sans (falling back to DejaVu Sans when it is not installed), ink-colored text on white and no top or right spines; drawing into a figure that was already open (an `ax` you pass, or pyplot's current figure) keeps that figure's colors and fonts (`plot_predictive` still removes the top and right spines of the axes it draws into, as before), and the global Matplotlib style is not changed. `colors=`, `linestyles=` and `linewidths=` still apply to both layers, except that `colors=` does not apply to cartoons of models with more than two choices, which use their per-choice colors; in `plot_predictive`, an `alpha=` or a color's own alpha scales the fill too. The values come from `hssm.plotting.theme`, which reads `_design_tokens.py`, generated in HSSMSpine from the design-system tokens.

3. **`plot_quantile_probability` and `RSSSM.plot_regime_recovery` follow the design system; `hssm.plotting.plot_style()` themes other plots** (closes #1551). The quantiles take ordered colors from the design-system wave, dark purple to `plot-observed` blue, instead of seaborn's default palette (pass `palette=` to choose others). The regimes take evenly spaced wave colors instead of Matplotlib's default cycle, and the true regime sequence is drawn in ink instead of black. Both, like `plot_predictive` and `plot_model_cartoon`, draw the figures they create in the HSSM theme. The new `hssm.plotting.plot_style()` block applies the same theme to other plots, such as ArviZ's: `with hssm.plotting.plot_style(): azp.plot_trace_dist(idata)`. Figures made inside the block keep the theme when a notebook draws them after the cell; figures made before or after it, and the global Matplotlib style, are unchanged. It sets fonts, text and axis colors, not series colors.

4. **A formula that names a missing column raises a `ValueError` naming the parameter** (#1558, closes #1244). When a regression formula such as `v ~ 1 + x` refers to a column that is not in the data, `HSSM(...)` now raises a `ValueError` that names the formula, the parameter (`v`) and the missing column (`'x'`). It used to raise formulae's bare pandas `KeyError: 'x'`, which did not say which formula was wrong. A `KeyError` raised by a function in `extra_namespace` still propagates unchanged.

#### Dependency changes:

1. **New optional extra `inspect`** (`lanfactory>=0.12.0`, which depends on torch) for the network-inspection plots (#1505). It is not installed by default or by the `dev` group.

### 0.6.0

This version includes the following changes:

1. **`full_ddm` no longer discards the response times between `t - st/2` and `t`** (#1292; by @EItanm1999). The blackbox likelihood behind `full_ddm` (`hddm_wfpt`) reads `st` as the full width of the non-decision-time distribution, so its support starts at `t - st/2`, yet on 0.5.0 and earlier the log-likelihood was floored for every response in `(t - st/2, t]`, biasing `t` downward (profile maximum 0.36 against a true 0.40 in a 2000-trial example). Refit any `full_ddm` model whose fastest response times fall within `st/2` below `t`.

2. **A likelihood can declare where its response-time support starts** (#1292; the configurable edge was proposed by @EItanm1999 in #1344, which this supersedes). The optional `"ndt_edge_shift": {"param": "<name>", "scale": s}` entry (the `hssm._types.NDTEdgeShift` `TypedDict`) places the floor at `t - s * param`; it is accepted in a `register_model` likelihood dict, as a `model_config` override on `HSSM(...)`, and as `make_distribution(ndt_edge_shift=...)`. `full_ddm` declares `{"param": "st", "scale": 0.5}`; a likelihood without the key keeps the floor at `t`, and a model without `t` has no floor. See [Declaring where the response-time support starts](explanations/likelihoods.md#declaring-where-the-response-time-support-starts).

3. **RLSSM decision processes carry the same declaration** (#1358). `register_ssm(..., ndt_edge_shift=...)` stores it with the decision-process spec, `RLSSMConfig.ndt_edge_shift` picks it up from there (as well as from a `ModelConfig` decision process, and, when the config is built from an `ssm-simulators` preset, from the spec of the decision process the preset names), and `RLSSM` forwards it to the RL likelihood.

4. **Default initial values that fall outside a parameter's bounds are clamped into them** (#1293; by @EItanm1999). A default start outside the declared `bounds` previously gave a `NaN` starting point (100% divergences under `numpyro`, "Bad initial energy" under PyMC) for bounded `Uniform` priors, bounded safe `Intercept` priors on identity-link regressions, and models whose `t` bounds start above 0.025; such defaults are now moved just inside the bounds, logged at `INFO` with a pointer to `sample(initvals=...)`. Initial values you supply yourself are used as given, and a regression with a `log` or `gen_logit` link keeps its link-scale default.

5. **Documentation: how bounds act on an identity-link regression** (#1343; by @EItanm1999). The `link_settings` docstrings, `RegressionParam.validate` and the priors how-to now say that a bounded parameter used in a regression with the identity link does not have its bounds built into the parameterization: a draw that puts any observation's value outside them is penalised by the likelihood (`apply_param_bounds_to_loglik`) rather than mapped back inside, which is usually harmless when the parameter sits well inside its bounds, and that `"log_logit"` composes the regression on the link scale instead. The runtime warning proposed in that PR was not adopted.

6. **The `p_outlier` regression and random-slope tutorials execute again** (#1366, closes #1363). Both had failed at model construction since the 0.5.0 safe-prior guards. `tutorial_p_outlier_regression` now gives `v` the `gen_logit` link through `link_settings="log_logit"`, since the guard refuses an unbounded identity-scale default for a group-only intercept on a bounded parameter; `random_slope_safe_priors` now shows HSSM rejecting the legacy free-mean group priors under `noncentered=True` instead of building that graph, and keeps every other comparison.

7. **A JAX version of the analytical DDM likelihood** (#1421, towards #1420). `hssm.likelihoods.logp_ddm_jax` ports `logp_ddm` (Navarro & Fuss, 2009) to JAX with the same parameterization, response coding, series switch and lower bound. Tests pin it to `logp_ddm` (per-trial difference at most 1e-10 in float64, including the floor and response times below `t`) and keep its float32 gradients finite. The DDM's `analytical` entry declares it as its `jax_loglik`, which is how RLSSM uses the analytical DDM (next item).

8. **RLSSM can use the analytical DDM** (#1422, towards #1420). `hssm.rl.RLSSM(data, model="2AB_RW_DDM", decision_process_loglik_kind="analytical")` fits the `ssm-simulators` Rescorla–Wagner preset with the exact DDM likelihood (`logp_ddm_jax`, #1421) instead of its LAN, and does not load the network. `get_rlssm_model_config`, `RLSSMConfig.from_ssms_model` and `register_rlssm_model` take the same argument, and the LAN stays the default. A likelihood entry declares its JAX implementation under the new optional `jax_loglik` key, as the DDM's `analytical` entry now does; plain `hssm.HSSM` still evaluates `loglik`. Behaviour change: `decision_process_loglik_kind` used to be a label only. `"analytical"` now switches the likelihood, a decision process without a JAX implementation of the requested kind (e.g. `angle` with `"analytical"`) raises, `RLSSM(model_config=..., decision_process_loglik_kind=...)` raises when the two disagree, and any kind other than `"analytical"`, `"approx_differentiable"` or `"blackbox"` is rejected (`register_rlssm_model` used to store any string).

9. **Documentation: using the analytical DDM in an RLSSM** (#1423, towards #1420). A new how-to fits a simulated two-armed bandit with `decision_process_loglik_kind="analytical"`, compares the fit with the LAN, and checks `logp_ddm_jax` against `logp_ddm`. See [Use the analytical DDM in an RLSSM](how_to/rlssm_analytical_ddm.ipynb).

10. **The HSSM-side two-armed-bandit learner handles `-1`/`1` responses** (#1419, closes #1418). `hssm.rl.likelihoods.two_armed_bandit.compute_v_subject_wise` and its copy in `hssm.likelihoods.rldm_optimized` used the response as the arm index, so with `-1`/`1` responses JAX wrapped `-1` to arm 1 and every trial updated arm 1, silently giving wrong drifts. The response now maps to arm `response > 0`. Data coded 0/1 and the `ssms.rl` presets (`2AB_RW_DDM`, ...) were not affected; refit any custom RLSSM that used this learner with `-1`/`1` responses.

11. **`lba2`, `lba3` and `lba4` start sampling at a valid point** (closes #1426). Their default start was `A = 2.0`, `b = 1.2`, where the likelihood's `b > A` check fails, so with `p_outlier=None` or `0` the PyMC sampler stopped with "Bad initial energy" and numpyro chains froze in place (r̂ above 3 on simulated `lba4` data); under the default lapse the LBA term contributed no gradient at the start. Each config now declares `A`'s default prior, unchanged at `HalfNormal(sigma=2)`, with `initval=0.5`. Priors you supply for `A` replace this default as before.

12. **Opt-in MLflow tracking of fits: `hssm.track()`** (new module `hssm.tracking`, optional extra `hssm[tracking]`). Wrapping a workflow in `with hssm.track(experiment=..., run_name=...):` records `HSSM(...)`, `sample()`/`vi()` and `save_model()` as one MLflow run following the HSSM-ecosystem run schema (`phase=infer`): model, likelihood kind, network file and its HuggingFace commit (and the missing-data network's, under `missing_data_network_file`/`missing_data_hf_revision`), sampler settings, `n_trials`/`n_subjects`, a `spec_sha256` of the model specification and a `data_sha256` of the data; metrics `sampling_seconds`, `divergences`, `r_hat_max`, `ess_bulk_min`, `ess_tail_min`; artifacts `model_spec.json`, `summary.csv`, `traces.nc`, `data.parquet` — the fitted data, covariates included (and `model.pkl` with `log_artifacts="all"`). Record your own variables with `params=` or `run.log_param(...)` so runs can be compared on the dimensions you are varying. `dataset_name=` registers the observed data as an MLflow dataset, filling the run's Datasets panel with its schema and row count. Variational fits add `method`, `niter`, `backend`, `vi_seconds`, `elbo_final`/`elbo_max` and `vi_traces.nc`. With nothing configured, runs go to a local `mlflow.db`. The `lineage_id` that ssm-simulators and LANfactory attach to training data and published networks is read from the repository's `manifest.json`, so one query lists every fit built on a dataset. Off by default; nothing changes for users who do not call `track()`. Failures while recording a fit are logged, never raised; an unreachable tracking server raises when the block opens, before the fit starts. See the "Track fits with MLflow" how-to.

13. **Rebuild a tracked fit: `hssm.load_run(run_id)`.** Reconstructs an `HSSM` model from a run's `model_spec.json` and `data.parquet` and restores its `traces.nc` / `vi_traces.nc`. Hugging Face networks, including a missing-data network, are fetched at the revision the run recorded, even when the working directory holds a file of the same name. Runs now carry `model_class`, `spec_restorable` and `rebuild_artifacts` tags (the last set once `data.parquet` and `model_spec.json` are stored, so `hssm.list_runs` needs no extra request per run); `spec_restorable=false` marks runs whose spec holds arguments recorded as text (`bmb.Prior` or `Link` objects, custom functions), which `load_run` refuses with a clear error.

14. **List tracked fits: `hssm.list_runs()`.** Returns a DataFrame of the runs recorded by `hssm.track`, newest first, with `run_id`, `run_name`, `experiment`, `start_time`, `status`, `user`, `model`, `loglik_kind`, `dataset_name` (from a new `dataset_name` tag, so inputs you log yourself are not mistaken for it), `n_trials` and `restorable` (whether `hssm.load_run` can rebuild the run). Runs logged by other tools on the same server are left out.

15. **RLSSM can use the LBA** (towards #1420). `lba2`, `lba3` and `lba4` declare a JAX likelihood (`jax_loglik`): `hssm.likelihoods.analytical.logp_lba_jax`, the `lba4` JAX code generalised to any number of accumulators. An `ssms.rl.ModelConfig` with `decision_process="lba3"` and the `RescorlaWagnerRaceDrifts` learner then fits through `RLSSMConfig.from_ssms_model(..., decision_process_loglik_kind="analytical")`; `ssm-simulators` has no Rescorla–Wagner + LBA preset yet (see [Use the analytical DDM in an RLSSM](how_to/rlssm_analytical_ddm.ipynb)). RLSSM now starts each non-regression parameter at the config's `params_default` (for `ssm-simulators` presets, the simulator's defaults) instead of its prior's midpoint, unless you specify its prior or HSSM's shared defaults set its start (`a`, `t`, `v`, `p_outlier`). The midpoint start put `A` and `b` both at 0.5, where the LBA's `b > A` check fails; for the existing presets it moves `rl_alpha`, `scaler`, `theta` and the softmax `beta` to the `ssm-simulators` defaults. The PyTensor `lba2` and `lba3` likelihoods computed their normal CDF with a float32 `sqrt(2)` even under float64, an error of up to about 3e-7 in log p; they now agree with `logp_lba_jax` to 1e-10, which the `jax_loglik` parity test checks. New tests check the model's log-likelihood against a NumPy learner for 2, 3 and 4 choices, and parameter recovery for 3 choices.

16. **`plot_quantile_probability` with ellipses no longer fails on other legend entries or cuts off ellipses** (closes #1430, closes #1431). With `predictive_style="ellipse"` or `"both"`, the ellipse colours were read from every legend entry in the axes, so drawing into axes that already held, for example, the bands of `plot_predictive` (which `plt.gca()` returns right after a `plot_predictive` call in a script or marimo) failed with `AttributeError: 'FillBetweenPolyCollection' object has no attribute 'get_color'`; only lines are read now. The ellipses were also added without rescaling the view, which stayed fitted to the observed quantiles and cut off ellipses reaching beyond them; the view now includes them, and axis limits you set before the call are kept.

17. **The lapse mixture no longer drops the lapse mass on missing-RT and omission rows** (closes #1322). The lapse mixture evaluated the lapse RT density at the `-999.0` placeholder of every missing-RT and deadline row, so the default `Uniform(0, 20)` lapse contributed `-inf` (no lapse mass at all) and other lapse priors contributed a meaningless finite value, biasing `p_outlier` and the SSM parameters whenever such rows were present. The lapse term is now marginalised like the SSM term: observed rows keep the lapse density at `rt`, missing-RT rows (choice observed, no deadline) use `1 / n_choices`, and omission rows use the lapse survival probability at the deadline, `1 - CDF_lapse(deadline)`. Lapse priors without a PyMC `logcdf` now raise a clear error on deadline data. The missing `1 / n_choices` factor on observed rows is tracked separately in #1323. Refit any model with a lapse (`p_outlier`, 0.05 by default) whose data has missing-RT or deadline rows.

18. **Documentation: `compile_logp()` returns the log-posterior; `distribution_utils` API page fixed** (closes #1436). `HSSM.compile_logp()` compiles the model's log-prior plus log-likelihood, plus any Bambi `potentials` (the unnormalized log-posterior), as a function of natural-scale parameter values, not the log-likelihood alone; the tutorial, renamed "Compile a log-posterior function", and the method's docstring now say so. It also gives `pip install zeus-mcmc` for `zeus`: `hssm[notebook]` installs no `zeus`, since `notebook` is a dependency group, not an extra. The `distribution_utils` API page now lists `make_hssm_rv` in place of the nonexistent `make_ssm_rv`, and adds `make_distribution_for_supported_model`.

19. **Choice-only softmax models simulate, and their lapse likelihood is fixed** (#1416, closes #925, refs #1323; by @digicosmos86). `softmax_inv_temperature_2`, `_3` and the new `softmax_inv_temperature_4` now support `simulate_data`, `sample_prior_predictive` and `sample_posterior_predictive` through the `ssm-simulators` models of the same name (`ssm-simulators>=0.16.0`). Predictive draws contain the response only. On 0.3.0–0.5.0, choice-only `HSSM` models with `p_outlier` (on by default, 0.05) used `exp(1 / n_choices)` instead of `1 / n_choices` as the lapse likelihood, which overstated `beta * logit` (by about 17% for a 0.8/0.2 choice split); refit such models. `RLSSM` was not affected.

20. **Posterior predictive sampling works when `p_outlier` is the only trial-wise parameter** (#1416). With a `p_outlier` regression and every other parameter intercept-only, `sample_posterior_predictive` failed for every model (`cannot reshape array of size ... into shape (1, 5, 1)`); the other parameters are now broadcast to `p_outlier`'s shape before simulating. A regression on any other parameter avoided the error.

21. **Documentation: the choice-only tutorial simulates with `simulate_data` and checks predictions** (#1491, closes #1490). The tutorial now simulates its data with `hssm.simulate_data` instead of a hand-written simulator, explains the placeholder `rt` column (`-1.0`) that choice-only simulations return, and adds a prior and posterior predictive check of choice frequencies. It has been migrated to marimo (`docs/tutorials/choice_only_models.py`), and its outputs no longer show the old dummy-simulator warning.

22. **The `ddm` and `ddm_sdv` LAN bounds no longer reach outside the networks' training ranges** (closes #1440). A LAN is valid only inside the parameter range it was trained on; outside it, it returns a finite but wrong density. The `approx_differentiable` `ddm` config allowed `z` in `(0.0, 1.0)`, while `ddm.onnx` was trained on `[0.1, 0.9]`, and `ddm_sdv` let `t` and `sv` start at 0.0, while its network was trained from 0.001. The bounds are now `z` `(0.1, 0.9)` for `ddm`, and `t` `(0.001, 2.0)` and `sv` `(0.001, 2.5)` for `ddm_sdv`. With these likelihoods, the default `z` prior becomes `Uniform(0.1, 0.9)` and the default `sv` prior `Uniform(0.001, 2.5)`; parameter values outside the bounds hit the likelihood floor; `link_settings="log_logit"` maps `z` into `(0.1, 0.9)`; and RLSSM decision processes that HSSM builds from these model configs inherit the new bounds. `RLSSMConfig.from_ssms_model()` takes its bounds from the ssms preset instead, so this change does not affect it; ssms' `2AB_RW_DDM` already declares `z` `(0.1, 0.9)`. Fixing `sv=0.0` (or `t=0.0`) with the `ddm_sdv` LAN now raises a `ValueError`; for zero drift variability use `model="ddm"`. The analytical and blackbox likelihoods are unchanged. An audit of every other built-in LAN config found its bounds equal to the training range; `test_lan_bounds_match_training` now enforces this with no exceptions and no rounding of the lower edge. Refit any `ddm` LAN model whose `z` posterior had mass below 0.1 or above 0.9.

23. **Documentation: the site uses the shared HSSM design-system theme** (#1501, closes #1500). The docs now match the HSSM website: an indigo header, a navy dark mode, IBM Plex Sans and Mono (self-hosted, so pages no longer request Google Fonts), the design system's code colours in code blocks and notebook cells, and plots on a white card in dark mode. The theme is vendored from HSSMSpine's `docs-brand/` bundle; `mkdocs.yml` now starts from its shared base (`INHERIT: docs/overrides/.mkdocs-brand.yml`), which owns the palette, fonts, logo and stylesheets. The home page shows the on-dark HSSM logo in dark mode.

24. **`set_floatX("float32")` keeps JAX matrix multiplications at full float32 on GPUs** (closes #1463). JAX's default runs float32 matrix multiplications as TF32 (a 10-bit mantissa) on NVIDIA GPUs from Ampere on, so a LAN likelihood was computed below float32 precision: for `angle` with 10,000 trials, the log-likelihood at the initial point was off by about 1.3e-3 per trial, and 3 of 4 NumPyro fits failed to converge (R-hat 1.6–9.7). `set_floatX("float32")` now also sets `jax_default_matmul_precision` to `"highest"`, unless you have already chosen a precision (`JAX_DEFAULT_MATMUL_PRECISION` or `jax.config.update`). Full float32 costs speed: on one RTX A5000, a LAN log-likelihood and its gradient on 10,000 or more trials took about 1.3x as long as under TF32, and data-center GPUs (A100, H100) can lose more. Set `JAX_DEFAULT_MATMUL_PRECISION=tensorfloat32` before importing JAX to keep TF32. CPUs and older GPUs are not affected.

25. **`set_floatX` reaches every graph and PyMC's worker processes** (closes #1464). Three things kept a float32 model partly in float64, and a fourth broke the DDM's gradient once the graph really was float32. (1) Constants HSSM created at import upcast the `ddm`, `ddm_sdv`, `angle` and `lba2` graphs built after `set_floatX("float32")`: `LOGP_LB` and the DDM's π and τ terms were typed with the `floatX` of import time (float64 by default), and the LBA's √2 came from `np.sqrt`, which is always float64. They are Python floats now and take the graph's dtype. (2) The default lapse's log-density entered the graph as a float64 constant; it is now in `floatX`. (3) PyMC's chains under the `spawn` or `forkserver` start method (the default on Linux from Python 3.14, on Intel macOS and on Windows) run in fresh interpreters that imported PyTensor at float64 and turned JAX's x64 back on, so an RLSSM fit at float32 failed with `unexpected JAX type ... for argument to VJP function`. `set_floatX` now also writes `floatX` into `PYTENSOR_FLAGS`, keeping your other flags, and JAX's matmul precision into `JAX_DEFAULT_MATMUL_PRECISION`, so worker processes started afterwards use the same precision. Call it before the first multi-process fit of a session: a forkserver that is already running keeps the environment it started with. (4) In float32, the DDM's fast-time series (`ddm`, `ddm_sdv`) gave NaN gradients for `a` and `t` when a response time was within a few milliseconds above `t`: the density underflowed to the `LOGP_LB` floor, and dividing by its 1/√(2π t³) normalization overflowed. The normalization now goes into the exponent, as in the JAX likelihood; float64 values and gradients change by less than 1e-13. Under float64, the DDM's `log 4` term, which was `pt.log` of an integer and so always float32, is now float64. A regression on any predictor (`v ~ 1 + x` as well as a categorical one) still carries Bambi's float64 design matrix as a graph constant; the log density still comes out float32.

26. **`plot_quantile_probability` stays readable when conditions have similar accuracy** (closes #1488). The observed markers had seaborn's white edge, which cut each quantile line around its markers; where two conditions sit at nearly the same proportion (`LL` and `WW` in `cavanagh_theta`), the short step between them vanished under two touching markers and one line read as three. Markers are now drawn without an edge; `data_kwargs={"markeredgewidth": ...}` (or `mew`) still sets one. The condition labels on the top axis overlapped for the same conditions; a label that would overlap its left neighbour now sits one row higher.

27. **`plot_quantile_probability` shows five quantiles by default** (closes #1474). The default `q=5` was turned into `np.linspace(0, 1, 5)` without its ends, so the plot showed three quantiles (0.25, 0.5, 0.75). The default is now `(0.1, 0.3, 0.5, 0.7, 0.9)`, the quantiles conventionally shown in quantile-probability plots. An integer `q` keeps its meaning; pass `q=5` for the previous plot.

28. **Posterior predictive draws can be seeded** (closes #1473). `sample_posterior_predictive` takes `random_seed` (an `int` or a `numpy.random.Generator`) and passes it to bambi's `predict`; in safe mode each chunk of draws gets its own seed spawned from it. `plot_predictive` and `plot_quantile_probability` take `random_seed` too: it picks the posterior draws they use and, when they sample the posterior predictive themselves, the simulated responses, so a seeded plot is the same on every run. Without a seed nothing changes.

29. **A formula that uses a data column named like a model parameter now fails with a clear error** (closes #1471). For example, `cavanagh_theta`'s `theta` column in an angle-family model, which has a `theta` parameter: `a ~ 1 + theta` failed later with `Variable name a_theta already exists`, and with another regression in the model it built without any message. HSSM now raises a `ValueError` at construction that names the column and suggests renaming it.

30. **`sample_do` simulates the intercepts it is given** (closes #1470). With bambi's default `center_predictors=True`, the PyMC intercept of a regression with common predictors belongs to the centered design, while posteriors report it on the original scale, so `sample_do(params={"v_Intercept": b0, "v_x": b1})` simulated an intercept of `b0 - b1 * mean(x)`. `sample_do` now converts each fixed intercept to the centered design when all of that parameter's slopes are fixed too (and warns when they are not), so `params` means what the posterior reports. Behaviour change: simulations from such models change; refit any recovery study built on them. `sample_do` also gains `strict=True`, which raises when a free variable is not in `params` instead of drawing it from its prior, and a full docstring. The hierarchical-regression tutorial, whose stated intercept of 0.0 was simulated as about -0.4, is re-executed.

31. **Free random variables no longer depend on Python's string-hash seed** (#1493, closes #1492). bambi collects a family's auxiliary parameters in a set. So in a model with two or more free non-parent parameters without a formula (`a`, `z` and `t` in the default DDM, or the logits of `softmax_inv_temperature_3` and `_4`), the order of the free random variables, and with it the draws of `sample(random_seed=...)`, depended on the per-process string-hash seed (`PYTHONHASHSEED`). HSSM's families now keep the order of `list_params`, so a seeded fit of such a model from an earlier version cannot be reproduced draw for draw.

32. **Default intercept priors on bounded parameters are scaled to the bounds** (towards #1472). With `prior_settings="safe"` and an identity link, a regression intercept on a parameter with finite bounds got `Normal(mean(bounds), 0.25)`, truncated to the bounds; the SD is now a quarter of the bounds' width. For LAN models the bounds are the network's training range, so the old prior pulled typical values toward its middle: `angle_extended`'s `v_Intercept` prior was `Normal(0, 0.25)`, and a hierarchical fit recovered a group drift of 0.86 against a true 1.00. Behaviour change: default intercept priors are now `Normal(0, 3)` for `v` in `angle` (its bounds are (-6, 6), see item 45), `Normal(1.65, 0.675)` for `a`, `Normal(0.5, 0.2)` for `z`, `Normal(1.0005, 0.5)` for `t` and `Normal(0.6, 0.35)` for `theta`. The analytical `ddm` (HDDM-based priors), slopes and priors you set yourself are unchanged. The prior follows the bounds, so a parameter whose bounds are much wider than its plausible values, as can happen in a custom model, gets a nearly flat intercept prior: give it an explicit `prior`. A parameter with finite bounds and no regression already gets a `Uniform` over them by default.

33. **`sample(random_seed=...)` is reproducible across processes for models with group terms** (closes #1494). When it builds a model, HSSM jitters the default start of every vector parameter by up to `initval_jitter` (0.01), and it drew that jitter from NumPy's unseeded global generator, which `random_seed` does not control. A model with a group term, such as `v ~ 1 + x + (1|subject)`, therefore started from a different point, and gave a different posterior, in every new process. The jitter now comes from a generator with a fixed seed, so `model.initvals` is the same in every process; `initval_jitter` keeps its meaning, and `sample(initvals=...)` still overrides the start. With #1493 (item 31), seeded fits of such models now reproduce across processes once PyTensor's cache of compiled code is filled. The first fit of a new model can still differ from later ones, with or without group terms (seen with the analytical DDM on the PyMC sampler): PyTensor's numba backend compiles with fast-math, and newly compiled code rounds differently from the cached code that later fits load. Set `PYTENSOR_FLAGS=numba__fastmath=False` when fits must match exactly.

34. **Models registered in ssm-simulators work by name** (closes #1467). `hssm.simulate_data` and `HSSM(model=...)` looked models up in `ssms.config.model_config`, a snapshot taken when `ssms` is imported, so a model registered with `ssms.config.register_model_config` was rejected by `simulate_data` and got none of its configuration in `HSSM`. Both now resolve the name through the ssm-simulators model registry. For a model HSSM does not ship but ssm-simulators knows, `HSSM` takes `list_params`, `bounds` (from its `param_bounds`, the training range of a LAN trained on it), `choices` and `ndt_edge_shift` (declared where the simulator's response times start below `t`, as for `full_ddm_rv`) from the ssm-simulators config unless `model_config` sets them (or, for `choices`, the `choices` argument). This includes ssm-simulators built-ins that HSSM does not ship, which previously took only `choices` from there. A bound that ssm-simulators gives as another parameter's name (`full_ddm_rv` bounds `st` by `t`) has no HSSM form, so that parameter gets no bound from ssm-simulators. With `loglik_kind="approx_differentiable"`, a `loglik` given as an ONNX path or file name now defaults `backend` to `"jax"`, as the docstring stated, instead of raising. A registered model with its own network is then `hssm.HSSM(data, model="name", loglik="net.onnx", loglik_kind="approx_differentiable")`. Lapse responses in predictive samples of a registered model are drawn from its own choices; ssm-simulators up to 0.16.0 reports `[0, 1, 2]` for it. The "not supported" warning ssm-simulators logs for such a model when HSSM builds its simulator is fixed in ssm-simulators (lnccbrown/ssm-simulators#427).

35. **Faceted plots no longer draw the figure title over the facet titles** (closes #1513). With `col`, `row` or `col_wrap`, `plot_predictive` and `plot_model_cartoon` placed the figure title at a fixed fraction of the figure height, so at the default facet size (one row of facets, 3 inches high) "Posterior Predictive Distribution" was drawn over the facet titles; `plot_quantile_probability` did the same at some facet heights. The title now sits above the facet titles at any figure height, and a tall grid no longer leaves a tenth of its height empty for it. A faceted figure with a title is laid out once more with `tight_layout` after its legend is added, so its margins change slightly; `title=None` is unaffected.

36. **Documentation: tutorials pass `simulate_data` only the parameters of the simulated model** (#1511, refs lnccbrown/ssm-simulators#424). The scenic-route tutorial (twice) and the archived *PyMC to HSSM* notebook called `hssm.simulate_data(model="ddm", ...)` with a `theta` dictionary that also held entries the DDM does not have: `theta`, and in the tutorial the known regression coefficients `v_x`, `v_y` and `v_Intercept`, which later cells use as reference values. Until now, ssm-simulators dropped such keys without a message; its next release raises a `ValueError` for them. The calls now pass `v`, `a`, `z` and `t` only. The simulated data, and with them the published outputs, are unchanged.

37. **Each lapse row in a predictive sample gets its own lapse draw** (closes #1507). The lapse simulation handed out its draws by row position instead of in order, so several lapse rows of one simulated dataset held the same response time and response. `sample_prior_predictive` and `sample_do` simulate one dataset per call, and there about a third of the lapse rows repeated another lapse row: over 30 prior predictive draws of 400 trials, 556 lapse rows held 365 distinct lapse response times. `sample_posterior_predictive` simulates its draws in batches, which repeated lapse draws only when a batch held fewer than about `1 / p_outlier` draws (20 at the default 0.05), and then between draws rather than within one. A batch did draw as many times too many lapse values as it had draws, so the lapses of a batch of 200 draws of 1,000 trials now take 0.06 s instead of 11 s. Which rows lapse and the distribution of a single lapse draw were already correct; fitting and choice-only models are not affected. Seeded predictive samples change on their lapse rows, about a fraction `p_outlier` of all rows: the same rows lapse, but with other lapse response times and responses. All other rows are unchanged, also in later predictive calls that are given the same `numpy.random.Generator`.

38. **`log_likelihood` reads chains and draws by position, not by coordinate label** (closes #1447). `HSSM.log_likelihood` and `RLSSM.log_likelihood` used the `chain` and `draw` coordinate values as array indices. A posterior with burn-in dropped or thinned (`dt.isel(draw=slice(500, None))`) raised `IndexError`, and duplicate labels, as in two runs concatenated along `chain`, raised nothing and left the affected draws at a log-likelihood of `0.0`. The output keeps the posterior's coordinates, and traces labelled `0..n-1` give identical values. Recompute any log-likelihood, and any LOO derived from it, obtained from a posterior with duplicate labels.

39. **`missing_data` finds the missing rows wherever the `rt` column sits** (closes #1449). `_rearrange_data` looked for `-999.0` in the first column of the DataFrame instead of in `rt`, so with another column first (`hssm.load_data("cavanagh_theta")` starts with `participant_id`) the missing rows stayed in place and `assemble_callables`, which scores the first `n_missing` rows with the missing-data network, scored the wrong rows without any warning (log-density -576.1 instead of -78.1 on a 40-trial example). Refit any model with `missing_data=True`, with or without `deadline`, whose `rt` was not the first column of `data`. A row whose nullable `rt` is `pd.NA` also stays in the data instead of being dropped, so building the model raises an error about the incomplete row.

40. **Fixed-vector parameters stay with their rows when HSSM moves missing rows** (closes #1451). With `missing_data=True` (with or without `deadline`), HSSM moves the rows with `rt == -999.0` to the top of the data, because the missing-data network scores the first rows. A parameter fixed to a vector (`v=np.array(...)`, one value per row) kept the user's row order, so rows at or above the last missing row got another row's value; on an 8-row example the log-likelihood was off by 6.9. The vectors are now reordered with the rows. Models whose rows HSSM did not move are not affected; refit any other model with a fixed-vector parameter.

41. **The legacy RLDM likelihood gives its angle network `-1`/`1` choices** (closes #1399). `hssm.likelihoods.rldm_optimized.make_rldm_logp_func` (and `make_rldm_logp_op`) passed the response column to the angle LAN unchanged, so data coded 0/1 reached the network with choice `0`, outside the `-1`/`1` choices that `angle_config` declares, and lower-boundary trials got a wrong log-likelihood (-6879.15 instead of -6618.57 summed over the test fixture, at the unit tests' parameters). The response now maps to choice `-1`/`1` (the positive response is the upper boundary) for the network, as it already did for the Q-value index (#1419), so 0/1 and `-1`/`1` data give the same likelihood; `-1`/`1` data were not affected since #1419. The docstring now states the `[rt, response]` column order, and the test values pinned from 0/1 choices, in this module's tests and in the RL likelihood-builder tests, are re-derived. A response other than `-1`, `0` or `1`, NaN included, gives a NaN log-likelihood, and data that do not have exactly the two columns `[rt, response]` raise a `ValueError`. Nothing in `hssm` calls this module; recompute any likelihood you evaluated with it on 0/1 data, and refit any model you fitted with it on such data.

42. **`log_likelihood` refuses Bambi `constrained(...)`, `truncated(...)` and `censored(...)` responses** (closes #1452). Bambi stores these responses as several columns: the observed values, then the bounds or the censoring status. `hssm.utils.log_likelihood` read the extra columns as observations and raised a shape `ValueError`; for a constrained response with `y` passed, every draw returned the first draw's log-likelihood. HSSM models do not build these responses, so the function now raises `NotImplementedError` for them and no longer carries a copy of Bambi's handling. Bambi's own `compute_log_likelihood` has the same defect (bambinos/bambi#1101). The function also reads the response through `Model.response_term` where Bambi has it, which avoids the deprecation warning of Bambi 0.21.

43. **Predictive draws use the values of parameters fixed to a vector** (closes #1453). A parameter fixed to a vector (`v=np.array(...)`, one value per row) reaches Bambi as the placeholder `0.0`, and only the likelihood that `HSSM` builds (unless `loglik` is a `pm.Distribution` class) replaced it with the vector, so `sample_posterior_predictive`, `sample_prior_predictive` and `sample_do` simulated every row with `0.0` for that parameter, without a warning. In the example of #1453, the correlation between `v` and the simulated mean response was near zero (+0.05 in one run, against +0.97 with this fix). For `HSSM` models whose `rv` is a model name or a simulator function, the simulator now receives the vector and simulates row *i* of `model.data` with value *i*. A custom `rv` given as a `RandomVariable` still receives `0.0`, and building the model logs a warning. With such a parameter, `sample_posterior_predictive(data=...)` and `predict(data=...)` with `kind="response"` raise a `ValueError` unless the rows of `data` are those of `model.data`, in the same order, since the vector has no values for other rows: `data` must share at least one of the columns the model reads (response, formula variables, extra fields), and those it shares must hold the same values; the error names the first column that differs. Other columns, the index and the dtypes are ignored. `HSSM` models whose `loglik` is a `pm.Distribution` class used `0.0` in the likelihood as well as in the simulator; they now raise `NotImplementedError` for a parameter fixed to a vector (for `aDDM` and `RLSSM`, see item 53). The likelihood and the posterior of other `HSSM` models were not affected; redo any posterior or prior predictive check of an `HSSM` model with a fixed-vector parameter, and refit any `HSSM` model with a `pm.Distribution` class as `loglik` that had one.

44. **Prior predictive sampling works for `gamma_drift` and `gamma_drift_angle`, whose `shape` parameter is now `k`** (closes #1456). PyMC reads a keyword named `shape` as the shape of the response, so these models built their response as a single trial: `sample_prior_predictive` failed with "cannot broadcast a non-scalar to a scalar array" under the default lapse, and returned wrongly shaped draws with `p_outlier=None`. Fitting and posterior predictive sampling were not affected. The parameter is now `k`, the usual symbol for the shape of a gamma distribution, here and in `ssm-simulators` from 0.17.0; that release also rejects `theta` keys that are not model parameters, for example in `hssm.simulate_data`. `make_distribution` now rejects a parameter whose name PyMC reads as a distribution keyword (`shape`, `size`, `name`, `observed`, `dims` and the rest of `PYMC_RESERVED_NAMES`) and asks for it to be renamed; only these names are guarded, since HSSM still passes parameters to PyMC by keyword. A keyword argument to `HSSM(...)` that is neither a model parameter nor a `bambi.Model` argument now raises a `TypeError` that lists the model's parameters.

45. **`angle` is now the wider-range angle network** (closes #1529). `model="angle"` loads `angle_extended.onnx`, the network trained on `v` in (-6, 6) that 0.5.0 offered as `angle_extended`, instead of the 2023 network `angle.onnx`. In an RLSSM recovery check at about 3,000 trials the 2023 network put `a` and `theta` 1.2 and 1.6 posterior standard deviations too high; the wider-range network covered both. Behaviour change: fits with `model="angle"` change, and the bounds of `v` are (-6, 6), so its default prior is `Uniform(-6, 6)`, or `Normal(0, 3)` for a regression intercept. The RLSSM presets `2AB_RW_Angle` and `2AB_RW_DualAlpha_Angle` and the default network of `hssm.likelihoods.rldm_optimized` follow. `model="angle_extended"`, also as an RLSSM `decision_process`, still works: it builds `angle` and raises a `FutureWarning`, and the name is no longer in `hssm.list_models()`. No file on the Hugging Face Hub changed, so earlier HSSM versions keep their network. To reproduce an earlier `angle` fit: `hssm.HSSM(model="angle", loglik="angle.onnx", model_config={"bounds": {"v": (-3.0, 3.0)}})`.

46. **`full_ddm_lan`: the full DDM with a likelihood approximation network** (#1435, plan in #1434, towards #353; by @EItanm1999). `model="full_ddm_lan"` fits the seven-parameter DDM (`v`, `a`, `z`, `t`, `sz`, `sv`, `st`) with the network `full_ddm_lan.onnx` in place of the blackbox likelihood of `full_ddm`, so it samples with NUTS. `full_ddm` is unchanged. The two models read two parameters differently: in `full_ddm_lan`, `sz` and `st` are half-widths (`z ± sz`, `t ± st`); in `full_ddm`, as in HDDM, they are full widths. A `full_ddm` value of `sz` or `st` is therefore twice the `full_ddm_lan` value; `sv` is a standard deviation in both. The bounds are the network's training box, so `t` starts at 0.25 s and `sv` at 0.3. `sz` is not recovered from a design with a single condition: fix it or treat it as a nuisance parameter. The network was trained on data without lapses. Its [model card](https://huggingface.co/franklab/HSSM/tree/main/lan/full_ddm_lan) reports the recovery results and the caveats, among them intervals that are too narrow above a few thousand trials per estimated quantity.

47. **`ddm_st`: the DDM with uniform trial-to-trial variability in non-decision time** (#1346, plan in #1394; by @EItanm1999). `model="ddm_st"` fits `v`, `a`, `z`, `t` and `st` with the network `ddm_st.onnx`. Each trial's non-decision time is drawn from `Uniform(t - st, t + st)`, so `st` is the half-width: half of the `st` of `full_ddm` and of HDDM, which is the full width. The bounds are the network's training box, narrower than those of `ddm`: `t` starts at 0.25 s, `z` lies in (0.3, 0.7) and `st` reaches 0.35. The network was trained on data without lapses; its [model card](https://huggingface.co/franklab/HSSM/tree/main/lan/ddm_st) reports the recovery results and the caveats.

48. **`circular_diffusion`: response times with a continuously reported direction** (#1518; likelihood in #1516, response domains in #1266). `hssm.HSSM(data, model="circular_diffusion", p_outlier=None)` fits the fixed-boundary circular diffusion model ([Smith, 2016](https://doi.org/10.1037/rev0000023)). Evidence starts at the centre of a disk of radius `a` and drifts with `(v_x, v_y)`; the point where it first reaches the circle gives the reported angle, and the time taken plus `t` gives the response time. The `response` column holds that angle in radians on [−π, π), not a choice code. The likelihood is analytical and differentiable, so the model samples with NUTS and needs no likelihood network. `hssm.simulate_data("circular_diffusion", ...)` and prior and posterior predictive sampling work by name. Lapses are not available for a circular response: pass `p_outlier=None`, the default raises a `ValueError`. `plot_quantile_probability` and `plot_model_cartoon` need categorical choices and raise for this model. The simulator is part of ssm-simulators 0.17.0.

49. **`plot_predictive` shows response time and direction for circular responses** (#1521). For a model with a response time and one circular response, `model.plot_predictive()` returns two axes drawn from the same predictive datasets: a histogram of the response times and a polar histogram of the observed and simulated angles. The polar panel spans the full turn; its radius is the percentage of trials per angular bin, computed within each simulated dataset and shown with a pointwise uncertainty band. `outcome="rt"` or `outcome="response"` draws one panel. HSSM picks the plot from the model's response domain, not from its name, so a custom model with a circular response gets the same panels. The polar panel is a histogram without facets; for a KDE or for `row`, `col` and `groups`, use `outcome="rt"`. Plots of models with categorical responses are unchanged.

50. **Documentation: a circular diffusion walkthrough** (#1522). *Learn → Model walkthroughs → Circular diffusion* simulates 250 trials with a response time and a reported direction, fits both drift components, the radius and the non-decision time with NUTS, and reads the two-panel posterior predictive check, including what two marginal panels cannot show. The model reference links to it.

51. **Choice-probability networks (CPNs) receive the observed choice as their last input** (closes #1324). Missing-RT rows (`rt == -999.0`, no deadline) are now scored by the CPN on `[θ…, extra_fields…, choice] -> log P(choice | θ)`, the same layout the omission network already uses with the deadline (`[θ…, deadline]`), so both networks have input width `n_params + 1`. HSSM passes each missing row's `response` exactly as coded in `choices`, and missing rows whose response is not a valid choice now raise a clear `ValueError`. The lapse term on these rows is the `1 / n_choices` of item 17. The test fixture `tests/fixtures/ddm_cpn.onnx` was regenerated from the DDM LAN fixture with the choice as its last input column; its provenance (source LAN, derivation settings, training summary) is recorded in `tests/fixtures/ddm_cpn.provenance.json`.

52. **A custom RLSSM's `choices` follow its decision process** (closes #1461). `register_rlssm_model` defaulted `choices` to `[0, 1]` whatever the decision process, and the response column reaches the decision process unchanged, so 0/1 data on a decision process coded `-1`/`1` (`angle`, or the `ddm` LAN) scored every lower-boundary trial at choice `0`, outside the network's training range, without a warning. On simulated two-armed-bandit data (2,000 trials), 0/1 coding missed the generating `a`, `z`, `t` (and `theta`) in all four fits, by up to 0.34 in `z`, and when most responses were at the lower boundary the angle fit lost the learning signal (`scaler` 0.18 against 3.0); the same data coded `-1`/`1` recovered every parameter. `choices` now defaults to the choices the decision process's model config declares (`[-1, 1]` for `ddm` and `angle`, `[0, 1, 2]` for `lba3`; a custom SSM declares its coding with the new `choices` argument of `register_ssm` and keeps `[0, 1]` without it), so 0/1 data on `ddm` or `angle` raise `Invalid responses found in your dataset: [0]` (the message now also names the model's choices, here and in `hssm.HSSM`), and `choices` that differ from the ones a decision process declares raise when the config is built, whether given at registration or per call. HSSM's choice-only decision processes `inv_temp_softmax_3` and `inv_temp_softmax_4` now declare `0, ..., n - 1` too, so a custom model on them no longer defaults to two choices. Behaviour change: recode such responses to `-1`/`1`, including for the analytical DDM, which read 0/1 correctly; the built-in Rescorla–Wagner learner maps `response > 0` to arm 1 (#1419), and a custom learner that indexes Q-values by the response needs the same mapping. Refit any custom RLSSM on a LAN decision process registered without `choices` or with `choices=[0, 1]`. A model saved with 0/1 responses is rebuilt on load and raises as well; read its posterior with `RLSSM.load_model_traces(path)`. Presets from `ssm-simulators` (`2AB_RW_DDM`, `2AB_RW_Angle`) carry `(-1, 1)` and were not affected.

53. **`aDDM` and `RLSSM` use the values of parameters fixed to a vector** (closes #1531). Both classes build their distribution themselves and did not pass on a parameter fixed to a vector (`eta=np.array(...)`, one value per row), so the likelihood and the simulator used Bambi's placeholder `0.0` for it on every row, without a warning: `hssm.aDDM(data, eta=0.4)` was fitted with `eta = 0.4`, `hssm.aDDM(data, eta=np.full(n, 0.4))` with `eta = 0.0`. They now pass the vectors on, as `HSSM` does: the likelihood scores row *i* with value *i*, and so do the predictive draws of an `aDDM` (an `RLSSM` has no simulator). The vector follows the rows of the data as given; for an `RLSSM`, whose learning process runs over each participant's trials in row order, that is one value per trial of each participant. The rule of item 43 for `sample_posterior_predictive(data=...)` and `predict(data=...)` applies. Refit any `aDDM` or `RLSSM` model that had a parameter fixed to a vector.

54. **`ddm_normal_st`: the DDM with Normal trial-to-trial variability in non-decision time** (#1345; by @EItanm1999). `model="ddm_normal_st"` fits `v`, `a`, `z`, `t` and `st` with the network `ddm_normal_st.onnx`. Each trial's non-decision time is drawn from `Normal(t, st)`, so `st` is a standard deviation. It is not interchangeable with the `st` of `ddm_st` (item 47), a half-width whose standard deviation is `st / sqrt(3)`. The Normal kernel has no lower edge, so HSSM floors the likelihood at `t - 3 * st`. The bounds are the network's training box, the same as for `ddm_st`. The network was trained on data without lapses; its [model card](https://huggingface.co/franklab/HSSM/tree/main/lan/ddm_normal_st) reports the recovery results and the caveats, among them an `st` posterior that sits about 15% low for a true `st` between 0.05 and 0.11.

55. **Regime-Switching Sequential Sampling Models (`RSSSM`, experimental)** (#957): a new top-level class for fitting SSMs whose parameters switch across hidden regimes that evolve as a Markov chain. The discrete regimes are marginalised out by the forward algorithm (one batched `pytensor.scan`, contributed as a scalar `pm.Potential`), leaving only continuous parameters for NUTS. Features: any HSSM model with response times and categorical choices as the emission (analytical and LAN backends), `K >= 2` regimes generic in the number of participants (unbalanced panels supported), label-switching handled by an `ordered`-transform anchor (`AutoOrdering` / `OrderByParam` / `NoOrdering`), a three-mode per-parameter rule (shared / fixed-per-regime / inferred-per-regime), full and no pooling across participants, an estimable initial-state distribution, and per-regime `p_outlier` lapse mixtures. Post-hoc helpers `infer_regimes` (Forward-Filter Backward-Sample), `compute_log_likelihood` (per-trial logp for `arviz.loo`), and `plot_regime_recovery`. The class is experimental: its interface may change in a later release without a deprecation period.

56. **Bambi is capped below 0.22.** HSSM now requires `bambi>=0.19.0,<0.22`; the requirement had no upper limit. Bambi's development branch restructures internals that HSSM uses, and HSSM does not import on it, so a Bambi release from that branch would have broken new HSSM installs. The cap will be raised once HSSM supports it.

57. **`plot_model_cartoon` simulates its predicted RT histograms at the simulator's default time step** (closes #1413; by @AxelNoun). The histograms were simulated at `delta_t_model=0.01`, ten times coarser than the step the posterior predictive uses. A coarse step misses boundary crossings between grid points, so the plotted response times were too slow (about 7% on the mean upper-boundary RT in the gallery's default call). `delta_t_model` now applies only to the drawn geometry and the example trajectories. Plotted values change for a given `random_state`, and the renderer takes about a third longer.

58. **`racing_diffusion_3` simulates from its parameters in the right order** (closes #1370; by @AxelNoun). The model declared its parameters as `A, b, v0, v1, v2, t`, while ssm-simulators reads them as `v0, v1, v2, A, b, t`. Fits were unaffected, but every prior and posterior predictive draw was simulated from permuted parameters, without an error. `list_params` and the signature of `logp_rdm3` now follow the simulator's order. A new test compares the parameter order and the choices of every model that has a simulator with the ssm-simulators registry.

59. **`choices` accepts an integer** (closes #932; by @krishnbera). `HSSM(choices=n)` was documented, but an integer raised `TypeError` for custom models. It now expands to `(-1, 1)` for 2 and to `(0, …, n - 1)` for more; a value below 2 raises `ValueError`. For custom models, `choices` set in `model_config` now takes precedence over the argument and over the ssm-simulators fallback, as the log message already said.

60. **`plot_quantile_probability` accepts `marker=` and, with `groups=`, plots each group's own data** (closes #1401 and #1402; by @fmuia). `marker="o"` raised `KeyError`, because the value was looked up as a data column. With `groups=`, every per-group figure showed all groups.

61. **Initial values set on bounded priors are kept** (closes #959; by @fmuia). An `initval` on a prior with bounds, or on a parent parameter without a regression (e.g. `v`), was replaced by HSSM's default start. It now takes effect, so a value outside the support gives a `NaN` start. A regression prior dict without an `Intercept` key no longer raises `KeyError: 'Intercept'` when the model is built.

62. **A custom JAX likelihood that returns the wrong shape fails with a clear error** (closes #1092; by @fmuia). A wrapped JAX function that did not return one value per trial, for example because it summed over trials, gave garbage values on PyTensor's default backend and a bare `AssertionError` on the JAX backend. The shape is now checked where the function is wrapped, and the error says what was returned and what is expected.

63. **The row-order error of `RLSSM` suggests a stable sort** (closes #1410; by @AxelNoun). The message suggested `data.sort_values('participant_id')`. pandas' default sort is not stable, so this grouped the rows by participant but could scramble each participant's trial order, which the learning process reads from row order; the result passed validation. The message now suggests sorting by participant and trial column with `kind='stable'`.

64. **Documentation: fixing `ddm_st` and `ddm_normal_st` fits that won't converge** (closes #1496; by @EItanm1999). A how-to under "Sampling and diagnostics" walks through five symptoms on simulated data: responses faster than `t`, negative simulated response times, group means pulled to the middle of the bounds by the default group prior, a lapse term the data do not have, and the different meaning of `st` in the two models.

65. **Documentation: `beta` and the logits of the softmax models are identified only as products** (#1459; by @kalyani137). The models reference explains why `softmax_inv_temperature_<n>` cannot separate `beta` from its logits in a plain choice-only fit and recommends fixing `beta` there; the model descriptions say so too.

66. **Documentation: the PyMC tutorial shows how to add a hierarchy** (#370; by @kiante-fernandez). A short section builds a hierarchical model directly on HSSM's `DDM` random variable in PyMC.

67. **Models with an analytical likelihood written in JAX sample with NumPyro by default.** `circular_diffusion`, `lba4` and `racing_diffusion_3` have analytical likelihoods implemented in JAX. `sample()` chose PyMC's NUTS for them, which runs the likelihood in forked worker processes, where JAX can deadlock: on macOS a default `model.sample()` never returned for these three models. HSSM now picks NumPyro whenever the likelihood runs in JAX, as it already did for network likelihoods, and the warning about parallel sampling with `sampler="pymc"` covers these models too. For `lba4` and `racing_diffusion_3` this changes the default sampler; pass `sampler="pymc", cores=1` to keep PyMC's NUTS.

68. **`find_MAP` starts from the model's initial values** (#1102; found by @fmuia in #1218). `find_MAP()` let PyMC choose its own starting point (`a = 2`, `t = 2` for a DDM) and ignored `model.initvals`, the point sampling starts from. On some data the gradient at that point is not finite although the log-probability is; the optimizer then stops at once, and `find_MAP()` returned the starting point as the estimate. This happens for a plain DDM on the `cavanagh_theta` data. It now starts from `model.initvals` unless you pass a starting point (`initvals`, or `start` on PyMC before 6.4), and warns when the optimizer returns its starting point.

69. **`plot_quantile_probability` keeps top-level keyword arguments when `data_kwargs` or `predictive_samples_kwargs` is given** (closes #1406; by @jay23606). Passing either dict made the plot it styles ignore every top-level keyword: `linewidth=3` no longer reached the observed lines once `data_kwargs={"linestyle": "--"}` was added. Top-level keywords now go to both plots, as the docstring says, and a dict overrides them for its own plot. Behaviour change: a keyword that only one of the two plots accepts, such as `s` (predictive points) or `markeredgewidth` (observed lines), now raises when it is passed at the top level together with the other plot's dict, as it already did without a dict; pass it in the matching dict.

#### Breaking changes that require migration:

1. **Choice-only models accept only the uniform lapse** (#1416). The lapse of a choice-only model, `RLSSM` included, is `1 / n_choices`; any other number, dict or `bmb.Prior` passed as `lapse` now raises `ValueError`. On 0.5.0, `RLSSM` accepted a scalar lapse in (0, 1], which does not sum to one over choices unless it equals `1 / n_choices`. Omit `lapse`.

2. **The `ddm_sdv` LAN no longer accepts `sv=0.0` or `t=0.0`** (#1440). Its bounds now start at 0.001, where its network's training range starts, so fixing either parameter at 0.0 raises `ValueError`. For zero drift variability, use `model="ddm"`. Likewise, a fixed `z` outside `[0.1, 0.9]` now raises with the `ddm` LAN.

3. **`gamma_drift` and `gamma_drift_angle`: the parameter `shape` is now `k`** (#1456). Write `k=` (or `"name": "k"` in `include`, or the key `k` in the `theta` of `hssm.simulate_data`) where 0.5.0 code wrote `shape`.

4. **`angle` fits change, and `angle_extended` is a deprecated name** (#1529). `model="angle"` now uses the wider-range network with `v` in (-6, 6). Write `model="angle"` where 0.5.0 code wrote `model="angle_extended"`. To keep the 2023 network, pass `loglik="angle.onnx"` and `model_config={"bounds": {"v": (-3.0, 3.0)}}`.

5. **CPN input contract is `[θ…, choice]`** (#1324). Previously a CPN was called with the
   parameters only (input width `n_params`) and had to encode, by a convention invisible to
   HSSM, *which* choice's probability it returned. A network trained to that convention is now
   rejected when the model is built, with a message pointing to
   [#1324](https://github.com/lnccbrown/HSSM/issues/1324):

   ```text
   CPN artifacts take the observed choice as their last input since HSSM 0.6.0
   (input width n_params + 1 = 5); this network has input width 4.
   ```

   The new contract works for any choice coding and any number of choices, and removes the
   hidden category: the network returns the probability of the choice it is handed. To migrate,
   retrain the CPN on a corpus whose last input column is the choice (the `[θ…, choice]` rows,
   labelled with `P(choice | θ)`); LANfactory's trainers export the matching single-trial ONNX,
   and its `derive-aux` command (LANfactory 0.10.0 and later) derives such a corpus from a trained
   LAN. The `hssm.HSSM(...)` API always passes
   the choice; when assembling likelihoods yourself with
   `hssm.distribution_utils.assemble_callables(..., params_only=True)`, a params-only callable is
   still accepted and is then invoked as `f(None, *params)`. No CPN artifact was ever published on
   the `franklab/HSSM` Hub repository, so only user-trained networks are affected.

6. **`racing_diffusion_3`: the parameter order is `v0, v1, v2, A, b, t`** (#1370). Nothing changes for parameters passed by name. Code that relies on the position of a parameter, by indexing `list_params` or by calling `logp_rdm3` with positional arguments, must use the new order. Fits need no refit; rerun prior and posterior predictive draws made with an earlier version (item 58).

#### Dependency changes:

1. **`ssm-simulators` floor raised to `>=0.17.1`**. 0.16.0 brought the `softmax_inv_temperature_{2,3,4}` simulators (lnccbrown/ssm-simulators#421), which replace HSSM's own adapter (#1416); 0.17.0 calls the gamma shape of `gamma_drift` and `gamma_drift_angle` `k` (#1456), gives `angle` the `v` range (-6, 6) of its network (#1529), and adds the `circular_diffusion` simulator (#1518); 0.17.1 seeds the LBA simulators from `random_state` (lnccbrown/ssm-simulators#457), so `hssm.simulate_data(..., random_state=...)` and `ssms.rl.Simulator` return the same data on every call for the LBA models (`lba2`, `lba3`, `lba4`, `lba_angle_3` and their variants). On 0.17.0 and earlier these models ignored the seed and followed `np.random.seed`; their seeded output now has different values.

2. **`pymc>=6.3.0` is declared** (#1389). HSSM imports PyMC directly but only received it through Bambi, which accepts 6.0. PyMC 6.3.0 passes the JAX samplers' options through `nuts={...}`, which replaces the patch HSSM applied to `pymc.sampling.jax` on 6.0 to 6.2.

3. **Sampler options go into `nuts={...}`**. From PyMC 6.4.0, `model.sample(sampler="numpyro", chain_method="vectorized")` raises `TypeError: Unexpected keyword arguments for numpyro`; write `nuts={"chain_method": "vectorized"}`, which HSSM forwards on PyMC 6.3 as well. The plotting tutorial is updated.

4. **Bambi is capped below 0.22** (item 56).

### 0.5.0

This version includes the following changes:

1. **`plot_model_cartoon` displays posterior uncertainty as graded bands by default** (#1124), adopting the same `uncertainty="band" | "samples" | "both" | None` vocabulary as `plot_predictive` (#1122): pointwise quantile bands on the RT histograms, fan-chart ribbons on the decision bounds, a graded drift-quantile fan, graded non-decision-time spans (replacing the per-draw vertical-line smear), and a starting-point whisker. `uncertainty=None` reproduces the previous mean-only look; the default call now runs per-draw simulations (seconds). New parameters: `hdi`, `alpha_mean`, `alpha_uncertainty`, `hist_height`, `legend`; `plot_predictive_mean`/`plot_predictive_samples` are deprecated with a `FutureWarning`. The previously documented-but-ignored `bins`, `step`, `colors`, `linestyles`, and `linewidths` parameters now work. With uncertainty display on, the drawn mean is the pointwise predictive mean across draws (it cannot exit its own bands) rather than the plug-in simulation at the posterior-mean parameters. The figure uses a three-way color encoding — model geometry stays neutral black (`color_model`), predictions and data use the predictive palette. Note for regression/hierarchical models: the drawn geometry of each posterior draw derives from that draw's trial-mean parameter vector (see the correctness entry below). See the new "Model cartoon plot gallery" tutorial.

2. **`plot_model_cartoon` correctness follow-up** (#1125). Each posterior draw's geometry now derives from **one coherent θ vector** — the across-trials mean by default, or one trial via the new `obs=` parameter (which then conditions every simulated layer on that trial; the observed histogram stays pooled, with a warning). New `random_state=` (int or `np.random.Generator`) makes the whole figure reproducible: which posterior draws are displayed (previously chosen by the unseeded global RNG before any seed applied), every simulator seed, and the trajectories — facets consume successive segments of one stream. Geometry and trajectory simulations now receive a `max_t` horizon derived from the x-limits instead of the simulator's 20 s default (previously ~75% of every boundary polyline lay outside the axes); the noisy RT simulations deliberately keep the long horizon so defective densities are not silently re-normalized by censoring. Trajectories are noisy realizations of the reduced reference θ, so their crossing markers land on the drawn boundary by construction. `n_trajectories`, `xlims`, and `ylims` are promoted to documented parameters (None keeps each renderer's defaults). Bug fix: the >2-choice renderer simulated each draw's RT histogram with `n_samples=1` (silently ignoring `n_reps`) and one seed shared across draws, so its uncertainty bands summarized degenerate, noise-correlated histograms. Deliberate value changes for a fixed `random_state`: a new seeding protocol, trial-mean instead of trial-0 geometry for regression models (intercept-only models unaffected), and reference-θ trajectories. Documented caveat: geometry is nonlinear in θ, so the trial-mean curve is not the mean of per-trial curves and need not sit mid-band — the reduction is a display convention.

3. **`plot_model_cartoon` accepts `hist_height="auto"`** (#1127): fits the tallest RT-histogram curve to 90% of the vertical headroom between the histogram baseline (ribbon-aware — expanding bounds are cleared too) and the upper y-limit, so histograms can never overrun the axes; resolves per facet. Its mirror image, `ylims="auto"`, keeps the raw density scale and grows the frame around the content instead (never below the default limits; the two spellings are mutually exclusive). The defaults remain unchanged. The >2-choice renderer now also draws per-choice drift-uncertainty cones in band mode (graded fills in each accumulator's color; previously slope uncertainty appeared only as per-draw spaghetti in the samples display).

4. **Safe priors now zero-center matching group-specific effects** (#1224). HSSM matches each Formulae group expression to an exact common-term counterpart and assigns the generated group deviation `mu=0`. This removes disconnected group-mean variables under non-centering and the redundant common/group location under centering. Explicit priors are not rewritten, including Bambi's `common` and `group_specific` wildcards; parameterization diagnostics now describe the graph Bambi actually builds. Item 12 below adds compatibility validation and defines population-location ownership for unmatched group-only effects.

5. **`hssm.Link` now constructs Bambi built-in and custom links** (#1231). Standard links delegate correctly to Bambi, while HSSM's bounded `gen_logit` behavior remains unchanged.

6. **Safe common-intercept priors now recognize every identity-link spelling consistently** (#1232). An omitted link, `"identity"`, `bambi.Link("identity")`, and `hssm.Link("identity")` all retain response-scale priors, including HDDM-derived priors; transformed links use a coefficient-scale `Normal(mu=0, sigma=0.25)`. Item 12 below extends semantic identity handling to generated unmatched group-only intercepts and defines their transformed-link predictor-scale behavior. See [Link functions and safe priors](tutorials/link_functions.ipynb) for the underlying model-design logic.

7. **Invalid model-level prior and link presets now fail fast** (#1233). `prior_settings` accepts only `"safe"` or `None`, and `link_settings` accepts only `"log_logit"` or `None`; wrong-case strings, booleans, mappings, and other unsupported values now raise a clear `ValueError` instead of silently changing prior, link, initial-value, or display behavior. The API documentation now clarifies that both presets act on regression parameters: `prior_settings=None` delegates missing regression-term priors to Bambi but leaves HSSM's simple-parameter defaults unchanged. The Poisson-race tutorial has also been migrated to marimo and no longer presents `prior_settings` as a prior dictionary.

8. **`hssm.load_data` now returns a `pd.DataFrame` unconditionally** (#1146). Its `dataset` argument is required, and the return type is no longer `pd.DataFrame | str`, which forced type-checkers (and users) to narrow away a `str` branch that existed only to print the dataset listing. Use the new **`hssm.list_data()`** to get the names of the built-in datasets as a `tuple[str, ...]` (mirroring `hssm.list_models()`). Breaking: `hssm.load_data()` with no argument now raises `TypeError` instead of returning a listing string.

9. **New built-in model: `gamma_drift`** (#1248) -- a drift-diffusion model whose drift is a constant `v` plus a gamma-shaped bump with signed peak amplitude `c`, its time course set by `shape` and `scale`. This is the conflict-task (DMC-style) family: a negative `c` pulls evidence toward the wrong boundary early in the trial, then decays back to baseline. Parameters `v, a, z, t, shape, scale, c`.

10. **New built-in model: `gamma_drift_angle`** (#1296) -- `gamma_drift` with a linearly collapsing (angle) decision bound. Parameters `v, a, z, t, theta, shape, scale, c` in ssms registry order (`theta` at index 4 -- the order is the ONNX input contract), bounds set to the network training box, and a registry cross-check test asserting both against `ssm-simulators`. The LAN artifact ships at the root of `franklab/HSSM`; its parameter-recovery report (published alongside) documents identifiability limits of `shape`/`scale` when the collapsing bound truncates the drift bump -- see the model card on the Hub.

11. **New built-in model: `angle_extended`** (#1298) -- the angle model with drift bounds widened to (-6, 6) for designs producing strong evidence. Bounds and parameter order asserted against the `ssm-simulators` registry; the LAN passed a 240-fit parameter-recovery sweep with zero coverage or bias failures (report published beside the artifact). Raises the `ssm-simulators` floor to `>=0.14.0`, the first release containing the model.

12. **Safe priors now preserve a unique unmatched group-only population location and reject ambiguous or unrepresentable specifications** ([#1225](https://github.com/lnccbrown/HSSM/issues/1225)). When HSSM generates a prior for a group term with no exact common Formulae counterpart, the group distribution owns the population location. HSSM therefore preserves its location-bearing hierarchy and centers that generated term even when the model or component requested non-centering, because Bambi's current non-centered construction omits `mu`. For previously generated unmatched Normal terms under default non-centering, this intentionally changes the likelihood by reconnecting the location that Bambi had discarded. Exact common/group matches remain zero-mean deviations and honor the requested parameterization ([#1224](https://github.com/lnccbrown/HSSM/issues/1224)). Repeated unmatched expressions now fail when safe generation has no unique owner. Explicit priors are never rewritten, but HSSM raises before Bambi when a group prior cannot be represented faithfully and warns about buildable centered specifications with multiple free owners of one location. Identity-linked group-only intercepts retain their response-scale hierarchy for every identity spelling ([#1232](https://github.com/lnccbrown/HSSM/issues/1232)); transformed links use a hierarchy on the linear-predictor scale. For generic models, safe generation now fails closed when such an identity-linked intercept has finite response bounds, rather than inventing an unqualified unbounded hierarchy ([#1269](https://github.com/lnccbrown/HSSM/issues/1269)). Explicit priors remain authoritative, and exact/black-box HDDM likelihoods retain their calibrated natural-support hierarchies. Follow-ups cover upstream location-aware non-centering ([#1268](https://github.com/lnccbrown/HSSM/issues/1268), [Bambi #1003](https://github.com/bambinos/bambi/issues/1003)) and broader numeric regression-term semantics ([#1271](https://github.com/lnccbrown/HSSM/issues/1271)).

#### Breaking changes that require migration:

1. **Safe priors now refuse to invent a hierarchy for a bounded parameter** (#1269). With the
   default `prior_settings="safe"`, a **group-only intercept** — a formula with no matching common
   intercept, such as `v ~ 0 + (1|subject)` or `v ~ -1 + (1|subject)` — on an identity-linked
   parameter that carries any finite bound now raises `ValueError` instead of silently generating an
   unbounded hierarchy. HSSM's generic group hierarchy is unbounded, so applying it to a bounded
   parameter through an identity link would place a response-scale default outside the parameter's
   support.

   **This affects every `approx_differentiable` (LAN) model, including existing ones** such as
   `angle`, `weibull`, `levy` and `ornstein` — not only models new in this release. Exact and
   blackbox `ddm`, `ddm_sdv` and `full_ddm` keep the previous warning. The ordinary hierarchical
   form `v ~ 1 + (1|subject)` is unaffected.

   To migrate, pick one:
   - keep a common intercept: `v ~ 1 + (1|subject)`;
   - use a support-respecting link, e.g. `link_settings="log_logit"`;
   - supply an explicit group prior for the term (or a `group_specific` wildcard) — note this
     currently also requires `noncentered=False` for that parameter;
   - set `prior_settings=None` and specify the complete prior policy yourself.

2. **Explicit group-specific priors that bambi cannot represent faithfully now raise** (#1225).
   Previously a logged warning, these are now an aggregated `ValueError` raised before sampling.
   Under the default non-centered parameterization, an explicit group prior supplying a `mu`
   hyperprior cannot be represented, because bambi builds `offset * sigma` and drops `mu`. Pass
   `noncentered=False` for that parameter to keep the prior as written.

3. **`ddm_sdv`'s `approx_differentiable` `sv` bound widened from `(0.0, 1.0)` to `(0.0, 2.5)`**
   (#1230), matching the range the shipped network was actually trained on. The bound feeds
   default priors and initial values, so fits of existing `ddm_sdv` models may differ from
   0.4.0.

4. **`hssm.load_data()` now requires its `dataset` argument** (#1146) and always returns a
   `pd.DataFrame`. Use the new `hssm.list_data()` to list the built-in datasets.

#### Dependency changes:

1. **`ssm-simulators` floor raised to `>=0.14.0`** — the first release containing `angle_extended`.
   0.14.0 also fixes `omission_p` / `choice_p_no_omission`, which were computed against the wrong
   column and read as identically zero on deadline models.

### 0.4.0

This version contains major breaking updates for HSSM. Please read the release notes below to migrate to HSSM 0.4.0.

#### Major new features:

1. A new `RLSSM` class has been added to support reinforcement learning sequential sampling models.
2. **Attentional Drift Diffusion Model (aDDM)**: new `hssm.aDDM` model (with `aDDMConfig`) built on a vendored, differentiable JAX first-passage-time likelihood. Supports per-trial fixation covariates (`r1, r2, flag, sacc_array, d, sigma`), **trial-wise regression / hierarchical priors** on the core parameters (`eta, kappa, a, b, x0`), a sampled non-decision time `t`, and posterior-predictive checks conditioned on the observed fixations (via the aDDM simulator in ssm-simulators). See the "Attentional DDM" tutorial and `scripts/addm_parameter_recovery.py` for an end-to-end recovery check.
3. **Analytical four-choice LBA (LBA4)**, with a JAX likelihood enabling JAX/NumPyro-compatible sampling and gradients for the analytical LBA4 model.
4. Per-parameter centered vs. non-centered parameterization. Pass `noncentered` to `HSSM(...)` as a `dict` keyed by parameter name (e.g. `noncentered={"v": False, "a": True}`), or set a per-prior `noncentered` field on a group term's prior (dict or `hssm.Prior`) to override the model-level choice. Requires Bambi >= 0.19. See the "Per-parameter centered vs. non-centered parameterization" tutorial.

#### Breaking changes that require migration:

1. Dependencies have been streamlined to support PyMC 6.0+, pytensor 3.0+, ArviZ 1.0+, and Bambi 0.19+.
2. We added support for Python 3.14.
3. Consistent with PyMC 6.0+ and ArviZ 1,0+ expectations, the `model.sample()` by default uses `numba` as the compute backend.
4. `model.sample()` now returns an `xarray.DataTree` object instead of the `arviz.InferenceData` object. Other functions that expect `arviz.InferenceData` objects have been updated to accept `xarray.DataTree` objects.
5. `model.summary()` and `model.plot_trace()` methods are now removed. Use `az.summary()` and `az.plot_trace_dist()` instead.
6. HSSM can now be installed directly from PyPI via `pip` or `uv`. Conda support is no longer provided.

#### Dependency changes:

1. `bambi` floor raised to `>=0.19.0` (per-parameter non-centered support); `ssm-simulators` floor raised to `>=0.13.1` (aDDM engine + fixation continuation).

#### Bug fixes:

1. **Restore JAX-NUTS jitter control**: HSSM again disables the built-in initial-value jitter of the `numpyro`/`blackjax` samplers (PyMC 6 removed the public switch that made this possible), so sampling starts from HSSM's own controlled `initval_jitter` instead of an extra uniform jitter (#999).
2. **Python 3.14: posterior/prior predictive sampling fixed.** On 3.14, the dynamically created SSM random-variable class carried PEP 649 annotation metadata that numba's vendored cloudpickle could not serialize (`TypeError: cannot pickle '_abc._abc_data' object`), breaking `sample_posterior_predictive` and related plotting under the numba backend. The class attributes are now un-annotated plain assignments, and the previous 3.14 xfail markers on the predictive/plotting tests have been removed.
3. **`model.vi(..., backend="jax")` now works (#1056).** PyMC 6 added a `backend` option to `pm.fit()`, which `HSSM.vi()` forwards. Requesting `backend="jax"` failed with `NotImplementedError: No JAX conversion for the given Op: LANLogpVJPOp`, because the operator that computes LAN likelihood gradients had no JAX translation. It now has one, and its gradients are tested to match the existing execution path exactly. Two remaining PyMC bugs (which break `pm.fit(backend="jax")` for *any* model, HSSM or not; tracked in #1056) are worked around by scoped, self-disabling compatibility shims in `hssm._vi_compat`, applied only when `backend="jax"` is requested — they detect a fixed PyMC and become no-ops, and will be removed once the pinned PyMC includes the upstream fixes. Known limitation: models with a single free parameter dimension may still fail to compile; use `backend="c"` there.
4. **Fixed incorrect gradients for choice-only models with all-scalar parameters and outlier modeling.** For likelihoods that take parameters only (CPN/OPN networks) with no regression parameters, the gradient computation ignored any transformation applied downstream of the likelihood — for example the `p_outlier` mixture. Gradient-based fitting (VI, or NUTS on the default backend) of such models silently used incorrect gradients. The gradient is now exact, and a regression test asserts the chain rule holds on every backend.
5. **Internal cleanup of the LAN likelihood operators.** The Op classes are now defined once at module level instead of once per model, so building many models in one long-running process (e.g. a parameter-recovery loop in a notebook) no longer grows PyTensor's dispatch registry — which previously kept every model's network weights in memory for the lifetime of the process. The gradient hook was also migrated from PyTensor's deprecated `grad` to the new `pullback` API, silencing a `FutureWarning` that appeared on every model fit.
6. **Documentation build fix for the marimo aDDM tutorial.** The docs build now includes the marimo dependency needed to parse the aDDM marimo tutorial, and skips CI execution for its button-gated sampling cells.

### 0.3.1

This version includes the following changes:

1. **sbi NRE ONNX integration**: train an sbi Neural Ratio Estimator (NRE), export it to ONNX via `lanfactory.onnx.transform_sbi_to_onnx`, and load it into HSSM's `loglik_kind="approx_differentiable"` pipeline for MCMC inference (keystone tutorial `sbi_nre_integration.ipynb`).
2. **ONNX loader hardening**: `onnx2jax` now rejects ONNX graphs with dynamic/symbolic input dimensions (enforcing the single-trial + `jax.vmap` contract), and raises a clear error when JAX x64 is disabled and a graph carries int64 constants that would be truncated (guarding against silent likelihood corruption from flow-export sentinels). Applies across all ONNX exporters (LANfactory, BayesFlow, sbi).

### 0.3.0

This version includes the following changes:

1. Support for **choice-only models**: the HSSM class, data validator, distributions, and model configs now handle models without reaction times, including a softmax likelihood family.
2. **Racing Diffusion Model (RDM3)**: analytical likelihood, model configuration, and tests for a 3-choice RDM, with safe negative-RT handling and JAX backend support.
3. **Poisson Race model**: initial implementation of the Poisson race model.
4. **Hidden Markov Model (HMM-SSM)** example notebook.
5. **BayesFlow LRE integration** through HSSM for likelihood ratio estimation.
6. **RLSSM config system**: new `RLSSMConfig` and `BaseModelConfig` classes with comprehensive validation, plus a generalized RL likelihood builder supporting multiple computed parameters.
7. New tutorials: choice-only modeling, first HMM-SSM example, and updated existing tutorials.
8. `DataValidator` refactored to `DataValidatorMixin` for improved extensibility.
9. Bug fixes: default prior assignment, dimensionality errors with Bambi 0.17.0, negative-RT checks on missing data, flaky tests.
10. Infrastructure: Python 3.13 support, restructured CI test workflows with coverage reporting, updated `model.sample()` API to match Bambi conventions.

### 0.2.12

This version includes the following changes:

1. Compatibility with Python 3.13 and Bambi 0.17.1+.
2. A new `make_distribution_for_supported_model` convenience function for creating `pm.Distribution`.
3. Bug fix for default prior assignment.
4. Initial private implementations of RLSSM features.
5. Added disaggregation of quantile computation by grouping of choice.

### 0.2.11

This version include the following:

1. Simplification of simulator logic inside HSSM random variables (see the `ssm-simulators` `0.11.3` release as well)
2. Plotting functions now allow `prior_predictive` plots wherever suitable.
3. A new tutorial on using [bayeux](https://github.com/jax-ml/bayeux) for sampling
4. Consolidated `plotting` tutorial
5. New tutorial on how to use the `do-operator` from PyMC to control forward simulations

### 0.2.8

This version of HSSM incorporated the following changes:

1. Addition of tutorials for RLSSM paradigms.
2. Restructure `rldm.py` to make it more template-based to allow easy introduction of new models.

### 0.2.7

This version of HSSM incorporated the following changes:

1. Bugfix in `mkdocs.yml`. No tutorial notebooks should be actively executed when re-building docs.

### 0.2.6

This version of HSSM incorporated the following changes:

1. Overhaul of our development infrastructure to depend on `uv`
2. Addition of various new tutorials (highlight: how to fit RL+SSM models)
3. New `rldm` likelihoods
4. Major internal refactor (e.g. `DataValidator` class for pre-processing)

### 0.2.5

This version of HSSM incorporated the following changes:

1. We added a new tutorial on how to use custom likelihood functions with HSSM.
2. Added convenience function `compile_logp()` to return a compiled log-likelihood function to be used freely downstream.
3. Some improvements to internals to allow for (1.)
4. Major improvments to plotting with `model_cartoon_plots()`
5. Refactoring and minor improvements to pre-existing plots
6. Added functionality to save and load models with `save_model()` and `load_model()`.

### 0.2.4

This version of HSSM incorporated the following changes:

1. We updated HSSM to be compatible with the major API changes in `bambi` v0.14.0.
2. We fixed various graphing issues in `pymc` 5.16.0+, thanks to the API changes in `bambi`.
3. We added variational inference via native `pymc`.
4. We can now use `float64` inference.
5. We fixed some minor bugs in providing initial values.
6. We added a model.dic() convenience function.
7. We added a model.restore_traces() convenience function.
8. Other minor bug fixes.

### 0.2.3

This is a maintenance release of HSSM, mainly to add a version constraint on `bambi` in light of the many breaking changes that version `0.1.4` introduces. This version also improved compatibility with `PyMC>=5.15` and incorporated minor bug fixes:

1. We incorporated a temporary fix to graphing which broke after `PyMC>=5.15`.
2. We deprecated `ndim` and `ndim_supp` definition in `SSMRandomVariable` in `PyMC>-5.16`.
3. We fixed a bug that prevents new traces from being returned if `model.sample()` is called again.

### 0.2.2

HSSM is now on Conda! We now recommend installing HSSM through `conda install -c conda-forge hssm`. For advanced users, we also support installing the GPU version of JAX through `pip install hssm[cuda12]`.

This version incorporates various bug fixes:

1. We fixed a major bug that causes divergences for models using `approx_differentiable` and `blackbox` likelihoods. We are still looking into the issues of divergence with `analytical` likelihoods.
2. We made the model creation process more robust, fixing errors when categorical variables are used with group identifiers.
3. We updated the codebase according to the deprecations in higher versions of JAX.
4. We implemented a temporary fix to an issue that might cause the kernel to die due to OOM.

### 0.2.1

We added a few new features in 0.2.1:

1. We have finished updating the HSSM code base to support go-nogo data and deadline. We will provide documentation once the networks are added to our huggingface repo.
2. We updated `hssm.distribution_utils` to streamline the creation of `pm.Distribution`s.
3. We now support response variables other than `rt` and `response`. They can be specified through `model_config` via the new `response` field.
4. We have fixed some of the issues with convergence when using `log-logit` link functions and/or safe priors.

Other minor updates

- Fixed an incompatible shape error during posterior predictive sampling when `p_outlier` is estimated as a parameter.
- Updated documentation for using `make_distribution` with PyMC.

Bug fixes:

- Fixed default list of parameters for `ddm_full` model and the bounds for `ddm_sdv` model.

### 0.2.0

This is a major version update! Many changes have taken place in this version:

#### Breaking changes

When `hierarchical` argument of `hssm.HSSM` is set to `True`, HSSM will look into the
`data` provided for the `participant_id` field. If it does not exist, an error will
be thrown.

### New features

- Added `link_settings` and `prior_settings` arguments to `hssm.HSSM`, which allows HSSM
  to use intelligent default priors and link functions for complex hierarchical models.

- Added an `hssm.plotting` submodule with `plot_predictive()` and
  `plot_quantile_probability` for creating posterior predictive plots and quantile
  probability plots.

- Added an `extra_fields` argument to `hssm.HSSM` to pass additional data to the
  likelihood function computation.

- Limited `PyMC`, `pytensor`, `numpy`, and `jax` dependency versions for compatibility.

## 0.1.x

### 0.1.5

We fixed the errors in v0.1.4. Sorry for the convenience! If you have accidentally
downloaded v0.1.4, please make sure that you update hssm to the current version.

- We made Cython dependencies of this package available via pypi. We have also built
  wheels for (almost) all platforms so there is no need to build these Cython
  dependencies.

### 0.1.4

- Added support of `blackbox` likelihoods for `ddm` and `ddm_sdv` models.
- Added support for `full_ddm` models via `blackbox` likelihoods.
- Added the ability to use `hssm.Param` and `hssm.Prior` to specify model parameters.
- Added support for non-parameter fields to be involved in the computation of likelihoods.
- Major refactor of the code to improve readability and maintainability.
- Fixed a bug in model.sample_posterior_predictive().

### 0.1.3

- Added the ability to specify `inf`s in bounds.
- Fixed an issue where `nuts_numpyro` sampler fails with regression and lapse distribution.
- Defaults to `nuts_numpyro` sampler with `approx_differentiable` likelihoods and `jax` backend.
- Added a `hssm.show_defaults()` convenience function to print out default configs.
- Added default `blackbox` likelihoods for `ddm` and `ddm_sdv` models.
- Various under-the-hood documentation improvements.

### 0.1.2

- Improved numerical stability of `analytical` likelihoods.
- Added the ability to handle lapse distributions.
- Added the ability to perform prior predictive sampling.
- Improved model information output - now default priors provided by `bambi` is also printed.
- Added a `hierarchical` switch which turns all parameters into hierarchical
  when `participant_id` is provided in data.
- Parameters are now named more consistently (group-specific terms are now aliased correctly).

- Fixed a bug where information about which parameter is regression is incorrectly passed.
- Added links to Colab to try out hssm in Google Colab.

### 0.1.1

- Handle `float` types in `PyTensor` and `JAX` more consistently and explicitly.
- Updated model output format to include likelihood kinds and display bounds more consistently.
- Support for `inf`s in bounds.
- Convenient method for simulating data with `ssm_simulators`.
- More test coverage.
- CI workflows for publishing package to PyPI.
- Enhancement to documentations.
