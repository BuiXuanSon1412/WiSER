# Implementation notes

Line numbers refer to `main.tex` as of 2026-12-10. Items marked "my analysis" are not in
the manuscript and should be checked by the author. `main.tex` has not been modified.

## A. Issues affecting mathematical correctness (author decision needed)

**I-1 Projection norm is inconsistent.** `alg:update-ons` (l.2597) projects in the
Euclidean norm. The proof of `lem:discregret` (l.2232) uses `Π_{A_n}` and needs
non-expansiveness in the `A_n` norm. The main text writes only `Π`. These are different
algorithms, and the regret bound does not cover the Euclidean one.
Recommendation: `A_n`-norm as default, Euclidean as a labelled option.

**I-2 `lem:eigbound` appears false for fixed β<1 (my analysis).** It claims that a.s.
`λ_min(A_n) ≥ μ/(2(1−β))` for all `n ≥ τ+n0`. A discounted sum has effective memory
`1/(1−β)`. Under i.i.d. sampling, runs of any fixed length L inside a tiny interval around
`x0` recur infinitely often. There `g_n` is proportional to `z(x0)` whatever `λ̂` is, so
`A_n` is nearly rank one up to `β^L Ā`. Hence `liminf λ_min(A_n)` can be made arbitrarily
small. The strong law used in the proof controls plain averages, not discounted ones.
Dependent results: `thm:online-tracking`, `thm:online-escape`. In `thm:online-escape` the
eigenvalue bound is also applied during the escape block, where the data are all in `I`
(near-collinear), not i.i.d. from `P`. `thm:arl-online`, `thm:online-safezone` and
`thm:online-bigjump` are unaffected.

**I-3 Further gaps in `thm:online-tracking` (my analysis).**
- l.2305 bounds the transient terms by `1/ε0`. Since `A_n = βA_{n−1}+gg^T`, only
  `λ_min(A_n) ≥ β^n ε0` holds, which decays.
- `n0(η,β(γ))` is random and its growth in W is not bounded, but it is treated as `O(W)`.
- The theorem is almost-sure. No bound on the conditional expectation `C_Q` is proved for
  the online detector, although the abstract claims the sharp delay for both.
- The statement takes `sup_τ` without conditioning on `T̂ ≥ τ`. With a pre-change false
  alarm (certain for large τ and unbounded support) the delay is 0, so the displayed
  supremum cannot vanish on those paths.

**I-4 Statistic versus stopping rule at large τ (my analysis).** `thm:bigjump` and
`thm:online-bigjump` give `T<∞` a.s. For γ moderate relative to τ, survival to
`τ = 5·10⁴` may be near zero, and the conditional delay then cannot be estimated.
Tier 1 needs a pilot that measures survival before γ and τ are fixed.

**I-5 ONS constant.** With `γ0 = ½min{1,1/(4GD)}`, the inequality
`ℓ(λ̂)−ℓ(u) ≤ gᵀd − γ0(gᵀd)²` (l.2230) is cited from Hazan et al. Lemma 3, which as I
recall gives `γ0/2` there. It fails for small `GD`: verified numerically at `GD = 0.1` and
`0.25`; it holds at `GD ≥ 0.34`. Probably harmless at realistic values. Proposed: implement
as written, log `G·D`, warn if below 1/3.

**I-6 Slice structure for m<0 (my analysis).** The proof of `prop:safezone` (l.2008)
assumes each `λ2`-slice is `[0, Φ(λ2)]`. For `m<0`, feasible `λ2` can exceed `1/B`
(checked numerically), where the slice does not contain `λ1=0`. The result concerns
`λ2→0`, so it is likely still true; the wording needs repair. It matters for slice-based code.

## A2. Observations from Stage 1

- **I-22** The restricted value `I_Q^η` is negative for large η (the origin is not in `R_η`).
  Example: `m=0, B=4, ε=0.5, Q=N(0.8,0.7²)` gives `I_Q=0.0411`, and `I_Q^η` = −0.156,
  0.0049, 0.0376, 0.0408 for η = 0.5, 0.1, 0.01, 0.001 times the inradius. If `I_Q^η ≤ 0`
  the online detector has no positive rate, so η must be chosen small.
- **I-23** In that example the optimiser lies on `∂R`, although `Q` is two-sided. Boundary
  optimisers for Tiers 1–2 must be identified numerically, not by distribution family.

## B. Manuscript inconsistencies (record only; no results are to be created)

- **I-7** l.538–542 reports "preliminary simulation" on B-calibration (1.3× versus 1.05×),
  but the abstract, l.207 and l.1381 say no simulation has been run.
- **I-8** l.569–586 reports a numerical check of `prop:bsens`. `Q` and the code are not
  given, so it cannot be reproduced.
- **I-9** l.1233 cites `discregret_check.py`. It is not in the repository. Its reported
  stabilisation of `λ_min` is also relevant to I-2. Please supply it if it exists.
- **I-10** l.805–807 says the truncated-baseline gap is "exactly Tier 1". The truncated
  baseline is in Tier 3.
- **I-11** `thm:online-tracking` cites a lower-bound argument (l.2328–2333) that is only one
  sentence. `prop:ach-as` needs strict moment slack, which `thm:delay` does not assume
  (the final proof route does not seem to need it).
- **I-12** `alg:eval-factor` clips with `max{0,u}`. The project rules forbid silent clipping.
- **I-13** The Tier 1 schedule is written `√(log γ)` (l.1410) and `⌈√(log γ)⌉` elsewhere.
- **I-14** `h_λ` denotes both the factor and its logarithm.

## C. Experimental details not specified (needed before Stages 4–8)

- **I-15** The 18 distribution configurations. The source is cited (Rana et al.) but no
  parameters are given.
- **I-16** `m`, `B`, `ε`, shift construction, γ grid, replication counts, horizons.
- **I-17** `η`, `ε0`, `λ̂_1`. `η` must be small: the region has a cusp at the origin.
- **I-18** Robust baseline: no specific method.
- **I-19** Truncated bounded-support baseline: truncation level and exact algorithm
  (`arXiv:2602.05272` is not in the repository).
- **I-20** Gaussian baseline: pre/post parameters under infinite variance. CUSUM, SR or both.
- **I-21** "Common target ARL": WiSER has a theoretical threshold (ARL ≥ γ, possibly very
  conservative). With empirical tuning, it is undefined which γ sets `β(γ)`.

## D. Numerical risks

1. **Short memory in the online detector.** `W=⌈√(log γ)⌉` gives W=3 (β=0.67) for
   γ=10²–10³ and W=4 (β=0.75) for γ=10⁴–10⁶. `A_n` will often be nearly singular. Use a
   2×2 solve, log `λ_min` and the condition number, fail loudly, and never add silent
   regularisation (it would change the algorithm).
2. **Small γ0.** `G(η) ≥ 1/min λ2` grows as η shrinks, so raw steps are huge and projection
   dominates. Log projection frequency and distance.
3. **Quadrature.** The region is thin and curved near the origin. Cell centres miss edges,
   which the manuscript says can cost most of the power (l.470). `d^{−α}` at cell centres
   converges slowly for α near 1. Boundary nodes never lie exactly on `∂R`.
4. **Finite grid is not the theorem's q.** Its rate is at best `max_g E_Q log h_{λg} < I_Q`.
   Report this node-level value beside `I_Q`.
5. **Overflow.** `|x|^{1+ε}` and per-node `R_g` for extreme draws. Check finiteness; log-space
   recursion is available if required.
6. **Information estimate.** `log h` has an integrable singularity at `y*` when the optimiser
   is on `Φ=0`. Monte Carlo has heavy-tailed error. Small `I_Q` makes normalised delay unstable.
7. **ARL estimation.** True ARL may be far above γ, so many paths are censored. Report
   survival curves and restricted means. Do not substitute the horizon for the stopping time.
8. **Moments are about zero.** A mean shift changes `E|X|^{1+ε}`, so every (P,Q) pair must be
   re-verified against B. Student-t needs `ν > 1+ε`; infinite-variance cases need `ε<1`.
9. **Compute.** 4 CPU cores, about 7 GB RAM (little free at audit time), no GPU.

## E. Engineering decisions (approved 2026-12-10)

- Python ≥3.11, local `.venv`, `pyproject.toml`.
- Runtime: numpy, scipy; pandas, pyyaml, matplotlib, tqdm are added when first needed.
  Dev: pytest, ruff, mypy.
- Frozen dataclasses for validation. No Pydantic, Hydra, cvxpy or PyTorch.
- Architecture follows `IMPLEMENTATION_PLAN.md` §3 with these changes:
  - merge `core/feasible_region.py` into `core/region.py` (full and restricted region,
    distance, projection), drop `core/types.py`;
  - detectors operate on a batch of paths (state shape `(paths, G)` or `(paths, 2)`), with
    the single-path case as the reference tested against it;
  - the projection must be fast enough for this: precompute cuts or a boundary
    representation, and test against the exact cutting-plane version;
  - create modules only as stages need them; git-ignore `outputs/` and `.venv/`.

## F. Numerical methods and tolerances (Stage 1)

| Item | Method / tolerance |
|---|---|
| negative factor | zero if within 64·eps × term magnitudes, else `InfeasibleFactorError` |
| `Φ` | closed form, log space |
| distance | 1601-point sinh grid plus refinement of up to 4 local minima (not a certificate) |
| inradius | cutting-plane LP, relative gap 1e-6 (reported radius is the true distance) |
| projection | cutting planes with exact 2-D QP; violation ≤ 1e-8·η, then moved inside `R_η` |
| diameter | boundary polyline (slightly underestimates `diam R`) |
| information | nested bounded line searches; local-improvement check, tolerance 1e-6 |
| density integration | `quad` with breakpoints at 0, ±10^k (k=−1..4), `y*`, user points |

- Density integration needs breakpoints near the bulk (`points=`) for laws that are
  concentrated away from the scales above. Cross-check against Monte Carlo.
- Speed: one information value takes about 20–25 s with a density. Projection is not yet
  fast enough for per-step use in large simulations; Stage 3 needs a precomputed boundary.

## G. Quadrature (Stage 2)

Rules: `grid_rule` (manuscript `alg:quadrature`) and `boundary_fitted_rule` (engineering
reference: Gauss-Legendre slices; Gauss-Jacobi for the Edge singularity). `edge=(alpha,
edge_mix)`. Delay sensitivity from `scripts/quadrature_convergence.py` (seed 20261210, 400
paired paths, one Gaussian pair, m=0, B=4, eps=0.5, tau=50, gamma=1000; output under
`outputs/experiments/quadrature_convergence/`):

| rule | nodes | Unif delay | Edge nodes | Edge delay |
|---|---|---|---|---|
| reference (fitted 48) | 2304 | 233.2 | 4608 | 186.9 |
| fitted 20 | 400 | 233.1 | 800 | 186.9 |
| fitted 10 | 100 | 231.8 | 200 | 186.2 |
| grid 10 | 78 | 198.2 | 78 | 143.0 |
| grid 20 | 307 | 217.2 | 307 | 169.9 |
| grid 40 | 1220 | 236.2 | 1220 | 195.8 |
| grid 80 | 4879 | 232.3 | 4879 | 187.6 |

- **I-24** The manuscript's grid converges slowly and not monotonically. Coarse grids give
  delays up to 24% away from the continuous mixture, in either direction. A coarse grid is a
  different detector, not just a noisier one, so Unif/Edge comparisons on it would be
  confounded by resolution. Recommendation: use `boundary_fitted_rule(20)` in experiments,
  and report the manuscript grid as a variant. Needs approval (departs from `alg:quadrature`).
- These delays are at equal threshold, not equal empirical ARL, on one instance. They are
  not evidence that Edge outperforms Unif.
- The distance computation for Edge weights costs a few ms per node; rules are built once.

## H. WiSER-Online (Stage 3)

**I-1 decision (2026-12-10):** `A_n`-norm projection is the default; `metric="euclidean"`
keeps the pseudocode variant.

**I-25 The manuscript's constants give a detector that does not learn at practical sizes.**
Gaussian pair `Q=N(0.8,0.7²)`, `m=0, B=4, eps=0.5`, gamma=500, 100 paths, 3000 post-change
steps; "rate" is the mean of `log h` of the multiplier in use over steps 1000–3000.
`I_Q^eta` = 0.0364 at eta = 0.01 × inradius.

| gamma0 | beta | rate | censored | median T |
|---|---|---|---|---|
| 3.3e-4 (manuscript) | 0.667 | −0.028 | 2 | 637 |
| 3.3e-4 | 0.99 | −0.026 | 2 | 530 |
| 3.3e-4 | 0.999 | −0.016 | 0 | 513 |
| 0.1 | 0.99 | 0.028 | 0 | 113 |
| 0.5 | 0.667 | 0.001 | 0 | 203 |
| 0.5 | 0.99 | 0.035 | 0 | 90 |

Cause (my analysis): `gamma0 ≈ eta/(8D)`, so the Newton step is multiplied by `1/(2 gamma0)`
(about 1500 here) and the multiplier jumps across `R_eta`. In the proof the running cost per
step is `G²(1−beta)/(2 gamma0 mu)`, of order `(1−beta)/eta³`, so the guarantee needs
`W(gamma) ≫ eta^-3`. `ceil(sqrt(log gamma))` is 3 or 4 for practical gamma. The theorem is
asymptotic and is not contradicted, but Tier 1 as specified would show no learning.
This is one instance, not a benchmark.

Handling: the default is the manuscript's `gamma0`. `OnlineDetector(gamma0=...)` is an
explicit override, recorded as `gamma0_source="override"`. ARL calibration is unaffected.
Which setting Tier 1 uses needs the author's decision; tuning it must use separate data.

**Numerics**
- Curvature stored as a triangular factor, updated by a Givens rotation. If
  `g' A^-1 g > 1 + 1e-6` (impossible exactly) it raises `CurvatureDegeneracyError`.
- Projection: polygon inscribed in `R_eta` (box-scaled sagitta ≤ 2e-5, about 300 vertices),
  so every multiplier is feasible. A distant target can land up to one edge (a few 1e-3
  here) from the exact projection; this did not accumulate over 25 steps.
- Defaults not fixed by the manuscript (I-17): `eps0=1`, `lambda_1` = centre of the largest
  inscribed disc.
- Speed: about 35 µs per path-step with 100 or more paths; 370 µs for a single path.

## I. Simulation framework (Stage 4)

- `X = loc + scale*Y` for all seven families. This parametrisation is an engineering choice.
- Moment finiteness is decided from the tail index. Finite values use quadrature of
  `P(|X|>t)` with an analytic power tail; tested against closed forms.
- `ass:nondegen` fails for Burr XII with `c<1` (unbounded density); it is flagged.
- Sampling is by inverse transform from per-path `SeedSequence([seed, path, segment])`,
  so paths are paired across detectors and change-points and independent of batching.
- `configs/distributions/tier3.yaml` is intentionally empty (I-15). The Stage 4 criterion
  "all required instances can be sampled" is therefore not yet met.
- The runner writes `config.yaml`, `metadata.json`, `raw_results.csv`, `status.json`,
  `run.log`. Censored paths have an empty stopping time. `metrics.json` and diagnostics
  files, and the information estimate per instance, belong to Stage 5.
- No resume of partial runs yet.

## J. Decisions of 2026-12-10 and Stage 5

- **I-24 resolved:** experiments use the manuscript's `BuildQuadrature` (`grid_rule`) with
  `(K1, K2)` given explicitly. `boundary_fitted_rule` is a diagnostic reference only. §G
  shows grid resolution affects delay materially, and a fixed grid does not inherit the
  continuous mixture's constant.
- **I-25 resolved for initial experiments:** WiSER-Online uses only the manuscript's
  constants and update. Possible later sensitivity studies: `gamma0`, `W(gamma)`, `eta`,
  `eps0`, `lambda_1`, projection norm.
- `eta`, `eps0`, `lambda_1` are not fixed by the manuscript (I-17): `eta` still needs a value.
- Metric definitions: `metrics.md`. Baselines: `baseline_requirements.md`.
- **I-15 update:** the 18 laws are in the source's Table 2
  (`distribution_parametrisation.md`); pre/post pairs are still undefined.
- **I-26** `main.tex` cites `rana2026minimal` as "Minimal confidence interval for
  heavy-tailed means"; arXiv:2611.36050v2 is titled "Optimal Rate Confidence Interval for
  Heavy-Tailed Means". Please check the entry.

### Grid quadrature size and cost (m=0, B=4, eps=0.5; this machine, 500 paths)
No resolution has been selected.

| K1=K2 | feasible nodes | Edge build (s) | µs per path-step |
|---|---|---|---|
| 10 | 78 | 0.04 | 1.3 |
| 20 | 307 | 0.15 | 5.5 |
| 40 | 1220 | 0.83 | 40–54 |
| 80 | 4879 | 2.7 | ~170 |

## K. Curvature floor (2026-12-11)

The revised manuscript uses `A_n = beta A_{n-1} + g g' + delta I`,
`delta = C(eta) sqrt(1-beta)`, `C = G/(sqrt(2) gamma0 D)`. Implemented, with `G = 1/eta`
(the upper bound) and `D = diam R`. `delta=0` reproduces the previous update.
The text above in §A, §H and §J predates this revision: I-1 is fixed in `alg:update-ons`,
I-2 is repaired by the floor, and I-3 is replaced by the revised theorem.

**I-25 update.** `scripts/online_learning_check.py` (one Gaussian law, tau=1, gamma=500,
eta = 0.01 x inradius, 100 paths). With the manuscript's `gamma0` and `delta`, the rate over
steps 1000-3000 is 0.037 against `I_Q^eta` = 0.038 for beta = 0.667, 0.99, 0.999; without
the floor it is -0.03 to -0.02. The start has rate -0.41, so the multiplier does learn.
Median T at the schedule's beta=0.667 is 193; the multiplier held at the learned point
gives 75, so the transient dominates delay at this gamma. One instance, not a benchmark.

**I-27 What the floor does here (my analysis).** `delta/(1-beta)` is about 1e7, far above
`g g'`, so the update is in effect projected gradient descent with step
`D sqrt(1-beta)/(sqrt(2) G)` (about 2e-4), whatever `gamma0` is. The step is set by `G`,
hence by `eta` through `G <= 1/eta`; a tighter `G` would change the detector. The regret
bound's per-step cost `D G sqrt(2(1-beta))` is about 300 here, so the theorem does not
explain the observed performance. The manuscript should say which `G` is meant.

**Late change-points** (`scripts/online_late_change_check.py`; pre N(-0.2,0.7²), post
N(0.8,0.7²), gamma=500, 2000 paths, no false alarms before tau). Mean delay:

| tau | 1 | 100 | 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|---|---|
| beta=0.667 (schedule) | 189 | 80 | 90 | 148 | 127 | 126 |
| beta=0.999 | 81 | 79 | 84 | 89 | 96 | 117 |
| fixed multiplier near optimum | 79 | 72 | 72 | 72 | – | – |

Under P the multiplier drifts toward the origin corner of `R_eta` (about (0.0013, 0.0012)
by tau=1000 at beta=0.667), which `eta` bounds. The 2000 and 4000 columns were run with a
temporary copy of the script.
The drop from 148 to 127 is explained below (statistic accumulated before tau).

### eta comparison (2026-12-12)
`scripts/online_late_change_check.py --eta-fraction f`, output in
`outputs/experiments/online_eta/`; same pair, gamma=500, 2000 paths, shared draws. Mean delay:

| beta, eta/inradius | 1 | 100 | 500 | 1000 | 1500 | 2000 | 4000 |
|---|---|---|---|---|---|---|---|
| 0.667, 0.003 | 490 | 366 | 69 | 72 | 79 | 88 | no survivors |
| 0.667, 0.01 | 189 | 79 | 90 | 148 | 129 | 127 | 127 |
| 0.667, 0.03 | 118 | 94 | 154 | 153 | 153 | 153 | 153 |
| 0.999, 0.003 | 855 | 318 | 85 | 69 | 68 | 68 | not run |
| 0.999, 0.01 | 81 | 79 | 85 | 89 | 93 | 97 | 118 |
| 0.999, 0.03 | 94 | 228 | 447 | 569 | 632 | 668 | 713 |

The 0.003 run stopped at tau=4000 (empty survivor set; script since fixed, not rerun).
`scripts/online_pre_change_check.py` (500 paths, beta=0.667, pre-change only): the
multiplier drifts to the origin corner, where h is near 1 and R grows with n until it
settles. Median R: 0.01: 162, 223, 230 at n=1000, 1500, 2000; 0.03: 75. For 0.003 the
settling level exceeds gamma and all paths had alarmed by n=4000. So delay across tau
mixes the multiplier position with the statistic's head start. The good 0.003 values at
tau >= 500 occur while the drift passes near the optimum and depend on lambda_1.
No eta is selected.
