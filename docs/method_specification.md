# Method specification

Extracted from `main.tex`. Equation sources are given by LaTeX label or section.
**[M]** = stated in the manuscript. **[E]** = engineering recommendation (not in the manuscript).
Open issues are referenced as `I-n` and described in `implementation_notes.md`.

## 0. Notation

The manuscript uses `h_λ` for the factor in most places, but for its logarithm in
`lem:fixedpoint`–`prop:uncond` (I-14). Code uses:

| Code | Meaning |
|---|---|
| `factor` | `h_λ(x) = 1 + λᵀz(x)` |
| `log_factor` | `g(λ;x) = log h_λ(x)` |
| `z(x)` | `(x − m, f(x) − B)`, `f(x) = |x|^{1+ε}` |
| `edge_mix` | Edge mixing coefficient (manuscript `β`, `sec:mixing-measure`) |
| `curvature_discount` | Online discount (manuscript `β`, `sec:online-construction`) |

## 1. Model — `ass:weakmoment`, `def:arl-cadd` [M]

- `ε ∈ (0,1]`, `B > 0`, `M = B^{1/(1+ε)}`, `m ∈ (−M, M)`.
- `L = {E f(X) ≤ B}`, `P_m = {P∈L: E X ≤ m}`, `Q_m = {Q∈L: E X > m}`.
- Observations are independent: `P` before change-point `k`, `Q` from `k` on.
- ARL target: `inf_{P∈P_m} E[T_γ] ≥ γ`. Delay: `C_Q(T) = sup_k E_k[(T−k+1)^+ | T ≥ k]`.
- Benchmark: `I_Q = KL_inf(Q;m) = inf_{P∈P_m} KL(Q‖P)`.
- Delay theorems additionally need `ass:nondegen` (Q has a locally bounded density everywhere).

## 2. Multiplier region — `sec:klinf`, `lem:RL`, proof of `lem:escape`

[M] `R = {λ ∈ [0,∞)²: h_λ(y) ≥ 0 ∀y}`. Compact, convex, contains 0, positive area,
inside `[0, 1/(M+m)] × [0, 1/(B − f(m))]`.

[M] For `λ2 > 0`, with `p = 1+ε`, `p' = p/ε`, `κ = 1/(p' p^{p'/p})` (eq. `(∗)`):

    Φ(λ1,λ2) = inf_y h_λ(y) = 1 − λ1 m − λ2 B − κ λ1^{p'} λ2^{−p'/p}

`λ2 = 0` is feasible only if `λ1 = 0`. So `R = {Φ ≥ 0} ∪ {0}`, and its boundary is the
segment `{λ1=0, 0≤λ2≤1/B}` plus the curve `Φ = 0`. There is no edge along `λ2 = 0`.

[E] Use the closed form for feasibility (no grid or optimiser needed). Evaluate the last
term in log space, since `p'` is large for small `ε`. The minimiser is
`y* = −(λ1/(p λ2))^{1/ε}`.

[E] Distance to the boundary. `R` is an intersection of half-planes, so for `λ` in `R`:

    d(λ, ∂R) = min( λ1,  inf_y h_λ(y) / ‖z(y)‖ )

(`‖z(y)‖ > 0` because `|m| < M`; the limit `|y|→∞` of the ratio is `λ2`.) This is a
one-dimensional minimisation. It needs multi-start or bracketing, and an independent test
against a dense polyline of the curve.

## 3. Factor and gradient — `sec:online-construction`

[M] `h_λ(x) = 1 + λ1(x−m) − λ2(B − |x|^{1+ε})`; `∇_λ g = z(x)/h_λ(x)`;
loss `ℓ = −g`, gradient `g_n = −z(X_n)/h_λ̂n(X_n)`.
`E_P h_λ(X) ≤ 1` for all `λ∈R`, `P∈P_m`.

`alg:eval-factor` returns `max{0,u}`. [E] Treat negative values within a documented
round-off tolerance as 0; raise on anything larger (I-12). `log 0 = −inf`, explicitly.

## 4. Information benchmark — `lem:fixedpoint`

[M] `I_Q = max_{λ∈R} E_Q log h_λ(X)` (concave in λ). Restricted version `I_Q^η` over `R_η`
(`lem:etalimit`: `I_Q^η ↑ I_Q` as `η→0`).

[E] Maximise with SciPy under the single convex constraint `Φ ≥ 0`. Two estimators:
adaptive integration against the density (split at `y*` and at 0) and Monte Carlo.
Report optimiser, value, KKT/feasibility residual, distance of optimiser to `∂R`,
and integration error.

## 5. Mixture WiSER — `sec:recursion`, `prop:recursion`

[M] `R_n(λ) = (1 + R_{n−1}(λ)) h_λ(X_n)`, `R_0 = 0`; `R_n = ∫R_n(λ) q(dλ)`;
`T_γ = inf{n≥1: R_n ≥ γ}`. Finite version: nodes `(λ_g, w_g)`, `w_g ≥ 0`, `Σw = 1`,
`O(G)` per step.

[M] `alg:quadrature`: cell-centre grid of `K1×K2` cells on
`(0, 1/(M+m)) × (0, 1/(B−|m|^p))`; keep feasible centres.

- Unif: `w_g = 1/G`.
- Edge: `v_g = d_g^{−α}`, `w_g = (1−edge_mix) v_g/Σv + edge_mix/G`, `α, edge_mix ∈ (0,1)`.

[E] Implemented in `quadrature/rules.py`. Also a boundary-fitted rule (slices in `λ2`, nodes in `λ1`) as a convergence
reference. Label it separately from the manuscript's rule. Slices need both endpoints
solved, because for `m<0` a slice need not start at `λ1=0` (I-6).

## 6. WiSER-Online — `sec:online`, `alg:update-ons`, `alg:wiser-online`

[M] `R_η = {λ∈R: d(λ,∂R) ≥ η}`, nonempty.
`γ0 = ½ min{1, 1/(4 G(η) D(η))}` (see I-5), `A_0 = ε0 I`, `λ̂_1 ∈ R_η`.

Per step, in this order:

1. observe `X_n`
2. `R̂_n = (1 + R̂_{n−1}) h_λ̂n(X_n)` (never discounted)
3. stop if `R̂_n ≥ γ`
4. `g_n = −z(X_n)/h_λ̂n(X_n)`
5. `A_n = β A_{n−1} + g_n g_nᵀ + δ I`, `δ = G √(1−β) / (√2 γ0 D)`
6. `λ̂_{n+1} = Π_{R_η}(λ̂_n − (1/(2γ0)) A_n^{−1} g_n)` (projection norm: I-1)

`β = 1 − 1/W(γ)`, `W→∞`, `W = o(log γ)`; example `W = ⌈√(log γ)⌉`.

[M] `G(η)`, `D(η)` are not computed in the manuscript (`D(η) ≤ diam R`).

[E] `G(η) = sup_{λ∈R_η, x} ‖z(x)‖/h_λ(x) ≤ 1/η`, because `d(λ,∂R) ≥ η` means
`h_λ(x)/‖z(x)‖ ≥ η` for all x (attained on the curved part of `∂R_η`). Take `G = 1/η` and
`D = diam R` (an upper bound for `D(η)`, from a boundary polyline). Hence
`γ0 = ½ min{1, η/(4D)}`. Record all three with every run.

[E] Projection and `R_η`: `R_η = {λ1 ≥ η} ∩ ⋂_y {1 + λᵀz(y) ≥ η‖z(y)‖}`, an intersection
of half-planes. Project by cutting planes: solve the 2-D QP on the active cuts, add the most
violated `y`, repeat. This works for Euclidean and `A_n` norms.

Implementation: `methods/ons.py`, `methods/wiser_online.py`, `core/polygon.py`
(inscribed-polygon projection). Default projection norm: `A_n` (notes §H).

## 7. Guarantees and what they cover

| Result | Statement | Needs |
|---|---|---|
| `thm:arl`, `thm:arl-online` | ARL ≥ γ | feasible nodes / predictable feasible λ̂ |
| `thm:delay` | `C_Q/log γ → 1/I_Q` | `ass:nondegen`; q density bounded below (not a finite grid) |
| `thm:online-tracking` | a.s. delay rate `1/I_Q^η`, uniform in τ | `ass:nondegen`, schedule; see I-2, I-3 |
| `prop:safezone`, `cor:dichotomy` | mixture bounded iff `inf supp>−M`, `sup supp≤m` | compact support |
| `thm:online-safezone` | online bounded if `supp⊆[−M,m]` | η>0 |
| `thm:bigjump`, `thm:online-bigjump` | `P(T<∞)=1` for unbounded support | |
| `thm:online-escape` | unsafe with escape mass for β near 1 | see I-2 |
| `prop:bsens` | `I^{(B)} ≥ I^{(B0)} (B0−f(m))/(B−f(m))` | `B ≥ B0` |

## 8. Experiments — `sec:experiments` [M]

- Tier 1: Pareto, Student-t, one boundary-optimiser instance; `τ ∈ {10, 10³, 5·10⁴}`;
  Online and Unif; ratio of delay to `log γ / I_Q`.
- Tier 2: fixed moderate γ, grid over `(α, edge_mix)`, boundary-optimiser instances.
- Tier 3: 18 distributions (10 with infinite variance); several shift sizes; Gaussian
  CUSUM or SR, truncated bounded-support mixture SR, one robust method, the three WiSER
  methods; several hundred paths; thresholds calibrated to a common ARL.
- No simulation for the boundary-touching regime.

## 9. Traceability to code (proposed)

| Component | Source | Module |
|---|---|---|
| parameters, factor, gradient | §1, §3 | `core/parameters.py`, `core/dual.py` |
| Φ, distance, projection | §2, §6 | `core/region.py` |
| `I_Q`, `I_Q^η` | `lem:fixedpoint` | `core/information.py` |
| quadrature, weights | `alg:quadrature` | `quadrature/` |
| mixture recursion | `alg:wiser-detailed` | `methods/mixture.py` |
| ONS and online detector | `alg:update-ons`, `alg:wiser-online` | `methods/ons.py`, `methods/wiser_online.py` |
