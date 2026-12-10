# Distribution parametrisation

Code: `src/wiser/distributions/`. X = loc + s*Y with s > 0, p = 1 + eps.
This is the form used in the benchmark source (Rana et al., arXiv:2611.36050, App. B.1).

## Standard laws Y

| family (parameters) | density of Y | E\|Y\|^r | E Y | E\|Y\|^r finite iff |
|---|---|---|---|---|
| pareto(a) | a y^(-a-1), y>=1 | a/(a-r) | a/(a-1) | r<a |
| student_t(v) | standard t | v^(r/2) G((r+1)/2) G((v-r)/2) / (sqrt(pi) G(v/2)) | 0 | r<v |
| lognormal(g) | exp(g N(0,1)) | exp(r^2 g^2/2) | exp(g^2/2) | all r |
| lomax(a) | a (1+y)^(-a-1), y>=0 | G(r+1) G(a-r) / G(a) | 1/(a-1) | r<a |
| frechet(a) | a y^(-a-1) exp(-y^-a), y>0 | G(1-r/a) | G(1-1/a) | r<a |
| burr12(c,d) | c d y^(c-1) (1+y^c)^(-d-1), y>0 | d Beta(d-r/c, 1+r/c) | d Beta(d-1/c, 1+1/c) | r<cd |
| contaminated_normal(w,k) | (1-w)N(0,1)+w N(0,k^2) | E\|N\|^r (1-w+w k^r) | 0 | all r |

G is the gamma function. Variance is finite iff the tail index (a, v, cd) exceeds 2.

## Effect of loc and s
- E X = loc + s E Y (when the tail index exceeds 1). s is not the standard deviation.
- If loc = 0: E|X|^p = s^p E|Y|^p. Otherwise there is no general closed form; it is
  computed numerically. Finiteness does not depend on loc or s.
- A shift changes the moment, possibly downwards, and the support. Membership is therefore
  re-verified for every law (`ChangeInstance.check`).
- Lomax(a) with (loc,s) is Pareto(a) with (loc-s, s). A lognormal location parameter is
  absorbed into s.
- `ass:nondegen` fails for burr12 with c<1.

## Class membership
Pre-change P_m: E X <= m and E|X|^p <= B. Post-change Q_m: E X > m and E|X|^p <= B.
A sufficient condition for the moment is |loc| + s (E|Y|^p)^(1/p) <= B^(1/p).

## The source's 18 settings (B = 6)
Verified with this code: moments equal 6 and means match to rounding (17 directly, the
mixture composed by hand).

| # | Y | p | loc | s | mean | var |
|---|---|---|---|---|---|---|
| 1 | pareto(1.3) | 1.25 | 0 | 0.3094 | 1.3408 | inf |
| 2 | pareto(1.5) | 1.25 | 0 | 1 | 3 | inf |
| 3 | pareto(2.5) | 1.25 | 0 | 2.4082 | 4.0137 | fin |
| 4 | t(1.3) | 1.25 | 1 | 0.3823 | 1 | inf |
| 5 | t(1.5) | 1.25 | 1 | 1.2659 | 1 | inf |
| 6 | t(1.8) | 1.25 | 1 | 2.0410 | 1 | inf |
| 7 | t(2.5) | 1.25 | 1 | 2.9629 | 1 | fin |
| 8 | t(4) | 1.25 | 1 | 3.7291 | 1 | fin |
| 9 | lognormal(1) | 1.25 | 0 | 2.2443 | 3.7003 | fin |
| 10 | lognormal(1.5) | 1.25 | 0 | 1.0275 | 3.1650 | fin |
| 11 | lomax(2) | 1.25 | 0 | 3.2248 | 3.2248 | inf |
| 12 | frechet(1.4) | 1.25 | 0 | 0.7326 | 2.3070 | inf |
| 13 | frechet(1.75) | 1.25 | 0 | 1.6748 | 3.4627 | inf |
| 14 | burr12(2,0.8) | 1.25 | 0 | 1.3637 | 3.1055 | inf |
| 15 | 0.9 N(0,1) + 0.1 Pareto(1.5) | 1.25 | 0 | 3.3227 | 0.9968 | inf |
| 16 | t(4) | 2 | 1 | 1.5811 | 1 | fin |
| 17 | lognormal(1) | 2 | 0 | 0.9011 | 1.4857 | fin |
| 18 | pareto(3) | 2 | 0 | 1.4142 | 2.1213 | fin |

## What this does not settle
- **Setting 15 is not our `contaminated_normal`.** The source contaminates a normal with a
  Pareto, ours with a wider normal. Adding that family needs approval.
- These are single laws for confidence intervals. **No pre/post pairs, baseline m or
  change are defined.**
- Every law attains B exactly (zero slack). `prop:ach-as` assumes E_Q f(X) < B, and many
  shifts of such a law leave the class. A larger B costs rate (`prop:bsens`).
- p takes two values, so B, M and the multiplier region differ between settings.
- `configs/distributions/tier3.yaml` stays empty until the specification is agreed.
