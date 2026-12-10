# Baseline requirements (nothing here is implemented)

Sources were read on 2026-12-10. Items marked "mine" are my derivations or proposals and
need checking.

## 1. Gaussian CUSUM and Shiryaev-Roberts
With means mu0, mu1 and common scale s: llr(x) = (mu1-mu0)/s^2 * (x - (mu0+mu1)/2).
CUSUM W = max(0, W + llr); SR R = (1+R) exp(llr).

Required: mu0, mu1 (proposal: true means; this is oracle knowledge that favours the
baseline), s, and a calibration rule.

| Scale choice | Implication |
|---|---|
| pre-change standard deviation | undefined under infinite variance (10 of 18 settings) |
| robust scale of P (IQR/1.349 or 1.4826 MAD) | always exists; depends on oracle P |
| moment scale B^(1/(1+eps)) | uses only class information; typically large, giving small increments |
| sample estimate on separate null data | realistic; unstable under infinite variance, adds randomness |
| fixed s = 1 | arbitrary relative to the data scale |

- **CUSUM** (mine): W/k with k = (mu1-mu0)/s^2 does not depend on s. If the threshold is
  tuned to a target ARL, **the choice of s has no effect** on stopping times.
- **SR**: the "+1" breaks this invariance, so s matters.
- No ARL guarantee: E_P exp(llr) <= 1 fails in general and can be infinite. The
  threshold must be tuned empirically on null paths separate from the evaluation paths,
  with censoring handled as in `metrics.md`.

## 2. Bounded-support mixture SR (Ram and Ramdas, arXiv:2602.05272v1)
- Data in [0,1], known m in (0,1). Pre: mean <= m. Post: mean > m.
- e-factor L_l(x) = 1 + l (x/m - 1) = (1-l) + l x/m, l in (0,1).
- R_n(l) = (1 + R_{n-1}(l)) L_l(X_n); M_n = sum over a countable dense set of l with
  positive weights summing to 1; stop at M_n >= gamma.
- Theorem 8: ARL >= gamma; C_Q/log(gamma) -> 1/KL_inf(Q;m); uniform version over
  mean >= m + Delta.
- Calibration is the threshold gamma itself. No finite mixture, weights or experiments
  were found in the sections read; a finite grid is our approximation.

Using it on unbounded data (mine): clip to [-t, t], map U = (clip(X)+t)/(2t).
Clipping can raise the mean by at most B eps^eps / ((1+eps)^(1+eps) t^eps).

| Variant | Null mean used | ARL >= gamma over P_m? |
|---|---|---|
| naive ("naive, fixed truncation", `sec:experiments-full`) | m | no: clipping can raise the mean above m |
| bias-corrected | m + bound above | yes; detects only if Q's clipped mean exceeds it |

Choosing t: (a) from the bias bound, making the correction a stated fraction of a target
shift (needs post-change knowledge); (b) a quantile of separate pre-change data
(data-dependent, no uniform guarantee); (c) a pre-registered sensitivity grid. Needed
from you: variant, t rule, and the finite set of l with weights.

## 3. Robust method: candidates (none selected)

| | A: Sankararaman and Narayanaswamy (arXiv:2306.09548) | B: Shekhar and Ramdas (arXiv:2309.09111) with Wang and Ramdas CS (arXiv:2202.01250) |
|---|---|---|
| detector | clipped-SGD segment means and confidence radii | restart a confidence sequence each step; stop when evidence is incompatible |
| moments | known variance bound | p-th central moment, 1<p<=2 (infinite variance allowed) |
| criterion | false-positive rate, not ARL | ARL >= 1/alpha |
| delay | bound, vacuous for small shifts (per summary) | bound via CS width |
| calibration | closed-form radius from delta | alpha = 1/gamma |
| fit | does not cover infinite variance; different criterion | matches composite mean-capped null and ARL |
| cost | grows with t | grows with t (one CS per start) |

- B uses p-Catoni supermartingales exp(+-phi_p(l(X-mu)) - l^p v/p) (Lemma 13).
  The class gives E|X-mu|^p <= (B^(1/p)+|mu|)^p <= 2^p B (mine; loose).
- The combination is not demonstrated in either paper for heavy tails, as far as read.
- **C (mine, not a published detector):** an e-detector (Shin et al., arXiv:2203.03532)
  with increment exp(phi_p(l(x-m)) - l^p v/p). O(1) per fixed l. It must be presented as
  our construction if used.
- A was read only through a partial extraction and summary.
