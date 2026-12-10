# Evaluation metrics

Code: `src/wiser/evaluation/`. Input: stopping times T (1-based) censored at a common
horizon H, so censored means T > H. n = paths with status `ok`; failed paths are counted
separately and flag the result.

## Null paths
| Quantity | Definition | Notes |
|---|---|---|
| `arl` | mean T, t interval | only when nothing is censored, else `null` |
| `restricted_mean` | mean min(T,H) | estimates E[min(T,H)] <= ARL; a lower bound |
| `survival_beyond_horizon` | #censored/n, Clopper-Pearson | |
| `constant_hazard` | sum min(T,H) / #detected, chi-square interval | **assumes** geometric T; approximate |
| `false_alarm_probability` | #(T<=h)/n, Clopper-Pearson | finite horizon only |

A lower interval end of `restricted_mean` above gamma supports ARL >= gamma. The
converse does not follow. With censoring the ARL is not identified without a model.

## Change-point tau
Survivors: T >= tau (censored paths survive). D = T - tau + 1, L = H - tau + 1.

| Quantity | Definition |
|---|---|
| `delay` | mean D over survivors, t interval; only if survivors >= `min_survivors` and none censored |
| `restricted_delay` | mean min(D,L) over survivors; lower bound |
| `all_paths_restricted` | mean min(D^+,L) over **all** paths; unconditional, not Pollak's criterion |
| `survival_probability` | survivors/n |
| counts | paths, survivors, pre-change alarms, detected after tau, censored |

Statuses: `ok`, `censored`, `insufficient_survivors`. `min_survivors` defaults to 30. This
is a convention, not a guarantee of accuracy.

**Pollak.** max over the *tested* tau of `delay`. It underestimates the supremum over all
tau, and a maximum of noisy means is biased upwards. The interval is Bonferroni
simultaneous over the tested tau. No value if any tau is unusable.

**Normalised delay.** `delay * I / log(gamma)` with I = KL_inf^L(Q,m) over the full region.
Delta-method interval from the standard errors of both. gamma is the threshold, which is
meaningful only for ARL-calibrated detectors. The error of I covers integration or Monte
Carlo error at the maximiser, not optimisation error; a Monte Carlo maximum is biased
upwards. Finite-gamma values need not be near 1.

**Paired difference.** mean of D1 - D2 over paths where both detectors survive. It is not
the difference of the two conditional criteria.

**Runtime.** `seconds / sum min(T,H)`: wall time per consumed path-step, including batch
overhead; it depends on batch size and machine. Peak memory is not measured.

## Assumptions and limits
- Paths are i.i.d. replications. t intervals are approximate; delays and run lengths are
  skewed and heavy-tailed data can make coverage poor at small n.
- A binomial interval is exact; no multiplicity adjustment is made across detectors,
  thresholds or instances.
- Conditioning on survival leaves few paths at large tau; the interval reflects only the
  survivors.
