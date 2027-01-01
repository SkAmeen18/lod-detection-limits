# Bootstrap intervals on detection limits (written before the bootstrap was run)

Honest note: written AFTER seeing the week 2 and spike-test results. The paper must say so.

1. Fits: every adequate, stable fit within 10 AIC at spike limit pi/N (both series, both variants),
   plus plateau and GGM for AOH (both variants) as smooth comparisons.
2. Parametric bootstrap: simulate N months from the fitted spectrum (circulant, L = 9600), then apply
   the same harmonic removal, Hann taper and bin selection as for the data.
3. Refit the SAME model with the same spike limit, from the fitted solution and 4 random starts.
4. 200 replicates per fit. Report the 2.5, 50 and 97.5 percentiles of the limit. No replicate is dropped
   unless no start satisfies the spike rule; the number dropped is reported.
5. The interval covers estimation error for a given model and start year only. It does not cover
   model choice, start year, or the assumption that the noise stays the same in future.

## Addendum (30 December 2026, before the 200-replicate results were seen)
A 2-replicate code test had been seen, and a partial run was stopped without its values being read.
- Rule 1 clarified: the smooth comparisons are all 12 stable plateau and GGM fits for AOH, including the
  6 "nobands" fits that FAIL the adequacy check. They are marked adequate = False in the output.
- Added logging per replicate: which start won, objective value, starts obeying the spike rule, pole radius.
- Rule 3 changed: refit from the fitted solution and 30 random starts (was 4). Reason: in a 2-replicate test,
  30 starts found better fits than 4 for several AR models and moved some limits by more than 30%.
  The best of the first 5 starts is also saved (limit_4), so the effect of this change can be reported.
