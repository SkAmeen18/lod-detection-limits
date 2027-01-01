# Model-search rerun: rules
Written 31 December 2026, before this rerun's full results, and after all earlier results had been seen.
Not a pre-registration. The search was developed and tested on one cell where the earlier search was
known to fall short (AOH, 1984, seasonal bands excluded, spike limit pi/N).

## Unchanged
Data, months, 17 models, seasonal treatments, start years, AIC, detection limit, adequacy test,
"best supported" (adequate, stable, within 10 AIC units), and the four spike limits pi/2N, pi/N, 2pi/N, 4pi/N.

## Search (new)
Two independent searches per fit, each with its own random numbers and its own lower-order solutions:
random starts, pole-placed starts, a pole pair added to lower-order solutions, repeated perturbation of
the best solution, and a second pass from higher orders down to lower ones.

## Stable (made stricter)
The two searches agree within 0.25 in the objective and 0.003 ms/yr in the limit, AND the AIC is not more
than 0.25 above the earlier runs' best, AND not more than 0.25 above the AIC found at a stricter spike limit.

## Use of the results
These results replace the earlier model search in full, whether limits go up or down.
Nothing is chosen for the number it gives. Unstable fits are listed, not dropped silently.
If best-supported fits change, their bootstrap intervals are redone.
