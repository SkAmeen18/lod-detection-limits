# Surrogate test, rerun (written before this rerun)

Honest note: written AFTER seeing the first surrogate test. The paper must say so.

Why: in the first test the AR(15) optimiser (30 random starts) ended 1.9 (1984) and 5.5 (1990) AIC units
above the week 2 fit on the real data.

1. Unchanged: data (AOH residual, seasonal bands excluded, from 1984 and 1990), the GGM spectrum used to
   simulate, the 100 simulated series per start year (same seeds), the spike limit pi/N, fit.py.
2. Changed: the optimiser only. AR(15) is reached through AR1,2,3,5,7,10,12, each started from the lower
   orders (as in week 2) and random starts (15 per order, 30 for AR15). This is repeated 12 times with
   independent seeds and the best is kept. GGM uses 80 starts.
3. The real data and every simulated series get exactly the same search.
4. Reported whatever they show, per start year: AIC gain of AR(15) over GGM for the real data; number of
   surrogates on the spike limit; median and 95th percentile of their gain; number with gain >= real;
   p = (that number + 1) / (101).
5. "Reaching the spike limit is not evidence of a peak" is kept only if at least half of the surrogates
   reach it in both start years.
6. Seen before writing: test searches on the real data only, which reached AIC -2552.96 (1984) and
   -2247.62 (1990). No surrogate had been refitted with the new search.
