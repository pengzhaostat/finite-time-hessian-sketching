# Tecator duplicate-row rule, before any Tecator CV fit

The prespecified screen stopped before fitting Tecator because its 215-row
export contains 22 pairs of exactly identical predictor rows. Inspection
found that all three response values are also exactly identical within
every pair. No Tecator validation score or optimizer outcome has been seen.

For the Tecator continuation, retain the first occurrence of each exact
predictor/response row and preserve the original row order. This yields
193 unique observations. Record all original-to-retained row indices and
the removed rows; use the same frozen 80/20 split, three five-fold CV
permutations, penalty grid, and eligibility rule on these unique observations.
Do not remove approximate duplicates, unusual observations, or any row on
the basis of predictive error. If identical X rows have unequal Y, stop and
require a separate grouped-observation model rather than average labels.

All three responses (Fat, Water, Protein) remain in the screen. The initial
four datasets' frozen outputs remain unchanged, and Tecator is recorded in
its own continuation directory. This prevents duplicate copies from landing
on both sides of a validation split without choosing cases by performance.
