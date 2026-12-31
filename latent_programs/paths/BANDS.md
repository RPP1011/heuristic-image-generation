# Do local detail weights help select the subject?

After seeing the [coarse bounds](BOUNDS.md), compare the middle and
fine band weights to constant per-source weights on the same 379
original poses in both the previous and path fits. This is a
retrospective audit. Do not change any images, weights or rankings.
Use category masks only for evaluation. No lesson masks.

For each occupied surface sample count the fraction of the coefficient
mass from the named category. Contrast each band with the result of
replacing its coefficients by their means over that pose. This gives
the expected result under a random spatial permutation of the weight
triplets, keeping their marginal strength and order fixed. Compare also
to the actual coarse weights at the same sites. Count the fraction of
sites at which the first source has the largest coefficient and its
mean mass. Report the share of mass landing on verified targets, not
the share of output energy. Correlated pixels, band filtering, gain
and clipping preclude that interpretation.

For a spatial breakdown use the 9 × 9 erosion from the original
fit. Compare locations at least four pixels inside to the remaining
rim. Give missing masks zero credit and repeat with all three masks
known. For both versions report sites without any target and sites
with all three, plus the coverage difference between interior and rim.
Use only poses with both regions for that difference. Preserve separate
denominators and use the same word means and paired 95% intervals.
Inspection should expose the actual triplet under a cursor, each
source's evaluation bit or unknown, and the sensitivity of measured
coverage to different assignments. No intervention using evaluation
bits belongs in generation.
