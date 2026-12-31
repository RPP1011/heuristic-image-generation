# Follow-up after the pairing and pose results

These are exploratory checks, using observations already studied.
Keep all forecasts, poses and the one-time evaluation unchanged.
No further testing of variants on shard 17.

1. Withhold each photo's fold from its own comparison. For each original
word rank its training observations by previous score, by that score plus
the frozen 1.6 times memory advantage and by memory advantage alone.
Freeze the highest quarter, rounded up. Separately take the actual
leading observations of the previous and memory poses, including repeats.
2. On the existing assessment masks test whether the pointed cell lies
on the intended category, what fraction of the category lies in the
candidate, and overlap outside radius 0.18 of the width of the 32-cell
grid around the pointer. Report all rows with missing targets given zero
credit, then rows with known targets. For the latter, compare leaders
only when both have a target mask. Re-rank quarter pools after excluding
unknowns. Report empty far regions separately, give those zero credit
for outside recall and use zero for empty unions. Bootstrap mean paired
changes by word. A good gesture match need not predict a good outline.
3. Check a speed optimization for the existing all-example comparison.
Precompute each class mean of each normalized block. Do not normalize
the means again. Compare the resulting scores against the original
sums for every available same-photo alternative on the development
panels. Time both scoring kernels with the same precomputed descriptors
and all 80 alternatives. Report simple matrix multiplication and the
extra cost of keeping the memory, without claiming a rendering speedup.
