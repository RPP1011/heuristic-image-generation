# Can a word recover parts that every extent missed?

The [retrospective bounds](../contrastive/README.md) show that none
of our earlier boundary rules reach about one third of the labeled
object area. Test a source of evidence that can score every location,
including a disconnected component. This is a development test of a
possible ingredient for generation. It cannot establish physical part
identity. Keep the earlier generator if the evidence fails.

For each of the same 3,052 observation pairs, use the prior word
support at 32 × 32 to index 16 foreground and 16 background patch
descriptors. Use RGB, local contrast, oriented edges and differences in
color from the photo mean. No held-out mask or target image is used to
build the index. Use the same number of sites per observation per class.
Keep empty masks in the counts. For each query use at most eight other
photos of the term, independent of the query image. Use the next original
word in lexical order as a negative control, with the same number of
photos. For lesson words cycle among the original terms. Use a fixed
hash ordering of photos and record all reference IDs. The shared weights
remain fixed. No photo or label is used for generation via retrieval.

For every cell of an entire new photograph, compute the difference in
nearest descriptor similarity to foreground versus background within
each reference. Average across references. Compare the matched word
with the exchanged word, with distance to the earlier estimate and
with local affinity to the current estimate. Local affinity uses
foreground and distant background points in the query. Report the
matched and exchanged scores separately and also their equal-weight
combination with local affinity. Use the same sites for both combinations.
Seal 8-bit or 16-bit signed evidence for all queries on shards 13, 16
and 14 before the evaluation join.

Primary question on each shard, can the method rank target cells above
non-target cells **outside the union of all the earlier estimates**?
Use the [extended panels](../contrastive/limits.py). Compare within
one-cell Euclidean distance bands from the old mask, rounding down.
Use the average of comparisons across eligible cell pairs, including
half credit for ties. Average queries within photos and then average
photos. Exclude strata without both classes, report all attrition and
keep every query. Require matched word above 50%, above exchange and
combined above both local and exchange plus local on every shard, with
paired 95% lower limits above zero for each test. Use 4,000 bootstrap
resamples of photos at seed 734721. Report the easier unrestricted
ranking outside the union separately.

Test a budgeted edit with no label input. Add the highest scoring
unoccupied cells, up to 20% of the earlier area rounded up, with at
least one cell when empty. Use only the earlier estimate at inference.
Compare every score at the same budget, including distance alone. Seal
actual additions before scoring. Measure target recovery, rival cost
and overlap, including all matched queries and size bands. Advance to
another renderer fit only if the ranking tests pass and the combined
estimate improves overlap over the original and all other expansion
rules on all three panels, with paired 95% lower limits above zero and
no increase in the share of added cells on other objects compared to
local alone. Do not fit or choose images using evaluation labels.
