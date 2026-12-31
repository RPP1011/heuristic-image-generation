# Recurring color regions before averaging

Use the frozen list in [partstudy](../../run/partstudy/library.json) only to
identify the 80 words and 3,052 observations. Recover the corresponding RGB
from shards 00 through 05, verify each JPEG against the earlier photo ledger
and localize it with its earlier Recurrence foreground support. No annotations,
pixels from a search engine, neural weights or hand drawn object paths.

Partition globally by photo ID, including photos used by several words. Hold
out IDs whose SHA-256 of the UTF-8 string `149/{id}`, interpreted as an unsigned
big-endian integer, is divisible by 5. 149 was the first nonnegative seed with
at least one query and three fit examples per word, chosen from IDs alone.
There are 2,000 fit photos with 2,418 observations and 524 query photos with
634 observations. The old noisy supports predate this split and the earlier
localizer used the wider collection. The isolation claim concerns the new
fit. The query region is supplied to scoring, so this is a conditional
recognition diagnostic, not a test of detection in a full scene.

Fit one editable program per word. First segment each fit example in its
own frame using its RGB boundaries. Keep connected regions, their contour,
appearance, location relative to the subject and coarse shape descriptors.
Associate these candidates between distinct same-word photos with one-to-one
matches and possible reflection. Choose a coherent observed arrangement
by training evidence alone. Pool corresponding regions after matching.
Do not call a component recurrent unless at least two different photos
support it. Do not serialize pixel grids or add any subject-specific code.
Use the same shared browser renderer for all forecasts. Show all words.
Build an average-first control by extracting regions once on the mean of
the same aligned-frame training samples, before any per-region assignment.

## Locked test

For each held-out region, rank all 80 terms by similarity to the rendered
prototypes. Use the same neutral background in queries and renderings, inferred
foreground only, and the better of direct or horizontally reflected comparison.
Use normalized distances with fixed weights 0.4 silhouette occupancy,
0.3 global color histogram and 0.3 spatial color. Do not learn a classifier
or adjust weights from these results. Report mean reciprocal rank, top one
and top five, with equal weights across words after averaging within each
word. Compare with average-first and a cyclic reassignment within the
64 original and 16 lesson lists. Separately score the proportion of generated
recurrent regions matching a held-out example of the same word versus that
cyclic reassignment. Use 4,000 paired word bootstrap draws at seed 734721
for confidence intervals on gains, report both subsets and preserve failures.
Freeze all fit outputs before opening any held-out crop for scoring.
Check for positive lower bounds on top-one gain against both controls
and on region recurrence versus the shifted control. Classification and
repetition do not establish human recognizability, part identity or generative
generalization beyond these empirical layouts.

## Training-only refinements before scoring

The first development montage overselected high-contrast backgrounds.
I added a leave-one-photo-out specificity term and penalized clipped
outlines. I reduced the squared region rejection distance from 4 to 2.25
after many fit candidates matched nearly every photograph. The root
silhouette is now pooled over the six best associated subjects. Check two
additional ablations to distinguish selection from region pooling. Render
the selected example's vectors alone, then the pooled program omitting
all single-photo regions. Evaluate both under the identical scoring rule.
They are diagnostic additions. Do not select among them on held-out results.
