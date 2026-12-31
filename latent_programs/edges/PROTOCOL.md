# Can repeated appearance tell us which side of an edge belongs to an object?

The [growth experiment](../reach/README.md) helped rank missing cells but
incurred a high cost on other objects. Keep its complete patch predictions
and stop forcing expansion. Test both ownership and the decision to
change an outline. This is a development study on the same COCO 2017
train photographs with Localized Narratives. Use all queries of shards
13, 16 and 14, with the same exclusions for retrospective evaluation.

## Decisions fixed before looking at the new outcomes

Use RGB, earlier extents and already recorded reference contrasts.
Within four cells of a boundary, consider horizontal and vertical
neighbors. For each step across an edge, test the signed difference
of evidence across the two cells against the direction given by the
evaluation mask. Include ties at one half. Also test the absolute
difference for recognizing a crossing versus no crossing. Report the
subset where the original estimate treats the two sides as the same.
Contrast all signed scores with distance alone, affinity within the
current image and a matched number of other-word photos. Use all
adjacencies in this band, including weak edges.

Use an image graph with contrast-sensitive links and a penalty
for leaving the initial estimate that grows with distance. Compare
the earlier mask, spatial graph alone, graph plus local appearance,
graph plus local and exchanged appearance, and graph plus local and
same-word appearance. The rule can add, remove or keep any cell in the
band. Outside the band retain the initial estimate. Test empty and
full estimates as exact no-ops. Keep one interior anchor in the mask.
Do not choose a version using the answers.

Freeze all forecasts and the source predictions before scoring. Join
the exact eligible masks in a separate step. Aggregate by photo on the
full matches and old small, medium and large bands. Record empty inputs,
unchanged forecasts, all per-query scores and all failures. Use 4,000
paired photo bootstrap samples at seed 734721 for pointwise 95%
intervals. Require an advantage for combined over local and exchanged
on direction at previously undetected crossings, and for combined over
all four other rules on intersection over union on the full sets. Also
require no increase in the wrong-category rate over the initial mask.
Use positive lower bounds on all required advantages on all three sets.

## Generation experiment

Independently of the result, carry this new two-way rule into one
experimental generator from the original 3,052 inferred regions. For
source photos remove the individual query ID from all reference
pools. Preserve full preview edges wherever a cell did not change.
Use exactly the [previous grouping](../distinctive/README.md) with
three distinct positive contributors, the existing registration,
quantization, renderer, contexts, learned placement and all 475 poses.
No refit of shared weights. Preserve all learned geometry controls.
Compare against that generator and [exclusion](../contrastive/README.md).
Archive poses and trace hashes before source evaluation. To credit
source assignment require higher named and lower rival material share
with paired 95% word intervals excluding zero against both controls.

Retain all 520 unselected images, the 32 reference attempts, all
reversals, each lesson and each deterministic region move. Verify
that adding lessons leaves earlier scenes unchanged. Include per-pose
detail, source resemblance, unselected comparisons, a manual state,
browser undo and Python replay. Keep unsuccessful variants separate.
Continue to use the [DreamLite2 standard](../quality/PROTOCOL.md) and
defer human review while below it.
