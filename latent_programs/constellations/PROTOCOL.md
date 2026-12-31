# Can the relative positions of nearby features help recover missing parts?

The [previous experiment](../coherence/README.md) found little agreement
between fine details even with three well localized contributors.
The [earlier matcher](../transport/README.md) averaged away some informative
correspondences. Here we test whether local configurations of edges match
better than isolated descriptors. Keep the earlier learned similarity
weights frozen. The operation is to inspect the destination predicted for
any point, even inside a hidden stripe, then use the same matching rule
in the generator and move a linked region while keeping its neighbors
fixed. No neural features, pasted examples, noun geometry, test annotations
or scene selection by a reader.

## Validation on full photos

Use all pairs of the large validation split of SPair-71k. Record any
overlap with the earlier test images by SHA-256 and separately report
pairs without either earlier image. No validation images enter training.
Use the [earlier evaluation protocol](../transport/PROTOCOL.md) with
full RGB only, at 128 square. The matcher receives neither landmarks nor
category, object box, mask, pose or flip. Save the fields for every site
before accessing this split's annotations. Sample all landmarks, with no
visibility filtering beyond the supplied pairs. Average within pair and
then within category. Use pointwise paired 95% intervals, resampling
categories 4,000 times at seed 734721. The primary threshold is 10% of
the longer target box side. Report 5%, 20% and normalized error as well.

Use two settings. In the first, both images are complete. In the second,
erase a vertical stripe of exactly 32 columns in the source image before
computing any features. Cycle among the four disjoint bands using the
pair index modulo four. Fill with the mean of the remaining pixels.
Report only source landmarks inside that stripe for the primary hidden
test, plus those outside separately. Use the same pairwise scoring with
empty pairs and categories explicitly counted. No ground truth locations
or matches are revealed for prediction. A stripe is simulated missing
evidence, not a physical occlusion.

Compare normalized coordinates, the [previous direct and smooth
estimates](../transport/match.py), and our new rule. The rule scores
possible matches by whether surrounding matches agree with their
relative positions, allows a common reflection inferred from RGB and
uses local interpolation around the winning displacement. Remove the
new positional support, displace that support without moving local
appearance and disable reflection in separate controls. Freeze these
methods before scoring. For each setting require a positive lower
bound on the primary gain over both previous learned rules and
coordinates. To attribute gains to neighborhood geometry also require
positive lower bounds over removed and displaced support, and to credit
reflection require an advantage over disabling it. Preserve failures.
These tests evaluate correspondence across images, not persistent
physical identity or natural occlusion recovery.

## Synthesis

Use the earlier structural fit's 475 triples and orientation choices
as the starting point. Keep all candidate IDs, number of poses,
backgrounds, prompt grammar, spatial rules and seeds fixed. Use relative
feature geometry for registration and membership, then refine nearby
edges on RGB before fitting the same quantized primitives. Compare
previous, new registration with previous material rule, and new
registration with new material rule. Keep geometry identical between
the latter two. Require three distinct positive contributors at every
pose. Measure signed interior agreement at the three [existing scales](../transport/DETAIL.md)
on common eroded interiors. Report raw and aligned results and require
positive paired improvement at all scales over the earlier registration
to credit the change. Give terms equal weight and use the same intervals.

Preserve direct hand editing and JSON replay. Verify enabling the 16
eight-example lessons leaves 256 base programs unchanged. Exercise
[the 520 frozen scenes](../discovery/PROTOCOL.md), pair reversals and
[local edits](../affinity/EDITS.md). Compare source resemblance, outlines,
region sizes and image statistics. Attempt all 32 reference captions
per fit and compare the complete unselected galleries against
[DreamLite2](../quality/PROTOCOL.md). No score replaces visual quality.
Do not solicit annotations while below that bar.
