# Can we keep different objects and poses apart before combining colors?

The [previous study](../profiles/README.md) blurred away distinctive shape.
Wrong subjects, attached bystanders and doubled edges are still visible.
Return to the [earlier source pool](../recurrence/PROTOCOL.md) and try two
changes. The user operation is to generate the same prompt and seed in
each condition, select a linked region and move it without moving
unrelated cells. Preserve manual scene construction and one shared
decoder. No reader, labels, cutouts, category-specific rules, new human
judgments or selection on rendered images.

## Ownership across narrations

Use original training photos, timed speech and gestures only. For each
original word mentioned in different records of a photo, use one
record to predict locations that another record associates with that
word versus other content in the photo. These are noisy observations.
The same person could have made multiple records. Use only original
terms as positive names and exclude the 16 lesson terms from training
rivals. Make no per-word changes to shared coefficients. Derive evidence
from spatial offset, intervening RGB boundaries, color, texture and
competition from nearby gestures at other times. Fit a shared regularized
linear ranking rule, averaging within photo before combining photos.

Use the rule to refine each previously inferred support. Compare the
unchanged support, the learned preference without competing gestures,
the learned preference with competing gestures shifted by half a frame
and the full estimate. Compare on the next disjoint COCO training shard
16. Use RGB and timed narrations, with masks and categories reserved for
evaluation. Save all proposals before reading their labels. Test the
rule's ranking directly on all eligible repeated records. Require
positive lower limits of paired improvement in ranking over spatial
proximity and the rule without competition. For localization require
positive paired changes in precision and overlap and a reduction in
other-category wins over the previous mask. Also require an overlap
gain over both controls to credit rival locations. Use [the established
grid and size bands](../seams/DIAGNOSIS.md). Include misses and missing
names. Average within photo, then give each photo equal weight.
All intervals here and below are paired pointwise 95% intervals from
4,000 resamples at seed 734721.

## Poses and generation

1. Retain the previous [regrouped model](../run/recurrence).
2. Refine object support in its fixed triples, retaining every source
   ID and reflection. Keep the original registration and material model.
3. Retain the refined supports and refit the triples. Score all three
   pairwise agreements in one consistent orientation. Use support,
   interior color, texture and edge arrangement at multiple scales.
   Discourage assigning the same evidence to many poses. Recompute
   registration and materials only after grouping. Use only the original
   candidate pool. Require three distinct observations with positive
   contributions per pose and the same number of modes per term.

Evaluate the chosen triples on a separate [source trace](../provenance/PROTOCOL.md).
Freeze per-pixel sites, weights and generators first. Measure the
fraction landing on the named subject, another object, neither or an
unknown source for all original 379 poses and fixed draws. Require a
positive lower bound for target share improvement and reduction of
other-object share to credit each change. This retrospective test
cannot establish recognition. Also measure [signed interior detail](../transport/DETAIL.md)
at all three scales using each pose's own eroded support, with paired
word intervals. Require higher post-registration signed agreement
at every scale to credit pose coherence. Do not feed outcomes back.

Keep every background, prompt, seed, placement rule and quantization
method fixed. Generate all 520 scenes in each condition and attempt
all 32 reference descriptions. Confirm the 256 original programs per
new fit survive enabling the 16 eight-shot lessons unchanged. Test 100
pair reversals, [all 520 edits](../affinity/EDITS.md), direct geometry
and JSON replay. Report source resemblance, silhouettes and full image
diagnostics with word or pair intervals. Inspect all galleries against
[DreamLite2](../quality/PROTOCOL.md). Preserve failures and avoid
human annotation below that minimum.
