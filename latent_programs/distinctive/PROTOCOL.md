# Which observations should contribute to a new pose?

The [previous ownership audit](../coherence/README.md) showed that
matching similar-looking surfaces can group the wrong objects. Compare
repetition among independent mentions of one word with the prevalence
of the same appearance across other words. A person should be able to
inspect why three observations contributed to a pose, generate a scene
from a prompt and seed, and move a region without changing sibling
coordinates or unrelated pixels.

## Estimate before grouping

Keep the [earlier support estimates](../recurrence/PROTOCOL.md) and candidate
IDs, all 64 original terms, 16 eight-example lessons, shared coefficients,
language rules, observation limits, mode counts, planner and renderer.
Use original RGB, narration and pointing only. No semantic evaluation
labels, simulator information, supplied geometry, neural features, pasted
examples, reader or postselection of images.

For each inferred extent summarize normalized occupancy, distribution of
colors, and the layout of local gradient orientations and contrasts.
For each patch compare its best match per independent photograph with
the same term against best matches in a deterministic sample of the
original vocabulary. Compare whole-extent descriptors too. Ignore the
query photo for all votes. Keep all eight observations per new term
and never use them as references for original terms. The extraction,
kernel and aggregation rules are programmed and shared. No shared refit.
Archive all candidate scores before looking at any evaluation labels.

Compare three generators on the [same challenge](../run/discovery/challenge.json).
Start with the earlier recurrence model. The second changes the grouping
priorities to include generic evidence of a clear and well isolated
extent, using the same masks and appearance alignment. The third adds
the relative recurrence of features with the spoken word. Give priority
to independent support for all three contributors including the lesser
weighted ones. Require three distinct positive observations per pose.
Keep poses editable and the same prior setting for each pose index.
No scoring generated pictures to decide what to include.

## Independent checks on unseen scenes

Test the proposals of the earlier model in the two disjoint development
sets from [recurrence](../run/recurrence/proposals.npz) and
[coherence](../run/coherence/predictions.npz), shards 13 and 16.
Use all events, the published 32-square estimated masks, RGB previews,
and only the reference bank from training. The earlier pointer and word
already influence the estimated extent. This tests which evidence to
trust given those noisy proposals. It is not unpointed localization.
Commit forecasts and fitted generators before evaluating.

For each term rank proposals from different photos using only generic
evidence, generic plus evidence of the next alphabetical word within
the original or lesson split, and generic plus evidence of the actual
word. Use the same coefficients for these checks. Preserve empty proposals
as misses. On the 64 original terms, compare the mean fraction of proposed
pixels on the requested category among the top quarter (round up, tie
break by photo ID). Use the established [grid](../seams/DIAGNOSIS.md).
Use zero for an unavailable exact mask and report those counts. Also
report intersection over union, other-category fraction and missing
fraction. Report the all-proposal baseline. Require positive paired
lower bounds on precision gains over both generic and exchanged on
both shards for an improvement.

Separately give the model an unordered pair of proposals in a photo
and their two spoken names. Predict the assignment by summed evidence.
Compare whole appearance alone, local patches alone, their combination
and the cyclic exchange. Ties receive half credit. Include all pairs,
including overlapping proposals. Aggregate within photo, then average
photos. Report originals, any lesson, and both lessons separately,
with coverage and failures. Require positive lower bounds above chance
and the exchange on both shards to credit each subset. This recovers a
speech association, not a physical part or an object's name from pixels.

## Trace and generate

Seal pose membership, material fractions, source coordinates and
[geometry hashes](../provenance/PROTOCOL.md) before scoring. Check the
379 original poses and fixed draws, and report the [signed agreement](../transport/DETAIL.md)
for all 475. Require an increased material share on the intended object
and a reduction on other objects over both prior and generic rules,
with paired intervals excluding zero. The trace is retrospective.
Use pointwise 95% intervals over 4,000 paired word or photo resamples
at seed 734721 throughout.

Render all 520 scenes per new generator. Preserve 256 programs when
lessons are disabled and 100 pair reversals apart from positions.
Check direct manual construction, all 520 local edits on the last fit,
JSON replay, image statistics and source resemblance. Try all 32 reference
captions and seeds per fit and inspect every full gallery against
[DreamLite2](../quality/PROTOCOL.md). Preserve failures. No proxy passes
the visual standard. No human annotation below the minimum.
