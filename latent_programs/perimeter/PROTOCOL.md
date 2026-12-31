# Can other observations recover a clipped outline?

Keep the [recent single-grid generator](../harmonics/README.md) and
[pose groups](../claims/README.md) fixed. The old estimated extent sets
the crop before alignment. In a region far from every registered boundary,
the first signed distance has 0.62 of the vote. Two other sources can
agree about a missing part yet fail to add it. Reopen the contour decision
in the original full photograph and test a different registration leader.
A person can compare the same group with these switches on or off, remove
a recovered region, or move a linked part and solve the scene again.

## Intervention before the crop

Use all 475 groups of three, 379 for the 64 existing words and 96 for
the 16 lessons. Treat each photograph in turn as the subject of a query.
These are different observations associated with a word. They need not
depict the same instance or even the same thing. Retain the exact earlier
source IDs, poses, mirror flags, lexical evidence, sampling probabilities
and settings throughout. All shared weights stay frozen and a lesson
keeps only its eight allowed observations. No raw source, generated
pixel, identity rule or assessment label may guide sampling.

1. Start with the previous outline from the competing mention estimates.
2. On the uncropped RGB preview, use local interior and surrounding
   color evidence, agreement with the pointed term and margins against
   competitors. Minimize a binary contour energy with weights derived
   from adjacent RGB differences. Permit growth and shrinkage. Keep
   connected pieces that touch the original interior. Record fallbacks.
3. Supply two other independently estimated supports, in coordinates
   relative to the original box center and longest dimension, using
   the existing reflections. Measure agreement and contradiction
   near a possible boundary. Apply the same local graph cut. Use a
   negative control with both spatial fields turned a quarter turn.
   No predictors use the true boundary.
4. Separately allow any one of the same three observations to lead
   registration. Favor supported contours with visible RGB boundaries,
   little contact with the image edge, stronger term evidence and
   agreement with the other observations. Do this before estimating
   pose values. Keep all three sources, fixed numerical blending,
   mesh bounds, region binding and quantization rules. Keep failures.

## Tests and controls

Freeze full resolutions, mask predictions, changes in role and all
weights before evaluation. For the existing 64 words, use previous
32-square COCO category masks only in a separate scoring process.
A category may have several instances. Keep all annotated queries
and report missing coverage. These are training-source diagnostics,
never an independent recognition test. Report precision, recall,
intersection over union, area and fraction in other annotated objects
on prior, local, rotated and aligned estimates. Also project the
actual generated silhouette through the registration map into the
lead photo. Keep the same 32-square assessment grid, report
precision and intersection over union, and account for off-frame
contributions. Report the effect of changing leaders on the common
set of poses with all three categories available. Include occupancy
changes and per-pose scores. A gain in shape recovery requires
positive lower paired limits in intersection over union and recall
over prior. For evidence of specific transfer require the same
relative to local and rotated estimates. A decline in precision
or increase in contamination is a competing failure.

Average within word first, using unique photo and word units within
each word for the pre-crop test by averaging repeated requests.
Average poses within word for the lead test. Use 4,000 paired resamples
over words with seed 734721. No label-guided changes to source choices,
parameters, weights or thresholds. Preserve all results.

## Generation

Keep the [520 tasks](../discovery/PROTOCOL.md), paired reversals and
the [minimum visual bar](../quality/PROTOCOL.md) unchanged. Archive
the previous version and full new trials for local, aligned, and
aligned with new leader. The rotated intervention is a geometry-only
control. Test retention with lesson entries disabled, stable measurements
for all 100 pair reversals, order invariance of the solver inputs, hand
edits, all 32 reference attempts and exact replay. Inspect unselected
sheets, first six opaque IDs and four fixed detailed prompts. Measure
the previously frozen visual diagnostics and source resemblance.
Keep the one decoder free of compositing, layers and postprocessing.
No human annotation below the quality gate.
