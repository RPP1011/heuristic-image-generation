# Can a second narrator teach the model where one object ends?

The [previous failure analysis](../affinity/DIAGNOSIS.md) found that
433 of 564 very low overlap estimates included a pointer that touched the
target. Test an alternative to expanding the whole gesture. Build several
explanations from an utterance, including short intervals where the
speaker may have pointed at one surface. Fit a shared rule that predicts
which explanation will agree with an independent narration of the same
word and image. Only preexisting timed speech, gestures and RGB enter
training. Never access a mask, category or simulator geometry during
fitting or generation. Do not ask for new judgments.

## Training and controls

Use only the [original training IDs](../run/discovery/challenge.json).
Among photos narrated more than once, find instances where different
records utter the same original target term and have aligned gestures.
Use the existing event priority within each narration. Hold each record
out in turn as the input gesture and average the spatial evidence from
the other records for that term. Different narration records may come
from the same person. Use no person metadata. Treat all gestures as
noisy evidence. Fit a shared linear ranking among candidate regions
within each event using equal total weight per photo. Fit no per-word
coefficient and no shared weight from the new lessons. Freeze the
solution, data split, scoring and all prediction code before evaluation.

## Evaluation

Use all RGB images and narrated queries from the next disjoint COCO
train shard, index 8. Use the same 80 terms, event priority, mask
evaluator, 32 × 32 grid and exact-name union as [before](../affinity/PROTOCOL.md).
Freeze all predictions before accessing test annotations. Publish all
matches, exclusions, candidate choices and intervals. Compare the
full learned ranker with the previous motion-based estimator, original
whole stroke, a size-only intervention using the same ranking rule on
the two whole-stroke scales, a uniform blend of all proposals and
reversed scores. The size intervention cannot change the time interval.
Also compare with discarding the learned coefficients and using just
the most time-concentrated gesture at the original scale.

Primary measure is intersection over union with photo as the unit.
Require positive lower paired 95% confidence limits against the previous
motion-based estimator, size-only intervention and uniform blend before
crediting learned choice among gesture segments. Report precision,
recall, centroid hit and very low overlap (less than .10), diagnostic
only. Bootstrap 4,000 times with seed 734721 throughout, resampling
photos, words or unordered pairs as appropriate.

## Generation

Use the full method regardless of the outcome. Keep the same source
eligibility and priority, alignment, motion grouping, material rules,
context, spatial coefficients, random draws and shared renderer as
[the previous study](../affinity/README.md). Change the foreground
estimate entering mode fitting. Keep three distinct sources with
positive weights in each mode. Check all 256 programs before and after
the 16 lessons. Report which earlier sources change. Test the same
[linked region edit](../affinity/EDITS.md) on all 520 scenes. Include
a manual example, offline editor, all unselected images, previous and
new prompt comparisons, source resemblance, silhouette diversity, grid
and image diagnostics, and the eight reference descriptions across four
seeds. Preserve failed cases. The [DreamLite2 requirement](../quality/PROTOCOL.md)
remains the minimum before any human evaluation. No metric, appealing
subset or location result can clear it. Do not rank generated images.
