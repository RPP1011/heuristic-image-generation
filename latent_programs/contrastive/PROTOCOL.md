# Can an object be separated from what usually appears beside it?

The [previous study](../distinctive/README.md) found that three aligned
measurements can all land on the wrong object. Change the inputs to
geometry estimation. Keep each triple, order, mirror, rendering rule and
draw from that study's word grouping. A person should be able to switch
between fitted boundaries, inspect the effects of the competing term,
move a linked region and edit cell coordinates directly.

## Evidence and controls

Use the same [original split and eight-example lessons](../run/discovery/challenge.json),
RGB, speech, gestures and frozen shared coefficients. No shared refit,
external features, category annotations, supplied object boundaries,
hand-designed nouns or reading generated images to make decisions.
Compute the existing color and oriented edge statistics for pointed
words, including contextual vocabulary chosen by frequency from the
original narration. Absence always means no exact token in this photo's
narration. A silent speaker cannot establish visual absence.

For each target mention find one other timed term in that photo,
preferring evidence of co-occurrence in the other descriptions, a
distinct pointing location and strong narration cues. Exclude the
query photo from every estimate. Compare contrastive structure and
color where each term was pointed at against elsewhere. For the
conditioned rule exclude references that also mention the other term,
in both directions. For the random control remove the same number
of independent examples by a deterministic permutation. Retain a
minimum of two references. Record ineligible and partial cases.
Do not use any lesson as a reference for a different term. A new
word can appear only in its eight teaching photos.

Compare five estimates on both [earlier development sets](../distinctive/PROTOCOL.md)
and keep all queries and control failures. Start from the archived
32-square extents, refine against RGB with spatial information about
the gesture pair alone, add both terms' appearance with all references,
remove the matched number at random, then use the conditioned pools.
Use identical edge costs and no access to labels. Freeze predictions,
generator rules and source traces before scoring. The two development
sets have been used before. Neither is the final blind test.

Use [existing localization metrics](../seams/DIAGNOSIS.md) and paired
95% intervals over 4,000 photo resamples at seed 734721. Include
statistics on the subset where the conditioned pool changes and both
terms remain estimable. Report size bands, unmatched records and
coverage. Require increased overlap and precision and fewer wrong-object
wins over the old estimate on both sets. To credit exclusion separately,
require a positive lower bound for overlap against both all and random
on eligible queries in both sets. Also test the direct evidence in
nonoverlapping target versus named rival cells, with a half for ties.
Require the same two comparisons there to claim transfer.

## Generation

For the original training measurements use their unrounded preview
extents with the same refinement. Generate with the all-reference
rule and the conditioned rule. Compare both to the published word
grouping (before local material reweighting). Retain 379 original
and 96 lesson poses with exactly three positive contributors per pose.
Use the [same trace](../provenance/PROTOCOL.md) on all original poses
and fixed draws. Require more material on the requested object and
less on rivals with paired word intervals excluding zero against both
controls on the pose panel. Check the 475 poses for aligned detail.

Render every one of the 520 frozen full scenes per new fit. Attempt
the same 32 reference inputs per fit. Assess both full galleries
against [DreamLite2](../quality/PROTOCOL.md). Keep failures. Verify
lesson retention, reversed prompts, all 520 region edits on the
conditioned fit, the hand-written program, JSON replay, appearance
statistics and source resemblance. No human annotation while below
the quality threshold. None of these checks establishes naming.
