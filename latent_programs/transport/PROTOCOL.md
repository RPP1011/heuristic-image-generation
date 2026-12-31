# Do part matches transfer between independent photographs?

[Matching local texture](../seams/LANDMARKS.md) worked between nearby
video frames. [Combining different objects](../extent/README.md) still
obscured their structure. Test a wider matching field before mixing
colors. Use RGB, timed speech and gestures only. No new human judgments.

## Correspondence

Fit a nonnegative similarity across RGB neighborhoods on the 32
[original video training clips](../run/affinity/split.json). Use only
image-derived tracks that agree forward and backward and distractors
from the same next frame. Give each usable clip equal weight. Build
a dense field from similarities, favor matches strong in both
directions and fit locally consistent displacements. Keep the method
shared across categories. No training on the benchmark or the 16 lessons.

Use the full large test split of [SPair-71k](https://cvlab.postech.ac.kr/research/SPair/),
12,234 ordered pairs in 18 categories. Give the matcher RGB only, with
each full image independently resampled to a 128 × 128 grid. No category,
object crop, mask, box, keypoint or initial match enters the matcher.
Do not use the benchmark's training data. Save all predicted fields
before opening test annotations. Compare unchanged normalized coordinates,
OpenCV DIS flow, descriptor matching without displacement consensus,
uniform descriptor weights with consensus, scrambled destination
descriptors with consensus and the full method. Apply no oracle flip.
The supplied pair list conditions the test on a possible correspondence.

Evaluate the location assigned to every annotated source point. Use
the annotated destination box's longer side in original image units.
Report fractions correct at 5%, 10% and 20% of that length, and mean
normalized Euclidean error. Average landmarks per pair, pairs per
category and categories equally. Also give pair-weighted results. Save
every prediction, exclusion, category result and paired pointwise 95%
interval from 4,000 category resamples at seed 734721. Require a positive
lower bound for 10% accuracy gain over coordinates, DIS and scrambled
matches to credit transfer. Additionally require positive lower bounds
over direct matching and uniform weights to attribute gains to consensus
and learned weights respectively. Do not infer persistence through
occlusion or object identity from this benchmark.

## Generation

Return to [the structural fit](../recurrence/README.md) before the
failed size constraint. Keep every one of its 475 source triples,
reflections, inferred supports and background programs. Condition 1
uses the learned displacement field in registration and re-estimates
the editable bindings. Condition 2 keeps this geometry and uses
agreement across matches when synthesizing material. Require all
three observations to contribute to a pose, with no extracted patch or
raw observation available to the generator. No noun-specific rule,
classifier or reader selects a generated image. Retain a manual
program and a switch between materials that keeps geometry edits.

Keep every full image in all three conditions across the fixed 520
prompts. Check 256 original programs with and without the eight-shot
lessons. Verify subject geometry on 100 pair reversals. Report outline
distances, region sizes, image statistics and source resemblance, with
intervals by word or pair. Repeat the [largest region edit](../affinity/EDITS.md)
on every final scene. Report all 32 attempts per fit at the [reference
descriptions](../quality/reference.json), including unsupported ones.
Compare complete galleries against the [DreamLite2 minimum](../quality/PROTOCOL.md).
No benchmark score clears this requirement.
