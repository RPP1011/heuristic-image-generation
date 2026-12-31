# Can three observations predict the outline of a fourth?

The [previous test](../transport/README.md) found little agreement in
fine edges across independent examples. Keep the earlier registration.
Separate occupancy that repeats across photographs from the signed detail
of a particular pose. Keep all 475 [original triples and reflections](../run/recurrence),
all backgrounds and the [original vocabulary, eight-shot lessons and prompts](../run/discovery/challenge.json).
No noun-specific rules, evaluation masks, category information, neural
synthesis, pasted patches or choosing an output with a reader.

## Predict another observation before seeing it

For each word, use only inferred foreground supports learned from the
original RGB, speech and pointing. Center each support at the middle
of its extent and scale the longer side to the same length. Preserve
aspect ratio. The orientation cue is vertical, with reflection in the
other axis marginalized. Use all other observations of the same word
outside a source triple as training targets. These estimates can be
wrong and correlated. The earlier proposals were also used to choose
the triples. Treat the fit as a training calculation only.

Learn one regularized linear predictor of occupancy per normalized
cell, using shape agreement, signed distance, aspect, cell position and
interactions. Give each original word equal weight. Fit shared weights
once on the 64 original terms. Use each 16-word lesson's own three-source
poses without changing shared coefficients or original codes. All lesson
inputs must be among the original eight photos per word. Average pose
predictions using the actual sampling weights. Make a second prediction
per word with the finalized pose coverage that the decoder will use.
Commit forecasts and both generation rules before scoring.

Test on the next disjoint COCO train shard, index 15. Give the predictor
only a word. No part of the fourth image, location, aspect, category
inventory of a test photo or mask is an input. Evaluate every eligible
non-crowd instance of every matching single term using original COCO
polygons normalized to a square canvas by the same rule. Exclude only
missing or degenerate outlines. Report all counts, absent terms and
all lesson coverage. The target coordinate normalization is for scoring
alone. It removes position and absolute size. This is a forecast of a
different instance of the noun, not the next view of a tracked instance.

Compare a shared average of all original word forecasts, a cyclic
exchange within original or lesson words, the mean of three raw
supports, previous generated silhouettes, the updated silhouettes,
and the learned prediction. Report mean squared probability error
(Brier score), soft intersection over union, and intersection over
union at half probability. Average within image and term, then within
term and equally across terms. Report per-word results, original and
lesson subsets, and paired pointwise 95% intervals from 4,000 word
resamples at seed 734721. Credit the word evidence only if Brier
improvement has positive lower limits over shared and exchanged forecasts.
Require a positive lower limit over the raw mean and previous silhouettes
for a better probability estimate, and over previous silhouettes for
a better decoded shape distribution. No annotation feedback into the model.

## Carry the same evidence into generation

Use earlier registration and compute a gently regularized outline from
signed distances, using the forecast to resolve uncertain boundaries.
Retain pose variation. For the first intervention retain the earlier
color mixing. For the second, separate the large-scale color field from
oriented detail. Estimate one consistent direction through the three
observations across neighboring frequencies instead of boosting each
high-contrast edge independently. Keep all observation weights positive.
Hold the entire geometry and the regions fixed across both materials.

Preserve all 520 complete images for both new fits and the earlier fit.
Check the 256 original programs with and without lessons, 100 reversal
pairs, all 32 reference attempts per fit, word-level silhouette change,
image statistics, source resemblance, and every [local edit](../affinity/EDITS.md).
Inspect every gallery against [DreamLite2](../quality/PROTOCOL.md).
A successful forecast or sharper edges cannot establish parity.
Keep a hand-written decoder case, allow direct coordinate edits and
allow changing material at the edited coordinates. No human reviews
below the minimum bar.
