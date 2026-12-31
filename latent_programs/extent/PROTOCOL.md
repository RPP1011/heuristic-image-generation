# Can pointing predict object size? Can derivative agreement reduce ghosting?

The [previous model](../recurrence/README.md) expanded small objects too
far and combined conflicting outlines. Test two interventions in order,
with all pose memberships, background programs, placement, prompts, seeds
and the decoder fixed. Use every [original and lesson term](../run/discovery/challenge.json).
Keep all outputs regardless of the scores. No reader, category, polygon,
simulator state or manual object geometry enters fitting or generation.

## Size

Use repeated narrations on the original training photos only. Predict
how widely another record points while saying the same word. Fit a
shared regularized linear model on log gesture size, using the first
record's timing, context and spread plus a typical spread from other
scenes for the word. Give equal weight to photos and average over the
other records for each input. Records can share a narrator. Keep
lesson words separate, eight examples each, with shared coefficients
frozen. Use the model as a soft area constraint on the same graph as
the previous study. The conversion from spread to area is an explicit
geometric assumption. The regression has no access to true sizes.

Freeze all predictions on the next disjoint COCO train shard, index 14,
before loading annotations. Use all eligible narrated queries with the
[previous mask evaluator](../recurrence/PROTOCOL.md) and size bands.
Compare the graph before structure, the previous structural graph, a
common size, direct gesture spread alone, the trained estimate with
word statistics exchanged cyclically within partition, and the trained
estimate. Test whether log spread prediction transfers to repeated
mentions in this shard against a constant, the input spread and a
word average. Use mean absolute log error. Report all cases.

To credit the constraint require positive paired 95% lower limits for
small-object overlap gain and rival rate reduction versus the structural
graph, plus an overall lower limit for overlap change above −0.5 percentage
points. To credit learning specifically require positive lower limits
for overall overlap against both constant and raw controls and lower
log error than the three spread controls. Report overlap, precision,
recall, centroid hit, boundary F1, rival scores, severe misses, signed
and absolute log area error. Average within photo, then bootstrap
4,000 times with seed 734721. Intervals are pointwise.

## Appearance

Fit two versions of all 475 poses with the new outlines. Keep every
source triple, reflection and layout from the regrouped structural model.
First use the original registered material estimator. Then replace it
with a shared reconstruction that estimates color and derivatives from
three aligned observations, downweights conflicting edges and integrates
the result. Each observation must contribute. Hold opacity, region
bindings, subject positions and sizes exactly fixed for this second
comparison.

Test the material change separately on all eligible photos from the
fresh shard. Use the whole preview resampled to the working grid, no
object labels or estimated masks. Three observations of the same image
have independent subpixel and local registration errors, small lighting
changes and noise at fixed seeds per ID. Measure mean absolute RGB and
horizontal and vertical derivative errors against the unperturbed image.
Compare the ordinary weighted mean, earlier material and new material
under the same full coverage with one region. Require lower paired
95% error limits for improvement over the earlier material in both
measures. This controlled test cannot establish quality on actual
independent observations. Do not use these photos to adjust any parameter.

## Generation

Keep all 520 full renders per variant and the previous baseline. Verify
that the 256 original programs per fit stay identical after adding
lessons. Measure silhouette distances, reversal and visibility invariants,
image statistics and source resemblance. Resample words or pairs as in
the previous study. Preserve editable region and manual geometry checks.
Make all 32 reference attempts in each condition. Compare unselected
galleries to [DreamLite2](../quality/PROTOCOL.md) before considering
human evaluation. Recognition and persistence remain separate open tests.
