# Does the visible surround predict a missing region?

The [earlier layer test](../patchvote/README.md) found that high
word scores survive scrambling. Keep the original [competing word
generator](../claims/README.md), its poses, all three sources,
alignments, appearance basis, outlines, mesh and linked regions
fixed. Change how much each source contributes to each occupied
site. Let the user erase a tile from a directly written pose, see
the evidence used to repair it, and move a region after repair.

## Recovery without the answer

Use the [same photo cohorts](../discovery/PROTOCOL.md) of 2,931
COCO and 400 Open Images photographs. Both sets have been studied.
Treat this as a new development intervention. Use only their RGB5
channels at 32 square. Sample 12 different interior positions per
image independently in raster file order with NumPy seed 68203
restarted per dataset. Each question hides the central 4 by 4
square in an 8 by 8 window. Never use a donor window touching the
hidden pixels. Each question is independent. Supply neither the
location of the strongest internal feature nor its identity.

Use the visible ring of 48 sites, searching for the same relative
positions elsewhere under translation and optional horizontal
or vertical reflection. Match relative RGB and absolute level.
Predict local layer values by discrete harmonic extension from
the immediate boundary. Add a weighted mean of matched residuals
over their corresponding harmonic extensions. Use a fixed shrinkage
of 0.55. Truncate values to their allowed range. Compare to local
extension alone, rotation of just the predicted residual by 180
degrees, and a matching search without reflection. Freeze all
predictions before looking at scores.

Measure mean square error in the RGB5 field. Use the frozen motion
motifs to name the largest signed projection on a centered 4 by 4
gray field. Measure the quadrant with highest internal 2 by 2
luminance variation too. Break ties in row-major order. Report
motif and quadrant hit rates separately and jointly, including
flat fields and a secondary analysis with true gray standard
deviation at least two levels. Average within photo and then
over photos. Require lower paired 95% bounds above zero for both
type and position gains and MSE reduction over local and misplaced
on both datasets. Fix 4,000 paired resamples, seed 734721.
These are local patterns, not a test of returning semantic parts.

## Does the generator mix in the surroundings?

On the 475 prior poses, count registered support in each of the
three source estimates, including lesson terms. Check the prior
state by replay. Source records are inferred from RGB, narration
and pointing. Retain the previous 64 words and 16 additional
words from eight observations each with unchanged shared weights.
No new weight optimization. No neural models, noun rules, pasted
examples or output-based selection. No evaluation masks in any
of the estimates or controls.

At each scale measure the original mixture mass outside each
contributing source's inferred support. Compare these interventions.

* Keep original coefficients.
* Discount the source where it falls outside its own inferred
  outline, using a soft transition. Renormalize locally with
  a uniform floor and a ceiling of 65% per observation.
* Give more evidence to a site when the same occupancy is predicted
  by similar spatial arrangements in the same registered view.
  Hold out that tile's RGB and occupancy in the predictor.
* For the misplaced control rotate just the predicted residual
  inside each tile. Also retain predictions with only local
  extension. These controls require no additional image fitting.

Test whether the actual weight on the requested category rises
without increasing weight on rival categories on all 379 original
poses. Compare outlines vs previous, context vs outlines, local and
misplaced. Score at the same sites using existing assessment masks
only after freezing all estimates. Coarse weight is primary. Report
all three scales, also on completely annotated poses. Average
within word then across words with the same paired intervals as
above. Preserve negative outcomes. A decline in the amount from
outside the inferred shape is by construction and cannot establish
better category ownership.

## Drawing

Keep [the challenge](../discovery/PROTOCOL.md) and
[the quality requirement](../quality/PROTOCOL.md) unchanged.
Render all 520 trials for outline and context alternatives,
preserve the ordering and compare with previous, inspect full
sheets, all 32 reference attempts, all 100 reversal checks, lesson
retention, source resemblance and linked edits in the final version.
Keep the single programmable decoder and bypass the planner in
a manual example. A repair may only set fields inside the missing
tile. Test changes in unobserved target values for leakage.
No human annotation while below the minimum.
