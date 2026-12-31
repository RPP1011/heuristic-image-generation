# Can a global boundary follow the image when the pointing estimate fails?

The [previous study](../gestures/README.md) often returned the pointing
prior exactly. Even where it did not, changing the three photos selected
to describe an object moved outlines substantially. The previous gesture
ranking failed its localization test. Return to the earlier, better
performing [motion method](../affinity/README.md) as the baseline.
Keep its exact triples, order, reflections, mixing algorithm, timing,
planner, relations, renderer and seeds. Change the inferred boundaries
before registration. Hold all trained shared coefficients fixed in this
study. Apply the change across all 475 modes without noun conditions.

## Prediction

Use the previous motion estimate and the timed stroke. Optimize a
single binary foreground over a pixel graph. Favor nearby pixels of
similar appearance staying together. Estimate colors of likely inside
and outside samples from the RGB and soft assignments for this photo.
There is no cross-photo supervised segmenter. Test these controls with
the same full set of spoken terms.

- Original whole-stroke partition. Record when it returns the exact
  gesture prior, before any optimization. This is the fallback subgroup.
- Previous motion-based estimator.
- Graph with the edge weights flattened to a common value.
- Graph with edge weights moved by half an image in each dimension.
- Graph with only the spatial unary evidence, leaving image edges intact.
- Full graph with appearance evidence and registered edges.

Use disjoint shard 9 of the same RGB collection, reading only IDs,
RGB, timed words and pointing. Use every query and match by the same
[scoring rule](../contours/score.py) after all predictions are frozen.
Preserve area exclusions and exact names. Require a positive lower 95%
paired limit for mean intersection over union against the previous motion
model, flat and shifted controls to credit edge placement. Test the
whole-stroke fallback subset separately against the motion model,
averaging within eligible photos. Report precision, recall and centroid
hits. Also report boundary F1 within one cell on the 32 × 32 grid,
using inner boundaries under 8-neighbor erosion with outside treated as
background. A gain in these diagnostics alone cannot satisfy the primary
test. No polygon enters generation or fitting.

## Generation

Publish the full [520 scenes](../run/discovery/key.json), including
failures, and the 32 attempts at the [paper descriptions](../quality/reference.json).
Use the full graph for generation regardless of the result. Compare
silhouette changes with fixed contributors. Measure source resemblance
and the same full-frame, retention and [linked edit](../affinity/EDITS.md)
checks. No optional lighting, learned readout or image selection. Keep
the [visual requirement](../quality/PROTOCOL.md) and defer human
annotation. All intervals use 4,000 bootstrap draws with seed 734721
on photos, terms or unordered pairs. This is a development comparison.
