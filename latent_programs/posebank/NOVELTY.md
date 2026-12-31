# Geometric novelty of stroke arrangements

Written before inspecting any generated configurations, fitted motion
coefficients or comparison distances. Use only the 48 frozen training
drawings of each noun in `cache/partfirst/train.json`. No test drawings,
name guesses, parameter selection or ranking of the four fixed variants.

## Primary rule

Compare each expanded program with variant zero of the same noun and
with every training drawing of that noun. Require **both** conditions
below. Keep the same cutoffs for all subjects, including single strokes
which cannot demonstrate reconfiguration. Report every result and
the nearest training index. Unit distances below are fractions of the
drawing's RMS radius, unless otherwise indicated.

1. **The relative pose changed.** Use the 64 paired samples per stroke
   with each stroke weighted by the square root of its neutral length.
   Fit a global least-squares similarity from neutral to variant, allowing
   reflection. Separately fit a similarity per stroke using that same
   reflection choice. The RMS projection onto these extra local degrees
   of freedom measures changes in relative positions, angles and sizes.
   Equivalently subtract the squared local residual from the squared
   global residual before taking the square root. Normalize by the
   target RMS radius. Require at least two strokes, a relative pose
   change of at least 0.05 and at least half of the nonglobal squared
   change explained by local similarities. A 5% radius displacement
   is about 3 to 4 pixels for a typical 256-unit sketch. Also report
   the residual curve change separately. The correspondence assumes
   fixed sample indices within a stroke.
2. **The ink differs from all 48 examples.** Integrate the unlabelled
   polylines by arc length, centering and scaling each to unit RMS
   radius. Compare smooth polar ink densities with radial and angular
   bandwidths of 0.08 radius and 0.07 radians, respectively. Use radial
   centers at 0.1 steps through 3.2 and angular harmonics 0 through 32.
   Find the closest rotation in either parity by cross-correlation on
   512 angles. Discount an upper bound on the angular discretization
   error before declaring novelty. Require a minimum Euclidean distance
   of 0.20 between unit-normalized descriptors, equivalent to at most
   0.98 cosine similarity. This guards against near-replays after
   translation, rotation, reflection, scaling and pen reordering.
   Record the neutral score against the same examples for context.

## Controls and limits

Test translated, rotated, reflected and resized exact copies. Check that
pure curve deformation orthogonal to each local similarity and one-stroke
changes cannot pass the first condition. Test a constructed multi-stroke
articulation and a reordered, reversed pen sequence. Compare each noun's
neutral against itself and transformed copies, and test a replay of the
first real training drawing. Do not derive cutoffs from those controls.

As a **secondary** diagnostic, use the observed transforms to reconstruct
the relative configuration of the same neutral strokes. Compare only
observations with at least two matched strokes accounting for at least
half the neutral stroke weight. Report coverage and minimum relative pose
distance, with a 0.05 cutoff and undefined status if nothing is comparable.
An incompletely observed drawing cannot exclude a replay on missing parts.

A variant passing the primary rule changed relative to the neutral pose
and differs geometrically from the training drawings. It could still
imitate a training pose using different curves. Even the secondary
diagnostic depends on uncertain correspondences. None of these checks
establish recognition, physical plausibility, semantic parts or novelty
outside the finite reference set.
