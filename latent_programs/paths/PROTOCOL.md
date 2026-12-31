# Can chains of visible matches predict a missing region?

The [weight audit](../consensus/DIAGNOSIS.md) found nearly uncorrelated
fine structure and a strong, unjustified reliance on the first observation.
Test whether the *sequence* of relative movements allows a visible region
to support a missing neighbor and whether that can guide one common shape.
A person should be able to inspect the displacement predicted behind a gap,
change which observation a shape bends toward, and move just one bound
region of the resulting subject. No object-specific geometry.

## Predict first

Use the [2,048 previously examined SPair-71k pairs](../constellations/HIDDEN.md)
with the identical horizontal missing quarter. Apply the same operation to
all [32 existing OVIS clips](../run/affinity/split.json) from the test
partition. In each clip use source and destination frame indices (1,3),
(3,1), (6,8), (8,6), zero based. Use a different missing quarter for each,
cycling through quarters in that order. This is a development study.
The withheld pixels are a diagnostic for missing information. This does
not measure natural occlusion or establish persistent part identities.

Work with 128-square RGB only. Keep the learned video descriptor,
the earlier SIFT features and the earlier reflection choice. At each
source site score a lattice of 2D displacements using local evidence.
Propagate that evidence in both directions along rows and columns.
Allow gradual motion and limit the price of a discontinuity. A match
in a blank area must rely on its surroundings. Infer low texture
from RGB. Do not pass the missing stripe coordinates, object mask,
category, box or landmarks into the matcher.

Compare unchanged coordinates, the earlier direct and smooth rules,
unfilled constellation matches and their uniform, misplaced and robust
fills. Also compare the new local scores alone, their propagation with
the displacement evidence assigned to the wrong source positions, and
the new rule with correct positions. Match the extra computation in
the misplaced control. Save all fields to 1/64 pixel before scoring.
Use the earlier frozen fields where available. Keep all outcomes.

## Score

Use [existing landmark scoring](../constellations/PROTOCOL.md) on SPair
with every source point in the missing stripe as the primary subset.
Require higher 10% accuracy than each control, with a positive paired
95% lower bound. Require the lower bound versus the earlier unfilled
matcher on visible points to exceed −0.5 percentage points. For both
datasets sample the target at the predicted locations by bilinear
interpolation, extending the nearest boundary. Measure absolute RGB
error against the withheld pixels and signed luminance gradient cosine
on the interior of the stripe, excluding its first and last rows.
Require lower error and higher cosine than every control on both
datasets with paired intervals excluding zero. Report excursions outside
the photo. These are appearance diagnostics, especially weak for
unrelated instances. Average pairs within category, trials within clip,
and bootstrap categories or clips 4,000 times at seed 734721, pointwise.
No selection based on evaluation outcomes.

## Decode all poses

Use the same three distinct observations, reflection choices, prompt
order, seeds, number of poses and learned layout as the previous
[regrouped model](../consensus/README.md). Compare it to removing
the shared neighbor votes alone, then add the path matcher with
symmetric evidence for choosing the structural reference. Among
the same three observations favor a reference whose estimates
agree with the other two under forward and backward alignment.
Use the bounded projected mesh, same shape and three-band mixture
and one renderer. Save the selected order, scores, actual meshes,
weights and source traces before the annotation join. Do not
use source RGB, labels or reference scores in generation.

Check target share and competing share before and after in the 379
original poses. Require better target share and lower competing share
with paired 95% intervals by word. Also compare first-source target coverage
and signed alignment at the three [prior scales](../transport/DETAIL.md).
Preserve trials even if the matching controls fail. Neither coding fidelity
nor pixel-level agreement establishes recognizable synthesis. The new
fit is experimental. Preserve original-word programs when adding the
16 lessons. Exercise all [520 scenes and 100 reversals](../discovery/PROTOCOL.md),
all [linked edits](../affinity/EDITS.md), hand-written geometry and JSON
replay. Compare to each registered input. Attempt all 32 reference
descriptions and apply the [quality requirement](../quality/PROTOCOL.md).
No user annotation below that minimum.
