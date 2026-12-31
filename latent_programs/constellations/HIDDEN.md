# Can visible displacements fill the gap?

The [first test](PROTOCOL.md) helped on visible points. The target
location of a landmark behind a stripe remained as uncertain as before.
Test an additional rule without changing any fitted generator. Within
a photo pair, visible source points predict nearby displacements.
Estimate reliability from appearance, matching ambiguity and local
displacement agreement. Use robust spatial regression to propagate
those observations to a missing region. Infer low texture from the
observed source. No occlusion flags, keypoints or category information
may enter the rule.

Use 2,048 previously untested SPair-71k large training-list pairs as a
new evaluation set only. Never learn parameters from them. Discard
pairs with either JPEG hash in the earlier validation or test set or
in generator training. Rank eligible pair IDs by SHA-256 of the UTF-8
string formed from "fill-v1/" and the exact list entry, take the first
2,048 and keep that order. Replace a horizontal quarter of the source
in each pair by the mean of the remaining pixels. Cycle through four
stripes in array order. This differs from the vertical masks in the
first study. Freeze dense fields before reading these annotations.

Use the [same landmark scoring](PROTOCOL.md) for covered points,
visible points and all points. Compare coordinates, the previous
direct and smooth predictors, the new unfilled matcher, interpolation
without reliability or robust rejection and interpolation with
misplaced evidence. Require a paired gain at the 10% threshold over
every control on hidden points to credit recovery. Require a lower
bound above −0.5 percentage points against unfilled predictions on
visible points for retention. Save every prediction and outcome.
No post hoc switch in the image generator. The stripe is a diagnostic
for a missing observation, not evidence of physical persistence.
