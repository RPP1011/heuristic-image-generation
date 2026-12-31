# One feature of the tabby image

This is a development exercise with the [published target](../one_to_one/README.md)
already inspected. The aim is to represent the long sloping edge of the
sunlit sill behind the cat with one editable coordinate system. The feature
and broad search rectangle are chosen by hand. No claim of automatic
object discovery. Do not use the fitted tokens of the cat image to
construct any test image.

Use x in [104,200) and y in [88,140) on the 256 square image. Keep the
central strip x in [136,160) out of all fitting. Estimate a shared line
from darkward vertical gradients, then freeze the line. Fit RGB transverse
profiles in line coordinates from the same visible columns only. Use
piecewise linear color with a few knots in signed pixels. Test in order

1. Two surfaces divided by a horizontal edge at the fitted center height.
2. Same edge following the fitted slope.
3. Add the narrow sunlit band and recessed dark seam. Keep the edge fixed.
4. Test gradual changes in width and tone along the same feature.

Use the unmodified 4 by 4 cell decoder and its shared book. Compile all
materials to one grid. No conditioning pictures, spatially indexed residuals,
overlays or postprocessing in replay. Report the complete small program.
Keep the failed steps. The full image outside the tested feature is
unspecified. Only show valid areas as feature comparisons.

Measure in decoded RGB on the same held columns, in a corridor from 15
pixels above to 6 pixels below the frozen line. Measure front edge location
from the strongest darkward gradient within four pixels of the line and
mean absolute channel error. Each new step should lower color error
without increasing edge error by more than 0.5 pixel. Show all attempts.
Separately report x in [200,256), where the illumination changes.
Compare with the exact inverse result for scale, never as an input.
Check moving a parent by 8 pixels moves the whole section; changing one
child's tone must leave the program's other coordinates and the decoded
cells beyond its footprint fixed. There is no held-out scene or claim of
text generation.
