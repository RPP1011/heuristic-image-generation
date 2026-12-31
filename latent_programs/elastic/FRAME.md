# Supplemental test after discovering clipping

The [frozen results](../run/elastic/geometry.json) show 22 pair images
with an occupied center outside the frame after bending. Keep all of
them. Do a separate check on every pair and its reversal. Do not change
the primary study or use any image reader.

Take the actual convex quadrilaterals of every nontransparent cell.
Hold everything but parent translation fixed. Project the two requested
axis coordinates onto the set of in-frame placements with disjoint
axis-aligned spans and a one-pixel gap, preserving their learned order.
Minimize squared displacement in integer pixels. If no such solution
exists use the two outermost in-frame positions to minimize overlap.
On the other axis simply clamp. Count any failure to fit an individual
span instead of resizing it. Compare occupied center clipping, corner
clipping at all opacities, direction, displacement, severe overlap and
infeasibility on all 200 images. Require zero clipping, no increase in
severe overlap, and all 100 reversal pairs unchanged except for parent
positions for a framing improvement. This test does not establish that
the depicted objects are recognizable.
