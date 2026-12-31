# Can an edit leave differently colored markings in place?

The [first modifier experiment](../PROTOCOL.md) touches almost every cell.
Test a replacement with narrower support. Keep the earlier archive intact.

## Point once, predict elsewhere

In each disjoint [development set](../../reach/README.md) use the same
two-color comparisons as before, in both orders. Within the higher
priority stroke for each word, sample the point at the first quartile of
timing mass. This is the anchor. Predict whether to change a different
location from its RGB and the anchor RGB alone. For the positive use the
same gesture at the third quartile of mass. For the negative use the
other gesture at the third quartile. Use 64 by 64 quantization, no
interpolation, and reject the entire ordered comparison if either point
lies within four cells of the anchor or the queries coincide. Include
a distance control by reporting the subset where the negative lies
no farther than the positive. Keep the original comparison units, also
reporting ties and all exclusions. The words establish the test only.
There is no claim that their timing is exact or that color identifies
a physical surface.

Compare fixed, raw Lab, narrower Lab, a color distribution learned
under pointing, and its combination with the narrower Lab rule.
Use the earlier log contrasts divided by 4096 and a softmax with
inverse temperature 2. Use the sum of square roots of corresponding
probability products to measure response similarity. Multiply the
narrower Lab edit strength by the ramp from 0.52 to 0.90 similarity.
Compare to an intentionally misplaced anchor by shifting half a frame
in both directions. Keep the implementation fixed before tabulating
outcomes. Use mean positive minus negative edit strength as the primary
measure. Record both components separately and rank accuracy, awarding
half for ties. Average within photo, then resample photos 4,000 times
at seed 734721. Require positive paired 95% lower bounds over *all*
alternatives on the complete split in every panel, positive contrast
on the distance control and positive mean strength of at least 0.40
on the target. Do not select thresholds after inspection.

## Transfer to generation

Use the same dominant center as the earlier modifier as the automatic
anchor. Let a person supply an alternative cell index. Apply the
combination using the same noun exclusions for source distributions
as for pigment destinations. Change only color codes. Retain the full
560 prompts in order, including the unsupported case. Check the
preserved geometry, background and sibling groups. Compare changed
cell counts and image changes against the earlier archive. Keep the
new version experimental regardless of the result. A drop in changed
area alone cannot show that the intended object was recovered.
