# Can training gestures predict which subject should appear larger?

The [diagnosis](DIAGNOSIS.md) used the old shard 10 evaluation to
identify a problem with how we compose scenes. No value estimated from
polygons will be used by the generator.

## Change only the paired framing

Reuse the frozen [appearance and gesture evidence](../referents/memory.py).
For each term, recover a typical cursor radius from the weighted geometric
mean of the offset RMS radii and remove the offset. Quantize it at
1/4096 of the shorter image side. No new fit. Each new term retains
the same eight teaching images. Use [the conditional mean background](../backdrops/mean.py)
for all comparisons, as the independent samples added noise.

Take the log ratio of the two typical radii and subtract the current
log ratio of the square roots of projected areas. Limit this correction
to ±log(2.5). Choose two scale multipliers whose ratio is the exponential
of the correction and whose sum is two. Round parent transforms to the
same integer percentages as before. Adjust the common center to allow
for the difference in extent, keeping the same learned placement vector.
Limit translation to keep high-opacity centers inside the image wherever
possible. Keep all parts, bindings, angles, colors and backgrounds fixed.
Leave single subjects unchanged. Use the negative correction as a
control with the same two multipliers exchanged. Also compare to the
unchanged baseline.

## Held-out scoring

Freeze the three predictions at each of the four seeds for all 2,016
unordered pairs of original terms before accessing labels. Use the
2,932 photos from [shard 11](../run/backdrops/split.json). This is a new
test for joint subject size. The earlier background study used the RGB
for a luminance prediction test. Use the exact timed mention logic and
mask rules of the shard 10 [diagnosis](DIAGNOSIS.md), without fitting
anything to these photos or using image inputs to predict size.

Primary scores are agreement on which word occupies more area (ties
worth half) and absolute error on the signed log₂ ratio of projected
areas versus observed areas. Use the same half-site floor for both.
Compute each error separately by seed and pair, then average within each
photo. Require positive lower paired 95% limits for both improvements
against each control. Report the size distribution alongside these
scores. Use 4,000 bootstrap resamples of photos with seed 734721.
Visible area depends on framing, visibility and number of instances.
The objective is to find information in the pointing history, not to
deduce the physical dimensions of objects.

## Scenes

Render all 200 reversed prompts under each new condition. Link all 320
single scenes by exact program equality with the mean archive. Include
the 32 reference failures per condition. Check invariants for every
image, symmetry under reversal and all centers against the boundaries.
Measure direction, size, full-image diagnostics and potential occlusion.
Show every pair, with the first six pairs in frozen order at native size.
Preserve hand edits. Do not infer recognition from numeric gains. Keep
the [quality requirement](../quality/PROTOCOL.md) in force.
