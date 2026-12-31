# Does the proposed outline actually follow the image?

The [pose intervention](../bisect_pose/README.md) showed that a striped
fragment can win over a more complete source. Test whether the boundary
of the inferred region corresponds to a change of surface in the original
RGB. Let a person compare the resulting pose, inspect its three sources,
move one bound region and warp the whole shape. Retain direct authoring.
No noun exceptions. No choice based on rendered images.

## Fixed observations

Use the same original 2,924 training proposals and 128 lesson proposals
as [claims](../claims/PROTOCOL.md). Reuse its withdrawn masks, source
scores, eligible pools, mesh, three-way material blend, seeded placement,
backgrounds, colors and quantized decoder. No shared weight optimization.
The selection rule is programmed. The actual three observations, poses and
region assignments must be estimated again. Do not use any category,
region or part annotations in estimates. Only scoring can read assessment
data. All panels are development data examined in prior studies.

## Ordering

First reproduce the scores and groups for the previous generator exactly.
Compare to two new orderings on the very same candidate list. Both add
evidence from agreement between the region and the pointer, area,
separation from the frame, compactness and fragmentation. At contour
points sample Lab along each normal and measure the jump across the
outline compared to the change within either side, at two widths
relative to the region. Discount the weakest stretches of supported
contour and favor high coverage around the whole boundary. The control
shifts the image half a frame on both axes, leaving the mask, pointer,
eligibility, scoring and grouping machinery intact. Also retain the
shape-only score without boundary evidence. Use the real alignment for
the experimental generator. Keep the two alternative generators and
all outcomes even if changes do not pass. Freeze code and choices
before opening any assessment labels.

## Does it favor a complete subject?

Evaluate the source selection rule independently on the three previous
disjoint development panels, shards 13, 16, 14, using the same 32-square
post-withdrawal masks and photo previews. Exclude lesson terms. Compare
standard language plus isolation, added geometry, displaced colors,
and actual alignment. Compare the best quarter within each term, rounded
up, with ties resolved by photo ID. Count an unavailable target as zero
credit. Primary measure is intersection over union of proposal and
target. Also report target precision, recall, other share, unknown share
and the fraction meeting the existing strict criterion of 75% coverage
and precision with at most 10% rival. Include the panel without unknowns.
Require a positive IoU gain over every control on every panel.

In the fit itself, measure the same quantities on each leading
observation before registration, on matched original terms. Also score
the actual 379 fitted poses on all original words with the existing
trace, including agreement, coarse and detail weights, and named rivals.
Require greater leader overlap, higher coarse target weight and lower
competing weight vs previous and shifted. Report all 95% paired intervals
from 4,000 bootstrap draws of words at seed 734721. Require the changes
to exclude zero. Keep unknowns and complete cases separate. Record
distinct source counts, concentration and changes in ordering. Report
the lessons separately, with at most eight examples for each new noun
and no assessment labels. Verify the original weights stay unchanged.

## Generation and limits

Keep both new generators' complete [520 trials](../discovery/PROTOCOL.md),
100 paired reversals, source comparisons and all 32 reference attempts.
Test linked edits on all 520 experimental scenes and inspect the complete
unselected sheets for all three groups. Use [the visual standard](../quality/PROTOCOL.md).
No quality claim from a proxy. No human naming while below the bar.
