# Does the pointing footprint tell us when to refine?

In the two [development sets](../../run/contrastive) the spatial
control improved overlap on small objects and lost overlap on large
ones. The evaluation size came from a hidden mask. The generator
cannot know it. Before looking at results for any of these rules,
test whether the estimated footprint of the gesture can decide.

Use the existing events, fitted timing and the ellipse returned by
the common [gesture routine](../../contours/support.py). Mark an
observation as small when the ellipse covers less than 1/16 of the
photograph, using the product of the two radii times pi, before
clipping. Refine these estimates only. Leave every other earlier
region unchanged. The refinement is the spatial control from the
[previous study](../PROTOCOL.md), using the same other timed word,
local RGB, old extent and graph. No cross-photo color or texture
difference enters this update.

Compare to the previous estimate, refining all, refining when the
earlier estimate occupies less than 1/16, and choosing the same
number by a fixed independent permutation of all observations within
a split. Use a single SHA-256 ordering on seed 319741, photo and term.
Keep the same original 32-square masks. Verify the spatial control
against every archived prediction on shards 13 and 16. Use shard 14
as a third, separate replication panel. It was used in an earlier
[size prediction study](../../extent/README.md) and was absent from
the exclusion experiment. Record empty estimates and missing labels.
Freeze all predictions before evaluating. Compare intersection over
union, recall, precision, boundary and rival rates on all exact matches
and the earlier area bands. Require paired 95% lower limits above zero
on overlap over the four controls on the full third panel and no
increase in wrong-object rate over the previous rule to credit a
replication. Use the earlier 4,000 paired photo bootstrap.

Fit one generator with the gesture rule at full preview resolution
and the previously fixed three observations per pose. Preserve all
draws, scene context, colour rules, language, materials algorithm,
region controls and renderer. Trace the same 379 original poses,
report all 475 sets of detail scores and test all 520 scenes and
32 reference inputs, independent of the replication outcome. Compare
against the earlier word grouping and full exclusion. Require a gain
in the material share on the intended category and a drop on others,
both with paired word intervals excluding zero against both controls.
No human annotation before the quality requirement is reached.
