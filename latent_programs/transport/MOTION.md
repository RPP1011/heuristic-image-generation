# Does a smaller region group points that move together?

The [test of correspondence](PROTOCOL.md) compared positions between
different photographs. The pose fits produced smaller regions. A smaller
region can also be a meaningless fragment. Before scoring motion,
test whether this change in grouping helps predict a withheld displacement
in another frame. This is supplementary evidence. It cannot establish
physical persistence, naming, occlusion recovery or the held-view edit goal.

Use every one of the 32 reserved OVIS evaluation clips from the [earlier
split](../run/affinity/split.json). None trained these weights. They
have been used to test older methods. Process three successive RGB
frames at a time, using the third as reference. Use all non-overlapping
triples that have a next frame, starting at indices 0, 3 and 6. Apply
the actual pose registration and region rules to the complete frame.
Provide no mask, foreground estimate, instance information or future
frame to the grouping rule. Freeze these assignments before scoring.

Use a regular grid of sites at generator cell centers. Measure one-step
displacements with forward and reverse Lucas–Kanade consistency checks
as in the earlier training track procedure. Use no tracks as inputs to
the partitions. Hide the displacements of alternating four-by-four cell
blocks. For each hidden location, predict its displacement from nearby
revealed sites. Use identical distance weights with extra weight for sites
in the same region. Compare spatial smoothing alone, the previous generator,
new alignment with the old grouping rule, a regular square grid of about
the same region count, a control that spatially offsets the displacement
and confidence evidence, and the full generator. Keep locations, tracks,
and all algorithm constants identical. Report coverage and missing cases.

Score mean Euclidean displacement error and fraction within two pixels in
the native 128-pixel frame. Average within clip. Report moving sites with
more than two pixels displacement separately. Require strictly positive
lower limits for mean error reduction over each control to credit the
new bindings, using 4,000 paired clip resamples at seed 734721. Tracks
are an RGB proxy and may be wrong. Report all states, including failures.
