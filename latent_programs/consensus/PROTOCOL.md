# When does a subject stop looking like one object?

The earlier [color experiment](../pigments/README.md) could recolor
a person standing in for a camera. Separate the inputs to generation
from the synthesis of their shape. Preserve the [original challenge](../run/discovery/challenge.json),
the [quality requirement](../quality/PROTOCOL.md) and the earlier
[edit test](../affinity/EDITS.md). This study uses previously examined
development panels. No new final tests or human judgments.

## Separate tests

1. Keep the distinctive estimator and its three observations per pose.
2. Freeze those exact triples, reflections, inferred extents and order.
   Replace the dense registration with smooth, bounded, positive-area
   mesh maps. Retain more of the initial geometry, give mismatched
   measurements less influence at an edge, and estimate colors at
   multiple scales. All three must contribute to every band and every
   output location. Cap any single input's weight at 0.65. Use one
   weight vector for the entire image in the low band. For finer
   scales only combine directional evidence compatible with the
   strongest structural measurement. Keep an auditable summary of
   the actual weights and displacements. No copying input tiles,
   source pixels at generation or noun-specific drawing rules.
3. Keep this synthesis rule. Change the choice of observations using
   the evidence that each independently points to the requested thing.
   Use relative pointing coverage, the speaker's timing and the extent
   to which other named objects also receive pointing inside it. Favor
   a compact gesture covering the interior of one subject. Penalize
   evidence from rival speech proportionately to how much of it lies
   inside the same region. Use all events in the 64-word vocabulary,
   apart from the query itself. Reuse only previous proposal scores,
   the same candidate IDs, number of poses and eight lesson photos.
   Use one scoring rule across nouns. Disable rival lesson words even
   after adding lessons. Keep the pose grouping algorithm unchanged.

## Before opening any new scores

Save the fitted shapes, source IDs, meshes, per-site trace hashes,
and all proposal rankings before reading evaluation labels. For each of
the three existing COCO train panels (shards 13, 16 and 14) rank each
of the previous regions within each original term. Use the common
generic evidence from the [distinctive study](../distinctive/PROTOCOL.md)
and compare it to adding own gesture alone, own plus rival gestures
shifted half a frame, and the full score. Use the same ranking
increments in training. Give a missing mask or empty region zero
precision. Keep the top quarter rounded up with ascending numeric
photo IDs to break ties. Require higher precision and lower
other-object share than all three controls on every panel. Also report
all candidates, missing names and overlap, and the full results on
each matched subset. These tests use no query image labels in scoring
the candidates for inclusion.

At each pose record how often registration turns a cell inside out,
the amount of motion, edge agreement in the interior, and source
membership of the synthesized surface after registration. Keep
per-band contributions separate. Use the [existing retrospective
audit](../provenance/PROTOCOL.md) and all original 379 poses.
Require higher average target and lower other-object fractions for
the new groupings relative to both earlier alternatives, using the
low-frequency weights. Report 256 single draws and the pair draws
separately. Include the 96 lesson poses in geometric and detail checks.
Test fold avoidance directly on both triangles per pixel square.
Preserving topology cannot establish recognition or correspondence.

## Independent check of the synthesis rule

Use all 32 previously reserved OVIS test videos. Given RGB frames
1, 0, 3 predict frame 2, and given 6, 5, 8 predict frame 7 (zero
based). Repeat using frames 3, 4, 1 and 8, 9, 6 respectively to
balance temporal direction. Treat the full image as one region.
Compare persistence of the nearest first input, uniform averaging,
the former dense registration and material rule, and the new
registration and material rule. Use the same 192-square canvas,
quantization and decoder on all four. Seal predictions before reading
the target frame for scoring. Report whole-image RGB error and
signed gradient cosine, averaging four results per clip. To credit
transfer require lower error and higher gradient cosine against
each control. This is a stress test of combining views and of
smoothing. It cannot measure naming or decide whether different
instances have corresponding parts.

Use 4,000 paired bootstrap samples of terms or clips at seed 734721,
with pointwise 95% intervals excluding zero in the required direction
on every criterion. Preserve failures.

## Images and control

Generate all 520 scenes under both new rules with the existing background,
prompt planner, learned spatial fields and renderer unchanged. Show the
three versions side by side without selecting favorites. Retain all
32 reference attempts per generator. Test lesson retention, reversals,
all 520 linked edits on the new grouping, hand-authored programs,
independent material and shape changes, JSON replay and resemblance to
all three registered inputs. No output selection or visual score can
certify the [DreamLite2 standard](../quality/PROTOCOL.md). Prioritize
the unselected full images.
