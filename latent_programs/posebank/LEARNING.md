# Learning two pose controls from training sketches

Run from `latent_programs/` with the [original split](../partfirst/PROTOCOL.md)
and [pooled strokes](../partfirst/STROKES.md) in place.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m posebank.learn
python3 -B -m unittest posebank.test_learn
```

[learn.py](learn.py) reads only `cache/partfirst/train.json` and
`run/partfirst/strokes.json`. It estimates two directions of relative variation
for each noun separately. A part is a pen trajectory. Variability includes
drawing style, different interpretations of the noun and correspondence
errors. There are no sequences of an object moving, joint annotations or
shared semantics for a given axis across nouns.

## What a control changes

In `cache/posebank/motions.json`, each noun has two `modes`, each listing
one signed-byte vector `[dx, dy, turn_deg, log_scale_pct]` per stroke in
frozen program order. Add the two vectors weighted by the controls in
[−1, 1]. A manual setting of (+1, 0) applies the first vector unchanged.
For each point `p` and arithmetic center `c` of its 64 original points,
before the decoder applies contact constraints, the intended transform is

```text
p' = c + [dx, dy] + exp(log_scale_pct / 100) * R(turn_deg) * (p - c)
```

Coordinates use the original 0–255 drawing units with downward positive y.
A positive turn sends the rightward unit vector clockwise toward the bottom.
The controls leave the underlying curve and number of strokes intact.
The training cache carries diagnostics. Only `modes` supplies motion
coefficients to the [compiled model](pack.py).

## Correspondence and registration

1. For each of the 48 training drawings, use the frozen one-to-one
   [matcher](../partfirst/strokes.py) against the pooled template,
   trying both whole-drawing horizontal orientations. Allow reversed
   pen direction and cyclic shifts on closed paths. Require match score
   ≥0.28, both RMS radii ≥1 and normalized magnitude of the centered
   complex inner product ≥0.68. Weight each pair by its score times
   `sqrt(32 + min(template length, 450))`.
2. Require two pairs, global RMS radii ≥1 and global normalized correlation
   ≥0.55. Choose the valid orientation with the larger total weight.
   Center both sets of matched points by weighted means. Align the drawing
   to the template using the ratio of RMS radii and the angle of the
   weighted complex inner product. This removes a shared translation,
   uniform scale and rotation.
3. Measure the remaining center shift per stroke and estimate its local
   turn and dilation using the same angle and radius rules. `observed`
   contains 48 rows in training order, including the anchor under the
   same matching rules. Each entry holds the four estimated parameters
   rounded to four decimal places before fitting the axes. An unmatched
   stroke or a failed row is null. `correspondences` gives reflection
   and zero-based pairs of program and training stroke indices.
   `support` counts these matches per stroke before pruning.

## Joint variation

Retain slots with support in at least four drawings, repeatedly requiring
at least two retained slots per surviving row and four such rows per slot.
Clip shifts to ±36, turns to ±42° and log scales to ±48. Subtract each
slot's mean over observed rows, filling missing residuals with zero. Convert
turns in radians and log scales to approximate displacements by multiplying
by the stroke RMS radius bounded to [34, 76]. Compensate for missing
observations by multiplying each slot by `min(1.7, sqrt(rows / count))`.

Compute principal directions over complete residual vectors using SVD.
Require a singular value of at least `2 * sqrt(rows)` and effective support
of at least 2.5, measured as `1 / sum(u_i ** 4)` for the unit left singular
vector. Take the first two qualifying directions, orienting each so its
largest absolute loading is positive. Undo the displacement units, scale
to 1.65 sample standard deviations and uniformly shorten each axis to
bound shifts by ±21 and turns and log scales by ±24. Round to integers.
Unsupported dimensions stay at zero. The `evidence` list records joint
row counts, effective support and share of weighted residual variance per
retained axis. This share is a training statistic before quantization.

## Coverage and limits

The fit yielded 7,962 transforms from 2,093 of 3,072 training drawings.
All 57 multi-stroke programs received two axes. The seven single-stroke
programs have zero motion because relative positions are undefined.
Across 336 slots, 320 have a nonzero coefficient and 318 have a turn.
The 12 development nouns contributed 11 active programs and the 52
remaining nouns contributed 46. Rules were fixed after inspecting
development training diagnostics. No reader or novelty scores entered
the fit.

Large rotations, missing strokes and mismatched pen boundaries can
bias estimates. The two projections can mix unrelated changes, and their
combinations can extrapolate beyond the drawings. The [evaluation](PROTOCOL.md)
checks whether a changed configuration remains readable and differs from
the finite training set.
