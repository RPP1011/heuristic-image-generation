# Exploratory motion within a single stroke

The [main experiment](PROTOCOL.md) leaves seven single-stroke programs fixed.
This separate follow-up asks whether variation along their existing paths
can give two usable pose controls. We chose these seven cases after seeing
the limitation of the original representation. The following rules were
fixed before inspecting any subdivision fits or evaluating the extension.

## Reproduce

From `latent_programs/`, with the [original training data](../partfirst/PROTOCOL.md)
and [pooled strokes](../partfirst/STROKES.md) present, run

```sh
python3 -B -m unittest posebank.test_split
OPENBLAS_NUM_THREADS=1 python3 -B -m posebank.split
```

The learner reads `cache/partfirst/train.json` and `run/partfirst/strokes.json`
only. It writes two separate cache files, `cache/posebank/split_programs.json`
and `cache/posebank/split_motions.json`. They contain exactly the seven nouns
selected by counting one original stroke. The original bank and measurements
remain unchanged. Use the original 29 primitives to encode the extension.

## How the five sections are obtained

1. Keep the pooled stroke's 64 sample positions. Choose four internal cuts by
   dynamic programming. Score each bend by one minus the cosine between
   directions measured two samples to either side. Penalize each section by
   twice the squared deviation of its length from one fifth of the path,
   in units of that fifth. Require three original intervals and at least half
   the nominal length per section. Resample each section at 64 positions.
   Adjacent sections share a contact at the cut. Also link the last endpoint
   to the first when they are within ten drawing units. The decoder couples
   endpoint displacements, preserving any pre-existing gap.
2. Consider all 48 training drawings per noun, including the anchor.
   Keep each normalized pen trajectory as a candidate. Also greedily join
   the two nearest endpoints of different paths if their gap is at most
   16 units, reversing traversal as needed. Retain every intermediate join.
   These connecting segments can cross empty space. They inform fitting
   only and never replace the pooled path.
3. In each whole-drawing horizontal orientation, use the original stroke
   matcher to choose one candidate. Permit reversed traversal and cyclic
   phase for near-loops. Require score ≥0.22. Elastically register the
   entire candidate to the pooled path with the original monotone
   [registration](../partfirst/strokes.py), then transfer all cuts jointly.
4. Resample the observed sections. Keep pairs with both RMS radii ≥1 and
   normalized complex correlation magnitude ≥0.65. Require at least three
   pairs. Weight each by that correlation times the square root of 32 plus
   its template length. Remove the global similarity and fit relative
   transforms as in [the main learner](LEARNING.md). Select the valid
   orientation maximizing whole-path score times the summed pair weights.
   Apply the unchanged joint PCA, support thresholds and quantization.
   Keep all seven outcomes including any unsupported modes.

## Reading the diagnostics

`cuts` lists inclusive endpoint indices in the original path. Every entry of
`observed` represents one training drawing in file order. Missing rows and
missing section transforms are null. `support` counts observed transforms
per section. `evidence` describes each retained axis. In `correspondences`,
`signed_pen_ids` gives **one-based** pen indices in concatenation order,
with negative indices marking reversed pen strokes. The separate `reversed`
flag applies to the entire candidate. These fields and observed transforms
are training diagnostics only.

Five sections are imposed on every path. Their boundaries are geometric
cuts with no evidence of semantic parts or physical joints. Residuals can
include drawing style, spurious joins and registration drift. Subdivision
itself gives the local transformation metric extra freedom. A positive
result here cannot count as independent replication of the original study.
