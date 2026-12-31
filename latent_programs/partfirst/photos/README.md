# A photo prototype with editable regions

[Full gallery](../../run/partfirst/photos/gallery.png) · [Recurring regions only](../../run/partfirst/photos/repeated.png) · [Selected pose alone](../../run/partfirst/photos/alone.png) · [Average first](../../run/partfirst/photos/average.png) · [Locked protocol](PROTOCOL.md) · [Scores by word](../../run/partfirst/photos/results.json)

**Pooling corresponding regions preserved some recognizable structure.**
The airplane has an outline and dark engines, the clock has a dial, and
the zebra has stripes. The skateboard and racket include large portions
of a person. The kite is mostly sky. Many contours are unidentifiable.
The gallery includes all 80 words in the original order.

## What the machine inferred

The source is the same 3,052 word and photo pairs as partstudy. Only the
training split of 2,418 pairs contributed to these programs. For each pair,
read the original JPEG from one of six cached shards, verify its hash and
dimensions, and resample the area around the largest weak foreground support
to a square 160 units wide. Run one GrabCut iteration and reject large changes
in support. The inherited localizer knew the word and used evidence from the
wider collection, so only the new program fit has a photo-disjoint test.

1. Independently in each photo, group pixels by Lab color, split connected
   components, and measure up to 36 contours. Keep size, relative location,
   a coarse shape description, color and a vertical color gradient.
2. Match components one-to-one across other photos of that word, allowing
   a horizontal reflection of the whole layout. Reject pairs at squared
   distance 2.25 or greater. Pick a training pose using agreement,
   within-word specificity, contrast, coverage, diversity and clipping.
3. For each component, combine its signed contour distance field with
   up to six matched peers in its bounding frame. The chosen pose carries
   60% of the shape and 73% of the color. Pool the subject outline using
   the best whole-layout matches. Anchor-only details remain explicit.
4. Attach a region to a nearby larger one when at least two other photos
   reproduce their displacement within 18 units, with at least half of
   joint matches agreeing. Otherwise attach it to the subject.

Of 2,530 regions, 2,409 had at least one other supporting photo. The
median support was 13 including the anchor. 1,328 had a region parent.
These are appearance correspondences. A stripe, an area of shadow and
a patch of background can all pass the same rule. The result retains
substantial geometry of an individual training example. It does not
infer a complete unseen pose or semantic part names.

## Frozen test

For 634 held-out observations from 524 photos, rank all 80 words against
the actual shared-renderer images. Score the better of two reflections
using 40% soft IoU on a 16×16 grid, 30% intersection of normalized
8×6×6 Lab histograms, and 30% spatial RGB agreement on an 8×8 grid.
Average within each word, then over words. Uniform random top one is 1.25%.

| Method | Top one | Top five | Mean reciprocal rank |
| --- | ---: | ---: | ---: |
| Pooled | 3.11% | 14.32% | .104 |
| Mean foreground and color before segmentation | 1.13% | 5.45% | .068 |
| Chosen vector pose alone | 2.32% | 12.27% | .097 |
| Pooled with single-photo details removed | 2.86% | 14.86% | .102 |
| Pooled, cyclic word reassignment | 1.34% | 4.81% | .057 |

The paired top-one gains in percentage points were +1.98 [0.08, 3.81]
over averaging first and +1.77 [0.06, 3.70] over reassignment. The
+0.79 [−0.46, 2.10] over the selected pose alone is inconclusive.
The average-first control has the same region budget. It spends less
compute on selection and can retain fewer actual components.

On average, 51.95% of recurrent regions found a match in a held-out
example versus 47.85% for a shifted word, +4.10 [1.39, 6.69] points.
The high shifted rate shows how generic many matches are. The overall
test narrowly passed, driven by the original 64 words with 598 queries.
The 16 lessons failed with zero top-one hits on 36 queries and −0.65
[−7.74, 6.64] points in recurrence. Only 16 of 80 words saw any
top-one hit. Intervals are pointwise 95% paired word bootstrap intervals.
Query matching cannot establish whether people can name the images.

## Edit and reproduce

From `latent_programs/`, export a standard scene with a manual shift of
`part_1` 12 units right and 6 up in the 256-unit frame. In the airplane
`part_3` follows the shift and `part_2` stays fixed. These shifts alter
geometry before rendering. The check verifies exact RGB agreement with
the frozen gallery and tests descendant and unrelated group transforms
for one parent in each of the 80 scenes.

```sh
node partfirst/photos/export.mjs airplane part_1 12 -6
node partfirst/photos/render.mjs | node partfirst/photos/export.mjs --check
python3 -B -m partfirst.photos.render
```

The [programs](../../run/partfirst/photos/programs.json) store normalized
polygon vertices relative to a pivot, color ramps, hierarchy and fit
provenance. Each peer entry contains a photo ID, zero-based region index
(−1 for the outline), reflection flag and distance or negative layout score.
Support counts include all accepted matches. Only the six used to pool
geometry are listed. The shared renderer resolves visibility before
evaluating material appearance. No image patches or textures are stored.

For a fresh run in a separate checkout with the same local caches and
dependencies, run the following commands. They replace fit outputs and
the [digest manifest](../../run/partfirst/photos/freeze.json) there.
The fit file records wall times so a fresh run has a different digest.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p run/partfirst/photos
python3 -B -m partfirst.photos.train
python3 -B -m partfirst.photos.freeze
python3 -B -m partfirst.photos.render
python3 -B -m partfirst.photos.score
```

CPU times here were 89 s for feature extraction, 27 s for matching
and assembly, about 5 s for rendering four galleries and 30 s for
evaluation including rendering. Peak observed fit memory was about
1.4 GB. Artifacts occupy under 7 MiB. No paid compute was used.
