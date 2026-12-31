# Finding the outline and matching details across photos

**Image edges helped locate an object. They rarely fixed a wrong
choice of object.** In 1,635 fresh photos with eligible matches, mean
intersection over union rose from .326 to .339. In roughly 23% of
cases a different annotated category overlapped the estimate more.
That rate hardly changed. Small objects were particularly difficult.

The [DreamLite2 requirement](../quality/PROTOCOL.md) is still far
out of reach. The generator produces fragments, missing parts, and
objects suspended against indistinct backgrounds. Human evaluation
stays deferred. The [original goals](../discovery/PROTOCOL.md) remain open.

[All 80 subjects at the first seed](../run/seams/comparison.png) ·
[Move a region](../run/seams/landmarks/edits.png) ·
[Outputs and weights](../run/seams)

![First six frozen prompts at native size in four conditions](../run/seams/native.png)

## Generate and hand edit

From `latent_programs/` with Python 3.12 and the published weights, run

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m seams.generate 'boat above cat' --seed 23 --out boundary
python3 -m seams.aligned 'boat above cat' --seed 23 --out matched
python3 -m seams.direct 'boat above cat' --seed 23 --out color
python3 -m discovery.editor --state color/state.json --png replay.png
cmp replay.png color/image.png
python3 -m seams.inspect
python3 -m unittest seams.test_seams
```

Open `cache/seams/scenes.html` in a current browser. Select a scene.
**Alignment** switches between the original registration with the new
boundaries and its refinement with video landmarks. Changing this
selector resets edits. **Keep 8-bit projected color** switches the
output precision while keeping your edits. The surface lighting and
older learned boundary filter are also available for experimentation.

Use **One part** to move or reshape a cell, **Move region** for linked
cells, **Parent group** for the whole subject, or **Shared type** to
change every occurrence of a local pattern. Save the coordinates as
JSON or the image as PNG. You can also write the geometry directly.

```python
from discovery.geometry import body, component, decode, edit, scene

a = component(3, 0, 0, 25, 31, 0, [20, 8, 14], gain=(3, 6, 1))
b = component(4, 46, 0, 22, 17, 12, [8, 16, 7])
z = scene([body(0, 0, []), body(40, 60, [a, b])], 128)
z["readout"] = "rgb8"
before = decode(z)
after = decode(edit(z, "one", 1, 0, x=-17, width=20, angle=16))
```

The [linked edit protocol](../affinity/EDITS.md) moves the largest
region in the first subject eight pixels right and six up. All 1,040
images changed, with zero pixels altered outside the prescribed
bounds. Other coordinates stayed fixed. The median largest region
still covers most of a subject. A region label is local to one pose.
No result here demonstrates a persistent identity through occlusion
or an edit that preserves a sibling in an unseen view.

| Fit | Median regions | Median share moved | Entire subject | Median pixels changed | Evidence |
|---|---:|---:|---:|---:|---|
| Boundaries | 4 | 79.3% | 18/520 | 14,771 | [Numbers](../run/seams/edits.json) · [Images](../run/seams/edited.zip) |
| With local alignment | 5 | 79.0% | 13/520 | 14,535 | [Numbers](../run/seams/landmarks/edits.json) · [Images](../run/seams/landmarks/edited.zip) |

## Complete generation comparison

[Prompts, IDs and seeds](../run/discovery/key.json) ·
[Previous motion baseline](../affinity/README.md#check-every-full-image) ·
[Previous 520 PNGs](../run/affinity/images.zip).
The four sheets per set cover 64 original words and 16 lessons or
100 pairs in both directions. No human, classifier or aesthetic score
selected the samples.

| Change | All single subjects by seed | All reversals by pair number | Native 256 × 256 |
|---|---|---|---|
| Fit boundaries | [1049](../run/seams/singles-0.png) · [2671](../run/seams/singles-1.png) · [3943](../run/seams/singles-2.png) · [5821](../run/seams/singles-3.png) | [1–25](../run/seams/pairs-0.png) · [26–50](../run/seams/pairs-1.png) · [51–75](../run/seams/pairs-2.png) · [76–100](../run/seams/pairs-3.png) | [520 PNGs](../run/seams/images.zip) |
| Also match local details | [1049](../run/seams/landmarks/singles-0.png) · [2671](../run/seams/landmarks/singles-1.png) · [3943](../run/seams/landmarks/singles-2.png) · [5821](../run/seams/landmarks/singles-3.png) | [1–25](../run/seams/landmarks/pairs-0.png) · [26–50](../run/seams/landmarks/pairs-1.png) · [51–75](../run/seams/landmarks/pairs-2.png) · [76–100](../run/seams/landmarks/pairs-3.png) | [520 PNGs](../run/seams/landmarks/images.zip) |
| Also keep 8-bit color | [1049](../run/seams/direct/singles-0.png) · [2671](../run/seams/direct/singles-1.png) · [3943](../run/seams/direct/singles-2.png) · [5821](../run/seams/direct/singles-3.png) | [1–25](../run/seams/direct/pairs-0.png) · [26–50](../run/seams/direct/pairs-1.png) · [51–75](../run/seams/direct/pairs-2.png) · [76–100](../run/seams/direct/pairs-3.png) | [520 PNGs](../run/seams/direct/images.zip) |

Compare with [DreamLite2 Figure 1](https://arxiv.org/pdf/2612.12225#page=2)
and [the rightmost column of Figure 3](https://arxiv.org/pdf/2612.12225#page=7).
In these runs the apple at 1049 has a stem and the bird at 2671 has a
distinct red beak. The bird at 1049 is a pale fragment. The zebra often
has stripes without legs. The orange at 1049 looks like a train. At
5821 the tree includes a rectangular piece of the surroundings and
the mouse resembles an entire computer. The lesson phone repeats its
shape across all seeds. At 697 the positions of two fragments reverse
for train and laptop. Neither looks convincing. The same weak contact,
mixed materials, missing anatomy and limited scene structure persist
across seeds and conditions.

The parser accepts a term or two terms with a spatial relation. The
[eight paper descriptions](../quality/reference.json) contain three
complete strings and five normalized fragments. It failed all 32
attempts in each condition. There were no substitute prompts.
[Boundaries](../run/seams/reference-results.json) ·
[Local alignment](../run/seams/landmarks/reference-results.json) ·
[Direct output](../run/seams/direct/reference-results.json)

## What changed the outline?

After the [failed gesture ranking](../gestures/README.md) we returned
to the earlier motion model. The [boundary protocol](PROTOCOL.md)
holds its triples, order and reflections constant. Each photo gets a
foreground estimate from timed speech, pointing and RGB with the earlier
motion and timing weights. Soft counts on a Lab color histogram compare
likely foreground with surrounding pixels. A [minimum cut](cut.py)
can move the estimate. A boundary costs more between neighbors whose
colors agree at two scales. Confident central pixels stay inside.
The cost function, scales and connectivity rules are programmed.

On [shard 9](../run/seams/split.json), 2,000 of 2,932 photos yielded
3,491 queries covering all 80 terms. All six [prediction grids](../run/seams/proposals.npz)
were frozen in commit `8df6567` before using the evaluation masks.
We matched 2,262 queries for 63 terms to exact names in 1,635 photos.
The reference is the union of non-crowd instances with 4 to 1,020
occupied cells at 32 × 32. Boundary F1 allows one cell of error.

| Method | Intersection over union | Precision | Recall | Centroid hit | Boundary F1 |
|---|---:|---:|---:|---:|---:|
| Timed stroke | .3099 | .5289 | .5246 | .6242 | .4660 |
| Previous motion estimate | .3262 | .4924 | .5997 | .6255 | .4802 |
| Constant edge costs | .3282 | .4989 | .5923 | .6286 | .4628 |
| Shifted edges | .3221 | .4860 | .5938 | .6253 | .4602 |
| Remove color histogram | .3326 | .5129 | .5860 | .6149 | .4831 |
| Full graph | .3394 | .5061 | .6044 | .6169 | .4895 |

The full graph improved overlap by .0133 [.0111, .0155] over the
previous motion model, .0113 [.0091, .0136] over constant costs and
.0174 [.0149, .0201] over shifted edges. Centroid hits declined.
The whole-stroke method returned the gesture prior unchanged for
1,127 queries. For the 671 matched cases in 577 such photos, overlap
rose from .2179 to .2258, a gain of .0079 [.0050, .0111]. In that
subset the histogram added no reliable benefit.
[Measurements](../run/seams/matches.json) ·
[Intervals](../run/seams/localization.json)

### The largest remaining errors depend on scale

An [exploratory analysis](DIAGNOSIS.md) looked for overlap with
another eligible category in the same image. A different category
won 23.09% [21.32%, 24.94%] of the time using the graph, compared
with 23.10% before, a change of −.01 percentage points [−.62, .60].
These are photo-weighted statistics. Objects with missing annotations,
multiple instances and scene complexity complicate interpretation.

| Target area | Matches | Mean overlap | Another category won | Predicted / actual area, geometric mean |
|---|---:|---:|---:|---:|
| Below 1/16 | 1,020 | .243 | 36.8% | 3.67 |
| 1/16 to below 1/4 | 792 | .401 | 16.5% | .91 |
| At least 1/4 | 450 | .412 | 13.8% | .46 |

[All rows](../run/seams/alternatives-rows.json) ·
[Estimates](../run/seams/alternatives.json).
The next priority is to distinguish a small named part from a larger
object it touches. Test whether neighboring words point to a different
surface and whether the same local shape recurs in independent scenes.
Keep the comparison across all terms. No evaluation labels enter fitting.

## Can video teach correspondence?

The [local alignment experiment](LANDMARKS.md) used the earlier
[32 training and 32 separate test videos](../run/affinity/split.json).
Track sites across adjacent frames with forward and backward
Lucas–Kanade checks. Learn a linear discriminant of where each track
lands versus a nearby random offset. At each of three scales, compare
normalized brightness, signed gradients, gradient directions modulo a
half-turn and gradient magnitude. The twelve [coefficients](../run/seams/landmarks/weights.json)
are in units of 1/4096. Use only the full discriminant. Training
included 58,444 sites and the test included 61,064. Average within
each clip, then across clips.

Given the first frame location and a guess four to ten pixels from
the inferred destination in the second, search a two-pixel grid in
a 21 × 21 window around that guess. Results use the same guesses.

| Search | Within three pixels | Mean distance in pixels |
|---|---:|---:|
| Leave guess unchanged | 0% | 7.00 |
| Normalized brightness correlation | 81.39% | 2.50 |
| Equal weight for all 12 comparisons | 87.32% | 1.84 |
| Learned weights | 88.45% | 1.77 |

[Clip results](../run/seams/landmarks/tracks.json) show a gain of
1.13 percentage points [.88, 1.39] over the equal blend and 7.05
[6.04, 8.06] over correlation alone. These are visible locations
selected for trackability with a nearby initial guess. The original
occlusion, cross-dataset and sibling preservation requirements remain
untested by this measurement.

For generation, refine the existing [registration](../contours/fit.py).
On a 24 × 24 lattice in the first aligned observation, use the learned
score to match each site to the other two observations. Smooth the
shifts, subtract weighted drift and cap each displacement at nine
pixels. Apply the resulting warp to the signed distances and colors.
The mean displacement was 3.36 [3.33, 3.39] at 192 × 192. No triple
had an empty common interior.

### How much of the agreement came from blur?

After seeing the reduction in high-frequency disagreement, we added
a [reversed displacement control](REVERSE.md). Compare the same sites
under opposite shifts with the same magnitude and interpolation.
Results on the 0–255 scale average over modes within words.

| Alignment | Detail disagreement | Chroma disagreement | Mean absolute detail |
|---|---:|---:|---:|
| Initial | 19.71 | 23.03 | 12.86 |
| Reversed refinement | 17.85 | 22.81 | 11.46 |
| Learned refinement | 17.13 | 22.78 | 11.49 |

Even reversed shifts reduced disagreement by 1.85 and softened the
image. The learned direction reduced detail disagreement a further
.72 [.62, .83]. Its chroma advantage was .032 [−.105, .158].
[All measurements](../run/seams/landmarks/reverse.json) support a
small directional effect on brightness patterns. They do not establish
an anatomical correspondence. The generated images also lost fine contrast.

## Program size, lessons and source resemblance

Each mode stores nine signed bytes and a two-byte region binding per
48 × 48 foreground cell, plus eight bytes per 32 × 32 environment cell.
The [379 base modes](../run/seams/base.npz) use 567 distinct training
photos. The [96 lesson modes](../run/seams/lessons.npz) use 109 lesson
photos, six to eight per word. Three distinct observations contribute
to each fit with positive shares between .069 and .836. The
[refined base](../run/seams/landmarks/base.npz) and
[refined lessons](../run/seams/landmarks/lessons.npz) keep the same
sources. Adding lessons preserved the shared weights in
[both](../run/seams/retention.json) [fits](../run/seams/landmarks/retention.json)
and left all 256 original programs unchanged. Actual naming accuracy
remains unknown.

At inference a word, seed and occurrence determine the draw. The
[spatial weights](../run/discovery/spatial.json) determine direction.
The planner uses each subject's extent for placement. It emits explicit
motif, position, color, opacity and region fields. The [same renderer](../discovery/geometry.py)
draws all programs without access to photos. The average normalized
Jaccard distance between silhouettes at fixed seeds was .159 [.147, .172]
for the boundary change and .044 [.040, .049] for local refinement
over 720 subject appearances. There were 2.99 distinct shapes per word
on average across four seeds in both fits.

Compare each appearance to the closest contributing photo before and
after registration. The mean absolute RGB difference was 42.35
[41.18, 43.55] and 30.07 [29.09, 31.09] for the
[boundary fit](../run/seams/resemblance.json), then 42.34 [41.18, 43.52]
and 27.70 [26.79, 28.69] with [refinement](../run/seams/landmarks/resemblance.json).
Minimum registered differences were 15.92 and 13.22. Each fit uses its
own registration. The remaining dependence on particular photos is
substantial. These checks cannot exclude memorization.

## Keeping projected color

The [readout test](READOUT.md) compares the older four-pixel residual
codec with direct 8-bit output of the exact same raster. On 120
[separate reconstruction photos](../run/seams/direct/ceiling.json),
PSNR increased from 24.94 to 25.38 dB, a gain of .445 [.418, .474].
The grid ratio fell from 1.91 to 1.09. Fine contrast decreased from
5.41 to 5.34, versus 10.48 in the photos. Reconstruction supplies the
whole source image. Text-only generation is much harder.

| 256 × 256 generations | Fine contrast, boundary → aligned → direct | Grid ratio, same order |
|---|---:|---:|
| 256 original | 3.72 → 3.46 → 3.45 | 2.51 → 2.56 → 1.68 |
| 64 lessons | 3.74 → 3.46 → 3.46 | 2.51 → 2.55 → 1.65 |
| 200 compositions | 4.30 → 4.06 → 4.30 | 2.73 → 2.76 → 1.80 |
| 400 separate photos | 10.20 | 1.01 |

[Boundary results](../run/seams/report.json) ·
[Alignment results](../run/seams/landmarks/report.json) ·
[Output precision results](../run/seams/direct/report.json).
All 95% intervals in this study use 4,000 bootstrap draws at seed 734721.
The unit is the photo, clip, word or unordered pair as appropriate.
Average repeated measurements within a unit first. Prompts have appeared
in earlier rounds and provide a development comparison. No metric or
subset establishes parity with the paper.

## Reproduce the study

Use a separate checkout for refitting because the scripts overwrite
outputs. Follow the [previous staging instructions](../gestures/README.md#reproduction-and-costs)
and keep the OVIS frames, timed narratives, original RGB photos and
COCO evaluation archive. Keep the published source tables and splits.
The first command below adds fitting dependencies. The dataset tooling
also requires PyArrow. Playwright and Chromium run the last check.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m seams.data
python3 -m seams.localize
python3 -m seams.fit
python3 -m seams.render
python3 -m seams.report
python3 -m seams.edits
python3 -m seams.audit
python3 -m seams.tracks
python3 -m affinity.solve < run/seams/landmarks/moments.json | cmp - run/seams/landmarks/weights.json
python3 -m seams.validate
python3 -m seams.refine
python3 -m seams.ceiling
python3 -m seams.paired
python3 -m seams.report --paired
python3 -m seams.gallery
python3 -m seams.aligned_checks
python3 -m seams.reverse
python3 -m seams.score
python3 -m seams.distractors
python3 -m unittest seams.test_fit seams.test_seams
python3 -m seams.inspect
python3 -m seams.check_browser
```

[Costs and freeze commits](../run/seams/ledger.json) ·
[SHA-256 manifest](../run/seams/hashes.json).
Runpod solved the shared correspondence coefficients from aggregate
statistics. Estimated active compute was $0.00113. The worker was
stopped explicitly and verified exited. Local replay matched byte for
byte. All image processing ran on the existing Cloud CPU.
