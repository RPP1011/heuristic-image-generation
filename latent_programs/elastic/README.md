# Editable shape changes from three observations

You can bend one subject while retaining its materials, region links, parent
and neighbors. The registration maps no longer fold. The attempt to learn
**which bends belong to which object failed**. Borrowing displacements
from other words gave better forecasts on both evaluation sets. The
generated pictures remain far below [DreamLite2](../quality/PROTOCOL.md).
No new human judgments were requested.

Download [the small offline editor](../run/elastic/try.html) and open it
locally. Choose **Bend mesh**, then click the triangle and **Apply shape**.
Group 2 is the first subject. Switch to group 3 to change the second.
[Generation and editing instructions](STUDIO.md) cover other prompts,
direct coordinate edits, saving JSON and independent replay.

![First six scenes in frozen order](../run/elastic/native.png)

## What a weight changes

The [frozen protocol](PROTOCOL.md) retains the [recurrence](../recurrence/README.md)
model's RGB observations, narration, pointers, inferred supports, triples
and reflections. We took the earlier optical flow, smoothed and sampled
its two components at 17 × 17 vertices with 12-pixel spacing. We limited
the change across each edge by moving its endpoints equally toward one
another. A final contraction about the mean reserves a rounding margin.
Each of three observations contributes a field of signed 16-bit codes at
1/64 pixel. Generation needs 3,468 extra bytes of uncompressed displacement
codes per pose. The earlier background is reused. Links depend on motion,
agreement of inferred supports and color. The three positive contributions
to a region's original material fit ranged from 6.90% to 83.49% before
feathering and detail adjustments. Strong resemblance to a single
observation is possible.

The [planner](generate.py) picks a pose with the old sampling weights.
A second deterministic draw by seed, term and occurrence chooses one of
three fields or one of their three pairwise averages. A person can set
any convex combination instead. [The mesh](mesh.py) moves the corners of
all four-pixel cells together, including shared edges. Each resulting
center is integral. Its corner residuals use hundredths of a cell. The
actual offsets go into the editable scene. The [shared decoder](../discovery/geometry.py)
uses these coordinates without narration, source images, a stored
hierarchy or a second rendering path. The earlier reference fit, the new
fixed fit and its bent variant use the same renderer. There are no
noun-specific drawing rules or reader-based choices.

**Why the surface stays ordered.** Each edge displacement difference
has length at most 0.74 times the pitch divided by √2. Inside a bilinear
cell each partial derivative is an average of two parallel edge slopes.
The Frobenius norm of the displacement Jacobian is at most 0.74. This
gives a global Lipschitz bound by integrating along segments. Adding the
identity leaves distances at least 0.26 times their original size.
Mixing fields preserves the bound. Rounding the four-pixel grid vertices
adds at most 0.02 to it. This argument applies to the generated mesh,
before arbitrary manual edits, clipping and discretizing the image.
The renderer projects each convex cell separately. Adjacent edges coincide
geometrically, although the texture can still be discontinuous.

Across 475 poses the full-grid fraction of finite-difference determinants
at or below zero fell from 2.58% to zero. Mean displacement fell from
10.78 to 9.98 pixels. These full-grid numbers use different support
than the [earlier interior study](../constellations/README.md). The
[rounded mesh checks](../run/elastic/mesh.json) cover all 2,850 standard
shapes and 6,566,400 cells, including transparent sites. The largest
bound was 0.7554 and the minimum normalized corner determinant was
0.2228. This says nothing about matching a physical part.

[Original fit records](../run/elastic/fixed/base-sources.json) ·
[Lesson records](../run/elastic/fixed/lessons-sources.json) ·
[Fixed programs](../run/elastic/fixed) ·
[Original fields](../run/elastic/base.npz) ·
[Lesson fields](../run/elastic/lessons.npz) ·
[Retention hashes](../run/elastic/retention.json)

## Do the movements carry information about the word?

We [committed the forecasts](https://github.com/RPP1011/Heuristic-Learning/commit/78d8bbc)
before scoring. These are repeat development tests using the
[COCO](../profiles/PROTOCOL.md) and [LVIS](../profiles/LVIS.md) evaluation
units. LVIS uses photos from the COCO collection. The forecast sees
only a word. Both horizontal orientations are equally weighted for this
diagnostic. Positions, absolute size and the setting are removed. The
exchanged control keeps each pose and applies the next word's fields in
alphabetical order within each split.

| Shape distribution | COCO energy ↓ | LVIS energy ↓ | COCO Brier ↓ | LVIS Brier ↓ |
| --- | ---: | ---: | ---: | ---: |
| Earlier generator | 0.29363 | 0.30761 | 0.15758 | 0.17092 |
| Fixed mesh | 0.29418 | 0.30861 | 0.15798 | 0.17177 |
| Exchanged motion | 0.27641 | 0.28950 | 0.14871 | 0.16106 |
| Own motion | 0.27949 | 0.29280 | 0.15062 | 0.16323 |

COCO covered 18,640 objects in 2,861 images and all 64 original terms.
LVIS covered 58,067 objects in 10,096 images, 53 original terms and
nine lesson terms. Those nine contributed 5,300 objects. There was no
COCO lesson coverage. Word means weight photos equally. Intervals use
4,000 paired word resamples.

The energy reduction over fixed shapes was 0.01470 [0.01341, 0.01603]
on COCO and 0.01581 [0.01439, 0.01728] on LVIS. Against exchanged
motion the reductions were **−0.00308** [−0.00412, −0.00209] and
**−0.00330** [−0.00445, −0.00216]. The nine lesson terms alone were
inconclusive at −0.00152 [−0.00428, 0.00156]. A
[post hoc breakdown](../run/elastic/breakdown.json) shows why this
matters. Compared with own motion, exchanged motion increased the
diversity term by 0.00392 on COCO and 0.00349 on LVIS. Neither
difference in mean distance to an actual target excluded zero.
The evidence supports additional variety. It fails the test for
object-specific structure.

[Forecasts](../run/elastic/predictions.npz) ·
[COCO results](../run/elastic/coco.json) and [rows](../run/elastic/coco.npz) ·
[LVIS results](../run/elastic/lvis.json) and [rows](../run/elastic/lvis.npz)

## Full images and edits

| Fit | Singles by seed | Reversed pairs in order | Full PNG archive |
| --- | --- | --- | --- |
| Earlier | [Earlier galleries](../recurrence/README.md#full-image-comparison) | [Comparison](../run/elastic/reversals.png) | [520](../run/recurrence/images.zip) |
| Fixed | [1049](../run/elastic/fixed/singles-0.png) · [2671](../run/elastic/fixed/singles-1.png) · [3943](../run/elastic/fixed/singles-2.png) · [5821](../run/elastic/fixed/singles-3.png) | [1](../run/elastic/fixed/pairs-0.png) · [2](../run/elastic/fixed/pairs-1.png) · [3](../run/elastic/fixed/pairs-2.png) · [4](../run/elastic/fixed/pairs-3.png) | [520](../run/elastic/fixed/images.zip) |
| Bent | [1049](../run/elastic/singles-0.png) · [2671](../run/elastic/singles-1.png) · [3943](../run/elastic/singles-2.png) · [5821](../run/elastic/singles-3.png) | [1](../run/elastic/pairs-0.png) · [2](../run/elastic/pairs-1.png) · [3](../run/elastic/pairs-2.png) · [4](../run/elastic/pairs-3.png) | [520](../run/elastic/images.zip) |

Inspect [the first six at native resolution](../run/elastic/native.png),
[the paired examples](../run/elastic/reversals.png) and
[every eight-example lesson](../run/elastic/lessons.png).
In the first six, the bus has a roof and dark windows, but bending
curves the chassis. The hat and tree are multicolored fragments. The
train and laptop float in a diffuse setting. Across seeds even clock
faces and oranges that remain recognizable lack consistent small
details. The lesson prompts often inherit unrelated material, and the
toothbrush in the first pair brings along a person. Reversals preserve
these mistakes. The [published examples](https://arxiv.org/pdf/2612.12225)
in Figures 1 and 3 show much more coherent anatomy, surface texture,
illumination, contacts with the environment and fidelity to complex
descriptions. Our grammar rejected all 32 attempts per fit, including
five partial captions and three complete captions at four seeds.
[Fixed log](../run/elastic/fixed/reference-results.json) ·
[Bent log](../run/elastic/reference-results.json).
We made no shorter substitutions. A matched-prompt comparison remains
unavailable.

Across the frozen scenes, the word-averaged normalized outline Jaccard
distance from fixed to bent was 14.85% [14.07, 15.63]. See
[fixed](../run/elastic/fixed/report.json) and [bent](../run/elastic/report.json)
reports for image statistics. Mean absolute RGB error to the closest
aligned contributor was [29.52](../run/elastic/fixed/resemblance.json)
and [29.62](../run/elastic/resemblance.json) respectively on the 0–255
scale. The bent audit projects each cell's interior with its own
homography. The smallest aligned errors were 11.41 and 11.49. This
cannot rule out memorization.

Enabling the 16 lessons left all 256 original programs unchanged per
fit. Each lesson uses at most its eight prescribed observations.
[All 520 region moves](../run/elastic/edits.json) changed pixels only
inside the affected footprints. The selected region was a median 35.6%
of occupied cells. [First six edits](../run/elastic/edits.png) ·
[All edited PNGs](../run/elastic/edited.zip). These are same-scene
interventions. Hidden-part transfer, physical persistence, new word
recognition and human judgments remain open.

## Fitting both directions in frame

The [primary run](../run/elastic/geometry.json) keeps parents unchanged
when bending, so some quads leave the scene. We tested [translation](FRAME.md)
and then [common scaling](SCALE.md) separately on all 200 pair images.

| Variant | Any clipped corner | Occupied center outside | Severe overlap |
| --- | ---: | ---: | ---: |
| Bent | 75 | 22 | 4 |
| [Translation alone](../run/elastic/frame.json) | 0 | 0 | 8 |
| [Translation and common scale](../run/elastic/contain.json) | 0 | 0 | 0 |

Severe overlap exceeds a quarter of the smaller high-opacity footprint.
For 56 images, translation alone could not fit the two complete spans
with a one-pixel gap. The second rule shrank both parents in those 56
images. The nominal scale averaged 96.94% overall and reached a minimum
of 75%. Mean occupied area as a fraction of the canvas fell from 7.01%
to 6.43% for the smaller subject and 15.81% to 14.57% for the larger.
Mean movement per parent was 6.82 pixels [5.70, 7.98]. All 100 reversal
pairs preserved all parameters apart from translation within each
variant. Center order agreed with the prompt on all 200 images. This
checks program coordinates. It cannot establish that a viewer could
identify either object.

![First five pair prompts](../run/elastic/framing.png)

[Translation gallery](../run/elastic/framed-all.jpg) and [PNGs](../run/elastic/framed.zip) ·
[Common scale gallery](../run/elastic/contained-all.jpg) and [PNGs](../run/elastic/contained.zip)

## Reproduce

Use Python 3.12 under Linux. Run from `latent_programs/` in a separate
checkout since the workflow overwrites study results. For full fitting
and resemblance checks, follow [prior staging](../recurrence/README.md#reproduce-the-study)
through `recurrence.propose train`. Keep earlier fitted weights,
memberships, splits and spatial rules. For scoring, stage the two
[verified annotation archives](../profiles/README.md) in
`cache/knowledge/`. The scorer joins official polygons to the previous
unit IDs. Only the scorer opens these files. Install DejaVu Sans for
figures and optionally Playwright with Chromium at `/usr/bin/chromium`
for browser checks. No new shared training is needed.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m elastic.fit
python3 -m elastic.predict
python3 -m elastic.score
python3 -m elastic.decompose
python3 -m elastic.render
python3 -m elastic.report
python3 -m elastic.edits
python3 -m elastic.lessons
python3 -m elastic.audit
python3 -m elastic.reframe
python3 -m elastic.reframe --resize
python3 -m elastic.figures
python3 -m elastic.check_browser
python3 -m unittest elastic.test_elastic
python3 -m elastic.bundle generator.zip
```

The tests run on committed evidence without the source images.
Open `cache/elastic/scenes.html` to edit all 520 original trials.
[Checksums](../run/elastic/hashes.json) · [Costs and chronology](../run/elastic/ledger.json)
