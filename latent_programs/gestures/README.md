# Can repeated pointing teach the model where an object ends?

**It helped choose between some guesses, but the previous method found
more of the right object.** When different people or narration records
mention the same term in one scene, their gestures often visit a common
area. That area can include a nearby object, or just the most noticeable
part of a larger object. A second experiment found no reliable improvement
from learning how brightness varies below a subject.

[Compare all 80 terms at seed 1049](../run/gestures/comparison.png) ·
[Move a region](../run/gestures/edits.png) ·
[See lighting differences](../run/gestures/light/native.png) ·
[Evidence, weights and outputs](../run/gestures)

![First six full images in frozen order under four conditions](../run/gestures/fixed/native.png)

## Where generation falls short

Compare with [DreamLite2 Figure 1](https://arxiv.org/pdf/2612.12225#page=2)
and [the last column of Figure 3](https://arxiv.org/pdf/2612.12225#page=7).
The [quality requirement](../quality/PROTOCOL.md) is still far out of
reach. Sometimes a clock face or laptop looks familiar. Often stripes
survive without a head or legs, or a person appears instead of the
requested object. The backgrounds look like blurred color fields. Objects
float over them, including in the paired scenes. A change of direction
can swap these fragments without producing two coherent objects. Texture,
material boundaries and contact with the environment remain weak.

At seed 1049 the bird is a green fragment. The orange resembles a train
at 1049 and 2671. At 5821 a rectangular patch with a person intrudes
into the new tree and the mouse looks like a monitor. In the bottle
above skis scene at 604 the upper object includes a person at a computer.
These are examples from the complete sheets below. No reader chose
the draws. The [original human and persistence tests](../discovery/PROTOCOL.md)
remain open. Human review stays deferred.

| Condition | All 80 terms at each seed | All 100 pairs in both directions | Native 256 × 256 |
|---|---|---|---|
| Previous | [All sheets](../affinity/README.md#check-every-full-image) | [All reversals](../affinity/README.md#check-every-full-image) | [520 PNGs](../run/affinity/images.zip) |
| New boundaries, previous sources | [1049](../run/gestures/fixed/singles-0.png) · [2671](../run/gestures/fixed/singles-1.png) · [3943](../run/gestures/fixed/singles-2.png) · [5821](../run/gestures/fixed/singles-3.png) | [1–25](../run/gestures/fixed/pairs-0.png) · [26–50](../run/gestures/fixed/pairs-1.png) · [51–75](../run/gestures/fixed/pairs-2.png) · [76–100](../run/gestures/fixed/pairs-3.png) | [520 PNGs](../run/gestures/fixed/images.zip) |
| New boundaries, regrouped | [1049](../run/gestures/singles-0.png) · [2671](../run/gestures/singles-1.png) · [3943](../run/gestures/singles-2.png) · [5821](../run/gestures/singles-3.png) | [1–25](../run/gestures/pairs-0.png) · [26–50](../run/gestures/pairs-1.png) · [51–75](../run/gestures/pairs-2.png) · [76–100](../run/gestures/pairs-3.png) | [520 PNGs](../run/gestures/images.zip) |
| Regrouped with lighting | [1049](../run/gestures/light/singles-0.png) · [2671](../run/gestures/light/singles-1.png) · [3943](../run/gestures/light/singles-2.png) · [5821](../run/gestures/light/singles-3.png) | [1–25](../run/gestures/light/pairs-0.png) · [26–50](../run/gestures/light/pairs-1.png) · [51–75](../run/gestures/light/pairs-2.png) · [76–100](../run/gestures/light/pairs-3.png) | [520 PNGs](../run/gestures/light/images.zip) |

[Prompts, seeds and IDs](../run/discovery/key.json) ·
[Reference descriptions](../quality/reference.json).
All 32 attempts at the paper descriptions failed in each of the
[fixed](../run/gestures/fixed/reference-results.json),
[regrouped](../run/gestures/reference-results.json) and
[lit](../run/gestures/light/reference-results.json) conditions.
Only one term or two terms with a spatial relation are supported.
Three captions are complete, five use normalized visible fragments.
There were no substitute prompts.

## Generate, hand edit and replay

From `latent_programs/` with Python 3.12 and the published weights, run

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m gestures.generate 'boat above cat' --seed 23 --out drawing
python3 -m gestures.fixed 'boat above cat' --seed 23 --out fixed
python3 -m gestures.light 'boat above cat' --seed 23 --out lit
python3 -m discovery.editor --state lit/state.json --png replay.png
cmp lit/image.png replay.png
python3 -m gestures.inspect
python3 -m unittest gestures.test_gestures
```

Open `cache/gestures/scenes.html` offline. Choose any of the 520
scenes or load a JSON program. Select a cell, choose **Move region**
and drag. Use **Parent group** to move a whole subject. Toggle **Use
learned surface lighting** and adjust **Near** and **Wide**. Negative
values darken the background. Use **Changed pixels only** to see the
extent, then save the PNG or the actual scene coordinates.

A decoder test can bypass all language and image inference. Here a
single motif moves right by 32 pixels. The negative light values are
deliberately strong hand edits for testing. The generated samples use
the actual fit.

```python
from discovery.geometry import body, component, decode, edit, scene

cell = component(1, 0, 0, 54, 42, 0, [3, 7, 9])
z = scene([body(0, 0, []), body(72, 78, [cell])])
z["surface"] = [-2020, -611]
before = decode(z)
after = decode(edit(z, "parent", 1, 0, x=104))
```

The [linked edit test](../affinity/EDITS.md) moved the largest region
of the first subject in each primary scene. All 520 images changed,
with zero changes outside the prescribed bounds. Median area changed
was 13,922 pixels out of 65,536. The median first subject had five
regions and the largest contained a median 78.1% of cells. For 13
images it covered the entire subject. These handles are coarse and
view specific. The test does not establish correspondence across views
or sibling preservation. Lighting was off for this test. Turning it on
allows changes to the surroundings.
[All edits](../run/gestures/edited.zip) ·
[Measurements](../run/gestures/edits.json) ·
[Manual and replay checks](test_gestures.py) ·
[Browser checks](check_browser.py)

## What did the model learn from pointing?

The [protocol](PROTOCOL.md) starts with [6,060 eligible training photos](../run/discovery/challenge.json).
Of these, 201 had multiple narration records, and 141 supplied 668
events where another record used the same word and pointed. Records
can come from the same person. For each event, derive ten candidate
regions using the whole gesture, middle, early, late or most revisited
part, each at two scales. Use RGB partitioning around the gesture.
Score each region by soft overlap with the smoothed pointing of the
other records. Center within each event, average moments by photo and
fit 24 shared linear coefficients in units of 1/4096. They combine
cursor coverage, nearby speech, position, size, contrast and boundary
cues. At inference one record suffices. No instance labels or masks
entered the fit.
[Features](choices.py) · [Target](teach.py) ·
[Counts](../run/gestures/fit-counts.json) ·
[Weights](../run/gestures/weights.json)

On [COCO train shard 8](../run/gestures/split.json), 2,089 of
2,932 new photos yielded 3,605 photo–word queries across 79 terms.
[All seven predictions](../run/gestures/proposals.npz) were frozen
in commit `b5822f1` before evaluation. Exact-name matching and the
area filter retained 2,311 matches in 1,680 photos for 63 terms.
The evaluator uses the union of non-crowd instances with 4 to 1,020
occupied cells at 32 × 32. Different instances of a term can all
contribute. Every method uses identical queries.

| Method | Intersection over union | Precision | Recall | Centroid hit | Overlap below .10 |
|---|---:|---:|---:|---:|---:|
| Previous motion method | .3280 | .5000 | .6110 | .6446 | 21.39% |
| Whole stroke | .3177 | .5356 | .5391 | .6419 | 25.19% |
| Choose scale only | .3226 | .5282 | .5577 | .6467 | 23.13% |
| Average all ten | .2863 | .5985 | .4174 | .6770 | 28.06% |
| Middle only | .2866 | .5640 | .4554 | .6567 | 28.42% |
| Reversed ranking | .1904 | .6258 | .2408 | .6696 | 49.23% |
| Learned ranking | .3197 | .4880 | .5916 | .6177 | 22.78% |

**The main test failed.** The learned ranking beat the average by
.0334 [.0255, .0414]. It trailed the previous method by .0083
[.0031, .0132]. Its difference against choosing scale alone was
−.0029 [−.0074, .0016]. The learned rule used the whole stroke for
1,895 queries. Agreement with other gestures is a poor substitute for
the subject boundary. The time-concentrated control in the frozen code
uses the middle of the cumulative gesture weight. Early and late
windows have the same programmed width.
[All matches](../run/gestures/matches.json) ·
[Paired results](../run/gestures/localization.json) ·
[Choices and low overlap](../run/gestures/tails.json)

All reported 95% intervals use 4,000 bootstrap draws with seed 734721.
Photo estimates average within each photo first. Generation results
resample terms for singles and unordered pairs for reversals. The
720-subject analyses average within terms first. The generation suite
has been used in earlier studies and serves as a development comparison.

## Why did the silhouettes change?

The generator uses the learned ranking regardless of the test result.
It considers up to 20 observations per term and aligns observations
in triples using bounded optical flow. The earlier [motion method](../affinity/README.md#how-the-model-generates-a-scene)
groups cells and pools materials. Three distinct photos contribute to
every mode with positive mixing weights ranging from .070 to .810.
Each mode stores a 48 × 48 field of nine signed bytes and a two-byte
binding per cell plus a 32 × 32 field of eight bytes per environment
cell. At inference a term and seed sample a mode and its variations.
[Learned directions](../run/discovery/spatial.json) and programmed
extent rules place the groups. One [renderer](../discovery/geometry.py)
draws the explicit cells. It needs no training images at inference.

The [379 original modes](../run/gestures/base.npz) use
[599 source IDs](../run/gestures/base-sources.json). The
[96 new modes](../run/gestures/lessons.npz) use
[112 IDs](../run/gestures/lessons-sources.json), six to eight per word.
[Adding the lessons](../run/gestures/retention.json) kept all shared
weights and all 256 original scene programs identical. We do not know
whether people could name these new objects. There is considerable
memory per mode. Comparing all 720 subject occurrences to each of
their contributors, the mean absolute difference to the closest was
40.57 [39.21, 41.89] before alignment and 29.63 [28.59, 30.67]
after alignment on a 0–255 scale, with minimum 13.74 after alignment.
[Memorization remains a risk](../run/gestures/resemblance.json).

Changing the boundaries also changes which photos group together.
At the same mode index, only 6.0% of original and 10.4% of lesson
triples kept the exact same IDs in order, averaged by term. After
seeing those IDs, we [specified a control](FIXED.md) that reuses
the earlier triples in order with the same reflections. The
[paired comparisons](../run/gestures/fixed/report.json) use the
normalized shapes of all 720 subjects before placement.

| Change at the same seed | Mean Jaccard distance between silhouettes |
|---|---:|
| Change boundaries and realign, keeping sources fixed | .219 [.203, .237] |
| Then allow regrouping and new reflections | .277 [.253, .303] |
| Both changes together, compared with previous | .324 [.302, .347] |

Regrouping moved the outlines more by .058 [.031, .085]. The order
of the interventions matters. The distances measure sensitivity, and
cannot tell us which shape better represents the requested object.
Across four seeds the mean number of distinct shapes per word remained
2.99. Pairwise distance rose from .301 to .312, a difference of .011
[−.014, .036].

| Full images | Flat area | Fine contrast | Coarse contrast | Grid discontinuity ratio |
|---|---:|---:|---:|---:|
| 256 original | 11.17% | 3.64 | 10.33 | 2.56 |
| 64 lessons | 10.23% | 3.64 | 10.33 | 2.59 |
| 200 compositions | 14.48% | 4.11 | 10.10 | 2.79 |
| 400 separate COCO photos | 5.99% | 10.20 | 21.64 | 1.01 |

[Full diagnostics and intervals](../run/gestures/report.json) ·
[Per-image measurements](../run/gestures/stats.npz).
Fine contrast remains low and grid seams remain visible.

### Why do some subjects look oval?

An [exploratory audit](fallback.py) after rendering regenerated all
ten hypotheses with the RGB partition replaced by its gesture prior.
Of the contributing photo–word estimates, 206/644 original and 64/112
lesson estimates exactly matched at least one gesture-only field.
Across 720 generated subject occurrences, 361 had at least one such
contributor, 204 had a majority and 73 had all three. The term-weighted
rate for a majority was 30.8% [23.3%, 38.5%]. Counts describe inputs,
not their mixing weight or the final visible area. For giraffe at
1049 and 3943 all three matched. For orange none did at any seed.
The [audit](../run/gestures/fallback.json) suggests two separate
problems. A follow-up should test image boundaries when the partition
fails, and use speech context to distinguish a named object from a
nearby one or a color. Keep source groups fixed first, then measure
the effect of changing membership separately across all terms.

## Does surface lighting help?

In the [lighting experiment](LIGHT.md), 776 of 1,154 training estimates
had enough room beneath and beside the subject, covering 705 of 1,026
photos. Model log brightness below the estimated subject relative to
the sides at the same height. The two [programmed distance profiles](../discovery/lighting.py)
yielded [coefficients](../run/gestures/light/weights.json) +64 and +92
in units of 1/4096. Both slightly brighten the background. The fitted
constant was +68. Test eligibility was independent of polygon matches,
with [2,584 of 3,605 estimates](../run/gestures/light/test-counts.json)
in 1,664 photos.

| Model | Mean squared error | Reduction from using learned field |
|---|---:|---:|
| Zero | .212509 | −.000177 [−.000589, .000243] |
| Constant | .212722 | .000037 [−.000121, .000198] |
| Reversed sign | .212820 | .000135 [−.000688, .000973] |
| Two fitted coefficients | .212685 | — |

[Neither required difference was reliable](../run/gestures/light/test.json).
The test uses a subject estimate derived from the same RGB. It cannot
demonstrate cast shadow prediction or hidden pixel recovery. Every lit
program differed only by the two values in `surface`. Lighting changed
4.08%, 3.81% and 2.27% of pixels for the original, lesson and pair
groups. [Absolute changes](../run/gestures/light/report.json) averaged
.194, .173 and .097 levels across the full images on a 0–255 scale.
The subjects still look suspended.

## Reproduction and costs

For refitting in a separate checkout, follow the [earlier dataset and
weight instructions](../affinity/README.md#reproduction-and-costs)
through the motion study. Keep the timed narratives, COCO training
photos and evaluation archive. The [split](../run/gestures/split.json)
records the held-out IDs and digests. The [shard list](../shards.txt)
pins the source. Scoring alone reads evaluation polygons. Regeneration
overwrites outputs. The last command requires Playwright and Chromium.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m gestures.data
python3 -m gestures.teach
python3 -m gestures.solve < run/gestures/moments.json | cmp - run/gestures/weights.json
python3 -m gestures.localize
python3 -m gestures.fit
python3 -m gestures.render
python3 -m gestures.report
python3 -m gestures.audit
python3 -m gestures.fallback
python3 -m gestures.edits
python3 -m gestures.lightdata
python3 -m gestures.lightsolve < run/gestures/light/moments.json | cmp - run/gestures/light/weights.json
python3 -m gestures.light_render
python3 -m gestures.light_report
python3 -m gestures.fixed_fit
python3 -m gestures.fixed_render
python3 -m gestures.fixed_report
python3 -m gestures.score
python3 -m gestures.lighttest
python3 -m gestures.timing
python3 -m gestures.inspect
python3 -m gestures.check_browser
```

An [optimization](../discovery/tiles.py) batches setup of background
cells before their individual warps. On the first 24 previous scenes,
that stage used 0.273 instead of 3.194 CPU seconds in total, an
11.7× speedup with [identical floating-point results](../run/gestures/tiles.json).
This measures only unmodified background grids. An earlier combined
remap differed in 1,716 channels by up to 0.00000191 on the first
image and was discarded.

[Runpod costs and freeze commits](../run/gestures/ledger.json) ·
[All output digests](../run/gestures/hashes.json). Two CPU workers
solved the two fits from aggregate moments for about $0.0021 total
estimated active compute. Both were explicitly stopped and verified
exited. Both solutions matched local replay byte for byte. Image
processing, mode fitting and evaluation ran on the existing Cloud CPU.
