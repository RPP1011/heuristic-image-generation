# Which object did the speaker mean?

**Appearance that recurs across photos helped locate the named object.**
Average overlap increased from 34.5% to 35.1% on 1,683 disjoint photos.
Small objects still lost to another category about one time in three.
New source groups improved some shapes and damaged others. Both fits
remain far below [DreamLite2](https://huggingface.co/papers/2612.12225)
in detail, scene coherence and prompt fidelity. [Human evaluation](../quality/PROTOCOL.md)
stays deferred. The [full objective](../discovery/PROTOCOL.md) remains open.

[First seed across all 80 terms](../run/referents/comparison.png) ·
[Move a linked region](../run/referents/edits.png) ·
[Outputs, failures and weights](../run/referents)

![First six full images in frozen order](../run/referents/native.png)

## Generate and hand edit

With Python 3.12, run from `latent_programs/`. The published generator
works with the training photos and evaluation archives unavailable.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m referents.fixed 'boat above cat' --seed 23 --out fixed
python3 -m referents.generate 'boat above cat' --seed 23 --out regrouped
python3 -m referents.direct 'boat above cat' --seed 23 --out color
python3 -m discovery.editor --state color/state.json --png replay.png
cmp color/image.png replay.png
python3 -m referents.inspect
python3 -m unittest referents.test_referents
```

Open `cache/referents/scenes.html` offline. **Training photos** switches
between the two fits for each prompt and clears edits. Change a cell,
linked region, parent or shared motif. Try direct color, surface lighting
and the earlier boundary correction. Export PNG or save the actual
geometry as JSON. This short program bypasses both the planner and the
encoder. The edit changes the first component and leaves the second in place.

```python
from discovery.geometry import body, component, decode, edit, scene

a = component(3, 0, 0, 25, 31, 0, [20, 8, 14], gain=(3, 6, 1))
b = component(4, 46, 0, 22, 17, 12, [8, 16, 7])
z = scene([body(0, 0, []), body(40, 60, [a, b])], 128)
z["readout"] = "rgb8"
before = decode(z)
after = decode(edit(z, "one", 1, 0, x=-17, width=20, angle=16))
```

## Evidence from speech and pointing

The [protocol](PROTOCOL.md) uses the [original split](../run/discovery/challenge.json).
All 6,060 base photos are eligible. Of those, 175 had multiple
narrations and at least one relevant mention. The same word occurred in
another record of the photo for 668 of 791 aligned mentions. Narrations
can come from the same person. Each photo contributes equal weight to
[aggregate moments](../run/referents/moments.json). Ridge regression
learns [15 coefficients](../run/referents/weights.json) at 1/4096 precision
for timing, word order and generic surrounding words. The result is
an uncalibrated score. Even a color word can be repeated.

[Memory](memory.py) accumulates one event per photo and word, with
5,635 for the original words and 128 in separate lessons. The score
sets an observation weight clipped to [.25, 1.1]. The gesture size
is a weighted mean log radius relative to the short side, with .035
added before the log. The appearance model compares smoothed joint
histograms under and away from each stroke. It encodes Lab color,
brightness with texture, and chroma with texture. To fit a training
view we subtract its own contribution from the word statistics.
Each new term has only seven other photos for that step.

The [support estimator](support.py) adjusts the distance penalty of the
[earlier graph](../seams/cut.py) using gesture size. It rewards
recurring appearance and penalizes proximity to a different content
word's gesture 0.75 to 6.4 seconds away. Such a word could describe
a part of the target. Coefficients for combining cues, smoothing and
reliability are shared design choices. The previous graph, a size
change alone, single cue omissions and a cyclic shift of the word
statistics within each vocabulary partition provide controls.

## Results on disjoint photos

The [split](../run/referents/split.json) covers 2,932 new COCO training
photos on shard 10. We [froze](../run/referents/proposals.npz) both speech
scores and all six predictions for 3,588 queries across 2,084 photos
before reading the evaluation polygons. Only 79 terms had aligned
events. Toaster was absent. Of 2,737 queries with exact category names,
2,287 had an eligible same-name union of non-crowd polygons covering
4 to 1,020 cells at 32 × 32. There were 63 matched terms. Neither an
unmatched mention nor an absent exact name proves the object was missing.

Within each of the 51 terms with both outcomes, score one matched photo
against one unmatched photo, ties worth half. Averaged over words,
the repeat score ranked the match higher .600 of the time, compared
with .644 for the earlier priority. **The repeat rule lost** by .045
[.004, .088]. The learned target differs from physical presence.

| Target size | Queries | Photos | Earlier IoU | New IoU | Paired change, 95% interval | Another category wins, earlier → new |
|---|---:|---:|---:|---:|---:|---:|
| All | 2,287 | 1,683 | .3454 | .3512 | +.0057 [.0039, .0077] | 21.19% → 21.17% |
| Below 1/16 | 1,036 | 836 | .2473 | .2497 | +.0024 [−.0003, .0052] | 34.15% → 33.82% |
| 1/16 to below 1/4 | 781 | 719 | .4066 | .4118 | +.0052 [.0027, .0079] | 15.76% → 16.25% |
| At least 1/4 | 470 | 453 | .4048 | .4171 | +.0123 [.0086, .0163] | 12.95% → 12.66% |

The full method gained .0039 [.0021, .0056] in intersection over union
over removing appearance, .0035 [.0015, .0055] over swapping priors
and .0006 [−.0002, .0014] over removing other gestures. Only the first
two comparisons have positive lower limits. Small targets still have
a predicted area roughly 3.55 times the annotated area on a geometric
mean basis. The small-target change in wrong-category rate was −.33
percentage points [−1.22, +.54]. **The joint criterion failed.**

[All measurements](../run/referents/localization.json) ·
[Matched rows](../run/referents/matches.json). Each row gives photo ID,
word, annotated area, number of alternatives and measurements in the
order recorded in the summary. Average within photo, word or unordered
pair before taking 4,000 paired bootstrap draws with seed 734721.
Intervals are pointwise and do not adjust for multiple comparisons.

## What changed in generation

The first fit holds all 475 ordered triples and reflections fixed.
The second considers up to 64 candidates per word, including at most
eight lesson observations. [Grouping](fit.py) uses the earlier contour
quality, priority, repeat score, appearance contrast, gesture size
agreement and the shape and relative brightness distance between views.
Both fits use the same registration, positive three-way material pooling
and [shared renderer](../discovery/geometry.py). Inference draws from
quantized parameters using a prompt and seed. It reads no photographs.
All 256 original scene programs reproduced exactly with the lessons
disabled. [Shared and original weights](../run/referents/retention.json)
kept their hashes. Program retention does not establish blind naming.

Within a pose the two groups shared on average 29.3% of their sources
for original terms and 54.5% for lessons. Only 12.2% and 26.0% retained
the first contributor. Appearance contrast rose by .274 and .113 in
the fitted units. On original terms repeat scores actually fell by
.012 [.004, .021]. [These comparisons](../run/referents/groups.json)
reflect multiple changes in eligibility and ranking.

## Image quality and failures

[DreamLite2 Figure 1](https://arxiv.org/pdf/2612.12225#page=2) shows
coherent views of a curled cat on a windowsill, a steaming cup with
a handle and a landscape with depth. The right column of
[Figure 3](https://arxiv.org/pdf/2612.12225#page=7) depicts detailed
faces, clothing, animals, branches, leaves and shadows. I compared
the first six full images at native size and inspected contact sheets
covering every image in both fits. These are observations from
development. The paper presents selected examples. A few favorable
comparisons cannot establish parity.

The regrouped model sometimes recovers useful shapes. At seed 1049,
the airplane has distinct wings and a fuselage, and the orange has
a round outline and orange surface. Previously that orange looked like
a train. The bear now resembles a toy. A fork often depicts a person
instead of the utensil. The tree at seed 5821 has a straight cutoff
through foliage. Mouse at 5821 still shows a screen and keyboard.
The new words include a plate with a number on it and a mountain
that resembles an animal. A word's recurring context and multiple
meanings can both mislead this procedure.

In the first six prompts the regrouped laptop and train have clearer
silhouettes than before. The pair has little indication of a common
ground plane. The frisbee has no clear disc and the cake resembles a
pizza. Across the galleries, perspective and illumination often differ
between subjects. Surfaces merge, limbs disappear, and sharp boundaries
meet a blurred field. Some poses recur across seeds. The background
model blends three inpainted estimates, then blurs their illumination.
It cannot recover a supporting surface or a plausible horizon reliably.
This remains **well below the minimum for human review**.

Each fit failed 32/32 attempts at the eight [paper descriptions](../quality/reference.json)
over four seeds. Three descriptions are complete and five are based on
visible caption fragments. The parser accepts one known term or two
joined by a spatial relation. It rejected every description before
rendering. [Fixed attempts](../run/referents/fixed/reference-results.json) ·
[Regrouped attempts](../run/referents/reference-results.json). No shorter
prompt counted in their place.

| Inputs | Same triples | Regrouped |
|---|---|---|
| 80 terms, seed 1049 | [All](../run/referents/fixed/singles-0.png) | [All](../run/referents/singles-0.png) |
| Seed 2671 | [All](../run/referents/fixed/singles-1.png) | [All](../run/referents/singles-1.png) |
| Seed 3943 | [All](../run/referents/fixed/singles-2.png) | [All](../run/referents/singles-2.png) |
| Seed 5821 | [All](../run/referents/fixed/singles-3.png) | [All](../run/referents/singles-3.png) |
| Pairs 1–25 both ways | [All](../run/referents/fixed/pairs-0.png) | [All](../run/referents/pairs-0.png) |
| Pairs 26–50 | [All](../run/referents/fixed/pairs-1.png) | [All](../run/referents/pairs-1.png) |
| Pairs 51–75 | [All](../run/referents/fixed/pairs-2.png) | [All](../run/referents/pairs-2.png) |
| Pairs 76–100 | [All](../run/referents/fixed/pairs-3.png) | [All](../run/referents/pairs-3.png) |
| Native images and [key](../run/discovery/key.json) | [520 PNGs](../run/referents/fixed/images.zip) | [520 PNGs](../run/referents/images.zip) |
| Linked edits | [520 PNGs](../run/referents/fixed/edited.zip) | [520 PNGs](../run/referents/edited.zip) |

On the 256 original, 64 lesson and 200 paired prompts, fine luminance
contrast measured 3.71, 3.77 and 4.27 with the fixed sources and 3.63,
3.73 and 4.17 with regrouping. The earlier sample of 400 photos averaged
10.20. For the original words, low-contrast area rose from 11.4% to
15.0% with regrouping. The [fixed](../run/referents/fixed/report.json)
and [regrouped](../run/referents/report.json) reports include uncertainty,
grid effects and all shape measurements. These measure properties of
the signal and cannot determine recognition or quality.

## Geometry, source dependence and speed

Across 720 subject appearances, average normalized Jaccard distance
between silhouettes at a given seed was .122 [.109, .136] from changing
support and .349 [.322, .376] after regrouping. Each fit produced
2.99 distinct silhouettes per word on average over four seeds.
A [post hoc check](PLACEMENT.md) found identical programs except for
subject translation in all 100 reversals in both fits. All 200 centroid
directions in each fit agreed with the request, none with the opposite.
Every high-opacity cell center was inside the canvas. The two subjects
were on average [112.6](../run/referents/fixed/placement.json) and
[111.2](../run/referents/placement.json) pixels apart along the requested
axis. These tests say nothing about recognizing the two objects.

The [linked edit](../affinity/EDITS.md) moved the largest region in
the first subject eight pixels right and six up. All 1,040 outputs
changed with zero changed pixels outside the predicted bounds. The
median region moved 80.2% of its subject's cells in the
[fixed fit](../run/referents/fixed/edits.json) and 75.3% in the
[regrouped fit](../run/referents/edits.json). It moved the entire
subject in 11 and 14 images respectively. These are local region IDs.
Persistence and sibling preservation in an unseen view remain unproven.

The fitted material shares for a contributing observation range
from .069 to .830 across both models. On a 0–255 scale, mean closest
source RGB error before and after registration was
[42.78 and 29.80](../run/referents/fixed/resemblance.json) with fixed
sources and [40.77 and 29.01](../run/referents/resemblance.json) with regrouping.
Minimum registered errors were 15.50 and 12.13. Individual source
influence remains substantial. An error above zero cannot rule out
memorization.

[Batching](RASTER.md) reuses the same quadrilateral projection in
the shared renderer. On the first 48 ordered scenes and their edits
per fit, rasterization was [2.91×](../run/referents/fixed/throughput.json)
and [2.74×](../run/referents/throughput.json) faster by process CPU
time. All 192 tested floating-point rasters matched exactly. The final
RGB arrays matched every original and edited PNG across both models.
Timing excludes planning and readout. Shared and individual warps
continue to use the general path.

## Reproduce the fits

Use a separate checkout for training. These commands overwrite results.
Follow the [previous staging instructions](../seams/README.md#reproduce-the-study)
for timed speech, training RGB, evaluation polygons and frozen models.
Keep the source tables and earlier splits. PyArrow is needed for staging,
and Playwright with Chromium runs the browser check.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m referents.data
python3 -m referents.teach
python3 -m gestures.solve < run/referents/moments.json | cmp - run/referents/weights.json
python3 -m referents.memory
python3 -m referents.localize
python3 -m referents.fit
python3 -m referents.render
python3 -m referents.report
python3 -m referents.audit
python3 -m referents.placement
python3 -m referents.speed
python3 -m referents.score
python3 -m unittest referents.test_fit referents.test_referents
python3 -m referents.inspect
python3 -m referents.check_browser
```

[Freeze points and costs](../run/referents/ledger.json) ·
[SHA-256 hashes](../run/referents/hashes.json).
The Runpod CPU worker solved the shared repeat rule from aggregate
statistics. Local replay matched byte for byte. Estimated compute
through shutdown verification was under $0.005. The worker was stopped
explicitly and verified exited. RGB processing, per-word estimation,
rendering and evaluation ran on the existing Cloud CPU.
