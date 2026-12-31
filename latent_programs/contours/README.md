# Learning shapes from timed pointing

**Image quality is still well below [DreamLite2](https://huggingface.co/papers/2612.12225).**
The new estimator improved average intersection over union (IoU) with the
pointed subject. The generator varied silhouettes more across seeds. The images still show wrong subjects, incompatible poses
blended together and objects floating apart from their surroundings.
Defer human annotation. The [quality requirement](../quality/PROTOCOL.md)
and [original challenge](../discovery/PROTOCOL.md) remain open.

[First six IDs at native resolution](../run/contours/native.png) ·
[All 80 terms at seed 1049, previous and new](../run/contours/comparison.png) ·
[Same 80, changing the background alone](../run/contours/focus/comparison.png)

![First six full images by study](../run/contours/native.png)

The first six IDs show some of the problems. At 2671 the old bus has a
long clear outline. The new one looks more like a block of buildings.
The new mouse is separated from its keyboard more cleanly. The tree at
5821 has an artificial oval boundary. The train and laptop look suspended
over the background. Elsewhere the red apple and striped zebra at 1049
are visible, but `orange` often yields a train and `mountain` yields a
skier or a board. A new mode can change which object is drawn.

The minimum reference is the complete scenes in
[Figure 1](https://arxiv.org/pdf/2612.12225#page=2) and the rightmost
column of [Figure 3](https://arxiv.org/pdf/2612.12225#page=7).
There is no consistent anatomy, fine material structure, shared lighting,
support surface or interaction comparable to those examples here.
The planner rejected all **32** requests as supplied in the
[reference test file](../quality/reference.json) in each condition.
Three captions were available in full and five descriptions use visible
fragments. There is no single-word substitution for unsupported requests.
[Original condition](../run/contours/reference-results.json) ·
[Defocused condition](../run/contours/focus/reference-results.json).
The reference only sets a visual standard. No reader scored or selected
outputs and no neural model contributed to synthesis.

## Run the generator and edit the geometry

Run from `latent_programs/` with Python 3.12. These commands require
only the checked-in weights and source. They work without training photos.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m contours.generate 'boat above cat' --seed 23 --out drawing
python3 -m contours.focus 'boat above cat' --seed 23 --out defocused
python3 -m discovery.editor --state drawing/state.json --png replay.png
python3 -m contours.inspect
python3 -m unittest contours.test_contours
```

Open `cache/contours/scenes.html` in a current browser. Each entry
contains the actual scene coordinates. Drag a parent center, drag one
occurrence's corner or transform all occurrences of a type. Group 1 is
the environment. Subject groups follow in prompt order. **Defocused** and
**Original** replace group 1 alone, resetting any edits to that group.
Undo recovers the prior values. **Apply learned boundary filter** switches
on the earlier optional [phase filter](../quality/FILTER.md). It was off
in both experiments. Save the whole program as JSON or the rendered
image as PNG. Change prompts and seeds in Python. The browser uses the
same [geometry](../discovery/geometry.py) and has small rounding differences.
The Python outputs are the measurement reference.

### All images in frozen order

| Single subjects | Defocused | Paired prompts in both directions | Defocused |
|---|---|---|---|
| [1049](../run/contours/singles-0.png) | [1049](../run/contours/focus/singles-0.png) | [1–25](../run/contours/pairs-0.png) | [1–25](../run/contours/focus/pairs-0.png) |
| [2671](../run/contours/singles-1.png) | [2671](../run/contours/focus/singles-1.png) | [26–50](../run/contours/pairs-1.png) | [26–50](../run/contours/focus/pairs-1.png) |
| [3943](../run/contours/singles-2.png) | [3943](../run/contours/focus/singles-2.png) | [51–75](../run/contours/pairs-2.png) | [51–75](../run/contours/focus/pairs-2.png) |
| [5821](../run/contours/singles-3.png) | [5821](../run/contours/focus/singles-3.png) | [76–100](../run/contours/pairs-3.png) | [76–100](../run/contours/focus/pairs-3.png) |

The [original background archive](../run/contours/images.zip) and
[defocused archive](../run/contours/focus/images.zip) each contain all
520 full images. Use the [key](../run/discovery/key.json) for prompts
and seeds, and the respective [original](../run/contours/manifest.json)
and [defocused](../run/contours/focus/manifest.json) manifests for these
images' hashes and part counts. The [earlier study](../quality/README.md)
remains available.

## Which parts of the pointing signal help?

The [protocol](PROTOCOL.md) uses the same [6,060 permitted source IDs and
128 lesson IDs](../run/discovery/challenge.json) as the earlier generator.
Use COCO Localized Narratives and RGB from detection-datasets/coco at
`cf0b22332314a937e9dc8a1957b21725430bb41d`. Extract the complete
pointer strokes at millisecond precision. On base data alone, compute
cross-photo agreement of local color and texture at 17 time offsets
for 695 words with at least 12 observations each. Maximize a regularized
ratio of agreement to total variance under nonnegative weights.
[The profile](../run/contours/profile.json) peaks 400 ms before the
middle of the word. Subtract the outer-bin median, retain the strongest
stroke, trim its outliers and seed an RGB graph cut from its extent.
If the appearance model fails to find a sufficiently large connected
region, use the path estimate. The primary procedure stayed frozen.

We made 3,517 proposals for 80 terms on 2,068 of the 2,932 photos in the
disjoint seventh train shard. We froze [all proposals](../run/contours/proposals.npz)
before opening test masks. The existing [polygon evaluator](../knowledge/grounding.py)
retains non-crowd unions covering 4 to 1,020 cells at 32 × 32.
An exact name and qualifying mask existed for **2,320** of these proposals,
covering 63 terms and 1,693 photos. A union can include instances that were
never pointed at. We averaged within photos before resampling.

| Method | IoU | Precision | Recall | Centroid hit |
|---|---:|---:|---:|---:|
| Previous single point | .264 | .425 | .589 | .565 |
| Uniform window and RGB | .308 | .530 | .514 | .623 |
| Timed path without RGB | .267 | .405 | .621 | .657 |
| Window shifted two seconds later | .192 | .396 | .332 | .446 |
| Learned window and RGB | .308 | .524 | .525 | .615 |

Mean IoU gained .0443 over the previous single point, with paired 95%
interval [.0354, .0532]. Recall fell. The difference from uniform timing
was −.0002 [−.0051, .0047]. These results support using the stroke and
the revised spatial estimator together. They give no measurable advantage
to learned timing over the simple window. This is localization with a
narrated photo available.
[Split and hashes](../run/contours/split.json) ·
[Term results and intervals](../run/contours/localization.json) ·
[All matched observations](../run/contours/matches.json).

## What the model stores

1. Rank at most 20 eligible views per word by speech prominence, clipping,
   contrast and mutual agreement. For each of four to six modes, align
   three different photos, allowing reflection. Use signed distance to the
   inferred edge and relative light as guides for bounded optical flow.
   Move all views toward intermediate coordinates. Fit opacity from
   truncated distances and pool color and two bands of local detail.
   Independently pool the context after filling the estimated foreground.
   No category-specific geometry was supplied.
2. For each mode store a 48 × 48 field of nine signed bytes per cell
   for motif type, RGB, gain, opacity and dispersion. Store a 32 × 32
   environment field of eight bytes per cell. These are substantial
   per-word appearance and shape parameters. The underlying 64 signed
   motifs, offset weights, spatial directions and codec stay shared.
   [Base weights](../run/contours/base.npz) contain 379 modes from
   [612 contributing source IDs](../run/contours/base-sources.json).
   [Lesson weights](../run/contours/lessons.npz) contain 96 modes from
   [110 of 128 allowed IDs](../run/contours/lessons-sources.json).
   Each new term has eight eligible photos. The original 256 programs
   and the [shared weight hashes](../run/contours/retention.json) stayed
   identical after adding these 16 entries. Naming remains untested.
3. Draw once per seed, word and occurrence. Programmed sampling weights
   fall by a factor of .81 per mode in fit order. A shared exposure and
   tint apply to the scene. The planner uses the learned spatial
   directions and sampled extents to place groups. Inverting the relation
   keeps the subject draws and environment fixed. No photo, external
   mask, location, reader or search over generated images is needed.
   These local motifs remain far from established persistent object parts.
4. Check [resemblance](../run/contours/resemblance.json) for all 720
   rendered subject occurrences. Map foreground cells back to the
   canonical grid and measure absolute RGB differences to each contributor
   before and after registration. Closest-view errors averaged by word
   were 42.34 [41.00, 43.70] and 31.98 [30.92, 33.10] on a 0–255 scale.
   The closest registered case was 16.12. Source resemblance and
   memorization remain concerns. Pixel differences cannot establish
   that meaningful structure transferred.

## What changed in the full images?

Average distinct normalized silhouettes across four seeds rose from 2.00
to 2.99 per term. Seventeen terms had four, 46 had three, 16 had two and
`phone` had one. Mean pairwise Jaccard distance rose from .214 to .334,
a change of .120 [.092, .149]. Wrong subjects also increase this distance.

| Group | Flat area, previous → new | Fine contrast | Grid ratio |
|---|---:|---:|---:|
| 256 original | 11.7% → 3.4% | 3.26 → 4.45 | 2.72 → 3.02 |
| 64 lesson | 11.3% → 2.4% | 3.51 → 4.55 | 2.56 → 3.03 |
| 200 pair | 17.0% → 0.6% | 3.83 → 4.96 | 2.76 → 2.83 |
| 400 validation photographs | 6.0% | 10.20 | 1.01 |

Grid artifacts grew worse in all three groups. Background clutter
contributed to the increase in fine contrast. See the
[metric definitions](../quality/PROTOCOL.md), [measurements](../run/contours/stats.npz)
and [estimates with paired intervals](../run/contours/report.json).
All paired intervals use 4,000 draws with seed 734721, resampling photos
for localization and terms or unordered pairs for generation.

### Change only the background

The [follow-up](FOCUS.md) replaces the environment parameters with
re-quantized estimates from a spatially varying disk blur in linear light.
The aperture and row-wise pooling are programmed. The 520 sets of
subject coordinates matched exactly. Every image had a nonempty interior.

| Group | Interior contrast, before → after | Outside contrast | Outside change, 95% interval |
|---|---:|---:|---:|
| Original | 9.269 → 9.269 | 5.784 → 2.019 | −3.765 [−3.994, −3.549] |
| Lessons | 9.208 → 9.207 | 6.212 → 2.080 | −4.132 [−4.603, −3.705] |
| Pairs | 13.356 → 13.356 | 6.023 → 1.865 | −4.158 [−4.333, −3.993] |

The outlines are easier to separate in some scenes. The backgrounds
are also flatter and many pairs still float. The softening does nothing
to restore incomplete anatomy or connect an object to the ground.
[All contrasts](../run/contours/focus/contrast.json) ·
[Intervals and full-image statistics](../run/contours/focus/report.json).

**Next priority.** The single-point baseline often includes too much
context, while the stroke estimator loses parts outside the gesture.
Test whether repeated local structures across views can recover missing
extremities and reject neighboring objects. Verify on new data before
using those structures to assemble new scenes. Keep the reference prompts,
failed outputs and [motion requirements](../discovery/PROTOCOL.md).

## Reproduction and cost

Use a separate checkout for refitting. Follow the [earlier cache
instructions](../discovery/README.md#reproduction-and-costs) and
[quality data instructions](../quality/README.md#reproduce-the-fit).
Retain the first six shards, metadata, four narration files and existing
shared weights. Staging fetches shard 6. Scoring alone uses the COCO
annotation archive. Fit and evaluation also used PyArrow 27.0.0,
SciPy 1.17.0, orjson 3.13.0 and the earlier data dependencies. The last
test uses Playwright 1.62.0 and Chromium. These commands overwrite results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m quality.data
python3 -m contours.stage
python3 -m contours.timing
python3 -m contours.solve < run/contours/agreement.json | cmp - run/contours/profile.json
python3 -m contours.localize
python3 -m contours.score
python3 -m contours.fit
python3 -m contours.render
python3 -m contours.report
python3 -m contours.audit
python3 -m contours.refocus
python3 -m contours.focus_report
python3 -m contours.compare
python3 -m contours.inspect
python3 -m contours.check_browser
```

The [ledger](../run/contours/ledger.json) records the freezes, retry and
shutdown. Runpod solved the timing coefficients using only aggregate
moments, with an estimated active compute cost of $0.00148. The worker
was confirmed exited. Local replay reproduced the profile byte for byte.
All image work ran on the existing Cloud CPU.
