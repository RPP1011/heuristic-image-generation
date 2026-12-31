# How much space should two subjects occupy?

[Compare six reversals at native size](../run/layout/native.png) ·
[See every severe overlap before and after translation](../run/layout/contact/severe.png) ·
[Generate and hand edit pairs](STUDIO.md)

**The model learned a wider range of sizes and positions. It often
assigned the larger size to the wrong subject.** Across 456 new photos
the distribution of relative area and the distribution of positions both
improved over the [previous planner](../framing/README.md). Shuffling
the link between relative size and placement actually helped. The
coupling hypothesis failed. The new views remain far below the
[minimum for human judgments](../quality/PROTOCOL.md).

## From co-mentions to two parent transforms

We kept the [original split](../run/discovery/challenge.json),
[subject programs](../referents/README.md), [mean backgrounds](../backdrops/README.md)
and [renderer](../discovery/geometry.py). On 6,060 training photos the
existing [speech rule](../referents/speech.py) yielded 3,232 events in
1,381 photos with at least two original terms. No photo in that group
jointly names either order of a challenge pair. After requiring centers
at least 1/12 of a frame apart along some axis, 1,205 photos contributed
2,141 comparisons across 508 distinct pairs, 1,164 horizontal and 977
vertical. These are [inferred measurements](observe.py) from RGB,
speech and pointing. Only scoring uses annotated regions.

For each word in a photo, the estimated area is the geometric mean of
the area of a predicted region and the area of a pointing ellipse.
The ellipse uses four times π times the square root of the determinant
of the time-weighted cursor covariance with 1/128² added to each
diagonal entry, capped at frame area. The region supplies the centroid,
box spans and square root of area. Each photo contributes unit weight
split across eligible pairs, subject to quantization.

* The [solver](solve.py) estimates one log₂ area per word by weighted
  least squares on within-photo differences. The ridge penalty has
  weight 5 toward twice the log₂ [pointer radius](../run/framing/radii.json).
  New terms keep that prior from their eight lesson photos each. They
  do not change the shared fit.
* For each dominant axis, include both orders. Divide the weighted
  residuals into octiles. In each, divide by signed offset across the
  axis, then spacing along the axis relative to mean box length, then
  sum of square roots of region areas. Each split halves the mass.
  Store means of those four variables and the two midpoint coordinates
  in each of 64 leaves. [Inputs](../run/layout/measurements.json)
  and [weights](../run/layout/weights.json) use increments of 1/4096.
* [Placement](place.py) uses the axis and sign from the existing
  [learned spatial lexicon](../run/discovery/spatial.json). A hash of
  the seed, unordered words and axis chooses a leaf. Reversing direction
  preserves the draw. A fixed permutation of the 64 residuals gives the
  shuffled control. This preserves the marginal over leaves, though any
  four seeds can sample different sizes. The mean control uses one
  vector for each axis.
* Programmed limits bound the area ratio between 1/16 and 16 and target
  longest span between 44 and 206 pixels before a common zoom. Spacing
  is 0.68 to 1.85 times the mean span along the axis with a 12 pixel
  floor on that mean. Transverse offset is at most 90% of spacing.
  A conservative 242 pixel box for both directions sets the zoom.
  Only the parents' x, y, width and height change. No scoring,
  redraw or reader guides the choice.

## Frozen photo comparison

[Protocol](PROTOCOL.md) · [Split](../run/layout/split.json) ·
[Predictions](../run/layout/predictions.npz) ·
[Evaluation records](../run/layout/test.json) ·
[Scores and intervals](../run/layout/scores.json)

We froze 129,024 programs' area and center predictions for all 2,016
pairs of original terms, all four seeds, all four directions and all
four methods before using the evaluation labels. Of 2,932 photos in
COCO training shard 12, 589 had at least two matched terms in speech
and 456 had at least two corresponding [evaluation masks](../knowledge/grounding.py).
These are non-crowd unions per category on a 32 × 32 grid with 4 to
1,020 occupied sites. The predicted areas count projected cells with
opacity at least 16/31 before occlusion. The masks measure visible
area. Multiple instances and occlusion make the two quantities differ.

The [evaluator](score.py) looked up each observed pair using the
dominant direction of its centroid difference. This gives every method
the same direction as input. There were 229 left, 228 right, 175 above,
167 below and no coincident centers. There were 799 comparisons,
270 distinct pairs and 61 terms. Scores average first within each
photo. Intervals below are paired pointwise 95% bootstrap intervals
on photos with 4,000 draws and seed 734721.

| Method | Area ratio CRPS ↓ | Centroid energy ↓ | Joint energy ↓ | Larger correct ↑ | Ratio MAE ↓ | Fourfold |
|---|---:|---:|---:|---:|---:|---:|
| Gesture | 2.0301 | .3019 | .3959 | 64.56% | 2.0381 | 0.00% |
| Mean | 1.9895 | .3011 | .4004 | 66.08% | 1.9987 | 0.11% |
| Shuffled | 1.6384 | .2654 | .3475 | 57.02% | 2.2895 | 26.27% |
| Joint | 1.7464 | .2658 | .3508 | 52.74% | 2.3786 | 22.70% |

Energy is mean distance from a draw to the observation less half the
mean distance between draws, including self pairs. The one-dimensional
case (CRPS) uses the signed log₂ area ratio. Centroid energy uses four
frame coordinates. Joint energy adds both square roots of area. Ties
in the ordering statistic receive half credit. The observed fraction
of at least fourfold differences was 49.49%. The model still
underproduces those differences.

Compared with Gesture, Joint reduced ratio CRPS by .284 [.212, .354]
and centroid energy by .0361 [.0317, .0405]. Both passed the
prespecified test. In the subset absent from layout training, 71
comparisons of 56 combinations in 64 photos, the reductions were
.544 [.355, .744] and .0342 [.0217, .0465]. Exposure to constituents
in training remains possible. These combinations differ from the
fixed 100-pair image challenge.

Joint reduced the combined loss relative to Shuffled by **−.00324
[−.00643, −.00010]**. The sign goes against coupling. There was no
demonstrated gain for unseen combinations either. The distribution
scores reward plausible spread. A single draw can still be worse.
Relative to Gesture, ordering fell by 11.81 percentage points
[7.48, 16.18] and absolute log₂ ratio error rose by .340 [.272, .410].
We retain every control and use Joint as the experimental starting
point in the editor.

## What changed in the images

All 100 reversal pairs preserved the complete program except the two
subjects' translations within each method. All 200 directions per
method agreed at the level of centers. No high-opacity cell center
went outside the canvas. In Joint, 44 images had at least fourfold
area differences and 115 had overlapping footprints. Full
[measurements](../run/layout/rows.json) and
[paired intervals](../run/layout/geometry.json) cover all four layouts.

The [follow-up](CONTACT.md) used the same development images. It is
a programmed visibility adjustment. [Separate](contact.py) changes
only x or only y, taking the first feasible integer displacement
along the requested axis that cuts intersection to at most 4% of
the smaller projected footprint. If space runs out it uses the
least intersection available. No shrinkage or second draw.

| Measure on 200 paired images | Joint | Separate |
|---|---:|---:|
| Mean intersection relative to smaller footprint | 11.89% | 3.07% |
| More than 4% | 96 | 27 |
| More than 25% | 38 | 2 |
| Within three pixels in both axes, including intersection | 118 | 118 |
| Maximum intersection | 64.37% | 36.51% |

The [paired reductions](../run/layout/contact/geometry.json) were
8.82 percentage points [6.57, 11.20] for mean intersection and
18 [11.99, 25.00] for the rate above 25%, resampling 100 pairs.
The edit moved 96 layouts, by up to 43 pixels of added separation.
All center directions and in-frame checks still passed. Both severe
failures were pizza and sink at seed 611. The large pizza left little
room to move the sink. This is a geometric check on the same scenes
that prompted the edit. Neither contact nor recognition follows
from this test.

| Method and all PNGs | Pairs 1–25 | 26–50 | 51–75 | 76–100 | Whole image diagnostics | Figure 3 attempts |
|---|---|---|---|---|---|---|
| [Gesture](../run/framing/images.zip) | [1](../run/framing/pairs-0.png) | [2](../run/framing/pairs-1.png) | [3](../run/framing/pairs-2.png) | [4](../run/framing/pairs-3.png) | [report](../run/framing/report.json) | [0/32](../run/framing/reference-results.json) |
| [Mean](../run/layout/mean/images.zip) | [1](../run/layout/mean/pairs-0.png) | [2](../run/layout/mean/pairs-1.png) | [3](../run/layout/mean/pairs-2.png) | [4](../run/layout/mean/pairs-3.png) | [report](../run/layout/mean/report.json) | [0/32](../run/layout/mean/reference-results.json) |
| [Shuffled](../run/layout/shuffled/images.zip) | [1](../run/layout/shuffled/pairs-0.png) | [2](../run/layout/shuffled/pairs-1.png) | [3](../run/layout/shuffled/pairs-2.png) | [4](../run/layout/shuffled/pairs-3.png) | [report](../run/layout/shuffled/report.json) | [0/32](../run/layout/shuffled/reference-results.json) |
| [Joint](../run/layout/images.zip) | [1](../run/layout/pairs-0.png) | [2](../run/layout/pairs-1.png) | [3](../run/layout/pairs-2.png) | [4](../run/layout/pairs-3.png) | [report](../run/layout/report.json) | [0/32](../run/layout/reference-results.json) |
| [Separate](../run/layout/contact/images.zip) | [1](../run/layout/contact/pairs-0.png) | [2](../run/layout/contact/pairs-1.png) | [3](../run/layout/contact/pairs-2.png) | [4](../run/layout/contact/pairs-3.png) | [report](../run/layout/contact/report.json) | [0/32](../run/layout/contact/reference-results.json) |

The 320 singles for all four new methods matched the previous PNGs
byte for byte. See all 64 original and 16 lesson terms for seeds
[1049](../run/backdrops/mean/singles-0.png),
[2671](../run/backdrops/mean/singles-1.png),
[3943](../run/backdrops/mean/singles-2.png) and
[5821](../run/backdrops/mean/singles-3.png). All 520 PNG hashes
within each method are distinct. Some seeds still show almost the same
subject, for example the phone with the hand and the orange. These
layouts leave all earlier [source dependence](../referents/README.md#geometry-source-dependence-and-speed)
and memorization concerns in place.

In the review of full images the bird can separate from the toothbrush
fragment, and the cake is easier to see beside the tie. Yet the book
can look like food, the horse carries an unrequested rider and skis
can become a person. The bus still hovers beside the toilet. Large
changes in apparent depth are inconsistent with the scene. The
background remains mottled regardless of where the objects move.
The ratio of four-pixel boundary differences to within-block
differences fell from 3.185 for Gesture to 3.045 for Joint and 3.006
for Separate. Fine contrast was 4.25, 4.24 and 4.29 respectively.
Grid structure remains obvious.

**The quality requirement fails.** Compare the cat and the cup on
the table with the depth, fur, rim, steam and shadows in
[DreamLite2 Figure 1](https://arxiv.org/pdf/2612.12225#page=2).
The generated cat can be a patch on bedding and the cup can be a
dark fragment. The [Figure 3 final column](https://arxiv.org/pdf/2612.12225#page=7)
shows fabric, faces, light across fur, animals resting on a branch
and distinct foliage. The new term tree can instead resemble an
isolated cluster of fruit. We cannot generate those settings or
relationships. Every variant rejected all eight [descriptions](../quality/reference.json)
at every seed. Only three captions are complete, five follow visible
fragments. No substitute images were scored. The grammar handles
one term or a pair with a spatial relation. Human judgments remain
deferred. This study does not establish naming, acquisition,
persistent parts, or reliable edits across views.

## Reproduction

From `latent_programs/`, [build the editor or generate a fresh image](STUDIO.md).
For the full 200-image editor, run `python3 -m layout.studio` and
open `cache/layout/scenes.html`. [Browser checks](check_browser.py)
covered one new pair and five challenge images. State matched Python
for each layout, region translation, layout switch, undo and JSON
reimport. Maximum mean absolute pixel difference was under 0.065
on a 0–255 scale. The [offline tests](test_layout.py) also check
a manually written program, archive hashes, splits and replay of
scores and weights without source photos.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m layout.solve < run/layout/measurements.json | cmp - run/layout/weights.json
python3 -m unittest layout.test_layout
python3 -m layout.bundle generators.zip
python3 -m layout.studio
python3 -m layout.check_browser
```

For the entire run use a separate checkout, since these commands
write over outputs. Follow the [prior setup](../referents/README.md#reproduce-the-fits)
for RGB, Localized Narratives, predicted regions and COCO evaluation
polygons. Use the [pinned shard list](../shards.txt) and the published
prior weights. Only the solve ran on Runpod. The solve replay below
checks its frozen output. Only the scoring step reads evaluation masks.

```bash
python3 -m layout.data
python3 -m layout.observe
python3 -m layout.solve < run/layout/measurements.json | cmp - run/layout/weights.json
python3 -m layout.mentioned
python3 -m layout.predict
python3 -m layout.score
python3 -m layout.render
python3 -m layout.report
python3 -m layout.contact_render
python3 -m layout.contact_report
```

[Cost, commit order and technical failures](../run/layout/ledger.json) ·
[Result hashes](../run/layout/hashes.json). The Runpod worker was
stopped and confirmed exited. Estimated active compute through
verification was under $0.001. The existing Cloud CPU processed
observations, rendered images and evaluated predictions.
