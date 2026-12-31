# What was under the learned shape?

**Only 52.6% of the material weight inside the current shapes traced
to a region annotated with the named object.** The 95% interval over
64 terms was 47.2–57.9%. In 24 terms fewer than half the weighted
locations matched. Matching the label still leaves substantial room
for failure when combining geometry and appearance.

[All 64 terms](../run/provenance/sources.png) ·
[All poses and draw counts](../run/provenance/maps.json) ·
[Measurements](../run/provenance/evaluation.json) ·
[Intervals](../run/provenance/results.json) · [Protocol](PROTOCOL.md)

![Earlier and current grouping across all original words](../run/provenance/sources.png)

## Compare with the images

From `latent_programs/`, run `python3 -m provenance.inspect` and open
`cache/provenance/gallery.html` locally. The gallery uses the published
[Joint archive](../run/layout/images.zip) and shows all 256 original
single-subject images and 200 pair images with their underlying source
measurements. The 16 new terms have no comparable mask test here.
See [all generated terms](../layout/README.md#what-changed-in-the-images)
for those images. The [browser check](check_browser.py) verifies
all 456 image hashes in the page, both layouts at narrow width and
switching between all 164 pages.

In the [first six reversals](../run/layout/native.png), seed 601
gives a fragment for toothbrush and a recognizable bird. For the
toothbrush, 12.7% of region weight lands on the named category and
71.7% on other categories. For bird, 85.2% lands on the target. At
seed 602, book still resembles food despite 77.8% on the target and
agreement from all three views at 48.4% of locations. Good coverage
alone does not establish that the object is well formed. It does
not identify which stage damaged its appearance.

## What the measurement means

This is a retrospective audit of the **training observations** in the
two frozen [referent fits](../referents/README.md). It cannot measure
generalization or what a viewer would name. Neither category labels
nor the results of this audit enter the image generator. The earlier
fit keeps the previous source groups. The current fit regroups
observations and provides the subjects in the layout experiment.

The [replay](trace.py) recomputed the 379 poses in each fit from their
three source observations. It checked exact equality of every
quantized color, shape, opacity, texture, variation, region ID and
stored context. At each of 16 sites in each 4 × 4 cell with opacity
at least 16/31, it traced the optical registration, optional reflection
and canonical crop back to the three photo locations. The earlier
and current fits gave 4,937,888 and 4,824,752 sites respectively.
The [map hashes](../run/provenance/maps.json), grouping and scoring
code were committed before evaluation.

Only the [evaluation pass](evaluate.py) reads COCO polygons. It uses
the same [32 × 32 evaluation grid](../knowledge/grounding.py) as the
prior studies. The named non-crowd union takes precedence over
other unions. Sites in neither include off-photo coordinates.
A missing eligible target annotation leaves the entire view unknown.
Small or thin objects, unioning multiple instances, incomplete labels
and uncertain boundaries all limit this test. The map tracks sample
centers. The actual image uses reflection at source edges,
interpolation, spatial smoothing, signed detail, quantization,
resampling and possible occlusion. These numbers describe the
region weights before smoothing and cannot partition the final RGB.

| Current fit | Named | Other | Neither | Unknown | ≥ 2 views agree | 3 agree |
|---|---:|---:|---:|---:|---:|---:|
| 379 poses, 64 terms | 52.62% | 17.58% | 21.35% | 8.46% | 55.37% | 23.06% |
| 256 draws, 64 terms | 52.89% | 15.66% | 21.64% | 9.81% | 56.22% | 23.09% |
| 400 appearances, 63 terms | 52.44% | 15.91% | 21.17% | 10.48% | 56.32% | 25.06% |
| 308 fully matched poses, 61 terms | 57.69% | 19.71% | 22.60% | 0% | 61.87% | 27.63% |

The first four columns use the same three material shares as the
[region model](../affinity/fit.py) before blurring. The last two count
how many views support the named object at the same canonical site.
Unknown views cast no vote. Agreement need not be on the same part.
For comparison, giving all observations equal weight yielded 53.67%
named support across all current poses. The first view alone gave
50.32%. Both reversals count in the pair panel, which omits person.
We first average within each term then give terms equal weight.

Named material support rose from 50.81% for the earlier groups
to 52.62% for the current ones. The paired gain was 1.80 percentage
points [−1.44, 5.18]. Two-view agreement improved by 4.31 points
[0.10, 8.91]. More source triplets had eligible target annotations.
Among fully matched poses, the paired differences over 57 common
terms were −1.25 [−4.83, 2.17] and 0.32 [−4.22, 4.97] respectively.
There is no clear evidence that regrouping improves the share on
the intended object when all three views can be checked. Intervals
are pointwise over 4,000 resamples of terms with seed 734721. Terms
can share photos and poses can share sources.

A useful next comparison would hold registration and rendering fixed
and test whether local shape and appearance recur across independent
pointed observations more specifically than in the surroundings.
Co-occurring objects can share the same coarse colors. The training
signal would need to come entirely from RGB, speech and pointing.
Keep these measurements separate from that fit.

## Reproduction

The chart, gallery and tests need only published files. Use the
[previous environment](../referents/README.md#reproduce-the-fits).
Playwright and local Chromium are needed only for browser checks.

```bash
python3 -m provenance.chart
python3 -m provenance.inspect
python3 -m provenance.check_browser
python3 -m unittest provenance.test_trace
```

To recompute measurements in a separate checkout, retain the earlier
training photos, inferred support cache from `referents.fit` and
the evaluation annotation archive. The first command regenerates
derived coordinate caches. The second verifies hashes before tallying
the source votes. These commands replace the published records.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m provenance.trace
python3 -m provenance.evaluate
```

[Costs](../run/provenance/ledger.json) · [Hashes](../run/provenance/hashes.json).
Existing Cloud CPU only. No new fitting, Runpod charge, human
annotation or change to the [quality requirement](../quality/PROTOCOL.md).
