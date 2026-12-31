# Predicting size and fitting one surface across three observations

**The size constraint failed.** The learned estimate pushed small objects
toward the middle of the size range. A second change reduced color and
edge errors on noisy views of the same photo, but softened details in
generated scenes. We kept both experiments, their failures and the
[earlier generator](../recurrence/README.md). Image quality remains far
below [DreamLite2](https://huggingface.co/papers/2612.12225). Human
evaluation stays deferred.

[All 80 subjects at the first seed](../run/extent/comparison.png) ·
[First six pairs, both directions](../run/extent/reversals.png) ·
[Geometry edits](../run/extent/edits.png) · [Frozen tests](PROTOCOL.md)

![First six trials at native resolution, in frozen order](../run/extent/native.png)

## Compare surfaces on a hand-edited scene

From `latent_programs/` follow the [generator guide](STUDIO.md) or use
the portable build. For example, run

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m extent.studio 'giraffe' 'lamp' 'book left of bowl' 'book right of bowl' --seed 786 --out collection
```

Open **collection/scenes.html** offline. Choose **Move region** and drag
a handle. Use **Original color** and **Integrated edges** under the image
to switch materials without moving the edited region. These controls
work with the two size-constrained fits because every cell and region
corresponds. A shared primitive edit locks the switch, since the two
materials can use different primitive IDs. **Starting fit** resets edits.
Save JSON before changing the scene. The [Python decoder](../discovery/geometry.py)
accepts the same geometry, including [coordinates written by hand](../seams/test_seams.py).

## What another narration can teach

On the [original split](../run/discovery/challenge.json), 141 photos had
223 eligible word and photo combinations with at least two narrations.
These covered 51 words. Each of 668 training examples tries to predict
the mean log spread of the *other* records for its word in that photo.
The same person may have produced multiple records. We use the [prior
timing estimate](../contours/support.py). Spread is the weighted root
mean squared distance from the cursor center on the unit square, with
a floor of 0.018. A shared [ridge fit](solve.py) combines this with
[gesture shape, speech context, neighboring mentions and word statistics](spread.py).
Each photo gets equal total weight. Word averages exclude the input
photo during training. Shared coefficients use only original terms.
The 16 new terms get private statistics from eight photos each.

[Shard 14](../run/extent/split.json) contains 2,932 new COCO 2017 train
photos, disjoint from the original and lesson photos and earlier shards
6–13. We staged RGB and Localized Narratives, then froze [3,535 predictions](../run/extent/proposals.npz)
for 2,066 photos and all 80 terms at `d0b9b3b` before the mask evaluation.
The [repeat test](../run/extent/forecasts.json) included 404 records for
135 combinations in 77 photos, covering 48 words including 10 lesson words.

| Spread predictor | Mean absolute log error | Learned minus control, paired 95% interval |
| --- | ---: | ---: |
| Constant | 0.4560 | −0.0541 [−0.0808, −0.0270] |
| Gesture in the input record | 0.4532 | −0.0512 [−0.1058, +0.0044] |
| Word average | 0.4512 | −0.0493 [−0.0756, −0.0237] |
| Learned | 0.4019 | |

The difference from the input gesture includes zero. We cannot claim
a reliable gain over every control. Predictions use only the input
record at inference. Other records provide the target in this test.

## Why the constraint failed

We translated the predicted spread into an area fraction. For points
uniformly distributed in a disk, area equals twice π times the squared
spread. This is a programmed assumption about coverage, with no
subject-specific geometry. Clip the fraction to 0.4–72%. [One update](propose.py)
adds 0.36 times the natural log of target area divided by current area
to the graph score, clipped to [−0.60, 0.48]. Then solve again.
The prior RGB, speech, word, edge and motion evidence stays fixed.

![Relationship of measured and estimated size for every eligible query](../run/extent/size.png)

This [exploratory breakdown](../run/extent/size.json) shows medians across
matched queries. The graph resisted the strongest pulls toward the middle,
but recovered less of both small and large objects.

| Object area in 32 × 32 grid cells | Queries | Annotated area | Predicted area target | Previous → new outline area | Previous → new IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4–63 | 1,003 | 2.1% | 9.9% | 8.8% → 9.1% | 22.36% → 21.10% |
| 64–255 | 781 | 12.8% | 12.9% | 14.4% → 14.2% | 42.84% → 43.79% |
| 256–1,020 | 501 | 38.8% | 15.2% | 22.5% → 21.1% | 42.09% → 41.43% |

The IoU column uses the frozen photo-weighted means. We retained every
prediction. Exact-name, non-crowd COCO unions of eligible size covered
2,285 queries, 1,675 photos and 64 words. A rival wins if its IoU exceeds
the target's. The exchange control uses the next word's typical log
spread in alphabetical order within the same split.

| Method | Mean IoU | Precision | Recall | Rival wins |
| --- | ---: | ---: | ---: | ---: |
| Before local structure | 34.09% | 51.22% | 61.19% | 21.12% |
| Previous structural graph | 34.19% | 49.15% | 65.07% | 22.22% |
| Constant size | 33.50% | 48.14% | 64.81% | 23.35% |
| Input gesture | 33.97% | 49.11% | 64.72% | 21.41% |
| Exchange word statistics | 33.78% | 48.31% | 64.80% | 22.69% |
| Predicted spread | 33.80% | 48.31% | 64.90% | 22.42% |

Overall overlap fell by 0.39 percentage points [−0.65, −0.15] relative
to the previous graph. For small objects overlap fell by 1.26 points
[−1.69, −0.86] and the rival rate rose by 0.63 [−0.49, +1.77]. The learned
constraint beat a constant size by 0.30 [0.15, 0.45] overall but trailed
direct gesture spread by 0.17 [−0.44, +0.11]. Both required tests failed.
[Full results](../run/extent/results.json) · [All matched rows](../run/extent/matches.json).
Intervals use paired resampling by photo after averaging within photos,
4,000 draws at seed 734721. They are pointwise.

## Reconstructing a surface

Each of 475 pose estimates keeps the same three independent training
photos and reflections as the regrouped structural fit. After re-estimating
outlines and alignment, we first use the [prior material](../affinity/fit.py).
Then we [estimate](material.py) a common color from the three registered
views, giving greater weight to observations inside the region with
smaller coarse color residuals. Each view keeps positive weight.
A robust average of horizontal and vertical RGB differences suppresses
disagreement and boosts contrast when the directions agree. We solve
a screened Poisson equation by discrete cosine transform, with color
penalty 0.028 and free outer boundary. The synthesis rule is programmed.
The colors, gradients, masks and geometry come from observations.
Both conditions use the same [quantized motifs](../quality/fit.py),
motion-based bindings and [one renderer](../discovery/geometry.py).

**Controlled test.** [Perturb](recover.py) the same whole RGB preview
three times with a different translation, local displacement, lighting
change and noise. Compare the fit with the original preview on a 192 × 192
grid before encoding. Seeds combine 734721 with the photo ID. No photo in
this test entered the generator. Errors are absolute, in 0–255 units,
averaged over all 2,066 photos.

| Method | RGB | Horizontal difference | Vertical difference |
| --- | ---: | ---: | ---: |
| Weighted mean | 8.250 | 5.628 | 5.137 |
| Previous material | 9.764 | 6.068 | 5.588 |
| Integrated edges | 8.298 | 5.578 | 5.092 |

The new fit reduced error relative to the previous material by 1.466
[1.425, 1.507] for color, 0.490 [0.484, 0.497] horizontally and 0.496
[0.489, 0.502] vertically. It passed this controlled test. The simple
weighted mean still had lower RGB error by 0.048 [0.041, 0.056].
[Summary](../run/extent/recovery.json) ·
[Every photo](../run/extent/recovery-rows.json).

**Independent observations give a harder problem.** Real views can
depict different objects or incompatible poses. Closest-source RGB error
averaged by word was 41.81 before and 29.25 after registration for
[previous material](../run/extent/shape/resemblance.json), compared with
40.37 and 30.97 for [integrated edges](../run/extent/resemblance.json).
The minimum registered errors were 9.22 and 10.97. These measurements
do not establish novelty. The substantial per-pose appearance tables
and tendency to resemble one input remain limitations.

## What the generator produced

The three settings share the [frozen prompts and seeds](../run/discovery/challenge.json).
No output was selected by a reader. Each ZIP contains all 520 full
images at 256 × 256. Each seed sheet contains 64 original and 16 new
words. Each pair sheet shows 25 pairs in both directions.

| Fit | Full PNGs | Single subjects by seed | Pairs in order |
| --- | --- | --- | --- |
| Previous | [ZIP](../run/recurrence/images.zip) | [1049](../run/recurrence/singles-0.png) · [2671](../run/recurrence/singles-1.png) · [3943](../run/recurrence/singles-2.png) · [5821](../run/recurrence/singles-3.png) | [1](../run/recurrence/pairs-0.png) · [2](../run/recurrence/pairs-1.png) · [3](../run/recurrence/pairs-2.png) · [4](../run/recurrence/pairs-3.png) |
| Constrain size | [ZIP](../run/extent/shape/images.zip) | [1049](../run/extent/shape/singles-0.png) · [2671](../run/extent/shape/singles-1.png) · [3943](../run/extent/shape/singles-2.png) · [5821](../run/extent/shape/singles-3.png) | [1](../run/extent/shape/pairs-0.png) · [2](../run/extent/shape/pairs-1.png) · [3](../run/extent/shape/pairs-2.png) · [4](../run/extent/shape/pairs-3.png) |
| Also integrate edges | [ZIP](../run/extent/images.zip) | [1049](../run/extent/singles-0.png) · [2671](../run/extent/singles-1.png) · [3943](../run/extent/singles-2.png) · [5821](../run/extent/singles-3.png) | [1](../run/extent/pairs-0.png) · [2](../run/extent/pairs-1.png) · [3](../run/extent/pairs-2.png) · [4](../run/extent/pairs-3.png) |

**The quality requirement remains unmet.** In the galleries, oranges,
planes and giraffes sometimes retain a distinctive outline. The hat
at 1049 is a distorted patch. The tree at 5821 includes people. The
bus at 2671 loses window and body detail after edge integration. Racket
and helmet still include much of a person. In the paired scenes many
objects float, share little lighting information with the background
and become hard to distinguish. Compare the coherent shapes and cast
light in [DreamLite2 Figure 1](https://arxiv.org/pdf/2612.12225#page=2)
and the fine fur, faces, supported bodies and individual leaves of the
last column in [Figure 3](https://arxiv.org/pdf/2612.12225#page=7).
We used these images only as a reference. The grammar still accepts
one supported term or a pair with a spatial relation. Both the
[size](../run/extent/shape/reference-results.json) and
[material](../run/extent/reference-results.json) fits rejected all 32
attempts on the [three complete and five partial reference descriptions](../quality/reference.json).
An exact prompt comparison remains unavailable.

The visual loss of detail is consistent with the [full-image measurements](../run/extent/report.json).
After integrating edges, fine contrast fell by 0.85 [0.79, 0.91] for
original terms, 0.99 [0.88, 1.09] for lessons and 1.10 [1.05, 1.16] for
pairs. Four-pixel blocking ratios rose in every group. Resampling uses
words or unordered pairs. The [size change](../run/extent/shape/report.json)
alone moved silhouettes by 12.77% [11.32, 14.35] in mean Jaccard distance.

## What stayed editable

All 256 original programs per fit were identical with and without
lessons. Both new variants have identical opacity, region membership,
layout and background. The [geometry test](../run/extent/geometry.json)
verified 100 reversals preserved every value except subject translation,
200 correct center directions and no high-opacity cell centers outside
the frame. Overlap exceeded a quarter of the smaller subject once per
new fit and twice previously. These checks cannot establish recognition.

We [moved the largest first-subject region](../affinity/EDITS.md) right
eight and up six local pixels in all 520 integrated images. Every edit
changed pixels, with zero changes outside the union of the two expected
footprints rounded out to codec cells. However, the selected region
covered a median 75.7% of subject cells. In 11 cases it covered every
cell. A large region that moves together does not demonstrate a persistent
part or sibling preservation across views.
[Per-image results](../run/extent/edits.json) ·
[All edited images](../run/extent/edited.zip).

## Reproduce

Use the [previous staging instructions](../recurrence/README.md#reproduce-the-study)
from `latent_programs/` with Python 3.12. Keep the earlier weights, splits,
timed speech, RGB and COCO evaluation cache. The new Parquet file stays
in a temporary directory only while making the previews. PyArrow is
needed for staging and Matplotlib for the diagnostic figure. The browser
check uses Playwright and local Chromium at `/usr/bin/chromium`.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m extent.data
python3 -m extent.spread
python3 -m extent.solve < run/extent/moments.json | cmp - run/extent/weights.json
python3 -m extent.propose train
python3 -m extent.propose test
python3 -m extent.fit
python3 -m extent.render
python3 -m extent.report
python3 -m extent.audit
python3 -m extent.edits
python3 -m extent.score
python3 -m extent.recover
python3 -m extent.diagnosis
python3 -m extent.check_browser
python3 -m unittest extent.test_extent
python3 -m extent.bundle generator.zip
```

Open `cache/extent/scenes.html` for the full editor. Clean extraction
of the portable generator passed all packaged hashes and reproduced a
saved scene exactly. Browser checks compared JSON and pixels with Python
on a fresh prompt and five frozen scenes, including a moved region,
two material changes, undo and reimport. Maximum observed mean absolute
error across those checks was below 0.07 of 255.

[Freeze commits, failures and costs](../run/extent/ledger.json) ·
[File hashes](../run/extent/hashes.json). Only anonymous aggregate
statistics entered the Runpod solver. The first worker failed, the
second returned a byte-identical match to local replay. Estimated
active CPU compute across both attempts was under $0.003. Both were
stopped and verified exited. Cloud CPU handled the remaining work.
