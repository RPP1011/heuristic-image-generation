# Matching parts by their relative positions

**Neighboring features helped locate visible landmarks across photographs.**
On 39,244 landmarks in 18 categories the hit rate rose from 10.63%
to 12.30% at the main tolerance. With the source landmark hidden behind a
vertical stripe, the same rule scored 6.01%. Simply carrying the source
coordinates across scored 5.98%. This remains a long way from reliable
part identity.

[Generate a scene and move a region](STUDIO.md) · [First six scenes](../run/constellations/native.png)
· [Reversals](../run/constellations/reversals.png) · [All 16 lessons and edits](../run/constellations/lessons.png)
· [Protocol](PROTOCOL.md) · [Follow-up](HIDDEN.md) · [Ledger](../run/constellations/ledger.json)

![First six scenes in archive order](../run/constellations/native.png)

## Try the correspondence test

Run `python3 -m constellations.data` and `python3 -m constellations.explore`
in `latent_programs/` with the dependencies below. Open
`cache/constellations/matches.html` locally. Click anywhere on the
left photo to predict the location in the other photo. Choose **Hide one
quarter** to see the effect of losing those pixels. Use **Next hidden
landmark** to visit a scored point. Switch the method without changing
the query. The orange prediction and turquoise reference use the same
coordinates as the scorer. A free query has no ground truth.

The [viewer](matches.html) contains all 5,384 validation pairs in the
original order. It reconstructs each query from the actual frozen fields.
We verified counts, sums and squared sums of the errors in Chromium
against Python across every landmark in both settings and all seven
methods. Image previews are recompressed for display. Source photos
stay out of the repository and the generation bundle.

## How points vote

The [previous study](../coherence/README.md) showed that even three
observations of the right object rarely agree on the fine detail inside
its outline. We kept the [earlier learned similarity weights](../run/transport/weights.json)
from RGB tracks in 32 training clips. These weights and the existing
generators remain frozen. All new matching constants were set by hand
and shared across subjects. The matcher receives a pair of RGB images
resized to 128 × 128. It receives no categories, masks, crops, original
boxes, landmark locations or facing directions.

1. On a 16 × 16 grid, combine the learned descriptor with
   square-root-normalized SIFT histograms at two scales. Measure local
   texture and the competition between matches in both directions.
2. Represent a possible link by its source position and displacement.
   Each link casts a vote at nearby source positions for a similar
   displacement. Remove a site's own contribution so it cannot vote for
   itself. This rewards nearby points that agree on where the neighboring
   features should be. The [implementation](match.py) uses four separable
   Gaussian passes.
3. Compare the target photograph with its reflection. Choose a reflection
   only if agreement among strong matches improves by more than 8%.
   Find the highest scoring destination per source point, then average
   near that peak. Store displacements to 1/64 pixel precision.
   Unseen points use bilinear interpolation. The two controls that
   remove or displace the neighborhood votes keep the chosen orientation,
   isolating their effect on local position.

## An independent photo split

We used the entire large validation list from
[SPair-71k](https://cvlab.postech.ac.kr/research/SPair/) by Min, Lee,
Ponce and Cho. The [split manifest](../run/constellations/split.json)
records JPEG hashes and anonymous pair indices. Two of the 322 images
also appeared in the previous study's test split. Omitting all 72 pairs
involving them gave 12.35% on complete photos and 6.04% on hidden
points. No JPEG hash matched the generator training pool. Hash checks
cannot exclude re-encoded copies. We saved [every prediction](../run/constellations)
before opening validation annotations.

A hit means the predicted location is within 10% of the longer target
box side in original pixels. The scorer averages within pairs, then
within each category, then across categories. All intervals on
landmark differences are paired pointwise 95% intervals with 4,000
category resamples at seed 734721. Pairs share photographs. Treating
individual landmarks as independent would overstate precision.

For the missing-pixel condition the source loses one of four vertical
bands in rotation. We replace its pixels with the mean of the rest of
the photo before any feature computation. The hidden column includes
9,814 points from 3,125 pairs. The visible column includes 29,430 points
in 5,166 pairs from the same masked input. Pairs without relevant
points contribute to neither the numerator nor the denominator for that
column. All 18 categories contribute in each case.

| Method | Complete source | Hidden points | Still visible |
| --- | ---: | ---: | ---: |
| Same coordinates | 5.56% | 5.98% | 5.53% |
| Earlier direct match | 10.50% | 5.81% | 10.25% |
| Earlier smooth match | 10.63% | 6.61% | 10.28% |
| Without local votes | 11.25% | 5.50% | 10.78% |
| Displaced votes | 10.07% | 5.19% | 9.61% |
| Without reflection | 11.78% | 6.44% | 11.17% |
| Relative positions | 12.30% | 6.01% | 11.88% |

On full images the change from the earlier smooth rule was +1.67
percentage points [0.31, 3.18]. Relative to removing the votes the
gain was +1.05 [0.61, 1.51]. Against displaced votes it was +2.23
[1.42, 3.09]. Reflection changed 2,092 decisions but its gain of
+0.52 [−0.73, 1.86] is uncertain. On the hidden points, the change
against the earlier smooth rule was −0.59 [−1.59, 0.45]. The
[complete results](../run/constellations/landmarks.json) include both
other tolerances, normalized distances and every category. The
[errors](../run/constellations/distances.npz) retain every trial.

## Predicting a missing stripe from visible points

We froze a [follow-up](HIDDEN.md) after seeing the first failure. We
reserved 2,048 pairs by a deterministic hash rule from 52,320 eligible
entries in the large training list. These photos served exclusively for
evaluation. The [split](../run/constellations/held.json) has 968 entries
with 958 distinct JPEG hashes, all disjoint by hash from training,
validation and prior test photos. This time we hid a horizontal quarter
of the source photo. Results across stripe directions involve different
photographs, so differences between tests cannot identify the effect
of direction.

The [new rule](fill.py) leaves textured grid sites alone. Low-texture
sites inherit nearby displacement estimates. A competing match at least
three grid steps away lowers confidence. Three iterations reduce
the influence of inconsistent displacements. The rule does not receive
the missing area. It can also change points in naturally smooth areas.
Controls give all visible matches equal initial trust without rejection
or move the evidence half a frame. We froze the
[fields](../run/constellations/filled.npz) before loading those
annotations. This study did not modify either image generator.

For 3,440 hidden points in 1,201 pairs the new estimate improved by
1.72 percentage points [0.55, 2.99] over the earlier smooth predictor,
but its improvement over the unfilled matcher was uncertain at 0.54
[−0.74, 1.89]. Uniform interpolation scored slightly higher. The
new estimate retained accuracy on the 10,791 visible points in
1,966 pairs under the prespecified margin. The change was +0.06
[−0.07, 0.19] points. The [recovery test](../run/constellations/completion.json)
failed. We retain [all errors](../run/constellations/fill-distances.npz).
Both missing-stripe studies use different objects in different photos.
Neither measures an object returning from real occlusion.

| Method | Hidden | Visible | All |
| --- | ---: | ---: | ---: |
| Same coordinates | 4.35% | 5.50% | 5.16% |
| Earlier direct | 4.47% | 8.99% | 7.90% |
| Earlier smooth | 4.82% | 8.51% | 7.49% |
| Unfilled | 6.01% | 10.99% | 9.69% |
| Uniform interpolation | 6.67% | 11.07% | 10.02% |
| Misplaced evidence | 4.03% | 11.19% | 9.56% |
| Reliability and rejection | 6.55% | 11.05% | 9.96% |

![All 18 categories with and without source evidence](../run/constellations/categories.png)

## How the matcher changes a generated scene

We retained the [earlier fit's](../recurrence/README.md) three source
observations per pose and initial orientations. The model makes the
following changes while estimating the quantized generator parameters.

1. Match the first view to both other views. Use the predicted orientation
   and confidence to adjust silhouette-based registration. The
   [original](../run/constellations/base-sources.json) and
   [lesson](../run/constellations/lessons-sources.json) records give
   initial orientations in `mirror` and effective orientations in
   `facing`. Of 950 possible changes, 332 were taken in 276 poses.
2. [Refine](register.py) the displacements using brightness differences
   in three locally normalized bands. Recompute each update from the
   original observations. Penalize grouping adjacent cells whose motion,
   confidence and color differences suggest a boundary. This reuses
   the [earlier binding rule](../transport/register.py).
3. Compare two appearance estimates at exactly this geometry. The
   first uses [earlier materials](../affinity/fit.py). The second
   [estimates one mixture](material.py) of signed edge patterns for
   each region. Five normalized iterations favor photos whose residuals
   agree across the region. There is a separate mixture for base color.
   The three observations retain positive weights. The largest single
   weight in the new material model is 83.3%. The pose program contains
   quantized cell types, colors, gains, opacity, variation and linked
   region assignments. The generator has no raw photos or landmark fields.

[Binding statistics](../run/constellations/bindings.json) across all 475
poses show a change from 5 to 11 regions at the median. The median
largest region falls from 75.8% to 32.2% of occupied cells. This permits
smaller changes within one pose. The regions still lack evidence of
physical persistence from one pose to another.

The [first change](../run/constellations/aligned/report.json) moved
outlines by an average Jaccard distance of 0.120 [0.110, 0.130] by word.
The [second](../run/constellations/report.json) left them unchanged.
After the material change, fine contrast increased by 0.006
[−0.010, 0.023] on original subjects, 0.031 [0.001, 0.060] on lessons
and 0.032 [0.015, 0.049] on pairs. This diagnostic can increase with
noise. Enabling the 16 eight-example lessons preserved the
[base weights](../run/constellations/retention.json) and all 256 base
programs per fit. All [100 prompt reversals](../run/constellations/geometry.json)
changed positions only. The requested center order held on 200 of
200 images per fit and no high-opacity cell center was outside the
frame. In two images per fit the overlap was greater than a quarter
of the smaller subject.


## An edge score can improve as geometry deteriorates

The [signed detail comparison](../run/constellations/detail.json)
uses the common occupied region eroded by four pixels. All 475 poses
had a usable interior. We averaged within words and then over 80 words.
Scores compare signed brightness patterns after removing a Gaussian
average of the stated radius. A perfect positive correspondence would
score one. Values near zero indicate little shared detail.

| Source alignment | 1 pixel | 3 pixels | 9 pixels | Folded sites |
| --- | ---: | ---: | ---: | ---: |
| Initial orientations only | 0.0005 | 0.0014 | 0.0131 | — |
| Earlier generator | 0.0106 | 0.0422 | 0.1065 | 3.38% |
| New positions before edge refinement | 0.0015 | 0.0091 | 0.0604 | 4.85% |
| After edge refinement | 0.1851 | 0.3710 | 0.4763 | 13.41% |

Refining local brightness raised agreement at every scale, meeting
the numerical criterion. Relative to the earlier generator, paired
gains were 0.175 [0.167, 0.182], 0.329 [0.317, 0.340] and 0.370
[0.356, 0.383]. The local mapping also folded back on itself more
often. The share of sites with nonpositive Jacobian determinant in
the chosen orientation increased by 10.03 points [9.70, 10.34].

Since the refinement optimizes a closely related signal, we froze
an [additional diagnostic](NULL.md) before reading the real pose
scores. The same final refinement aligned 96 triples of independent
random fields with no shared content. Even white noise gained 0.200
[0.198, 0.202] at the finest scale. For noise with amplitude inversely
proportional to frequency the gain was 0.259 [0.257, 0.261], with
6.46% folds and local stretches above two at 12.60% of sites.
[All three spectra](../run/constellations/null.json) gained agreement
at every scale. The controls start with zero displacement on a fixed
interior, so their values cannot simply be subtracted from the real
results. They demonstrate that the score alone cannot support a claim
about part correspondence. **Keep the earlier generator as the
baseline.** The visible landmark result concerns a separate stage,
before the local brightness adjustment.

## Edit and resemblance checks

We moved the first subject's largest linked region eight local pixels
right and six up in [every final scene](../run/constellations/edits.json).
The median edit moved 31.5% of the subject's cells. All 520 edits
changed pixels, from 452 to 26,062 with a median of 7,752. None
changed pixels outside the union of the two footprints.
[First six edits](../run/constellations/edits.png) · [Full edited archive](../run/constellations/edited.zip).
We verified move, material switch, undo and JSON import against the
shared Python decoder in a browser. The tests include a hand-written
geometry case that bypasses the encoder. These are within-view checks.
A physical sibling in a second view has yet to be tested.

Across all 720 rendered subjects per fit we measured the smallest
mean absolute RGB error to the three contributors inside the pose.
Average errors by word before and after registration were 42.53 and
25.59 for [aligned](../run/constellations/aligned/resemblance.json)
and 43.44 and 27.05 for [shared edges](../run/constellations/resemblance.json).
Some subjects remain quite close to one contributor. A lower distance
after deformation is expected and does not demonstrate novelty.

## Visual quality

The [frozen suite](../discovery/review.py) covers 64 original terms,
16 eight-example lessons and 100 pairs with reversed prompts. Each
singles sheet contains 80 images. Each pairs sheet contains 25 pairs
in both directions. The ZIPs contain every 256 × 256 PNG.

| Fit | 1049 | 2671 | 3943 | 5821 | Pairs 1–25 | 26–50 | 51–75 | 76–100 | Full images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Earlier fit | [80](../run/recurrence/singles-0.png) | [80](../run/recurrence/singles-1.png) | [80](../run/recurrence/singles-2.png) | [80](../run/recurrence/singles-3.png) | [50](../run/recurrence/pairs-0.png) | [50](../run/recurrence/pairs-1.png) | [50](../run/recurrence/pairs-2.png) | [50](../run/recurrence/pairs-3.png) | [ZIP](../run/recurrence/images.zip) |
| Align features | [80](../run/constellations/aligned/singles-0.png) | [80](../run/constellations/aligned/singles-1.png) | [80](../run/constellations/aligned/singles-2.png) | [80](../run/constellations/aligned/singles-3.png) | [50](../run/constellations/aligned/pairs-0.png) | [50](../run/constellations/aligned/pairs-1.png) | [50](../run/constellations/aligned/pairs-2.png) | [50](../run/constellations/aligned/pairs-3.png) | [ZIP](../run/constellations/aligned/images.zip) |
| Shared edges | [80](../run/constellations/singles-0.png) | [80](../run/constellations/singles-1.png) | [80](../run/constellations/singles-2.png) | [80](../run/constellations/singles-3.png) | [50](../run/constellations/pairs-0.png) | [50](../run/constellations/pairs-1.png) | [50](../run/constellations/pairs-2.png) | [50](../run/constellations/pairs-3.png) | [ZIP](../run/constellations/images.zip) |

We inspected all sheets and the fixed native examples against
[DreamLite2](https://huggingface.co/papers/2612.12225), Figure 1 on
page 2 and the rightmost column of Figure 3 on page 7. The paper is
a quality reference only. The images remain well below the
[minimum for human review](../quality/PROTOCOL.md).

* **Shape and detail.** Many poses lack connected parts. The bus in
  the first six has a clearer dark band under its windows, but the front
  and rear bend away from the body. The hat has no reliable rim or crown.
  Across all four seeds, some fruit, aircraft and clocks are recognizable.
  Animal bodies lose limbs and markings. The image of a mouse contains
  much of a hand. Both appearances repeat some poses across seeds.
* **Light, materials and background.** In the reference the sleeping
  cat rests on a window seat, with directional fur and sunlight crossing
  its body. A cup reflects its surroundings. Our subjects often have
  blotchy highlights and hard grid edges. They seem to float above blurred
  patterns and rarely cast plausible shadows. Switching the material has
  a much smaller visual effect than changing alignment.
* **Prompt fidelity.** The tree at 5821 still contains a person and
  part of a vehicle. Some helmet and racket images resemble athletes.
  In pairs, a few tiny subjects almost disappear. Correct center order
  does not establish that both subjects can be identified. The
  reference pandas share a branch, while our paired subjects rarely
  appear to occupy the same physical setting.

The grammar accepts one known term or two joined by a spatial phrase.
All 32 [reference attempts](../quality/reference.json) in both the
[aligned](../run/constellations/aligned/reference-results.json) and
[shared-edge](../run/constellations/reference-results.json) fits
were unsupported. These are three complete captions and five descriptions
of visible fragments at four seeds. We made no shorter substitutions
and sought no new human judgments.

## Reproduction

Use Linux with Python 3.12. The [portable studio](STUDIO.md) runs
offline after dependency installation without source imagery. Work
in a separate checkout of the repository for the full study since
the following commands overwrite results. From `latent_programs/`
follow the [prior data staging](../recurrence/README.md#reproduce-the-study)
through `recurrence.propose train`. Keep the fitted weights, spatial
programs, membership lists and splits. We reuse the
[video-trained weights](../transport/README.md) as published. No new
shared training or paid compute was needed. The [archive downloader](../transport/data.py)
checks the SPair-71k hash. Use PyArrow for staging, DejaVu Sans for
figures and Playwright with Chromium at `/usr/bin/chromium` for the
optional browser checks. The inspector needs DecompressionStream.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m constellations.data
python3 -m constellations.predict
python3 -m constellations.fit
python3 -m constellations.bindings
python3 -m constellations.score
python3 -m constellations.held
python3 -m constellations.fill
python3 -m constellations.evaluate_fill
python3 -m constellations.summary
python3 -m constellations.detail
python3 -m constellations.null
python3 -m constellations.render
python3 -m constellations.report
python3 -m constellations.edits
python3 -m constellations.lessons
python3 -m constellations.audit
python3 -m constellations.explore
python3 -m constellations.check_matches
python3 -m constellations.check_browser
python3 -m unittest constellations.test_constellations
python3 -m constellations.bundle generator.zip
```

Open `cache/constellations/scenes.html` to hand edit any of the 520
scenes. The [checksums](../run/constellations/hashes.json) cover the
published artifacts. The [ledger](../run/constellations/ledger.json)
records freeze commits, costs and implementation issues.
