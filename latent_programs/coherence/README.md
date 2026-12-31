# Does agreement among photos improve generation?

Three compatible observations can agree on the wrong object. The
regrouped poses gained a small amount of shared texture relative to
the same masks with fixed groups. They lost 2.49 percentage points of
material on the intended subject. **Keep the preceding generator as
the baseline.** The new ownership rule helped a retrospective source
check but reduced overall overlap in fresh photographs.

[Generate a scene and edit it](STUDIO.md) · [Reversed prompts](../run/coherence/reversals.png)
· [All eight-shot terms and edits](../run/coherence/lessons.png)
· [Study design](PROTOCOL.md) · [Ledger](../run/coherence/ledger.json)

![Three fits on the first six scenes in order](../run/coherence/native.png)

## Inspect the poses

Run `python3 -m coherence.explore` from `latent_programs/` in the repository
and open `cache/coherence/poses.html`. Switch words and seeds to see
each complete image, the corresponding learned silhouette and the
contributions from different parts of the training photos. The inspector
uses all 960 archived single-subject PNGs without resizing or conversion.
Only the 64 original terms have a source evaluation. The unknown portion
of a bar is the contribution of a photo without a usable annotation for
the named subject. The scene generator never reads these evaluations.

![Source contributions, regions and signed agreement for the first word](../run/coherence/atlas.png)

## Generation and the minimum bar

The first generator is the [earlier structural model](../recurrence/README.md).
The second estimates object boundaries again while retaining all three
contributors and their orientations. The third also changes which
photos to use together. The [trial definitions](../discovery/review.py)
give each archive ID a prompt and seed. Each singles sheet covers all
64 original and 16 new terms. Each pair sheet shows both directions of
25 pairs. Backgrounds and the drawing code stay fixed.

| Fit | 1049 | 2671 | 3943 | 5821 | Pairs 1–25 | 26–50 | 51–75 | 76–100 | Full images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Earlier fit | [80](../run/recurrence/singles-0.png) | [80](../run/recurrence/singles-1.png) | [80](../run/recurrence/singles-2.png) | [80](../run/recurrence/singles-3.png) | [50](../run/recurrence/pairs-0.png) | [50](../run/recurrence/pairs-1.png) | [50](../run/recurrence/pairs-2.png) | [50](../run/recurrence/pairs-3.png) | [ZIP](../run/recurrence/images.zip) |
| Separate objects | [80](../run/coherence/fixed/singles-0.png) | [80](../run/coherence/fixed/singles-1.png) | [80](../run/coherence/fixed/singles-2.png) | [80](../run/coherence/fixed/singles-3.png) | [50](../run/coherence/fixed/pairs-0.png) | [50](../run/coherence/fixed/pairs-1.png) | [50](../run/coherence/fixed/pairs-2.png) | [50](../run/coherence/fixed/pairs-3.png) | [ZIP](../run/coherence/fixed/images.zip) |
| Regroup poses | [80](../run/coherence/singles-0.png) | [80](../run/coherence/singles-1.png) | [80](../run/coherence/singles-2.png) | [80](../run/coherence/singles-3.png) | [50](../run/coherence/pairs-0.png) | [50](../run/coherence/pairs-1.png) | [50](../run/coherence/pairs-2.png) | [50](../run/coherence/pairs-3.png) | [ZIP](../run/coherence/images.zip) |


**Quality remains far below [DreamLite2](https://huggingface.co/papers/2612.12225).**
We inspected the complete sheets and the fixed native comparisons
against Figure 1 on page 2 and the last column of Figure 3 on page 7,
following the [quality protocol](../quality/PROTOCOL.md). The published
examples are a visual reference only.

* **Shape and fine detail.** In the first six, the tree at seed 5821
  changes from a person and part of a vehicle to foliage and a trunk.
  The bus changes to a yellow vehicle. Its windows and front still
  melt together. The hat becomes a blue strip. The mouse looks more
  like pieces of a desk. Across the sheets, some airplanes, bananas
  and pizzas keep their silhouettes. Animals often have broken contours
  and overlapping faces. Several poses repeat across seeds.
* **Light, material and background.** The reference cat has individually
  visible fur and rests on a sunlit surface. The cup catches light from the
  same window as its surroundings. Here the foliage looks like a floating
  patch. Pair subjects rarely share a shadow or a supporting surface.
  Fine features smear together and boundaries show a visible grid.
* **Prompt fidelity.** For the eight-example words, helmets often
  retain the wearer and several phone images retain part of a face.
  One recurring plate resembles a vehicle registration plate. In
  pairs, some objects shrink to marks that are hard to distinguish
  from the background. The train and laptop in the fifth trial are an
  example. The [reversals](../run/coherence/reversals.png) keep these
  problems in both directions.

All 32 [reference trials](../quality/reference.json) in each new fit
failed at parsing. We kept the [fixed](../run/coherence/fixed/reference-results.json)
and [regrouped](../run/coherence/reference-results.json) failures. These
use three complete captions and five descriptions of visible fragments
at four seeds. We made no substitutions. The grammar still takes one
known term or two related terms. Human review remains deferred.

## Learning to assign pixels

The training signal is a second timed narration for the same photo.
Given a mention in the first recording, can we rank points traced during
the same word in another recording above points traced during a different
word? The records can have the same speaker. The gestures are noisy and
may refer to different instances. We used 1,545 ordered comparisons in
[141 training photos](../run/coherence/training.json) and excluded new
lesson names from training competitors. Each comparison includes five
weighted path samples against the alternative locations. We averaged
within each recording pair and then within each photo.

The [features](evidence.py) include distance, color, texture, edges and
previously learned motion affinity. The full rule also uses the strongest
competing gestures and their relative evidence. We fit two nested ridge
regressions on [aggregate moments](../run/coherence/moments.json). The
[solver](solve.py) returned the same [weights](../run/coherence/weights.json)
on Runpod and locally. We evaluate the rule on a coarse grid, interpolate
and refine the [previous support](../recurrence/propose.py) using
[edge-aware cuts](support.py). The same shared rule applies to the 2,924
original candidates and the 128 examples across the 16 lessons.

On [87 new photos](../run/coherence/ranking.json), 1,025 eligible
recording comparisons covered 55 terms. Ranking accuracy was 68.36%
for proximity, 69.15% without competing cues, 69.21% with the competitors
displaced half a frame on both axes and 69.12% with real competitors.
Relative to proximity the gain was 0.76 percentage points [0.09, 1.42].
Relative to no competition it was −0.03 [−0.53, 0.46]. The ranking
criterion failed.

## Localization on new photos

[Shard 16](../run/coherence/split.json) contains 2,932 disjoint photos.
We froze all [3,601 predictions per fit](../run/coherence/predictions.npz)
across 2,083 photos before reading masks. Of 80 words only sandwich
had no proposal. Exact annotation matches on the established grid covered
2,360 cases in 1,716 photos for 63 original words. The remaining 1,241
had no eligible target mask, including all lesson records. We report
their absence separately. An estimate missing a valid target gets zero
overlap. All intervals are paired pointwise 95% bootstrap intervals from
4,000 resamples with seed 734721. Each photo has equal weight here.

| Estimate | Overlap | Precision | Recall | Boundary F1 | Another category wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 36.11% | 50.72% | 66.46% | 49.57% | 20.90% |
| Without competitors | 35.85% | 50.89% | 65.92% | 49.19% | 20.56% |
| Displaced competitors | 35.95% | 50.97% | 65.94% | 49.37% | 20.48% |
| Full | 35.85% | 50.91% | 65.85% | 49.19% | 20.59% |

The [overlap change](../run/coherence/results.json) against the previous
estimate was −0.25 points [−0.43, −0.09]. It was +0.30 [0.07, 0.54] on
1,023 small targets, −0.85 [−1.15, −0.57] on 858 medium targets and
−0.09 [−0.35, 0.16] on 479 large targets. Displacing competing gestures
even improved overlap slightly over the full rule. Neither localization
criterion passed. [Per-case measurements](../run/coherence/matches.json)
include center accuracy and area errors.

## Which observations supply each pose?

[Grouping](groups.py) enumerates unordered triples and the four distinct
relative reflection choices. Each pair contributes a distance in shape,
edge orientation, coarse color and local color variation. The score
penalizes the worst edge and reuse across poses. We retain distinct
anchors and three contributing observations per pose. The minimum
regional contribution across both new fits is 7.0%. Of 379 original
poses, 22 keep the same unordered triple at the same index. Of 96
lesson poses, 14 do. Enabling the lessons leaves the
[original parameters](../run/coherence/retention.json) and all 256
original single-subject programs in each new fit unchanged.

We sealed the [source coordinates and weights](../run/coherence/maps.json)
by hash before applying evaluation masks. The [audit](attribution.py)
checks the hashes after replay. These are region weights before feathering
and detail adjustments. The target wins ties at overlapping annotations.
The following [diagnostics](../run/coherence/attribution.json) give
each original word equal weight. The single and paired columns weight
the same poses by their occurrence in the 256 and 400 subject draws.
The pair schedule covers 63 distinct terms. The other four columns
cover all 379 poses. Rounding can affect the totals.

| Fit | Named | Other | Neither | Unknown | Named in singles | Named in pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 50.67% | 14.98% | 24.05% | 10.30% | 52.48% | 52.36% |
| Separate objects | 51.36% | 14.71% | 23.67% | 10.27% | 53.18% | 53.05% |
| Regroup poses | 48.86% | 15.79% | 23.60% | 11.75% | 50.86% | 51.83% |

With groups held fixed, the material share on the named object gained
0.69 percentage points [0.25, 1.20] and the other-object share fell
0.27 [0.09, 0.47]. Those changes also held on the two draw schedules.
Regrouping then lost 2.49 points [0.45, 4.60] of target share. With all
three photos matched, that loss was less certain at 2.21 [−0.13, 4.52]
across 58 common terms. The [per-pose records](../run/coherence/evaluation.json)
include equal weights, first contributor alone and majority agreement.
This retrospective result does not establish recognition or generalization.

## Detail agreement

In each pose we erode the interior by four pixels. We compare signed
brightness residuals in each pair of registered images at three scales.
All 475 poses across 80 terms had an eligible interior. A score of 1
would mean perfectly aligned patterns up to scale. The measured cosine
similarities are far smaller.

| Estimate | 1 pixel | 3 pixels | 9 pixels |
| --- | ---: | ---: | ---: |
| Previous | 0.01041 | 0.04221 | 0.10699 |
| Separate objects | 0.00950 | 0.04034 | 0.10657 |
| Regroup poses | 0.01138 | 0.04329 | 0.11439 |

Regrouping improved on the revised masks alone at every scale.
Paired intervals across words were [0.00051, 0.00321], [0.00009, 0.00575]
and [0.00009, 0.01579]. All three intervals crossed zero against the
original baseline. A [post hoc breakdown](../run/coherence/difference.json)
helps explain the small effect. Even among the 85 regrouped poses with
three matched sources and at least 75% material weight on target, mean
fine agreement per pose was just 0.01408. Getting color from the right
category still leaves the problem of finding corresponding edges.
This breakdown uses evaluation data only.

## Full images and edits

The [revised boundaries](../run/coherence/fixed/report.json) changed
the silhouette by 0.122 [0.111, 0.133] in mean Jaccard distance.
[Regrouping](../run/coherence/report.json) changed it by a further
0.334 [0.307, 0.363], or 0.349 [0.322, 0.377] relative to the previous
generator. Fine contrast fell from 3.84 to 3.75 on original words,
4.08 to 4.05 on lessons and 4.28 to 4.17 on pairs after regrouping.
All three paired intervals for these contrast changes included zero.
The reports include blank area, coarse contrast and grid artifacts.

For every one of the 720 rendered subjects per fit we measured the
closest mean absolute RGB difference from the three contributors.
Averaging by word gave 40.79 before and 28.88 after registration for
[revised boundaries](../run/coherence/fixed/resemblance.json) and
38.41 and 26.45 for [regrouping](../run/coherence/resemblance.json).
Some subjects resemble one contributor closely. These differences cannot
establish novelty or quality.

All [100 pair reversals](../run/coherence/geometry.json) preserved
everything except subject positions. The requested center order held in
200 of 200 scenes per fit. No high-opacity cell center was out of frame.
Overlap exceeded a quarter of the smaller subject in two previous
scenes, zero with revised boundaries and one after regrouping. These
are geometric checks only.

For each of [520 regrouped scenes](../run/coherence/edits.json) we
moved the largest linked region of the first subject eight pixels right
and six up in local coordinates. Between 718 and 36,959 pixels changed
per trial and none changed outside the two footprints. The median
largest region covered 75.9% of cells. Twelve trials had only one
region for that subject. See the [first six edits](../run/coherence/edits.png)
or the [complete archive](../run/coherence/edited.zip). An edit can
move most of a subject at once. We still need evidence that a region
tracks the same physical part across views and leaves a sibling intact.

## Reproduction

Run from `latent_programs/` on Linux with Python 3.12. The
[generator and editor](STUDIO.md) need no training inputs. Use a
separate checkout to repeat the study because it overwrites results.
Follow the [earlier staging procedure](../recurrence/README.md#reproduce-the-study)
through `recurrence.propose train` for RGB, timed speech, pointing and
the inferred supports. Retain the existing pose memberships, splits,
spatial model, weights and backgrounds. The [COCO mirror](../shards.txt)
supplies the new shard. Keep the verified COCO archive at
`cache/knowledge/annotations.zip` for evaluation only. Use PyArrow
for staging, DejaVu Sans for the lesson sheet and Playwright with
Chromium at `/usr/bin/chromium` for optional browser checks.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m coherence.data
python3 -m coherence.learn train
python3 -m coherence.solve < run/coherence/moments.json | cmp - run/coherence/weights.json
python3 -m coherence.propose train
python3 -m coherence.propose test
python3 -m coherence.learn test
python3 -m coherence.fit
python3 -m coherence.score
python3 -m coherence.difference
python3 -m coherence.render
python3 -m coherence.report
python3 -m coherence.edits
python3 -m coherence.lessons
python3 -m coherence.audit
python3 -m coherence.explore
python3 -m coherence.check_explore
cp cache/coherence/atlas.png run/coherence/atlas.png
python3 -m coherence.check_browser
python3 -m coherence.bundle generator.zip
python3 -m unittest coherence.test_coherence
```

Open `cache/coherence/scenes.html` for 520 editable scenes. The
editor check compares Python and browser pixels for five frozen
scenes and one custom prompt, switches fits, moves a region, undoes
the edit and loads the edited JSON. The tests include a hand-written
geometry case. The [checksums](../run/coherence/hashes.json) cover
the study files. The [ledger](../run/coherence/ledger.json) records
attempts, estimated costs, shutdown and the order of the commits.
