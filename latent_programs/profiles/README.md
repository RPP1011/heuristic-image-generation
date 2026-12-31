# What shape should another example have?

**The new rule predicts a little about typical shape on COCO, but it
erases much of the difference between words.** It did not reliably beat
a common outline on LVIS. Carrying the forecast into generation improved
thresholded overlap slightly while making overall occupancy estimates
worse on both datasets. We would keep the earlier fit for further work.

[Generate a scene and edit it](STUDIO.md) · [First six trials](../run/profiles/native.png)
· [Reversed prompts](../run/profiles/reversals.png) · [All eight-shot terms and edits](../run/profiles/lessons.png)
· [Study design](PROTOCOL.md) · [Ledger](../run/profiles/ledger.json)

![Three fits on the first six scenes, with no selection](../run/profiles/native.png)

## What the viewer shows

Run `python3 -m profiles.explore` from `latent_programs/` in the repository.
Open `cache/profiles/outlines.html` locally. Compare the same coordinate
across six maps, switch between datasets, then inspect all four complete
images for the word under each fit. All 960 previews use recompressed
images from the archives below. No source photos or test outlines appear
in the viewer. A blank score means that the dataset supplied no eligible
example. The first word in the frozen order illustrates the problem.
The three-support estimate has a much more distinctive outline than the
learned forecast.

![The six predicted maps and four generated images for the first word](../run/profiles/atlas.png)

## Generation and the minimum bar

We kept the [earlier registration](../recurrence/README.md) after the
[failure of the new matcher](../transport/README.md). The first change
uses the learned occupancy estimate near uncertain edges. The second
uses a consistent mixture for two scales of detail. All three conditions
have the same prompts, seeds, source triples, backgrounds and drawing
commands. The [trial definitions](../discovery/review.py) map each
archive ID to its input. Each singles sheet contains 64 original terms
and 16 lessons. Each pair sheet covers 25 pairs in both directions.

| Fit | 1049 | 2671 | 3943 | 5821 | Pairs 1–25 | 26–50 | 51–75 | 76–100 | Full images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Earlier fit | [80](../run/recurrence/singles-0.png) | [80](../run/recurrence/singles-1.png) | [80](../run/recurrence/singles-2.png) | [80](../run/recurrence/singles-3.png) | [50](../run/recurrence/pairs-0.png) | [50](../run/recurrence/pairs-1.png) | [50](../run/recurrence/pairs-2.png) | [50](../run/recurrence/pairs-3.png) | [ZIP](../run/recurrence/images.zip) |
| Forecast outlines | [80](../run/profiles/shape/singles-0.png) | [80](../run/profiles/shape/singles-1.png) | [80](../run/profiles/shape/singles-2.png) | [80](../run/profiles/shape/singles-3.png) | [50](../run/profiles/shape/pairs-0.png) | [50](../run/profiles/shape/pairs-1.png) | [50](../run/profiles/shape/pairs-2.png) | [50](../run/profiles/shape/pairs-3.png) | [ZIP](../run/profiles/shape/images.zip) |
| Shared detail | [80](../run/profiles/singles-0.png) | [80](../run/profiles/singles-1.png) | [80](../run/profiles/singles-2.png) | [80](../run/profiles/singles-3.png) | [50](../run/profiles/pairs-0.png) | [50](../run/profiles/pairs-1.png) | [50](../run/profiles/pairs-2.png) | [50](../run/profiles/pairs-3.png) | [ZIP](../run/profiles/images.zip) |

The full sheets remain far below [DreamLite2](https://huggingface.co/papers/2612.12225).
We used Figures 1 and 3 as visual references only, following the
[quality protocol](../quality/PROTOCOL.md).

* **Form and detail.** The paper's curled cat has connected limbs and
  distinct, oriented fur. Across our animal poses boundaries often
  break into competing profiles. Aircraft and fruit often have clearer
  outlines than the interiors. The bus in the first six keeps its profile,
  but its windows and markings smear together. The hat lacks a coherent
  shape in all three columns.
* **Materials, lighting and setting.** The reference has sunlight shared
  between a cat and its window seat, reflections on a cup, and individual
  leaves and branches. Here many interiors look mottled. Subjects often
  seem suspended over unrelated patches of light. Even with correct
  position, the two objects seldom share a convincing surface or shadow.
* **Fidelity.** Several lessons retain an associated object or person.
  The tree still contains a conspicuous figure. Helmet and racket often
  include much of a person. A few poses repeat across seeds. Correct
  center ordering cannot tell us whether both subjects are recognizable.
  Small subjects in the paired scenes frequently disappear into clutter.

The grammar accepts one known term or two joined by a learned relation.
All [32 trials](../quality/reference.json) from Figure 3 were unsupported
in both the [outline](../run/profiles/shape/reference-results.json) and
[material](../run/profiles/reference-results.json) fits. Those trials
use three complete captions and five descriptions of visible fragments
at four seeds. We made no substitutions. Human judgments remain deferred.
This study establishes neither blind naming nor persistent parts.

## Predicting a fourth instance

For each of the 379 original pose triples, we reserved the three
contributors as inputs. All other available inferred supports for the
same term supplied the training target. The [2,924 word and photo
records](../run/profiles/training.json) come from RGB, speech and
pointing. The masks can be wrong, and triple formation saw the other
training observations. This training calculation does not measure
generalization.

[Normalize](model.py) the supports into a centered 48 × 48 frame using
one scale for both axes. Average with the horizontal reflection. A single
[regularized regression](solve.py) uses 29 terms including position,
agreement, signed distance, aspect and interactions. Fit on the original
64 words with equal weight from each. A Runpod CPU worker received only
the [aggregate moments](../run/profiles/moments.json) and solver.
[Coefficients](../run/profiles/weights.json) have a scale of 65,536.
Each of the 16 lessons uses its own eight or fewer observations with
fixed shared weights. [Original pose files](../run/profiles/retention.json)
remained byte-identical. All 256 original programs per intervention
also stayed identical when enabling the lessons.

Each pose produces a map. Average with the actual pose sampling weights
proportional to 0.81 raised to the zero-based pose index. We
[froze the maps](https://github.com/RPP1011/Heuristic-Learning/commit/37e5f84)
for all 80 words before opening annotations. Inputs for predicting a
test instance consist only of the word. The evaluator centers and
uniformly rescales each target polygon, removing absolute position and
size. Neither that transform nor a test pixel enters the predictor.

The primary test uses [COCO train shard 15](../run/profiles/split.json).
Of 2,932 disjoint photos, 2,861 had eligible instances. All 64 original
words and none of the 16 lessons had matching categories. Of the
annotations, 2,180 used other names and 219 matching records were crowds.
All remaining 18,640 polygons were scored. We measured mean squared
occupancy error against fractional cell coverage, soft intersection
over union, and intersection over union after thresholding both maps
at 50%. Scores average within photo and term, then within term and
equally across terms. Intervals use 4,000 paired word resamples at seed
734721. These are pointwise intervals. Several objects can share a photo.

| Forecast | COCO error ↓ | Soft overlap ↑ | Overlap at 50% ↑ | LVIS error ↓ | LVIS lesson error ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean of original word forecasts | .14206 | 38.63% | 47.01% | .14695 | .14515 |
| Cyclically exchanged word | .14297 | 38.58% | 46.74% | .14741 | .14655 |
| Raw mean of inferred supports | .14393 | 41.54% | 47.21% | .15398 | .16618 |
| Earlier pose silhouettes | .15516 | 43.09% | 47.44% | .16790 | .18544 |
| Updated pose silhouettes | .16075 | 43.88% | 47.85% | .17493 | .19313 |
| Learned occupancy estimate | .13994 | 38.97% | 47.63% | .14601 | .14640 |

The [COCO forecast](../run/profiles/scores.json) reduced mean error by
.00212 [.00092, .00350] over the common map and .00304 [.00106, .00512]
over exchanged words. This passes the word evidence test. It reduced
error by .01523 [.00844, .02193] over previous pose silhouettes but only
.00400 [−.00244, .01030] over the raw mean. The stronger forecast test
failed. The [per-instance records](../run/profiles/outcomes.npz) include
image ID, annotation ID, word and scores for every method.

### Additional coverage

We fixed [supplementary rules](LVIS.md) after seeing COCO's coverage
gap and used the identical forecast files. LVIS v1 validation uses
the COCO photo collection. We excluded 4,573 overlapping photos,
leaving 15,236. The LVIS evaluator matched only whole names and
official synonyms. There were no ambiguous matches. It scored 58,067
objects in 10,096 photos across 53 original and nine lesson words.
See [all category matches](../run/profiles/lvis.json) and [outcomes](../run/profiles/lvis.npz).
The source is [LVIS](https://www.lvisdataset.org/) by Gupta, Dollár
and Girshick, CVPR 2019.

The overall error reduction was .00095 [−.00022, .00220] against the
common map and .00141 [−.00072, .00349] against exchange. Neither
comparison passed. The 5,300 lesson examples covered camera (379),
guitar (39), hat (1,036), helmet (707), lamp (678), phone (165),
plate (815), racket (17) and shoe (1,464). Bridge, fence, flower,
mountain, river, tower and tree remained unscored in both datasets.
The lesson error reduction against the shared map was −.00125
[−.00312, .00058]. Only three of the nine terms improved. Having
an editable representation after eight examples does not establish
acquisition of the requested object.

### How much specificity survived?

A [post hoc check](../run/profiles/spread.json) measured the RMS
departure of each map from its method's mean map across words.
Averaged over original terms, the raw mean varied by 15.24 percentage
points and the predictor by 2.13. The same figures for the lessons
were 15.63 and 2.11. Much of the variation disappeared.

The [calculation](spread.py) also separates the benefit of departure
in the right direction from the cost of any departure. For forecast
`p`, common map `c` and target `y`, the error reduction is the mean
of `2(p−c)(y−c) − (p−c)²`. This identity uses the recorded errors and
the maps alone. On COCO the raw estimate gained .02682 from alignment
with targets and lost .02869 through squared differences from the prior.
The learned estimate gained .00265 and lost .00054. Its small positive
result is compatible with a prediction very close to the common shape.

## What the decoder actually used

The [outline fit](fit.py) keeps the earlier registered signed distances.
Within ten pixels of the boundary it shifts the decision toward the
forecast where the three observations disagree. The correction is at
most 6.5 pixels and at most 5.5% of the pose extent. Neighboring cells
also receive a grouping penalty for disagreeing on coverage across
views. This is a programmed use of the learned probability. The renderer still uses each pose's
individual shape.

The [first intervention](../run/profiles/shape/report.json) changed
8.44% [7.78, 9.11] of the union of occupied cells. On COCO, thresholded
overlap of the resulting shape distribution rose by 0.41 percentage
points [0.13, 0.70], but probability error rose by .00559 [.00404,
.00712]. On LVIS the changes were +0.26 points [0.04, 0.50] and
+.00703 [.00558, .00845]. The decoded distribution failed the primary
error test on both datasets. The thresholded comparisons use centered
silhouettes of learned programs. They do not measure recognition.

The [second intervention](material.py) separates coarse color and two
levels of detail. For each neighborhood it measures agreement between
horizontal and vertical derivatives across the three views in both
bands. Four nonnegative power iterations, regularized toward the coverage
weights, estimate a common direction for mixing the bands. The result
is smoothed within each editable binding. We retain a positive share
for every observation. All material and shape values used at generation
are encoded into the same quantized pose format. No photographs,
evaluation maps or matching step are required at inference.

This [material change](../run/profiles/report.json) left geometry,
opacity and bindings identical. It increased fine contrast from 3.86 to
3.99 on original words, 4.13 to 4.33 on lesson words and 4.33 to 4.50
on pairs. Fine contrast also responds to noise. Over 720 rendered
subjects, the closest-source mean absolute RGB error before and after
registration was 40.84 and 28.85 in the [first variant](../run/profiles/shape/resemblance.json)
and 43.58 and 32.26 in the [second](../run/profiles/resemblance.json).
Some subjects remain similar to a contributor. These distances cannot
establish novelty or visual quality.

Across all [100 reversals](../run/profiles/geometry.json), only the
positions changed. All 200 center orders were correct and no high-opacity
cell center was outside the frame. Overlap exceeded a quarter of the
smaller subject in two previous scenes and one per new fit. The median
largest region in the new poses still occupied roughly 71% of the cells.
For all [520 edits](../run/profiles/edits.json), the largest region of
the first subject moved eight local pixels right and six up. Every
edit changed pixels, with a median of 14,393. None changed pixels
outside the prescribed bounds. [Examples](../run/profiles/edits.png)
and the [complete archive](../run/profiles/edited.zip) are available.
These are local edits in a single view. A visible sibling's survival
in a new view still needs a separate test.

## Reproduction

From `latent_programs/`, use Linux with Python 3.12. For the
[portable generator](STUDIO.md) no training inputs are necessary.
A separate checkout is recommended for the study because it overwrites
results. Follow the [staging procedure](../recurrence/README.md#reproduce-the-study)
through `recurrence.propose train` for the earlier RGB, speech, pointing
and inferred supports. Retain the existing pose memberships, splits,
spatial model, weights and backgrounds. The COCO evaluator uses
`cache/knowledge/annotations.zip` from the previous ground-truth staging
step. The pinned [COCO mirror](../shards.txt) supplies only IDs for the
new split. The [LVIS evaluator](lvis.py) downloads and verifies the
public validation annotations. Install PyArrow for data staging, DejaVu
Sans for figures and optionally Playwright with Chromium at
`/usr/bin/chromium` for browser checks.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m profiles.data
python3 -m profiles.learn
python3 -m profiles.solve < run/profiles/moments.json | cmp - run/profiles/weights.json
python3 -m profiles.fit
python3 -m profiles.predict
python3 -m profiles.score
python3 -m profiles.lvis
python3 -m profiles.spread
python3 -m profiles.render
python3 -m profiles.report
python3 -m profiles.edits
python3 -m profiles.lessons
python3 -m profiles.audit
python3 -m profiles.explore
python3 -m profiles.check_explore
python3 -m profiles.check_browser
python3 -m profiles.bundle generator.zip
python3 -m unittest profiles.test_profiles
```

Open `cache/profiles/scenes.html` for 520 editable scenes or
`cache/profiles/outlines.html` for the six maps per word and the
single-subject comparisons. The editor test compares a fresh prompt
and five frozen scenes with Python, moves a region, switches material
without changing coordinates, undoes edits and reloads JSON. The tests
also exercise a hand-written geometry case. [Checksums](../run/profiles/hashes.json)
cover the study files. The [ledger](../run/profiles/ledger.json) records
the worker, attempts, estimates and freeze commits. Local replay of
the fit matched byte for byte. The worker was verified exited.
