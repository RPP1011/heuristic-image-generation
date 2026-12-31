# Recognizing a pointed patch and drawing its object

[Layer viewer](../run/patchvote/layers.html) · [Edit the generators](../run/patchvote/try.html) · [Reproduce a prompt](STUDIO.md) · [First six scenes](../run/patchvote/native.png) · [Frozen protocol](PROTOCOL.md) · [Run record](../run/patchvote/ledger.json)

A bank of pointed examples can associate two spoken words with their
locations in a new scene. Using that evidence to choose the three
source observations of a pose did **not** improve the generator.
The [previous generator](../claims/README.md) remains the baseline.

## What transferred from RSI

The linked [RSI report](https://github.com/lidangzzz/RSI-heuristic-learning/blob/5a7867fab7fb1b91cc06e1866398833899be3612/REPORT.md)
studies English grammatical acceptability on CoLA. Its
[v12 policy](https://github.com/lidangzzz/RSI-heuristic-learning/blob/5a7867fab7fb1b91cc06e1866398833899be3612/src/cola_hl/policy_v12.py)
balances feature groups and uses held-out neighbor evidence.
The report also shows why internal improvement can mislead. v13
had higher internal out-of-fold correlation than v12, but official
validation MCC fell from 0.39468 to 0.38686 after several looks at
validation. We took the experimental ideas and reserved a new photo
panel. No CoLA rules, model, labels, data or implementation were imported.

At the median pointer cell of a spoken interval, [describe](features.py)
two windows spanning 29% and 61% of the shorter image dimension.
Use square-root Lab histograms (360 values), reflection-averaged
oriented gradients (256) and residual texture statistics (54).
Store the descriptors in signed integers at 1/4096 resolution.
Standardize using original memory observations, with scale floor
0.01 and clipping at five standard deviations. Normalize each block
to unit length. A constant division by square root of block width
cancels under this normalization and is omitted. Average three
dot products. The comparison with one normalization after concatenation
allows larger blocks to have more influence.

For each word the [primary vote](vote.py) averages the means of
the top 1, 3 and 5 similarities, capped at the available examples.
The all-example control averages every similarity for that word.
A pointed patch is described without giving the descriptor the
spoken word. Given **both** words and locations, choose whichever
assignment gives the larger sum. A tie earns half a point.

## A new disjoint test

[Shard 17](../run/patchvote/split.json) contains 2,932 photos and
their timed Localized Narratives. We retained all 981 photos with
at least two supported words and actual pointer samples. We made
no use of segmentation labels for this test. The 2,497 gestures
give 2,285 comparisons, including 47 coincident locations. We averaged
comparisons within each photo before averaging photos.

| Method | Correct | 95% interval over photos |
|---|---:|---:|
| Color | 57.61% | 55.00–60.29% |
| Oriented edges | 59.55% | 56.89–62.18% |
| Texture | 56.38% | 53.62–59.05% |
| One normalization | 61.65% | 59.03–64.18% |
| All examples | 64.79% | 62.08–67.25% |
| Single neighbor | 60.18% | 57.64–62.83% |
| **Primary vote** | **63.20%** | **60.57–65.78%** |
| Displaced window | 47.87% | 45.27–50.46% |

The primary vote beat chance, one neighbor and displacement.
Versus one normalization the difference was +1.55 points (−0.69
to 3.88). Versus all examples it was −1.59 (−4.28 to 1.15).
**The predeclared test failed.** All intervals use 4,000 paired
resamples with seed 734721. See [all rows](../run/patchvote/patchvote-pairs.json)
and [statistics](../run/patchvote/patchvote-scores.json).

| Subset | Photos | Pairs | Primary vote | All examples |
|---|---:|---:|---:|---:|
| Original words only | 654 | 1,274 | 63.49% | 65.92% |
| At least one added word | 529 | 1,011 | 62.28% | 64.25% |
| Both words added | 79 | 100 | 60.97% | 67.30% |

Subsets overlap by photo. On pairs with both words added the primary
interval is wide, 50.42–71.10%. Each added word had just eight
observations. These are associations conditional on two supplied
names. No identification or new part discovery follows from them.
On the previously examined [recurrence](../run/patchvote/recurrence-scores.json),
[coherence](../run/patchvote/coherence-scores.json) and
[extent](../run/patchvote/extent-scores.json) panels the primary
vote scored 61.44%, 60.94% and 62.41% respectively.

## Faster lookup

An all-example vote is the dot product of a query and the **mean of
normalized examples**. Keep the length of that mean. Normalizing it
again changes the score. The [implementation](means.py) reduces the
float32 search table from 3,052 × 670 to 80 × 670, or 8,179,360 to
214,400 bytes plus common normalization data. The original example
bank remains necessary for nearest neighbors and exclusions.

| Previously examined panel | Queries | Direct average | Class means | Ratio |
|---|---:|---:|---:|---:|
| Recurrence | 2,320 | 129.58 ms | 4.22 ms | 30.7× |
| Coherence | 2,512 | 145.62 ms | 4.48 ms | 32.5× |
| Extent | 2,429 | 143.50 ms | 4.37 ms | 32.8× |

[Timings](../run/patchvote/speed.json) are medians of 12 alternating
batches on one CPU thread with precomputed descriptors. Only scoring
all 80 words is timed. They exclude description, constructing the
table, source grouping and rendering. Maximum absolute differences
were below 0.0000004 across 580,880 entries and below 0.0000003
against all 20,375 retained alternatives. The decoder experiment
below uses the faster method.

## What happened during pose construction

There are 2,924 original observations and 128 lesson observations
from 2,524 different photos. For source scoring exclude the entire
photo fold, including from normalization. Each of the 16 additional
words uses the original bank plus only its own seven remaining
observations. The [specificity](../run/patchvote/specificity.npz)
is the word's advantage over the other original words at the
same point, in standard deviations with floor 0.035, clipped to
±2.5. [Add 1.6 times this value](fit.py) to the previous score and
regroup observations. Each pose uses three distinct observations.
Registration, resampling, rendering and layout procedures stay fixed.
The [original banks](../run/patchvote/retention.json) stayed unchanged
when the 96 lesson poses were added. Drawing a new prompt takes no
patch lookups or source photographs.

| Over 379 original poses, words weighted equally | Previous | [Contour](../integrity/README.md) | Memory |
|---|---:|---:|---:|
| Coarse target weight | 57.43% | 57.54% | 56.15% |
| Other annotated category | 11.95% | 11.94% | 11.78% |
| Missing target annotation | 10.45% | 10.99% | 11.66% |
| All three inputs on target | 30.03% | 28.94% | 29.49% |
| Draws where a single rival outweighs target | 34/256 | 36/256 | 33/256 |

The [paired change](../run/patchvote/audit.json) vs previous was
−1.28 points (−3.25 to 0.67) for target and −0.17 (−1.38 to 1.06)
for rivals. Both are inconclusive. On draws with complete labels
the [rival counts](../run/patchvote/rivals.json) were 13/194, 15/192
and 12/186. These subsets vary with source selection.

In a [follow-up](DIAGNOSTIC.md), we took the 747 observations in
the best quarter within original words. Counting missing targets
as zero, the pointer hit rate moved from 66.31% to 67.40%
(change −1.55 to 3.83 points at 95%). Outside a radius of 18%
of the grid width, mean intersection over union **fell from 31.07%
to 28.86%** (−4.43 to −0.24 points). Restricting to known targets
gave 34.19% to 31.35%. A larger fraction of those selected had
no target outside the radius. With the actual 379 leading observations
the change in outside overlap was inconclusive, −0.49 points
(−2.30 to 1.25). [All measurements](../run/patchvote/outside.json)
are diagnostic on old data. They do not identify the cause uniquely.

## What survives decoding?

[Open the viewer](../run/patchvote/layers.html) · [Four views side by side](../run/patchvote/layers.png) · [Intervention design](DECODE.md) · [All scores](../run/patchvote/readout.json)

For each generated subject take the center from the program, keeping
that location fixed when deleting layers. Score the pixels using an
independent reference of 7,261 pointed patches from 2,890 development
photos. The generator never uses those patches. Keep shard 17 out.
On gray, shuffle the color, motif and gain tuples among cells of each
subject, leaving position and opacity unchanged. This breaks spatial
patterns while retaining the material inventory.

| Memory generator | Complete | Background alone | Subjects on gray | Shuffled on gray |
|---|---:|---:|---:|---:|
| Single, requested word beats another word | 79.42% | 63.50% | 78.81% | 64.03% |
| Single, requested word first among 80 | 12.81% | 3.75% | 13.12% | 5.94% |
| Single, requested word among first five | 30.31% | 14.06% | 30.00% | 16.88% |
| Pair, correct assignment given both names | 91.50% | 49.00% | 90.00% | 82.50% |

The readout can exploit the setting. It also responds to the
arrangement of surface features. Preserving that arrangement on
gray raised relative rank by 14.78 points (9.23 to 20.36). On
the 16 lesson words alone this change was 7.85 points (−1.23 to
18.06). Even after scrambling, most two-word assignments still
succeeded. On prompts with one added word, only 3 of 64 full
scenes put that word first. Across all 320 single scenes, memory
put the requested word first 41 times vs 36 for the previous
generator. The paired difference is inconclusive (−0.94 to 4.38
points). On pairs the gain of 3.0 points is also inconclusive
(−2.0 to 8.0). See [all scores by location and layer](../run/patchvote/decoded.npz).

### Can the readout serve as a quality check?

No. For [calibration](CALIBRATION.md) we held out each development
panel and repeated the measurement using only the other two as
reference. All 80 choices were available each time. We compared
the same words on real gestures and generated single scenes.

| Held-out panel | Words measured | Real photo first place | Memory render first place |
|---|---:|---:|---:|
| Recurrence | 79 | 6.20% | 12.34% |
| Coherence | 79 | 6.34% | 9.49% |
| Extent | 80 | 7.83% | 12.81% |

Recurrence lacked a toothbrush gesture and coherence lacked a sandwich
gesture. [Paired results](../run/patchvote/calibration.json) include
each word. The real photos contain multiple named objects and imperfect
pointing. The synthetic images have predictable placement and a supplied
center. The measurement favors synthetic images on average despite
obvious visual defects. Use it to localize evidence within a fixed
scene. Further tests should ask whether other views predict missing
geometry once appearance is held constant.

## Pictures and limitations

[Edit geometry](../run/patchvote/try.html) or see the
[originals and additions](../run/patchvote/comparison.png),
[16 additions before and after editing](../run/patchvote/lessons.png)
and [pair reversals](../run/patchvote/reversals.png).

| Singles by seed | Pair blocks | All draws |
|---|---|---|
| [1](../run/patchvote/singles-0.png) [2](../run/patchvote/singles-1.png) [3](../run/patchvote/singles-2.png) [4](../run/patchvote/singles-3.png) | [1](../run/patchvote/pairs-0.png) [2](../run/patchvote/pairs-1.png) [3](../run/patchvote/pairs-2.png) [4](../run/patchvote/pairs-3.png) | [520](../run/patchvote/images.zip) |

The memory tree at seed 5821 is a fragment of a scene. The mouse
at the same seed looks like a keyboard and screen. The bus at 2671
has a recognizable portion but is cut off. Across the full sheets,
distinctive patches recur with damaged contours, missing limbs,
additional clutter and disconnected backgrounds. The fitted generator
preserved all 100 [reversals](../run/patchvote/geometry.json)
and placed all 200 pairs in the requested direction with no clipping
or severe overlap by the geometric test. All 520 [linked edits](../run/patchvote/edits.json)
changed only the expected footprint. These tests cannot establish
the identity of the objects. [Closest source differences](../run/patchvote/resemblance.json)
across 720 subjects reached 7.54 channel levels after registration.
Close resemblance remains a risk. All 32 [reference attempts](../run/patchvote/reference-results.json)
are unsupported. The [DreamLite2 minimum](../quality/PROTOCOL.md)
remains unmet. No human annotations were requested.

## Reproduction

Work from latent_programs with the [earlier caches](../integrity/README.md#reproduction).
The [standalone generator](STUDIO.md) and stored checks run without
the source data. The first staging command below fetches the pinned
RGB shard and uses the narration archive. The first four commands
produce predictions and poses without reading evaluation masks.
The follow-up analysis and decoder checks are separate from fitting.
[Output hashes](../run/patchvote/hashes.json) include per-trial
measurements, class means, fitted geometry and all failed results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m patchvote.data
python3 -m patchvote.features
python3 -m patchvote.vote sources recurrence coherence extent patchvote
python3 -m patchvote.fit
python3 -m patchvote.score
python3 -m patchvote.score --generation
python3 -m patchvote.render
python3 -m patchvote.audit
python3 -m patchvote.edits
python3 -m patchvote.report
python3 -m patchvote.extent_check
python3 -m patchvote.extent_check --score
python3 -m patchvote.means
python3 -m patchvote.decode
python3 -m patchvote.readout
python3 -m patchvote.calibration
python3 -m patchvote.inspect
python3 -m patchvote.check_browser
python3 -m patchvote.check_layers
python3 -m patchvote.bundle memory.zip
python3 -m unittest integrity.test_integrity patchvote.test_patchvote patchvote.test_decode claims.test_claims bisect_pose.test_bisect
```
