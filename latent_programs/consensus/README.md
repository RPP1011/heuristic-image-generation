# Why do subjects break apart?

The model can move a person when asked to move a skateboard. Precise
edits do not tell us whether the right thing was learned. We found
errors in choosing observations, aligning them, and coding fine detail.
Neither experimental generator met the [quality requirement](../quality/PROTOCOL.md).
The previous generator stays available unchanged and human annotation
remains deferred.

**[Weight inspection and diagnosis](DIAGNOSIS.md)** ·
[Inspect an individual cell](../run/consensus/weights.html) ·
[Compare source votes](../run/consensus/example.html) ·
[Hand edit geometry](../run/consensus/try.html) ·
[Generate from a prompt](STUDIO.md)

![First four original single subjects with per-site category agreement](../run/consensus/agreement.png)

For each site in an unplaced shape, the map counts how many of its
three original observation coordinates land on the named category.
An unavailable label gives no vote. Gray marks no usable labels.
The maps use annotations *after* generation and never enter inference.
They can combine several instances of one category. At seed 1049 all
three sources agreed on 95.1% of the previous pizza and 0% of the
previous fork. The model still has no guarantee that the corresponding
points on two pizzas depict the same part.

## What changed

Follow the [study design](PROTOCOL.md). Use the same 6,060 training
photos from COCO train with Localized Narratives, the same 128 eight-shot
photos, the same 64 original words and 16 additions, the earlier
[recurrence fit](../recurrence/README.md) and [distinctive ranking](../distinctive/README.md).
Use only RGB, speech and pointing for these changes. We reused existing
shared weights. The new scoring and mixing rules were programmed.
The 475 sets of foreground parameters and mesh coordinates per version
were estimated from the observations. The 379 original pose tensors
and their source lists were [unchanged](../run/consensus/retention.json)
by adding the 96 lesson poses in each fit.

- **Previous** uses the earlier dense alignment, regional mixture
  and distinctive scores.
- **Bounded mesh** holds the three input photos, order, reflection and
  original region estimates fixed. [Constrain](fusion.py) the motion
  by an ordered mesh. Combine signed distances at weights .62, .22,
  .16. Use a global color mixture and two detail bands. All three
  observations contribute at every site with positive weights in
  units of 1/4096, capped at .65. Every triangle retained positive
  area. The earlier dense field had 2.52% inverted or degenerate
  triangles at these same inputs.
- **Also regroup** keeps that synthesis rule. [Favor](evidence.py)
  observations with early mention, a trace inside the estimated
  region, and a sweep of compatible size. Penalize other original
  terms pointed at in the same region at different times. This
  increment changes the order and members of groups. Keep the
  [grouping algorithm](../recurrence/fit.py), pose counts, seed
  draws, background, placement and renderer fixed.

## What the candidates support

The [retrospective inventory](CANDIDATES.md) covers 2,924 regions
across 64 words in the training pool, with 456 unknown targets.
A strict region covers at least three quarters of the labeled
category, contains at least three quarters of that category by
area and includes at most one tenth of other labeled categories.
A looser test requires half coverage and half purity. Missing
annotations receive no credit. No audit label was used for grouping.

| [Condition](../run/consensus/candidates.json) | Qualifying regions | Words with at least three available | Previous triples with three | Regrouped triples with three |
|---|---:|---:|---:|---:|
| Loose | 916 | 55 / 64 | 102 / 379 | 98 / 379 |
| Strict | 332 | 42 / 64 | 21 / 379 | 20 / 379 |

Three eligible photos for a word may be incompatible and may not
support six different poses. The count is evidence of a selection
problem and limited coverage. It cannot estimate how many recognizable
drawings could be made.

[Material audit](../run/consensus/attribution.json), percent by word
over 379 original poses. The earlier regional weights are measured
before feathering. The new estimates use the low band. The table
also includes unweighted site counts.

| Fit | Target | Other category | Unknown | At least two votes | All three |
|---|---:|---:|---:|---:|---:|
| Previous | 52.32 | 15.47 | 10.84 | 53.24 | 24.70 |
| Bounded | 52.52 | 15.36 | 10.86 | 53.23 | 24.83 |
| Regrouped | 54.45 | 14.30 | 9.57 | 55.96 | 25.86 |

The rest of the weight is outside both category sets. Regrouping
gained 2.14 [0.16, 4.05] percentage points on target compared with
previous and 1.93 [−0.04, 3.82] compared with bounded. Neither drop
on other categories was conclusive. For the 256 original single
images the respective target fractions were 51.97%, 51.96%, 53.84%.
For 400 paired occurrences they were 53.86%, 53.77%, 53.91%.
Across single draws 114, 116 and 106 had at most half their measured
weight on target. Restricting to draws with three known annotations
gave 70/200, 70/200 and 67/207. None of these fractions is a
recognizability score.

## Checks on other photos and videos

These are previously examined, disjoint development panels. Rank
within each original term on each shard before examining the evaluation
masks. The base score here is generic appearance. Add the same
gesture increments as in training. Compare to shifting rival gestures
half an image. The table gives percent target precision over the top
quarter per word, rounded up, with missing categories scored zero.
Use all rows for the first column of scores. The links include the
other-object fraction, missing labels, matched subsets and individual
rankings. The intervals throughout this study are paired, pointwise
95% bootstrap intervals with 4,000 term or clip resamples at seed 734721.

| Shard | Mentions | All | Generic | Own | Shifted | Full | Joint test |
|---|---:|---:|---:|---:|---:|---:|---|
| [13](../run/consensus/recurrence-scores.json) | 2,652 | 37.09 | 42.87 | 44.37 | 45.13 | 44.44 | Failed |
| [16](../run/consensus/coherence-scores.json) | 2,744 | 38.22 | 40.18 | 41.41 | 42.92 | 44.62 | Failed |
| [14](../run/consensus/extent-scores.json) | 2,694 | 37.02 | 41.08 | 41.25 | 41.05 | 45.86 | Passed |

No sandwich mention was available on shard 16. A [follow-up](FOCUS.md)
tested selecting just the top three by how much of the whole narration
and pointer path concerned one region. On [13](../run/consensus/recurrence-focus.json),
[16](../run/consensus/coherence-focus.json) and [14](../run/consensus/extent-focus.json),
respectively, overlap reached 37.40%, 36.03% and 35.54%. The displaced
trajectory gave 39.27%, 37.67% and 36.80%. This control failed on all
three panels. Toaster had only one and two mentions on the first two
panels. No ranking from this follow-up entered generation.

For [128 forecasts](../run/consensus/video-inputs.json) in 32 OVIS
test clips, [average RGB error and signed gradient agreement](../run/consensus/video-results.json)
were 22.17 and .214 for the nearest input, 19.79 and .260 for a simple
mean, 22.05 and .215 for previous, 20.97 and .225 for bounded.
Against the mean the new error was 1.18 [0.76, 1.62] higher and
gradient agreement .035 [.023, .049] lower. This is a failure of
transfer to missing frames. It does not measure object names.

## All generated images

![First six full scenes without selection](../run/consensus/native.png)

| Model | 80 single subjects at each seed | 100 pair reversals | Native images |
|---|---|---|---|
| Previous | [1049](../run/distinctive/singles-0.png) · [2671](../run/distinctive/singles-1.png) · [3943](../run/distinctive/singles-2.png) · [5821](../run/distinctive/singles-3.png) | [1–25](../run/distinctive/pairs-0.png) · [26–50](../run/distinctive/pairs-1.png) · [51–75](../run/distinctive/pairs-2.png) · [76–100](../run/distinctive/pairs-3.png) | [520 PNGs](../run/distinctive/images.zip) |
| Bounded | [1049](../run/consensus/fixed/singles-0.png) · [2671](../run/consensus/fixed/singles-1.png) · [3943](../run/consensus/fixed/singles-2.png) · [5821](../run/consensus/fixed/singles-3.png) | [1–25](../run/consensus/fixed/pairs-0.png) · [26–50](../run/consensus/fixed/pairs-1.png) · [51–75](../run/consensus/fixed/pairs-2.png) · [76–100](../run/consensus/fixed/pairs-3.png) | [520 PNGs](../run/consensus/fixed/images.zip) |
| Regrouped | [1049](../run/consensus/singles-0.png) · [2671](../run/consensus/singles-1.png) · [3943](../run/consensus/singles-2.png) · [5821](../run/consensus/singles-3.png) | [1–25](../run/consensus/pairs-0.png) · [26–50](../run/consensus/pairs-1.png) · [51–75](../run/consensus/pairs-2.png) · [76–100](../run/consensus/pairs-3.png) | [520 PNGs](../run/consensus/images.zip) |

Compare the three versions at seed 1049 for [1–16](../run/consensus/subjects-0.png),
[17–32](../run/consensus/subjects-1.png), [33–48](../run/consensus/subjects-2.png),
[49–64](../run/consensus/subjects-3.png) and [all lessons](../run/consensus/subjects-4.png).

The bus, airplane and pizza sometimes read well. The mouse looks
like a laptop or a hand. A person occupies the skateboard and the
hat looks like a vehicle. Thin objects frequently disappear. The
same shape recurs across seeds, with limited scene variation.
Paired subjects float in a blurred setting and different objects
share inconsistent illumination, perspective and contact. These
failures remain obvious against [DreamLite2 Figure 1](https://arxiv.org/pdf/2612.12225#page=2)
and [Figure 3](https://arxiv.org/pdf/2612.12225#page=7). Of the eight
reference descriptions, three are complete and five are visible
fragments. The grammar rejected all 32 attempts for each of
[bounded](../run/consensus/fixed/reference-results.json) and
[regrouped](../run/consensus/reference-results.json). No substitute
prompt or human review was used.

All [100 reversals](../run/consensus/geometry.json) preserved the subject
programs apart from position. No pair was clipped. Severe overlaps
fell from three to two to zero. [Moving one bound region](../run/consensus/edits.png)
eight local units right and six up altered only the expected decoder
blocks in all 520 regrouped scenes. The nearest registered input
across 720 subject occurrences had mean absolute error of 27.73
for [bounded](../run/consensus/fixed/resemblance.json) and 27.87 for
[regrouped](../run/consensus/resemblance.json) with respective minima
10.06 and 9.56. These comparisons cannot exclude copied fragments.

## Reproduce from latent_programs

For offline generation, hand edits, color control and JSON replay see
[the studio guide](STUDIO.md). The small HTML demonstrations above
open locally. With the committed evidence run the following to
rebuild both full diagnostic pages and run the regression checks.

```bash
python3 -m consensus.inspect
python3 -m consensus.microscope
python3 -m unittest consensus.test_consensus consensus.test_weights
```

Open `cache/consensus/subjects.html` for 320 single draws across all
fits or `cache/consensus/weights.html` to explore 475 regrouped poses.
The second page reads actual values in the canonical grid. Click a
cell or use the arrows to examine the two motifs and each vote. Neither
diagnostic page is loaded by the generator.

The [original protocol](PROTOCOL.md) uses the prior caches from
[recurrence](../recurrence/README.md), [distinctive](../distinctive/README.md),
[the three panels](../contrastive/README.md) and [affinity](../affinity/README.md).
With these caches in a separate working copy, run modules with
`python3 -m consensus.NAME` in order. First run `evidence`, `fit`,
`video`. Then run `score`, `interpolate`, `render`, `edits`, `audit`,
`report`. Run `candidates`, `sites`, `inspect`, then `focus` and
`evaluate_focus`. For weight investigations run `filters`, `activation`,
`weights`, `signal`, `votes`, `intervene`, `microscope`. The optional
`check_browser`, `check_sites` and `check_weights` use Playwright and
local Chromium. Use one thread each for BLAS and OpenMP. The
[ledger](../run/consensus/ledger.json) records ordering and checks.
[SHA-256 manifest](../run/consensus/hashes.json)
