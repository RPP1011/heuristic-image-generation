# Recurring configurations around context word 104

Only proposal geometry and frozen word assignments entered this analysis. The anchor was supplied from round five. Its prior naming makes this an anchor-conditioned experiment. No masks, photographs, names or supervision entered the search. Modes and third-word probes were fitted on train before evaluating the other splits.

## Result

The strongest train mode repeated word 104 to the right, at a center separation near 4.76 geometric mean window widths, with approximately equal sides. It beat randomized directions in the remaining splits. **It failed the controls that keep the actual proposal geometry.** That distinction matters when many candidate locations already follow similar directions.

| Split | Photos with 104 | Mode 1 hits | Rotation mean | Partner shuffle mean | Joint shuffle mean |
|---|---:|---:|---:|---:|---:|
| Train | 635 | 105 | 48.75 | 125.63 | 149.45 |
| Name | 144 | 30 | 12.25 | 40.81 | 45.19 |
| Cars | 93 | 16 | 7.75 | 22.37 | 24.11 |
| Bikes | 96 | 13 | 6.50 | 16.82 | 18.71 |

No mode or optional third-word probe showed convincing excess recurrence under the partner shuffle in the nontraining splits. These counts describe proposal matches. They do not measure object identity or detection precision. Multiple proposals can represent the same structure, and the nulls need not preserve that dependence. A low hit count relative to the null could reflect local clustering of assignments.

## Search

Take every 104 occurrence as an anchor. Form all same-photo ordered pairs of nonoverlapping square proposals. A candidate specifies a partner dictionary and word plus three integer coordinates from `modes.json`.

- Angle centers are multiples of 22.5 degrees clockwise from the positive x axis in image coordinates.
- Radius centers are 2 raised to 0.75 times the index, in units of the geometric mean of the two side lengths.
- Ratio centers are 2 raised to 0.75 times the index for partner side divided by anchor side.

Each bin spans minus one to plus one index unit, including the lower boundary only. Count each supporting photo once. For each word, radius and ratio, compute the mean count across 16 directions. Rank by excess photos over that mean divided by the square root of the mean plus six. Require at least 20 photos and merit above two. From 6,581 candidates greedily retain six, suppressing near-duplicates within one bin on all axes, overlap above 65% of the smaller photo support, or partner aliases matching an earlier word on over half of candidate edges. Skip a direction already represented twice within one angular step. This diversity filter followed exploratory inspection of train counts only.

Within each mode, score by mean of anchor and partner confidence minus 0.1 times the mean squared deviation from the bin center in index units. Keep the best pair per photo. On those train pairs, find the most frequent additional word in a nonoverlapping third window at a common relative cell, counting each photo once. Its first two coordinates measure displacement from the midpoint along and perpendicular to the pair in half-separation units, rounded to nearest. Its third coordinate is the rounded log2 side relative to geometric mean size. Third words are diagnostic and do not change pair selection.

## Controls

- Rotate all eligible pair directions in a photograph together by a uniform multiple of 22.5 degrees. Average over all rotations independently per photo.
- Fix anchors and shuffle partner words among proposals within each photo and side-length octave. Compute the exact probability of any match by sampling without replacement in each stratum. For third words exclude both selected endpoints and condition on the selected pairs. For both exact controls, convolve per-photo Bernoulli distributions to obtain the one-sided tail.
- As a follow-up to the repeated-word ambiguity, move both roles together in 4,096 random assignments within each photo and octave. This preserves the number of distinct 104 tokens and actual candidate boxes. See `self_check.json`.

The tails in `diagnostic.json` are unadjusted descriptive checks. Train tails are affected by model selection. Name was used in prior anchor naming. The rotation null does not control generic scene direction or proposal placement.

## Replay

From `part_discovery` run

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
python round6/relations/run.py fit evaluate
python round6/relations/self_check.py
python round6/relations/tests.py
```

Omit `fit` to use frozen modes. `pairs.npz` stores zero-based source indices in split order, shaped 6 × 40 × 2 for each split. Each row lists anchor then partner, strongest first, with −1 padding. `pair_scores.npz` has aligned confidence scores and negative infinity padding.
