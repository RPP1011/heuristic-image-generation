# Do independent photographs tell us what is missing?

**The correct word helped rank missing locations on all three photo
sets. Forced growth hurt the outlines.** This resolves two different
questions about the [previous generators](../contrastive/README.md).
Their existing estimates collectively miss 31–32% of the object area.
Useful visual evidence survives there, even outside every prior outline.
The model still lacks a reliable rule for deciding which cells to add.

[Inspect every forecast](#reproduce) in the offline viewer. The first
observation in the alphabetic list illustrates the failure. Three
different appearance methods put many new cells around the same
upper edge. All three reduce overlap in this example.

![One original estimate with six alternative additions](../run/reach/example.png)

## Test

The [protocol](PROTOCOL.md) predates the new forecasts. It uses the same
training observations and three disjoint COCO 2017 train and Localized
Narratives development sets as the [boundary study](../contrastive/README.md).
The earlier study motivated this experiment. There is no new blinded
test here. Evaluation masks enter after the new evidence and actual
additions have been committed.

* [Encode](propose.py) the RGB photo into 21-dimensional descriptors
  on a 32 × 32 grid. Use local Lab color, differences from mean color,
  two scales of oriented gradients and edge energy, and a constant
  component. Normalize to unit length and quantize to signed bytes.
* Use the earlier inferred foreground and a distant part of the same
  photo as background. Take 16 points at equal intervals of row-major
  occupied area in each. Repeated points are allowed for tiny regions.
  Two source regions vanished at this resolution, leaving 3,050
  observations. Keep the [omissions and reference indices](../run/reach/references.json).
  No new shared weights were fitted.
* For each term use the first eight eligible photographs in a fixed
  hash order, or fewer if the term or its exchange has fewer. Seventy
  terms have eight, two have seven, six have five, and two have four.
  The 16 lessons each draw from their own eight photos. Every exchange
  uses an original term. Photos in each evaluation set are absent from
  the reference bank.
* For each query location and reference photo, subtract the best
  background dot product from the best foreground dot product. Average
  across photos. Compare to a different word, local evidence from
  the current photo, and the negative distance to the previous mask.
  Also combine local and cross-photo evidence with equal weights.
  Every score is stored or exactly reconstructible in signed 16-bit
  units. The controls share all six budgets and the same initial mask.
* [Score](score.py) outside the union of the extended earlier candidates
  for that shard. Compare a target cell with a non-target cell only
  when the distances to the old boundary round down to the same integer.
  Average over pairs within each query with ties worth half. Average
  queries within photos, then average photos. Intervals are paired 95%
  estimates from 4,000 bootstrap samples of photos at seed 734721.
  A non-target may belong to another object. A target mask can contain
  multiple instances of the same category.

## How well does the raw evidence transfer?

| Outcome | [Shard 13](../run/reach/recurrence-scores.json) | [Shard 16](../run/reach/coherence-scores.json) | [Shard 14](../run/reach/extent-scores.json) |
|---|---:|---:|---:|
| All mentions | 3,432 | 3,601 | 3,535 |
| No exact evaluation match | 1,196 | 1,241 | 1,250 |
| Matches with no remaining target cells | 477 | 515 | 478 |
| Matches with no remaining non-target cells | 1 | 0 | 0 |
| Eligible queries | 1,758 | 1,845 | 1,807 |
| Eligible photos | 1,394 | 1,452 | 1,406 |
| Distance alone | 57.00% | 57.01% | 57.12% |
| Local | 64.25% | 65.01% | 63.84% |
| Other word | 54.42% | 53.72% | 53.77% |
| Same word | 63.31% | 63.77% | 62.85% |
| Local + other word | 63.56% | 63.64% | 62.39% |
| Local + same word | **66.84%** | **67.24%** | **66.18%** |
| Same word advantage over other word, pp | +8.90 [7.34, 10.43] | +10.05 [8.49, 11.58] | +9.09 [7.47, 10.70] |
| Combined advantage over local, pp | +2.60 [2.07, 3.13] | +2.23 [1.75, 2.72] | +2.34 [1.78, 2.91] |
| Combined advantage over local + other, pp | +3.29 [2.51, 4.02] | +3.60 [2.83, 4.37] | +3.78 [2.95, 4.64] |

The one-cell bands leave subcell differences in Euclidean distance.
Distance alone still ranks above chance. Removing the band restriction
raises its results to 79.13%, 79.14% and 77.86%, ahead of the combined
scores of 77.91%, 78.85% and 76.91%. The combination met the specified
comparisons under the distance restriction. This is evidence of
appearance associated with the word. Context, texture and co-occurrence
can also support this association. The task supplies the term and
cannot establish open naming, semantic part identity or persistence.

## What if we actually change the outline?

From the original mask, add up to 20% of its size rounded up, with
one cell for an empty mask. Use every location outside the old mask,
independently of the evaluator's union of controls. Break ties by
row-major order. Compare intersection over union on **all 6,881 matched
mentions**, including the cases with no missing target area.

| Overlap or change | Shard 13 | Shard 16 | Shard 14 |
|---|---:|---:|---:|
| Previous | **35.34%** | **36.11%** | **34.19%** |
| Nearest boundary | 33.71% | 34.31% | 32.73% |
| Local | 33.30% | 33.81% | 32.17% |
| Other word | 31.94% | 32.46% | 30.87% |
| Same word | 32.46% | 33.15% | 31.62% |
| Local + other word | 33.18% | 33.63% | 32.04% |
| Local + same word | 33.40% | 33.99% | 32.37% |
| Combined minus previous, pp | −1.94 [−2.18, −1.71] | −2.12 [−2.35, −1.88] | −1.82 [−2.06, −1.59] |

For the combined rule, 20.94%, 20.80% and 21.22% of added cells were on
the target on average. The shares on other annotated categories outside
the target were 22.41%, 22.48% and 23.07%. Recall increased by 3.54 to
3.67 points while precision fell by 4.75 to 5.10 points. Even on large
objects, for which expansion helped on average, adding nearby cells
worked better than the combined rule. The study failed the expansion
criterion. No generator was refitted with these additions.

This suggests a more specific test for generation. Start with the RGB
surface shared by a subject and its immediate surroundings. Ask if
independent appearances can predict **which side of a local edge belongs
to the object** and when both sides are part of the same material.
Permit both contraction and growth. Keep a no-change option and compare
against signed distance and local color before carrying this into
the editable geometry. Requiring added area on every example wastes
precision when the object is already inside the estimate.

## Reproduce

Use Python 3.12 from `latent_programs/`. The tests and viewer run from
the committed [forecasts and measurements](../run/reach) alone.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m unittest reach.test_reach
python3 -m reach.explore
python3 -m reach.check_browser cache/reach/inspector.html
```

Open `cache/reach/inspector.html` offline. Use the word and observation
selectors to compare the same six forecasts. Enable **Show evaluation
overlap** to reveal the post hoc comparison where available. The final
browser check needs Playwright and Chromium at `/usr/bin/chromium`.
The viewer embeds no RGB photos or reference masks.

To regenerate the evidence in a separate copy, first prepare the caches
from the [boundary study](../contrastive/README.md#reproduce-from-latent_programs).
Keep the training photos, previously inferred supports and the three
preview sets. Run the two steps separately. The score step alone reads
the original COCO annotation archive.

```bash
python3 -m reach.propose
python3 -m reach.score
```

See the [record of the run](../run/reach/ledger.json) and
[checksums](../run/reach/hashes.json). Additional Runpod cost was $0.
The [latest full generated scenes](../run/contrastive/scale/native.png)
remain below the [visual minimum for human annotation](../quality/PROTOCOL.md).
