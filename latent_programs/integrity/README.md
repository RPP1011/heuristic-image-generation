# Does the selected outline follow a visible boundary?

[Compare the three generators](../run/integrity/try.html) · [First six scenes](../run/integrity/native.png) · [All 16 additions](../run/integrity/lessons.png) · [Protocol](PROTOCOL.md) · [Checks](../run/integrity/ledger.json)

The [direct pose intervention](../bisect_pose/README.md) showed that
a source can supply characteristic material and cut off important
parts. Here we tried to choose a more complete outline automatically.
The previous [competing word method](../claims/README.md) stays in
place. The new rule did not reliably improve overlap.

## What changed in the encoder

The [rule](contour.py) measures agreement with pointer spread, area,
compactness, concentration in a single component and contact with
the frame. It also compares Lab color change across the contour with
change along the same normal on either side at two distances. The
response is 65% mean and 35% lower quartile, so weak stretches
lower the score even when a few edges are sharp.

The aligned score adds the geometry adjustment and eight times this
response to the previous score. The control rolls RGB by half the
frame in both dimensions. It keeps the outline, coordinates, score
formula and subsequent registration unchanged. An additional ranking
uses only geometry on top of the previous score. The measurements and
the multipliers are programmed. The source IDs, alignment, fitted
pose, material and bindings depend on the observations. These
estimates use RGB, narration, gestures and existing shared weights.
Only the assessment stage can read COCO category masks.

## Results on development photos

We used the [previous ranking inputs](../claims/README.md) and the
same proposals after competing words had removed cells. Of 10,568
queries, 8,090 concern the 64 original words. Each row below shows
mean intersection over union after taking the highest quarter per
word, rounding up. Words have equal weight. An unavailable target
counts as zero. The language column includes the previous isolation
and salience terms.

| Panel | Queries | Selected | Previous | Geometry | Shifted | Aligned |
|---|---:|---:|---:|---:|---:|---:|
| [Recurrence](../run/integrity/recurrence-scores.json) | 2,652 | 686 | 33.84% | 35.11% | 35.69% | 36.04% |
| [Coherence](../run/integrity/coherence-scores.json) | 2,744 | 713 | 35.00% | 33.79% | 33.76% | 35.68% |
| [Extent](../run/integrity/extent-scores.json) | 2,694 | 698 | 34.69% | 33.85% | 34.12% | 34.66% |

The paired 95% intervals for aligned minus shifted were −0.87 to
1.48, 0.15 to 3.79 and −1.01 to 2.06 percentage points respectively.
We used 4,000 word resamples with seed 734721. Coherence had 63
eligible words. The other panels had 64. The files also show all
decisions and results after excluding missing annotations. No panel
passed against every control when missing targets were included.

## What reached the renderer

Across 379 original poses, alignment changed the leading source
at 68.2% of indices averaged by word. All leaders within each word
were distinct. Only 19.8% of the leaders were absent from that
word's earlier set. Before registration, [leader overlap](../run/integrity/leaders.json)
rose from 42.72% to 44.19% (change −0.32 to 3.33 points at 95%).
Recall rose from 60.80% to 64.71%. Precision went from 58.87%
to 58.72%. The strict coverage criterion rose from 20.60% to 23.98%.

| Quantity after registration | Previous | Shifted | Aligned |
|---|---:|---:|---:|
| Coarse weight on target | 57.43% | 56.65% | 57.54% |
| Weight on other category | 11.95% | 12.76% | 11.94% |
| Weight with missing target annotation | 10.45% | 10.17% | 10.99% |
| Sites with all three inputs on target | 30.03% | 30.17% | 28.94% |
| Original single draws with one rival heavier than the target | 34/256 | 39/256 | 36/256 |

The [weight trace](../run/integrity/audit.json) puts the change in
coarse target weight vs previous at +0.11 points (−1.90 to 2.14).
See also the [rival counts](../run/integrity/rivals.json) and
[retention hashes](../run/integrity/retention.json). All 16 lessons
used eight observations each. Adding their 96 poses left all three
original banks unchanged.

## Images and failure cases

| Setting | All singles by seed | All pairs by block | Archive |
|---|---|---|---|
| Shifted | [1](../run/integrity/shift/singles-0.png) [2](../run/integrity/shift/singles-1.png) [3](../run/integrity/shift/singles-2.png) [4](../run/integrity/shift/singles-3.png) | [1](../run/integrity/shift/pairs-0.png) [2](../run/integrity/shift/pairs-1.png) [3](../run/integrity/shift/pairs-2.png) [4](../run/integrity/shift/pairs-3.png) | [520](../run/integrity/shift/images.zip) |
| Aligned | [1](../run/integrity/singles-0.png) [2](../run/integrity/singles-1.png) [3](../run/integrity/singles-2.png) [4](../run/integrity/singles-3.png) | [1](../run/integrity/pairs-0.png) [2](../run/integrity/pairs-1.png) [3](../run/integrity/pairs-2.png) [4](../run/integrity/pairs-3.png) | [520](../run/integrity/images.zip) |

The [bus loses its front](../run/integrity/native.png) and the
mouse can turn into a laptop. Many similar-looking poses recur
across seeds. Foreground pieces float over blurry settings. Lighting,
limbs and material boundaries fail across both sheets. All 32
[aligned](../run/integrity/reference-results.json) and 32
[shifted](../run/integrity/shift/reference-results.json) reference
attempts were unsupported. Both fail the [visual minimum](../quality/PROTOCOL.md).
Human review remains deferred.

All 100 [reversals](../run/integrity/geometry.json) preserved subject
parameters except position. Four shifted pairs had severe overlap,
zero aligned. The 520 [aligned edits](../run/integrity/edits.json)
all changed the intended footprint without affecting outside pixels.
The [closest registered source](../run/integrity/resemblance.json)
had mean absolute channel error 11.86 in the closest case. For the
[shifted version](../run/integrity/shift/resemblance.json) it was 13.16.
The inputs can remain visibly similar. These distances cannot rule
out copying.

## Reproduction

Use the earlier [claims caches](../claims/README.md#review-and-reproduction)
for estimates and assessment. Work from latent_programs. The tests
use stored results only. They include a directly written two-region
program and interventions on individual subjects. For isolated use
see the [joint generator guide](../patchvote/STUDIO.md).
[File digests](../run/integrity/hashes.json) cover the retained outputs.

```bash
python3 -m integrity.contour
python3 -m integrity.fit
python3 -m integrity.score
python3 -m integrity.render
python3 -m integrity.audit
python3 -m integrity.edits
python3 -m integrity.report
python3 -m integrity.check_browser
python3 -m unittest integrity.test_integrity
```
