# Identifying people in a group and editing one of them

A useful test for the [sixth audit](../run/shared_vocab/context.json) is moving the person on the right in a group. The selected head should follow the torso. The neighbors should stay still. Each head and body needs its own evidence even when nearby people help locate it.

## Results on the local inventory

| Measure | [Previous](ALIGNMENT.md) | Current |
| --- | ---: | ---: |
| Photos with no visible name | 3,062 | 3,086 |
| Photos with a COCO object proposal | 919 | 885 |
| COCO object proposals | 1,142 | 1,240 |
| One-to-one box matches among 33,078 instances | 605 | 692 |
| Visible mask matches among 33,078 | 524 | 599 |
| Photos with at least one box match | 524 | 537 |
| Photos with every non-crowd box matched | 32 | 32 |
| Original 35 without a visible name | 3 | 0 |
| Box matches among their 240 instances | 27 | 29 |
| Mask matches among their 240 instances | 23 | 25 |
| Additional regions matched among 441 | 21 | 23 |

The [audit](COVERAGE.md) matches within category at intersection over union of at least 0.50, separately for boxes and masks. The integer latent retains 692 box and 596 mask hits after rounding. The 548 proposals without a box match include localization errors and false labels. All 331 crowds remain open. Twenty-three have some overlap with automatic detections and only one reaches half coverage. The earlier false person in 96737 persists. Supplying the evaluation outlines separately gives 31,222 visible mask hits. These are excluded from automatic results.

Ten previously blank photos gained names. Eight have a matching box and mask. Removing dubious heads left 34 other frames blank. On the original 35, only 25 have even one matching box, and only three have every non-crowd box matched. None has a full audit of every visible part, object and background. The sky audit is unchanged at 234 matches among 250 marked regions in a selected sample. Treat all results as development measurements. The five inventory splits have all been examined.

## Where the person search failed

Clock faces, lamps and wheels can fit a head outline. [The new check](group_shape.py) scores the same image location upright and in three quarter turns with the existing [directional weights](profile_shape.py). It checks the upright fit at 0.83, 1 and 1.2 times the width. A weak peak that fits a competing rotation better needs supporting body evidence. A second check measures whether contrast follows a closed rim through the expected neck opening. It combines this with relative brightness comparisons and the competing poses. Rejected roots take their own descendants with them. The encoder reindexes all surviving links.

A strong upright head invites a second search at up to 14 scales. Candidates need shoulder and flank evidence, agreement across scales, compatible relative position and size and an upright advantage above 0.30. New heads cannot trigger another search. When there is no starting head, the five strongest profile peaks can instead support distinct pairs. Both must beat alternative rotations by more than 0.45, one by at least 0.80. At least one needs leg support or a plausible lower frame cut. The five-peak limit applies only to this fallback. Thresholds and relations are programmed. The encoder reuses previous fitted edge and contrast statistics. No image identifier, reference or review enters this decision.

| Change tested | Photos changed | Added people | Removed people | Boxes gained / lost | Masks gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verify existing heads and search around strong ones | 156 | 140 | 57 | 75 / 1 | 63 / 0 |
| Pair search without a starting head | 5 | 9 | 0 | 7 / 0 | 6 / 0 |

In 18466 the rule finds the two people beside the central figure. In 90570 it removes a head on a lamp. The former torso overlapped a person well enough for a box hit, which was lost. A giraffe's horns in 101292 support two false people. The distance test cannot rescue a shared mistake in local shape. Overall, 581 boxes and 498 masks match among 9,181 people.

### Independent center checks

Agents estimated head centers and widths from shuffled full frames with ruler ticks and no predictions. The first sample covered 156 changed photos and 24 controls. The second covered the other five changes and 13 controls. They share no photos. These estimates are noisy for small and partly hidden heads. [Matching](audit_profiles.py) allows center error up to 35% of the marked width and a width ratio of 0.60 to 1.50 with one-to-one assignment.

| Sample | Estimates | Earlier hits / predictions | Current hits / predictions | Photos with multiple hits, earlier → current |
| --- | ---: | ---: | ---: | ---: |
| 180 photos | 542 | 147 / 227 | 244 / 310 | 28 → 77 |
| 18 photos | 47 | 2 / 3 | 8 / 12 | 0 → 3 |

Of 57 removals, 42 lost to a competing direction and 15 failed the closed rim check. One removed center matched a mark. The skateboarder in 24242 is real. His upright score of 3.39 lost to a rotation scoring 4.00. This regression is separate from the lost box in 90570. On two earlier samples the center hits increased from 195 to 218 of 424 and from 137 to 164 of 325. These samples overlap and should be read separately.

[Replaying the earlier 325 estimates](probe_profiles.py) with the body fitter recovers 60 mask matches among 161 missed centers. Of those 161, 83 have no nearby peak, 71 fail scoring, six fail body or scale agreement and one fails later competition or assignment. Head search and body fitting both limit recall. This replay is diagnostic only.

## Three previously empty scenes and a separate bottle test

* In 11398, supplying a center alone still failed the ear test. The [resting cat rule](resting_shape.py) looks for a widening pale stripe down the forehead, bilateral socket contrast and ear edges. The visible body mask reaches 0.57 IoU but includes bedding. The head matches a supplemental region. The paws and tail are missing.
* In 29643, corrected ears left the face test unresolved. A second path uses lid strokes, forehead stripes, bridge, chin and ears. The mask reaches 0.75. The head carries two eyelids and both ears. The review requires a different parent role for the eyelids, so those matches remain open. The book is missing. In 80234 only the head and its parts were identified.
* In 63648, [two projected faces](parcel_shape.py) share an edge and a narrow strip has repeated markings. The parcel matches a supplemental region at 0.56. The flap and shipping label fail localization. The child and piano remain missing. Flattening the marks removes the proposal. The rule also fails at 70% size and a 12-degree tilt. This single success provides very weak evidence of transfer.
* [Bottle geometry](bottle_shape.py) requires a narrow neck widening into sides, a light band and support at the base. Four proposals across 1,027 instances match both boxes and masks. They describe a narrow upright bottle shape.

All three rule families ran on 4,932 original frames and three perturbed versions of each frame. Reflection retained the positive frames. Mild blur retained the parcel and cat heads but lost two bottles and added a utensil. Raising brightness 10% added two false cat heads. These checks test sensitivity on the same photographs. The cat and parcel rules need more independent positives.

## Latent control

This example bypasses the encoder. Both people use the same roles. After expansion, only the last two pieces should shift by (−20, 8). Removing the second head's parent should leave that head stationary. The decoder still draws simple filled shapes.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "person", "form": "fabric", "outline": [36,96,104,96,112,206,28,206]},
    {"role": "person_head", "form": "skin", "parent": 0,
     "outline": [50,52,90,52,90,96,50,96]},
    {"role": "person", "form": "fabric", "outline": [156,80,224,80,232,190,148,190]},
    {"role": "person_head", "form": "skin", "parent": 2,
     "outline": [170,36,210,36,210,80,170,80]},
]}}
moved = lib.edit(z, "right person", move=[-20,8])
before, after = lib.expand(z), lib.expand(moved)
```

Five automatic edits checked the displacement of every part. In 18466 the person on the right moves with their head. In 11291 the bottle moves with its neck and label. In 11398 and 29643 the cat head moves with its ears and any eyelids. In 63648 the parcel carries its upper flap and marked strip. Other transforms stay fixed.

## Reproduction

Run the [inventory protocol](COVERAGE.md#reproduce-the-audit) with the original local caches. Keep the previous directory to compare detections. This run reused unchanged rule outputs and recomputed all changed families on every original frame. A fresh three-mode replay matched on 100 photos. The full observer ran on 47 photos. Of 15 saved examples, 14 agree exactly with the benchmark. In 90570 the observer retains one unnamed horizontal boundary. JavaScript compiled 5,068 automatic bindings and 33,850 evaluation bindings separately.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.compare_audits "$previous" "$out" "$out/comparison.json"
python3 -B -m shared_vocab.audit_profiles "$out"
python3 -B -m shared_vocab.audit_profiles "$out" --angle
python3 -B -m shared_vocab.audit_profiles "$out" --group
python3 -B -m shared_vocab.audit_profiles "$out" --pair
python3 -B -m shared_vocab.probe_profiles "$out" cache/coverage/all.json
python3 -B -m shared_vocab.audit_sky "$out"
python3 -B -m shared_vocab.probe_feline "$out"
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```
