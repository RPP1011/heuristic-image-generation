# Which parts of a subject can we recover by changing its boundary?

The model can learn the color and edges of a screen when a speaker
points to a mouse on the desk. What changes if we exclude references
mentioning a competing word? In a second experiment, can we restrict
refinement to small objects using only the path of the pointer?

**Both rules failed their tests.** Exclusion increased the share of
material measured on the named category by 0.94 percentage points.
It also lost object coverage on both development sets. Gesture size
caught fewer than one in four small objects on a third set. Neither
made the resulting scenes comparable to DreamLite2. Human review
remains deferred.

[Open the four-prompt example](../run/contrastive/scale/try.html)
by downloading the HTML and opening it locally. In **Boundary rule**,
switch between Previous, Exclusion and Gesture area. The silhouettes
show what changes before any manual edits. Each row below lists the
observation ID, competing term, number of references and estimated
gesture area. An asterisk marks an observation that triggered the area
rule. Select a subject, change A, B and C and apply the shape. Save the
state before switching cases. [Generate your own scenes](scale/STUDIO.md)
or [compare the all-photo rule](../run/contrastive/try.html).

![First six frozen prompts with three different boundaries](../run/contrastive/native.png)

## What the generator sees

Use [the same observation split](../run/discovery/challenge.json),
[spoken evidence](../distinctive/README.md) and [shared renderer](../discovery/geometry.py).
The generator takes a prompt and a seed. The prompt grammar accepts
one of 80 terms or a pair and one spatial relation. The same inferred
background, placement algorithm, color model, mesh construction and pose draw
are used for each comparison. A changed outline can affect registration,
material, region membership, the size of the subject and the final
spacing. No renderer sees the annotations. There is no new shared
training, noun-specific drawing rule, reference retrieval at inference
or search over candidate images.

1. [Index speech and RGB](observe.py) in 6,060 photos. Start with
   the original 64 words and add contextual words of three or more
   letters that occur in 24 to 1,450 photos after a stop list. This
   gives 478 candidates and 57,819 observations. Store signed
   32-bit statistics at increments of 1/16,384. [The index](../run/contrastive/index.json)
   records exact token and event membership, order and file hashes.
   The 16 lesson terms are absent from the original vocabulary. Each
   receives its own eight narrated and pointed photos. These contribute
   only to the new term. The earlier programs remain unchanged.
2. [Choose a competing term](reference.py) using co-occurrence in
   other photos, the timing, pointing separation and cue strength.
   Require at least three references for contextual terms and exclude
   the current photo from every pool. Compare the target and competing
   term using local color and oriented edges. The all-photo variant uses
   all remaining references. Exclusion removes photos where the other
   word occurs if two observations can remain, independently for each
   direction. A deterministic random control removes the same number.
   A missing word does not establish that an object was absent.
3. [Refine each extent](support.py) using the earlier estimate, local
   RGB and the relative locations of the two gestures. This is the
   spatial control. Add the difference between the two terms' visual
   responses for the three appearance variants. Use the same graph cut,
   anchoring and connected-component rules. Freeze all fields before
   [joining evaluation masks](score.py).
4. [Fit poses](fit.py) from the same three distinct observations in
   the previous order and orientations. The actual pose estimator uses
   full preview extents. The separate localization comparison begins
   with archived 32 × 32 fields. A term is represented by quantized
   shape and appearance, region bindings and optional displacement
   fields. All three sources contribute positive material weight.
   A learned region can include multiple objects or a piece of the
   background. Region numbers do not imply physical identity.

## Object coverage

The [first protocol](PROTOCOL.md) uses COCO 2017 train RGB and Localized
Narratives on two disjoint [development shards](../shards.txt).
The [second protocol](scale/PROTOCOL.md) adds shard 14, used in an
[earlier size experiment](../extent/README.md). None shares photos
with the observation bank. All are development evidence. Exact name
matches use the union of eligible noncrowd instances on a 32 × 32 grid.
They cannot distinguish two instances with the same name. No aliases
are added to rescue unmatched queries.

| Shard | Spoken queries | Photos | Matched queries | Matched photos | Unmatched |
|---|---:|---:|---:|---:|---:|
| 13 | 3,432 | 2,048 | 2,236 | 1,655 | 1,196 |
| 16 | 3,601 | 2,083 | 2,360 | 1,716 | 1,241 |
| 14 | 3,535 | 2,066 | 2,285 | 1,675 | 1,250 |

Overlap below is intersection over union in percent, averaged within
photos then across photos. Brackets give paired 95% intervals from
4,000 photo resamples with seed 734721. The source measurements later
in this report resample words. Intervals are pointwise.

| Boundary | [Shard 13](../run/contrastive/recurrence-scores.json) | [Shard 16](../run/contrastive/coherence-scores.json) |
|---|---:|---:|
| Previous | 35.34 | 36.11 |
| Spatial | 35.24 | 35.74 |
| All photos | 34.82 | 35.50 |
| Random removal | 34.88 | 35.51 |
| Exclusion | 34.89 | 35.42 |
| Exclusion minus previous, pp | −0.45 [−0.70, −0.20] | −0.68 [−0.97, −0.40] |
| Change in precision, pp | +0.71 [+0.39, +1.03] | +0.51 [+0.20, +0.81] |
| Change in recall, pp | −1.92 [−2.31, −1.53] | −1.76 [−2.12, −1.39] |
| Change in wrong-category wins, pp | −0.75 [−1.41, −0.10] | −0.81 [−1.54, −0.06] |

The other category wins when its best overlap is strictly higher than
the target's. Precision increased and fewer rivals won, but the model
discarded too much of the target. The [source pools](../run/contrastive/sources-pools.json)
change for 2,995 of 3,052 observations, including 120 of 128 lesson
examples. There was no competing term for 21 observations. The rival
can be a word such as “which”. Co-occurrence is a poor semantic test.

On 2,207 and 2,337 eligible matches, exclusion gained 0.07 and lost
0.08 points of overlap versus all photos. Neither gain over matched
random removal was established. Just 187 and 202 eligible comparisons
had both named masks with exclusive cells. The probability that a
target cell outranked a rival cell fell from 70.94% to 69.90% and
73.22% to 70.83%. Ties count half. These restricted comparisons cannot
establish that other objects have been separated.

### Can pointing tell us when to refine?

The spatial rule improved overlap on small targets on both sets and
hurt larger ones. The actual size was available only to the evaluator.
[Estimate the uncut gesture ellipse](scale/propose.py) instead. Refine
only when its area is below 1/16 of the photograph. Compare with
using the old predicted area and refining a matched number of randomly
ordered observations. The earlier spatial predictions reproduced
bit for bit in both sets.

| Overlap in percent | [Shard 13](../run/contrastive/scale/recurrence-scores.json) | [Shard 16](../run/contrastive/scale/coherence-scores.json) | [Shard 14 replication](../run/contrastive/scale/extent-scores.json) |
|---|---:|---:|---:|
| Previous | 35.34 | 36.11 | 34.19 |
| Always refine | 35.24 | 35.74 | 33.97 |
| Old predicted area | 35.51 | 36.15 | 34.31 |
| Matched permutation | 35.26 | 36.07 | 34.14 |
| Gesture area | 35.39 | 36.06 | 34.12 |
| Gesture minus previous, pp | +0.05 [−0.07, +0.17] | −0.05 [−0.16, +0.06] | −0.07 [−0.19, +0.04] |
| Gesture minus old area, pp | −0.12 [−0.22, −0.03] | −0.09 [−0.19, −0.01] | −0.20 [−0.32, −0.09] |

The rule activated on 648, 712 and 693 queries. Three, one and five
output masks were empty, respectively. On shard 14, only 240 of 1,003
small objects were flagged, with 130 additional flags on larger objects.
The earlier outline's area was a better guide on all three sets. The old
area method is a control here. No generator was chosen by these scores.

## How much could a better choice recover?

After the two failures, [compute two upper bounds](limits.py).
These are retrospective diagnostics with access to the correct answer.
No label-dependent choice is used in any generator or gallery.

* **Whole outline** takes the highest overlap in each set of stored
  predictions for a given query.
* **Per cell** lets the answer key pick any prediction independently at
  each location. The largest possible intersection is the part of the
  object covered by at least one proposal. The smallest possible extra
  area is the part outside the object covered by every proposal. Both
  are attainable at once. Divide the first by the object area plus
  the extra area. The test suite checks this calculation against every
  possible cell selection for pairs of 2 × 2 masks.

The [results](../run/contrastive/limits.json) include the two spatial
options alone, the five speech variants where available and the enlarged
sets below. The latter add previous work on [structure](../recurrence/README.md),
[ownership](../coherence/README.md) or [size](../extent/README.md),
including deliberately weak controls. There are eight, eight and ten
columns per shard, respectively. Some rules give identical predictions
on a particular query. The bounds apply to these specific masks on these
photos. The three enlarged sets differ across shards.

| Shard | Previous overlap | Best whole outline | Best per cell | Object area entirely out of reach |
|---|---:|---:|---:|---:|
| 13 | 35.34% | 39.03% | 41.86% [40.60, 43.18] | 31.67% [30.29, 33.13] |
| 16 | 36.11% | 38.69% | 40.61% [39.37, 41.82] | 31.03% [29.57, 32.43] |
| 14 | 34.19% | 37.97% | 40.58% [39.33, 41.81] | 32.11% [30.67, 33.48] |

For objects occupying at least a quarter of the frame, **47–50% of
the object area was absent from every estimate**. For objects occupying
less than 1/16, every candidate had overlap below 10% in roughly 32% of
cases. The unit here is a narrated term and the evaluation mask can
contain several instances. A gesture may refer to just one. The archive
reports all 6,881 matches and the per-word counts. These bounds concern
localization, with no direct interpretation as a naming rate.

## What reached the renderer?

The [original evidence](../run/contrastive/attribution.json) traces
each inside location of all 379 original poses to the three training
observations and their actual material weights. [Gesture evidence](../run/contrastive/scale/attribution.json)
uses the same pose and draw indices. The reported mean first averages
over poses of a word and then over 64 words. Samples outside all eligible
masks and observations with unavailable labels are retained. These
measurements are about where the model looked in the original photos.
The 96 new poses have no such label claim.

| Rule | Named material | Other material | Outline change from previous | Changed images out of 520 |
|---|---:|---:|---:|---:|
| Previous | 52.32% | 15.47% | — | — |
| All photos | 53.02% | 15.12% | 14.68% | 520 |
| Exclusion | 53.25% | 15.18% | 14.53% | 520 |
| Gesture area | 52.43% | 15.42% | 1.30% | 77 |

Exclusion gained 0.94 [0.52, 1.35] points of named material versus
previous and 0.24 [0.04, 0.46] versus all photos. The paired changes
for other objects were −0.29 [−0.63, +0.10] and +0.05 [−0.08, +0.17].
Gesture area lost 0.83 [0.42, 1.22] points of named material versus
exclusion. Neither met the joint criterion. Across 475 poses, the
aligned fine-scale agreement stayed near zero for every method. The
three aligned detail correlations for Previous were 0.009, 0.039 and
0.106. For Exclusion these were 0.009, 0.035 and 0.098.

Outline change measures one minus overlap between the two generated
pose silhouettes, averaged by word across 720 subject appearances.
The area rule selected 456 of the 3,052 input observations. Only 39
original poses and 29 new ones used a selected observation. The 77
different PNGs include 23 original images, 16 lesson images and 38
pairs. The other 443 matched the previous PNG hashes exactly.

## Full scenes and failure cases

Each new generator made the same 256 original, 64 lesson and 200 pair
images. The links show the complete unselected 256 × 256 outputs.
Each folder also contains four single-subject sheets and four reversal
sheets in the same frozen order, plus pixel statistics and manifests.

| Fit | All images | Contact sheets and records | Reference attempts | Source resemblance |
|---|---|---|---|---|
| Previous | [520 PNGs](../run/distinctive/images.zip) | [Folder](../run/distinctive) | [32](../run/distinctive/reference-results.json) | [720 subjects](../run/distinctive/resemblance.json) |
| All photos | [520 PNGs](../run/contrastive/all/images.zip) | [Folder](../run/contrastive/all) | [32](../run/contrastive/all/reference-results.json) | [720 subjects](../run/contrastive/all/resemblance.json) |
| Exclusion | [520 PNGs](../run/contrastive/images.zip) | [Folder](../run/contrastive) | [32](../run/contrastive/reference-results.json) | [720 subjects](../run/contrastive/resemblance.json) |
| Gesture area | [520 PNGs](../run/contrastive/scale/images.zip) | [Folder](../run/contrastive/scale) | [32](../run/contrastive/scale/reference-results.json) | [720 subjects](../run/contrastive/scale/resemblance.json) |

Compare [DreamLite2](https://huggingface.co/papers/2612.12225)
Figure 1 on page 2 and the rightmost column of Figure 3 on page 7
with the sheets above, the [first six scenes](../run/contrastive/scale/native.png),
[lesson images](../run/contrastive/scale/lessons.png) and [reversed compositions](../run/contrastive/scale/reversals.png).
The [eight descriptions](../quality/reference.json) include three
complete captions and five descriptions of visible fragments. Every
one of the 96 new attempts was unsupported by the grammar. There is no
matching output for the lit window seat, the friends in a café or the
two red pandas. We did not shorten the prompts to make them work.

The gap is already clear in the less demanding tasks. On the first six
trials the bus has windows and a broken lower boundary. The tree is a
block of foliage. The mouse resembles computer equipment and the hat
includes much of its surroundings. Across the sheets, some animals,
fruit and vehicles have recognizable outlines. Many textures run over
part boundaries. People merge with equipment, seeds can repeat nearly
the same object, and two subjects often seem to float at unrelated
scales over a blurred setting. The model does not produce comparable
fine structure, materials, coherent lighting or contact with the scene.
These are development observations. There were no naming judgments.

The mean closest registered source errors on a 0–255 scale were 27.98,
28.19 and 28.46 for All photos, Exclusion and Gesture area. Minima were
11.43, 11.63 and 10.00. Direct RGB retrieval is absent from generation.
The use of only three observations leaves genuine resemblance risk.
These errors do not establish novelty or visual quality.

## Geometry checks

- All 100 prompt reversals preserve every field except the subject
  positions in the [first comparison](../run/contrastive/geometry.json)
  and [follow-up](../run/contrastive/scale/geometry.json). Every pair
  has the requested coordinate ordering and stays in frame. Two pair
  scenes under each speech fit and three under Gesture area have severe
  overlap. These are coordinate checks. Identifying both objects in
  a complete image remains a separate requirement.
- The [hand-written example](../run/contrastive/manual.png) bypasses the
  encoder. The same program tests one linked region and an unchanged
  sibling. The editor can bend the cells of either subject while
  preserving its material and all other groups. Every tested triangle
  mixture kept positive orientation on all 1,425 newly fitted meshes.
- The largest region moved eight units right and six up on each of the
  [520 Exclusion](../run/contrastive/edited.zip) and [520 Gesture area](../run/contrastive/scale/edited.zip)
  scenes. Every result had changed pixels and none changed outside the
  tested footprint. This is a renderer check. It gives no evidence that
  a particular physical part can be found again after occlusion.

## Reproduce from latent_programs/

Python 3.12 and the committed programs suffice for new prompts, the
tests and the offline editors. For the browser checks install Playwright
and Chromium at `/usr/bin/chromium`. See the [quick start](scale/STUDIO.md)
for manual and automatic generation with the same renderer.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m unittest contrastive.test_contrastive contrastive.scale.test_scale contrastive.test_limits
python3 -m contrastive.scale.bundle generator.zip
python3 -m contrastive.render
python3 -m contrastive.scale.render
python3 -m contrastive.check_browser
python3 -m contrastive.scale.check_browser
```

Open `cache/contrastive/scenes.html` or
`cache/contrastive/scale/scenes.html` offline. Each holds all 520 prompts
with three boundary rules. A saved JSON state can be replayed after
removing the training cache.

For a full rebuild follow the [previous study](../distinctive/README.md#reproduce),
[extent preparation](../extent/README.md) and [mesh preparation](../distinctive/surface/mesh_fit.py).
Retain the speech caches, training RGB, inferred supports and the narrated
preview sets. Only the scoring and retrospective limits commands need
COCO evaluation annotations in `cache/knowledge/annotations.zip`. Save
the forecasts and pose files before each scoring step. Use a separate
working copy to keep the original evidence.

```bash
python3 -m contrastive.observe
for split in sources recurrence coherence
do
    python3 -m contrastive.propose "$split"
done
python3 -m contrastive.fit
python3 -m contrastive.score
python3 -m contrastive.render
python3 -m contrastive.edits
python3 -m contrastive.report
python3 -m contrastive.lessons
python3 -m contrastive.audit
python3 -m contrastive.scale.propose
python3 -m contrastive.scale.fit
python3 -m contrastive.scale.score
python3 -m contrastive.scale.render
python3 -m contrastive.scale.edits
python3 -m contrastive.scale.report
python3 -m contrastive.scale.audit
python3 -m contrastive.limits
```

The [ledger](../run/contrastive/ledger.json) and [hash manifest](../run/contrastive/hashes.json)
record the order of the studies and the artifacts. Additional Runpod
compute was $0.

The next generation test should let a candidate part extend beyond
every existing outline. One specific test is whether repeated local
shape and texture in other observations can recover such a part on an
unseen object. Compare against the same evidence from other words and
measure extra coverage of unrelated objects. A reliable test must
keep the same parts editable through a change of view.
