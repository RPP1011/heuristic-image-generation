# What follows the word when the scene changes?

**We can match spoken names to pointed areas better than chance. We still
frequently render the wrong object.** In two disjoint collections, matching
two names to two gestures reached 61.9% and 63.8%. This uses a circular
window at each gesture. Even with the correct name supplied, some rendered
objects incorporate a large part of the background or a nearby object.
For example, the fourth prompt below asks for a mouse and produces a laptop.

[Try the offline shape and material editor](../run/distinctive/surface/try.html) ·
[Compare grouping rules](../run/distinctive/try.html) ·
[Generate from a new prompt and seed](STUDIO.md) ·
[First six pairs and their reversals](../run/distinctive/surface/reversals.png) ·
[All 16 lessons](../run/distinctive/surface/lessons.png)

![The first six complete scenes in frozen order across three pose fits](../run/distinctive/native.png)

The two editors above are small custom demonstrations. Download the raw HTML
and open it offline. The experiments use the [same 520 trials](../run/discovery/challenge.json)
for each fit. The [complete archives](#full-images-and-quality) include all
failures. These are development results. The [quality standard](../quality/PROTOCOL.md)
remains unmet and human annotation is deferred.

## What the generator uses

We retain the [learned recurrence weights](../run/recurrence/weights.json),
the [gesture and speech processing](../referents/README.md), previous
object extent estimates, pose counts, sampling, backgrounds and spatial
planner. The original bank contains 2,924 word observations from 2,396
photos within the original split. Adding a term needs its eight RGB
observations with timed speech and pointing. The 16 additions use 128
distinct photos. The previous models, source lists and failed studies
remain available. The new evidence is stored nonparametrically. There is
no shared refit. The descriptor, similarity rule and constants are programmed.

1. [Describe the region](features.py) on a square grid with the original
   aspect ratio. Record occupancy, a Lab histogram and the layout of edges.
   Describe 16 patches at equal intervals of occupied area using local
   color, gradients and contrast at two scales. Keep empty extents at
   the bottom of the ranking. Two original estimates vanished at the
   coarser resolution and one evaluation estimate was empty.
2. [Compare independent observations](evidence.py) of the word with a
   fixed reference sample of up to four observations per original word.
   Exclude the query photo from every pool. A patch gets one best match
   per photo. A normalized log mean exponential with exponent 10 pools
   these similarities across photos. Subtract the reference response,
   divide by the reference deviation with a 0.055 floor and clip to ±3.
   The whole region gets 56% of the vote and the patches get 44%.
3. [Regroup the measurements](fit.py). Isolation scores area, separation
   from the rim, compactness and contact with the frame. Word evidence
   adds 1.35 times the vote. Both fits add 1.35 times the clipped score
   to 0.68 times the earlier priority. The [grouping rule](../recurrence/fit.py)
   also accounts for appearance distance. Three distinct measurements
   contribute positive weight to each pose. A new term can use only its
   own eight examples and the fixed original reference bank.
4. [Fit the material](surface/fit.py) in a follow-up experiment. Each
   program stores quantized color, detail, coverage and region bindings.
   Generation chooses a pose using the prompt and seed and expands it
   into [editable scene coordinates](../discovery/geometry.py). No training
   images, evaluation masks, similarity search, neural synthesis or reader
   are used to produce an image at inference time.

The [inspector](explore.py) shows the IDs and scores of the three
observations behind every single-subject draw. The source bars use
evaluation masks after fitting. No such coverage result is claimed for
the 16 lesson words.

![The same draw and the three reasons for selecting observations](../run/distinctive/atlas.png)

## Which name goes with which gesture?

These are the two earlier development sets from [COCO train 2017](../shards.txt)
and Localized Narratives. Shard 13 contains 3,432 eligible mentions in
2,048 photos. Shard 16 contains 3,601 in 2,083. Neither shares a photo
with the other or with the observation bank. We considered every
within-photo pair of different terms, including overlapping gestures.
The task supplies both names and two locations. The assignment with
higher summed evidence wins. A tie earns half. We average pairs within
a photo, then average photos. Brackets show pointwise paired 95% intervals
from 4,000 resamples at seed 734721. The assignment panels cover 79 terms
per shard, including all 16 new words.

| Evidence for the two supplied names | Shard 13, 2,024 pairs in 936 photos | Shard 16, 2,285 pairs in 994 photos |
|---|---:|---:|
| Earlier estimated extents, whole region | 68.01% | 66.23% |
| Earlier estimated extents, patches | 67.00% | 66.99% |
| Both | 68.38% [65.73, 71.03] | 67.29% [64.77, 69.77] |
| Both with cyclically exchanged words | 47.35% | 46.38% |
| Gesture disks alone | 61.91% [59.10, 64.87] | 63.76% [61.17, 66.30] |
| Same disk centers on displaced photos | 50.41% | 51.25% |
| Paired gain over displaced photos | +11.50 [7.44, 15.43] pp | +12.51 [8.91, 16.14] pp |

The first four rows use regions that already depend on the spoken word.
The [disk test](POINTS.md) centers an equal-radius window on each
weighted gesture. Only timing and photo dimensions determine that window.
The displaced control cycles through eligible photos in ID order while
retaining normalized gesture positions. Stronger performance on matching
photos establishes an association with RGB at the indicated locations.
The scene around a target can also predict its name.

| Gesture disks | Shard 13, correct / displaced | Shard 16, correct / displaced |
|---|---:|---:|
| Both words original | 63.45 / 51.94% | 66.49 / 50.77% |
| At least one new word | 59.29 / 49.58% | 61.21 / 51.90% |
| Two new words | 63.47 / 56.62% | 66.48 / 54.76% |

For pairs involving a lesson, the gains were +9.71 [3.87, 15.46] and
+9.31 [4.31, 14.44] percentage points. When **both** were lessons,
there were only 81 and 95 pairs. Both intervals against displacement
include zero, at [−8.68, 21.46] and [−2.56, 25.64] points. The new-word
test with earlier, word-dependent masks did pass in this subset. We
cannot infer independent naming or acquisition of persistent parts.

[Protocol](PROTOCOL.md) ·
[Shard 13 rankings](../run/distinctive/recurrence-scores.json) ·
[Shard 16 rankings](../run/distinctive/coherence-scores.json) ·
[Shard 13 gestures](../run/distinctive/recurrence-points.json) ·
[Shard 16 gestures](../run/distinctive/coherence-points.json)

## What reached the generated object?

For each original word, we ranked its observations in each development
set, kept the top quarter and measured the fraction of proposed pixels
on the intended object. The evaluation uses the [existing grid](../seams/DIAGNOSIS.md).
An unavailable exact annotation counts as zero, affecting 416 of 2,652
original mentions on shard 13 and 384 of 2,744 on shard 16.
Means give words equal weight. Shard 16 has no sandwich mention.

| Precision | Shard 13, 64 words | Shard 16, 63 words |
|---|---:|---:|
| All proposals | 37.09% | 38.22% |
| Isolation | 42.87% | 40.18% |
| Isolation with exchanged words | 43.55% | 41.12% |
| Isolation with actual words | 44.73% | 44.52% |
| Gain over isolation | +1.86 [−0.29, 4.03] pp | +4.34 [1.84, 7.24] pp |

**The ranking test failed on shard 13.** The control for exchanged
words also had an inconclusive difference there. In a separate
[retrospective audit](../run/distinctive/attribution.json) we traced
material coefficients at aligned sites back to the photos used for
379 original poses. Missing annotations remain unknown in this audit.
These numbers describe inputs to the material calculation before
contrast adjustment and quantization. They are not the percentage of
recognizable pixels in an output.

| Material share by source | Intended | Other object | Neither | Unknown |
|---|---:|---:|---:|---:|
| Earlier grouping | 50.67% | 14.98% | 24.05% | 10.30% |
| Isolation | 51.16% | 16.63% | 21.84% | 10.37% |
| Word evidence | 52.32% | 15.47% | 21.38% | 10.84% |
| Foreground adjustment | 53.07% | 15.52% | 20.59% | 10.82% |
| Local word evidence | 53.51% | 15.26% | 20.52% | 10.71% |

Changing groups gained 1.65 [−0.87, 4.32] percentage points on target
versus the earlier grouping. The share on other objects changed by
+0.48 [−1.48, 2.67] points. Neither change met the criterion. Aligned
fine-scale agreement across all 475 poses was also weak, with signed
cosine 0.0092 versus 0.0104 previously. Even among the 288 new original
poses with all three annotations available, on average 16.82% of sites
had **no** contributor on target. A different blend at these locations
cannot supply a missing observation.

### Change the surface while holding geometry fixed

After the grouping result, we [specified a second experiment](surface/PROTOCOL.md).
Keep the 475 pose triples, mirrors, region IDs, coverage, planner and draws.
Compute patch evidence on a 12 × 12 lattice per observation. Exclude all
three sources from the reference bank. Align these scores to the material
sites and combine them with the estimated foreground coverage and earlier
regional coefficients. Smooth and store three positive weights summing
to 65,535 at every site in the audit. Only the foreground and full local
variants produce new generation banks. The displaced and broadcast
variants are controls for the source analysis.

| Full local minus each control, percentage points | Intended | Other object |
|---|---:|---:|
| Original region mixture | +1.19 [0.71, 1.72] | −0.21 [−0.55, 0.15] |
| Foreground only | +0.44 [0.04, 0.85] | −0.26 [−0.56, 0.06] |
| Evidence moved half a frame | +0.71 [0.20, 1.24] | −0.82 [−1.34, −0.37] |
| Mean evidence per source | +0.35 [0.15, 0.56] | −0.28 [−0.46, −0.13] |

Local evidence increased target share over all four controls. The [joint
criterion](../run/distinctive/surface/results.json) failed because two
intervals for the other-object share include zero. The same file reports
the 256 single and 400 paired subject appearances. A pose is counted once
in the primary analysis. Repeated draws from a pose do not provide
additional independent evidence.

![First six scenes with fixed geometry and three material estimates](../run/distinctive/surface/native.png)

## Full images and quality

There are 2,080 new full images. Each bank contains 256 original singles,
64 lesson singles and 200 two-object scenes. Every row below uses the
same seed order for the singles and the same 100 reversed pairs.
Each PNG sheet shows complete frames. The archives hold the native
256 × 256 images keyed by trial.

| Fit and images | Four single-subject sheets | Four pair sheets | Source resemblance | Reference failures |
|---|---|---|---|---|
| [Isolation](../run/distinctive/fixed/images.zip) | [1](../run/distinctive/fixed/singles-0.png) [2](../run/distinctive/fixed/singles-1.png) [3](../run/distinctive/fixed/singles-2.png) [4](../run/distinctive/fixed/singles-3.png) | [1](../run/distinctive/fixed/pairs-0.png) [2](../run/distinctive/fixed/pairs-1.png) [3](../run/distinctive/fixed/pairs-2.png) [4](../run/distinctive/fixed/pairs-3.png) | [720 subjects](../run/distinctive/fixed/resemblance.json) | [32 attempts](../run/distinctive/fixed/reference-results.json) |
| [Word evidence](../run/distinctive/images.zip) | [1](../run/distinctive/singles-0.png) [2](../run/distinctive/singles-1.png) [3](../run/distinctive/singles-2.png) [4](../run/distinctive/singles-3.png) | [1](../run/distinctive/pairs-0.png) [2](../run/distinctive/pairs-1.png) [3](../run/distinctive/pairs-2.png) [4](../run/distinctive/pairs-3.png) | [720 subjects](../run/distinctive/resemblance.json) | [32 attempts](../run/distinctive/reference-results.json) |
| [Foreground](../run/distinctive/surface/support/images.zip) | [1](../run/distinctive/surface/support/singles-0.png) [2](../run/distinctive/surface/support/singles-1.png) [3](../run/distinctive/surface/support/singles-2.png) [4](../run/distinctive/surface/support/singles-3.png) | [1](../run/distinctive/surface/support/pairs-0.png) [2](../run/distinctive/surface/support/pairs-1.png) [3](../run/distinctive/surface/support/pairs-2.png) [4](../run/distinctive/surface/support/pairs-3.png) | [720 subjects](../run/distinctive/surface/support/resemblance.json) | [32 attempts](../run/distinctive/surface/support/reference-results.json) |
| [Local evidence](../run/distinctive/surface/images.zip) | [1](../run/distinctive/surface/singles-0.png) [2](../run/distinctive/surface/singles-1.png) [3](../run/distinctive/surface/singles-2.png) [4](../run/distinctive/surface/singles-3.png) | [1](../run/distinctive/surface/pairs-0.png) [2](../run/distinctive/surface/pairs-1.png) [3](../run/distinctive/surface/pairs-2.png) [4](../run/distinctive/surface/pairs-3.png) | [720 subjects](../run/distinctive/surface/resemblance.json) | [32 attempts](../run/distinctive/surface/reference-results.json) |

We checked these galleries against DreamLite2 [Figure 1](https://arxiv.org/pdf/2612.12225#page=2)
and [Figure 3](https://arxiv.org/pdf/2612.12225#page=7). The reference
shows coherent fur, feathers, features, vessels, windows, shadows and
reflections integrated into a setting. The current generator can produce
a recognizable airplane, bus, orange or pizza, but also shows fused
animal bodies, stray human fragments and material ending in straight
cuts. Several lesson words yield scenery with no legible subject. The
pair galleries show objects hovering in unrelated light against a soft
field. Small second subjects can disappear into that field. The four
draws per original word use only 190 of 379 pose indices, with just two
distinct indices for 14 words. The paper's examples provide a visual
minimum. Its model and images supplied no features, weights or training data.

All 32 [reference description attempts](../quality/reference.json)
per generator were unsupported. Five of the eight descriptions are
summaries of partly visible text. The planner currently understands
one term or a pair linked by a known spatial relation. The material
rule did not solve this limitation. The [fine detail diagnostic](../run/distinctive/surface/report.json)
for original singles fell from 3.970 in the word grouping to 3.885 in
the local material fit. The four-pixel grid discontinuity ratio rose
from 2.612 to 2.641. This is still far below the visual minimum.

Source resemblance remains a risk. In the final local model a single
input can carry up to 93.63% of a site's material weight. Across 720
subject appearances, mean absolute RGB error to the closest registered
source averaged 29.67 on a 0–255 scale after averaging within word.
The smallest was 8.94. This checks resemblance to contributors only.
It cannot exclude a near copy. The [inference bundle](bundle.py) stores
quantized pose programs and shared weights. It excludes training images,
candidate scores, evaluation archives and rendered outputs.

## Hand edit the geometry

[Run the editor](STUDIO.md) or [download the example](../run/distinctive/surface/try.html).
Select a subject and apply a mixture of three measured displacements.
Switch material underneath the triangle to keep the new coordinates.
Each shape control comes from the same pose's three observations. A
manual edit expands into cell positions and corner offsets. Saved JSON
contains the coordinates that the renderer actually uses.

![Manual control of one subject and independent material changes](../run/distinctive/surface/manual.png)

The [manual extension](SHAPE.md) uses the [earlier mesh bound](../elastic/README.md).
It starts unbent for every scene. The [mesh check](../run/distinctive/surface/mesh.json)
found positive corner determinants for all 6,566,400 cells in 2,850
standard bends. The minimum was 0.2223 relative to an undeformed cell.
The controls change geometry even without running an encoder. A
[separate hand-written test](test_distinctive.py) also bypasses the planner.
Neither ordering nor local changes establish a persistent physical part.

- All 256 original programs per fit survived disabling the lesson bank.
  [Grouping hashes](../run/distinctive/retention.json) and [material hashes](../run/distinctive/surface/retention.json)
  preserve the original banks over enrollment.
- Across 100 pair reversals only group coordinates changed. All 200
  generated center orders agreed with the requested relation. Three
  scenes in the word and material fits had overlap above the 25% threshold.
  No tested subject was out of frame by the [geometry measure](../run/distinctive/surface/geometry.json).
  These are mechanical checks. They do not establish that someone could
  recognize both objects.
- Moving the largest region in subject one eight pixels right and six
  up changed each of the 520 scenes in both [grouping](../run/distinctive/edits.json)
  and [local material](../run/distinctive/surface/edits.json) runs with
  zero changed pixels outside the tested footprint. [Edited grouping
  images](../run/distinctive/edited.zip) and [edited material images](../run/distinctive/surface/edited.zip)
  include every trial.
- The browser tests compared all program fields with Python on a custom
  prompt and five frozen trials. They checked region moves, shape changes,
  repainting, undo and JSON import. The maximum mean absolute RGB error
  over those checks was below 0.08 on the 0–255 scale. Browser and Python
  arithmetic differ slightly. Replaying the three exported examples with
  the Python decoder reproduced their PNGs byte for byte.

## Reproduce

Run from `latent_programs/` with Python 3.12. The committed banks suffice
for [new prompts](STUDIO.md), inspection and all unit tests. The browser
checks require Playwright and Chromium at `/usr/bin/chromium`.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m unittest distinctive.test_distinctive elastic.test_elastic
python3 -m distinctive.bundle generator.zip
python3 -m distinctive.explore
python3 -m distinctive.check_explore
```

Open `cache/distinctive/poses.html` offline. For a full rebuild use the
[recurrence](../recurrence/README.md) and [coherence](../coherence/README.md)
data preparation steps, including training photos, inferred supports and
the two sets of narrated photo previews. Keep COCO annotations in
`cache/knowledge/annotations.zip` for the two score commands only.
Preserve each set of estimates and pose programs before joining labels.
The [ledger](../run/distinctive/ledger.json) gives the commit ordering.

```bash
python3 -m distinctive.extract
python3 -m distinctive.evidence
python3 -m distinctive.fit
python3 -m distinctive.points
python3 -m distinctive.score
python3 -m distinctive.render
python3 -m distinctive.report
python3 -m distinctive.edits
python3 -m distinctive.lessons
python3 -m distinctive.audit
python3 -m distinctive.check_browser
python3 -m distinctive.surface.fit
python3 -m distinctive.surface.score
python3 -m distinctive.surface.render
python3 -m distinctive.surface.report
python3 -m distinctive.surface.edits
python3 -m distinctive.surface.lessons
python3 -m distinctive.surface.audit
python3 -m distinctive.surface.mesh_fit
python3 -m distinctive.surface.shape --frozen-editor
python3 -m distinctive.surface.check_browser
python3 -m distinctive.surface.check_shape
```

The two render commands and the manual extension also run directly from
the committed banks. Open `cache/distinctive/scenes.html` for the three
grouping rules and `cache/distinctive/surface/shapes.html` for manual
shapes and repainting. See [file hashes](../run/distinctive/hashes.json)
and [all outputs](../run/distinctive). This round cost $0 in additional
Runpod compute.

The next generation experiment should target the missing observations
before color blending. Separate the named object from co-occurring
objects using evidence from photos in which those neighbors are absent.
Test whether that changes the actual outline and the background contact
of the generated subjects, including small and newly acquired terms.
Open naming, relational recognition, lesson retention by viewers and
physical part return after occlusion remain unverified.
