# What can a word predict before someone points?

The learner picked up local visual patterns that recur across scenes.
They helped distinguish two named objects in a new photo. They also
expanded object boundaries into their surroundings, especially for
small targets. **The transfer test passed and the downstream test failed.**
The images remain far below [DreamLite2](https://huggingface.co/papers/2612.12225).
Human evaluation stays deferred.

[First six scenes at native resolution](../run/recurrence/native.png) ·
[First six pairs in both directions](../run/recurrence/reversals.png) ·
[Generate and edit a scene](STUDIO.md) ·
[Protocol](PROTOCOL.md) · [Additional pointing test](POINTS.md)

![All 16 new terms with their four seeds and exploratory agreement with pointing](../run/recurrence/lessons.png)

## Two ways to inspect a decision

From `latent_programs/` with the [generator dependencies](../contours/requirements.txt),
run the following to make a small offline comparison.

```bash
python3 -m recurrence.studio 'horse' 'bridge' 'boat above cat' 'boat below cat' --seed 23 --out collection
```

Open `collection/scenes.html`. Switch **Subject fit** to change the inferred
foreground while keeping the background fixed. Choose **Move region**, move
a handle, and inspect the changed pixels. Save JSON before switching fits.
The same decoder accepts a [hand-written program](../seams/test_seams.py).
You can also set individual coordinates, a whole group's transform or all
occurrences of a shared primitive. A region ID groups motion-related cells.
Its physical identity across views remains unproved.

The full build below makes `cache/recurrence/scenes.html` with all 520 scenes
and `cache/recurrence/fields.html` with all 3,432 queries. In the latter,
choose another word in the **same** photo. The middle view uses RGB and
the selected word alone. The right view adds pointing and speech. Switch
the control to a shared response or to another word's learned weights.
The four generations underneath depend only on prompt and seed.

## Evidence on fresh photos

We used [COCO 2017 train shard 13](../shards.txt) and Localized Narratives.
All [2,932 IDs](../run/recurrence/split.json) are disjoint from the original
6,060 photos, 128 lesson photos and shards 6–12 used by earlier studies.
2,048 photos had eligible timed words across the 80-term vocabulary.
We [froze all fields and outlines](../run/recurrence/proposals.npz) at
`b101903` before looking up masks for these predictions. Only 2,236 of
3,432 queries had an eligible exact-name annotation, in 1,655 photos
across 64 terms. Unmatched queries remain in the files. The annotation
test uses non-crowd unions on a 32 × 32 grid.

For a word and an unseen photo, how often does a target cell get a higher
response than a comparison cell? Ties count half. For named rivals we
exclude cells common to the target and the union of rivals.

| Comparison | Photos | Queries | Shared | Exchanged | Word |
| --- | ---: | ---: | ---: | ---: | ---: |
| Anywhere outside target | 1,655 | 2,236 | 74.41% | 60.15% | 77.24% |
| Another named object | 461 | 1,018 | 50.66% | 48.47% | 61.43% |

The second row covers 62 words. Gains were 10.76 percentage points
[9.36, 12.22] over shared and 12.96 [10.64, 15.31] over exchanged.
A strong result against arbitrary background can mostly reflect shared
salience. The second row is the more informative check.

**Eight-example lessons.** With two spoken terms, we assigned them to
two gestures by maximizing summed response along the traces. Predictions
were frozen before using gestures to score them. Overlapping gestures
stay in. The shared control gives 50% by construction.

| Terms | Photos | Pairs | Exchanged | Word, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Both original | 639 | 1,145 | 48.80% | 62.56% [58.94, 65.98] |
| At least one new | 466 | 879 | 49.99% | 63.85% [60.06, 67.45] |
| Both new | 73 | 81 | 51.14% | 72.60% [62.10, 82.19] |

The last row is a subset of the middle row. Both include all 16 lesson
words. Each assignment depends on both words. The [exploratory breakdown](../run/recurrence/by-lesson.json)
reuses photos across rows, with as few as four photos for guitar.
For example, helmet reaches 72.3% agreement yet its images show much of
a person. Mountain scores 40.6% and several seeds resemble a shoe.
Neither experiment measures blind recognition.

**Boundaries after pointing.** Both higher overlap and fewer cases where
another annotated category had greater overlap were required.

| Target cells | Queries | Previous IoU | New IoU | Change in points, 95% interval | Rival wins, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 2,236 | 34.86% | 35.34% | +0.48 [0.13, 0.83] | 20.03% → 20.59% |
| 4–63 | 952 | 24.44% | 22.78% | −1.66 [−2.15, −1.16] | 34.21% → 36.33% |
| 64–255 | 822 | 41.07% | 42.37% | +1.31 [0.77, 1.88] | 13.53% → 13.27% |
| 256 and up | 462 | 42.03% | 44.62% | +2.59 [2.06, 3.14] | 10.11% → 9.56% |

The rival rate changed by +0.56 points [−0.15, 1.30] overall and
+2.12 [0.76, 3.45] for small objects. Recall rose from 61.54% to 65.98%,
precision fell from 51.64% to 49.60%. The mean log₂ ratio of predicted
area to target area increased from 1.87 to 2.09 for small
objects. Treating local resemblance as evidence for the whole extent
can pull a neighboring object inside the outline.

[Region and field results](../run/recurrence/results.json) ·
[Measurements](../run/recurrence/matches.json) ·
[Gesture results](../run/recurrence/points.json) ·
[All assignments](../run/recurrence/pairs.json).
We average within photo, then resample photos in pairs across methods
4,000 times at seed 734721. Intervals are pointwise.

## How the learner and renderer work

1. [Features](features.py) are programmed. The 96 numbers describe
   unsigned edge directions, strength, contrast and relative light
   across a three-by-three neighborhood at two scales. The patch code
   ties horizontal reflections, uses a four-pixel stride on a 128-pixel
   long side and subtracts the image mean.
2. [Training](moments.py) accumulates the difference between features
   near the timed cursor and away from it in the same image. The shared
   covariance and common contrast use 5,635 mentions in 3,784 eligible
   original photos. [Solve](solve.py) adds 28% of each variance to its
   diagonal with a variance floor of 0.0001 and inverts the matrix.
   Word statistics and the inverse have a quantization step of 1/65,536.
   The [16 lessons](../run/recurrence/lessons.json) add separate sums.
3. [Prediction](response.py) subtracts the current observation from
   its word's sum during training. The shared statistics stay fixed.
   Each word estimate shrinks toward the common contrast with weight 12.
   We multiply by the shared inverse and take a dot product at each
   patch. The field is 1.5 times that response minus 0.75 times the
   common response. The exchange control substitutes the next word
   alphabetically within the original or lesson partition. For outlines,
   the clipped field enters the [earlier graph](../referents/support.py).
4. [Fit](fit.py) re-registers all 475 pose estimates from triples of
   distinct photos. The first variant keeps every previous triple and
   reflection. The second also regroups up to 64 candidates per word using
   contrast inside versus outside the inferred object and agreement of
   local edge orientations. Its triples retain on average 37.2% of the
   original contributors and 58.0% for lessons at matched pose indices.
   We keep the previous [registration and material estimator](../affinity/fit.py).
5. [Generation](generate.py) uses a word or a pair with a relation and
   a seed. The pose index picks an estimated subject with quantized
   geometry, appearance and region bindings. All three fits keep the
   prior mean background for the index, [layout](../layout/README.md)
   and [renderer](../discovery/geometry.py). Per-word pose tables still
   carry substantial appearance information. No raw photos, reference
   images or reader scores enter generation.

## Full-image comparison

Each row links to all 520 unselected 256 × 256 PNGs. Singles include
the 64 original and 16 new terms in frozen order. Pair sheets cover
all 100 reversed pairs in blocks of 25. [Prompts and seeds](../run/discovery/challenge.json)
are unchanged. The 320 previous singles are byte-identical to the linked
mean-background control. No results were chosen for recognition.

| Subject fit | All images | Singles by seed | Pair sheets |
| --- | --- | --- | --- |
| Previous | [ZIP](../run/layout/contact/images.zip) | [1049](../run/backdrops/mean/singles-0.png) · [2671](../run/backdrops/mean/singles-1.png) · [3943](../run/backdrops/mean/singles-2.png) · [5821](../run/backdrops/mean/singles-3.png) | [1](../run/layout/contact/pairs-0.png) · [2](../run/layout/contact/pairs-1.png) · [3](../run/layout/contact/pairs-2.png) · [4](../run/layout/contact/pairs-3.png) |
| New outlines | [ZIP](../run/recurrence/fixed/images.zip) | [1049](../run/recurrence/fixed/singles-0.png) · [2671](../run/recurrence/fixed/singles-1.png) · [3943](../run/recurrence/fixed/singles-2.png) · [5821](../run/recurrence/fixed/singles-3.png) | [1](../run/recurrence/fixed/pairs-0.png) · [2](../run/recurrence/fixed/pairs-1.png) · [3](../run/recurrence/fixed/pairs-2.png) · [4](../run/recurrence/fixed/pairs-3.png) |
| Also regroup | [ZIP](../run/recurrence/images.zip) | [1049](../run/recurrence/singles-0.png) · [2671](../run/recurrence/singles-1.png) · [3943](../run/recurrence/singles-2.png) · [5821](../run/recurrence/singles-3.png) | [1](../run/recurrence/pairs-0.png) · [2](../run/recurrence/pairs-1.png) · [3](../run/recurrence/pairs-2.png) · [4](../run/recurrence/pairs-3.png) |

**Quality remains below the [minimum](../quality/PROTOCOL.md).** Compare
the continuous shapes, materials and natural window light in
[Figure 1](https://arxiv.org/pdf/2612.12225#page=2) and the distinct
faces, tabby fur, red pandas supported by a branch and fine leaves in
the last column of [Figure 3](https://arxiv.org/pdf/2612.12225#page=7).
Across the full galleries some planes, giraffes and oranges have a
readable outline. Many silhouettes fragment. Texture bleeds across
parts, shadows and contact are weak and backgrounds have visible blocks.
Seeds sometimes repeat nearly the same view. In the first six scenes
the bus at 2671 has doubled details, the tree at 5821 includes people
and the train beside the laptop lacks support. Racket repeatedly
includes a player. Reversing subjects does little for their poor
integration into a common scene.

Both fits rejected all 32 [reference attempts](../quality/reference.json)
each, including the three complete prompts and five descriptions of
visible fragments at four seeds. The grammar cannot express them.
[First log](../run/recurrence/fixed/reference-results.json) ·
[Second log](../run/recurrence/reference-results.json).
This precludes an exact prompt comparison. We used the published
figures solely as a quality reference.

**What changed.** The average silhouette Jaccard distance by word
was 15.71% [14.11, 17.33] from the previous fit to fixed triples,
32.30% [29.59, 35.08] from fixed to regrouped, and 34.76% [32.37,
37.23] from previous to regrouped. All 256 original programs per
variant were unchanged with lessons enabled. Across all three fits,
[100 reversals](../run/recurrence/geometry.json) preserved the program
apart from subject translations. All 200 directions agreed with center
ordering and no high-opacity cell center was outside the frame. Overlap
exceeded a quarter of the smaller subject in 2, 3 and 2 cases respectively.
These checks concern coordinates only.

[Image diagnostics with fixed triples](../run/recurrence/fixed/report.json)
and [after regrouping](../run/recurrence/report.json) include blank area,
fine and coarse contrast, blocking and paired intervals by word or pair.
Closest-source mean absolute RGB error, averaged by word, went from
42.12 to 29.12 after registration with [fixed triples](../run/recurrence/fixed/resemblance.json)
and from 40.86 to 28.95 [after regrouping](../run/recurrence/resemblance.json).
Some subjects are close to one contributor. These distances cannot
establish novelty, quality or persistent parts.

## Reproduce the study

Use Python 3.12 from `latent_programs/`. Follow the [prior staging
steps](../referents/README.md#reproduce-the-fits) for RGB, speech and
annotation caches. Keep the earlier split, membership, layout and
background files. Staging requires PyArrow. The optional browser tests
use Playwright and Chromium at `/usr/bin/chromium`. The chart uses DejaVu Sans.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m recurrence.data
python3 -m recurrence.moments
python3 -m recurrence.solve < run/recurrence/moments.json | cmp - run/recurrence/weights.json
python3 -m recurrence.propose train
python3 -m recurrence.propose test
python3 -m recurrence.fit
python3 -m recurrence.points
python3 -m recurrence.score
python3 -m recurrence.render
python3 -m recurrence.report
python3 -m recurrence.audit
python3 -m recurrence.lesson_report
python3 -m recurrence.explore
python3 -m recurrence.check_browser
python3 -m recurrence.check_fields
python3 -m unittest recurrence.test_recurrence
python3 -m recurrence.bundle generator.zip
```

The [ledger](../run/recurrence/ledger.json) records freeze commits, failed
attempts and costs. The Runpod CPU solver saw only anonymous aggregate
statistics. Local replay matched byte for byte. Three workers were
stopped and verified exited. Estimated active compute was below $0.003
across the three attempts. Local Cloud CPU handled the other steps.
[File hashes](../run/recurrence/hashes.json) cover both fits and every
generated archive. The portable generator excludes all source images
and all evaluation data.
