# People in motion and round dishes

[Results and errors](../run/shared_vocab/cluster.json) · [Previous audit](ANCHORS.md) · [Scoring protocol](COVERAGE.md)

The structural encoder matched **1,308 of 33,078 individual objects** in 4,932 photographs. It made 2,399 predictions, of which 1,091 failed the joint test. Recall is **3.95%**, precision **54.52%** and F1 **7.37%**. A match needs the right class and at least 0.50 intersection over union for both the box and visible mask. Independent one-to-one assignments must pair the same prediction with the same reference in both tests.

| Check | Previous matches | Matches | Recall | Precision | Matches after integer replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,488 | 1,549 | 4.68% | 64.57% | 1,540 |
| Visible mask | 1,346 | 1,404 | 4.24% | 58.52% | 1,399 |
| Both | 1,250 | 1,308 | 3.95% | 54.52% | 1,302 |

The encoder added 26 matches from 31 new person predictions and 32 from 40 pizza predictions. All 58 gains survived integer replay. No previous joint match was lost. Across all predictions, rounding removes 16 matches and adds 10. The encoder proposed 42 of the 80 target classes. It correctly identified 835 of 9,181 individual people and 32 of 244 pizzas.

| Pool | Photos | Objects | Prior matches | Matches | Additional matches / predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitting | 1,965 | 11,686 | 501 | 535 | 34 / 40 |
| Outside this fit | 2,967 | 21,392 | 749 | 773 | 24 / 31 |
| Original 35, included in the preceding row | 35 | 240 | 38 | 38 | 0 / 0 |

These are development measurements. Visual inspection and rule selection used examples outside the fitting pool. Generalization to unseen photographs remains unmeasured.

## How much is missing?

- 993 photos contain at least one joint match. Only 82 have every annotated individual matched and no extra prediction. Parts, crowds and background regions still need separate audits.
- 46 previously unnamed photos gained a visible label. Of those, 39 gained a joint match. The other 2,106 unnamed photographs contain 11,859 individuals.
- Of 31,770 misses, 7,611 belong to classes with no proposals anywhere. In 20,341 cases the class appears elsewhere but is absent from that photo's proposals. The audit assigns 3,761 to location or count errors and 57 to experimental candidates.
- The original 35 photos still have 42 of 441 supplemental regions matched, 365 missing roles, 21 unmatched outlines and 13 parent mismatches. The separate 24-photo omissions audit has 7 of 239 matches. Three proposals cover the 331 crowd groups poorly, with one matching box and zero matching masks.

## Where the rules fail

The previous queue's first 26 photos contain 784 individual objects, including 191 people. None acquired a new name. In these photos 116 people are shorter than 19 pixels and 97 narrower than 8 pixels at the working resolution. A total of 130 violate one or both dimensions of the initial contour search.

The [candidate diagnostic](audit_cluster.py) runs the contour search before consulting any reference shapes. It then allows an oracle to choose among all raw masks, with one-to-one assignments constrained by both overlaps. The counts describe how many existing contours could have worked before classification, simplification, extension and occlusion. They contribute zero detections to the results above.

| Pool | People | Possible at 160 px | Possible with a second 2× scale | Of those, in scenes passing the sports check |
| --- | ---: | ---: | ---: | ---: |
| Lowest 26 | 191 | 8 | 32 | 0 |
| Original 35 | 45 | 4 | 4 | 1 |

The larger grid uses interpolation of the same input. It changes the physical size of the search kernels. Recovering small people in ordinary scenes will also need local checks that operate independently of the sports scene vote.

## What the latent stores

Three agents inspected shuffled RGB frames from the fitting pool, producing 466 training rectangles across 361 photos. They marked 153 athletes, 157 animals, 50 pizzas, 72 bowls and 34 plates. These approximate marks provide weak supervision. Regions without marks can contain missed objects, so sampled negatives are noisy. The offline fit uses linear scores and threshold tests on measured features. It exports shared numeric tables, with no photo identifiers or review boxes. The animal species and extra bowl classifiers were unreliable during review and do not emit new labels.

For people, the encoder proposes closed contours from edge gaps, threshold crossings and interruptions against nearby background bands. It compares row and column occupancy and where edges continue beyond each shape. The second check was fitted on difficult fragments and complete contours. A high head peak above a candidate can cause the encoder to trace continuous left and right body edges back to it. A peak can also be an arm, so the encoder does not automatically name a face. When reducing the path to twelve vertices it measures the mask overlap after each proposed removal.

For pizzas, the encoder projects circular rims into ellipses and aligns them to observed radial transitions. The wider search produced a fitting box in 40 of 44 marked pizza photos, up from 11. The selection rule measures consistent arcs around the perimeter and variation in the interior across twelve sectors. Ambiguous candidates also need texture agreement across radial bands relative to the dish's own color distribution. The current rule selects at most one pizza per image.

Both checks preserve prior foreground assignments and suppress duplicates. Each accepted contour adds a single editable polygon with a role and material. There are no source pixels, inferred ingredients or fabricated body parts. The polygon cannot capture fine limbs or the appearance of a meal.

In 91373 three new people join an existing detection. Six annotated people remain missing. The skater in 94619 gains an upper body but the board is absent. In 87398 a single outline merges several pieces of pizza, in 94084 a bowl of broccoli becomes a false pizza, and in 92649 a board and a surfer's legs become one person prediction.

## Reproduction and checks

| Input | Person proposals | Original people recovered | Pizza proposals | Original pizzas recovered |
| --- | ---: | ---: | ---: | ---: |
| Original | 76 | 76 | 43 | 43 |
| Horizontal reflection | 71 | 64 | 44 | 42 |
| Brightness ×1.1 | 84 | 60 | 42 | 34 |
| Gaussian blur, sigma 0.65 | 33 | 29 | 36 | 26 |

These are pre-conflict proposals on all 4,932 photographs. Repeatability requires same-role one-to-one box overlap of at least 0.50 in the original coordinates. It measures sensitivity to the transformation.

The full audit reused earlier unchanged stages. Fresh inference agreed on all 208 checked photos in the three audit modes, covering all 110 triggered photos, the original 35, the lowest 26 and other controls. Five independent latent moves changed only the selected instance. The separate full observer matched the structural audit exactly on 13 of 18 examples. The other five retained the same sets of named roles.

Run from latent_programs with the local image caches for fitting and the scale diagnostic. The scoring command needs the extracted evidence directory. The previous evidence directory supplies the frozen earlier queue.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_cluster /tmp/cluster_votes.json
cmp /tmp/cluster_votes.json run/shared_vocab/cluster_votes.json
python3 -B -m unittest shared_vocab.test_cluster_shape
python3 -B -m shared_vocab.audit_cluster /path/to/previous/evidence cache/coverage/all.json
python3 -B -m shared_vocab.accuracy /path/to/evidence
```
