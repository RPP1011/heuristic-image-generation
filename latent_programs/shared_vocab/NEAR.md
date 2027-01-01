# Small people in ordinary scenes

[Results by class and error](../run/shared_vocab/near.json) · [Previous run](CLUSTER.md) · [Scoring protocol](COVERAGE.md)

The automatic structural encoder matched **1,363 of 33,078 individual objects** in 4,932 local COCO photos. It made 2,492 predictions. Joint recall is **4.12%**, precision **54.70%** and F1 **7.66%**. The remaining 31,715 misses and 1,129 unmatched predictions leave most of the task open.

A joint match requires the correct class and at least 0.50 intersection over union for both the box and visible mask. Each assignment is one-to-one. The same prediction must match the same reference in both. Reviewed regions, training marks and editable subparts receive no extra object credit.

| Check | Previous matches | Matches | Recall | Precision | Integer replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,549 | 1,608 | 4.86% | 64.53% | 1,599 |
| Visible mask | 1,404 | 1,466 | 4.43% | 58.83% | 1,459 |
| Both | 1,308 | 1,363 | 4.12% | 54.70% | 1,355 |

Integer replay loses 19 matches and gains 11 compared with the measured outlines. Relative to the previous saved latents, it gains 53 and loses none. The pre-rounding gains were all people. Correctly matched people increased from 835 to 890 of 9,181. Among the other 23,897 objects, 473 pass both checks.

| Pool | Photos | Individuals | Prior matches | Matches | Additional matches / predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitting pool | 1,965 | 11,686 | 535 | 543 | 8 / 10 |
| Outside this fit | 2,967 | 21,392 | 773 | 820 | 47 / 83 |
| Original 35, also in the preceding row | 35 | 240 | 38 | 38 | 0 / 0 |
| Lowest 26 in the previous queue, across pools | 26 | 784 | 0 | 5 | 5 / 5 |

These are development results. Diagnostics, visual checks and selection of thresholds used images outside the fitting pool. Accuracy on untouched data remains unknown.

## Where coverage breaks down

- 1,026 photographs have a correct joint match. In 82 photos every annotated individual matches with no extra prediction. This leaves parts, crowds, background regions and unlabeled objects to check separately.
- 22 photos gained their first visible name, including 12 with a joint match. The 2,084 photos that still lack a name contain 11,601 annotated individuals.
- Of the 31,715 misses, 7,611 are in 38 classes with zero predictions anywhere. Another 20,061 have no proposal of the right class in that image, 3,986 fail location or count and 57 have only experimental candidates. Chairs, cars and books have 12, 6 and 13 matches respectively out of 1,473, 1,264 and 1,218 instances.
- The supplemental audit remains at 42 of 441 regions, with 365 missing roles, 21 unmatched outlines and 13 parent mismatches. A separate 24-photo omissions audit has 7 of 239 matches. Of 331 crowd groups, three have proposals, one has a matching box and none has a matching visible mask.

The [search diagnostic](audit_near.py) freezes the earlier queue, runs both searches on the original orientation and then asks how many people could be paired with their raw rectangles at box IoU of at least 0.50. It allows up to 15 peaks per template and a width of 0.36 times height. These counts measure potential box placement before selection and outline fitting. They contribute zero automatic labels.

| Pool | People | Narrow search | Mixed search | Union | New joint matches after both orientations and all checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lowest 26 | 191 | 26 | 25 | 39 | 5 |
| Original 35 | 45 | 4 | 7 | 10 | 0 |

The five new matches in the lowest 26 are two people in a market (97211), one on a street (60387), one in a terminal (94925) and one behind a tennis court (95659). The remaining 22 images in this group have no visible names. In 97882 the encoder finds two skiers but neither outline passes both thresholds. In 57194 the encoder calls a bottle a person. A spurious zebra on the snow in 91696 survives from the preceding rules.

## Evidence and editable parts

Three agents inspected shuffled RGB frames from the fitting pool and marked 876 approximate rectangles in 334 images. With earlier standing examples there were 946 marks. A second pass judged 864 candidates across 550 frames. It accepted 42, rejected 539 and set aside 283 uncertain cases. No COCO annotations, image identifiers or review records are used by the detector. The training code uses identifiers to join manual observations to their source frames.

The [offline fit](measure_near.py) estimates two linear templates over oriented edge cells. One uses previously observed standing figures. The second includes the new configurations. The local check uses 341 measurements of edges around the crown, torso, flanks and feet, including whether lines extend beyond either end. It uses 56,336 training examples including 611 positives. Explicit reviews override weak supervision. Other candidates with overlap above 0.46 against the manual boxes count as positives and those below 0.18 as negatives. Regions away from a mark can still contain people. The 120 trees have at most six leaves each. Fitting uses scikit-learn. The [37,002-byte table](../run/shared_vocab/near_votes.json) holds the templates and threshold checks used at inference.

The [local rules](near_shape.py) search ten heights from 11 to 62 pixels on a 160-pixel frame. They check nearby positions and remeasure a crown and stance at source resolution when available. The existing sports-scene vote is unnecessary for this path. A second search uses a horizontal reflection. The strongest single figures can pass alone. Weaker candidates need corresponding evidence in the opposite direction. A neighboring figure can support a candidate at least 35 pixels tall. Smaller groups often confused rows of trees with people. The higher scoring outline wins conflicts between the two directions. Both directions use the same weights.

| Basis of acceptance | New predictions | Joint matches |
| --- | ---: | ---: |
| Strong single figure | 78 | 47 |
| Agreement at neighboring scales | 7 | 3 |
| Nearby figure at a similar level | 8 | 5 |

The one-direction trial added 52 matches on 100 predictions. Merging both directions unconditionally added 68 on 151. The selected checks add 55 on 93. Of 38 failed new labels, seven occur in photos with no individual person annotation. Eleven more have less than 0.10 box overlap with any annotated person, 16 have 0.10 to below 0.50 and four reach at least 0.50. This last breakdown uses the unoccluded polygon bounds to diagnose proposals. The scorecard always uses visible geometry.

Every accepted figure in this run generated a body polygon with an attached head. No new leg splits survived. The head is an inferred part, with no independent face or identity claim. The five translation checks moved the selected body and head together and preserved all unrelated transforms. The emitted geometry contains no image patch. The decoder shows coarse silhouettes.

## Verification

| Input | Proposals | Original proposals recovered |
| --- | ---: | ---: |
| Original | 93 | 93 |
| Horizontal reflection | 93 | 93 |
| Brightness ×1.1 | 89 | 83 |
| Gaussian blur, sigma 0.65 | 32 | 28 |

These controls retest the 81 triggered photos with earlier occupancy fixed or reflected. They compare one-to-one proposal boxes at IoU of at least 0.50 before insertion. Searching both orientations makes repeatability under reflection expected. Blur is still a severe failure. The one-direction control retained 51 of 101 proposals after reflection on its own 76 triggered photos.

The audit reuses unchanged stages. Fresh inference reproduced all three audit modes on 173 checked photos including all triggers, the original 35 and the earlier lowest 26. The separate full observer agreed on the entire latent for 8 of 18 selected examples and on the set of named roles for 13. Its earlier stages can operate on higher resolution input than the inventory pass. In 88575 an older stance rule already occupied the figure, which prevented adding a head. The four other role differences involved plants or canopy. Both versions of each differing latent are saved with the evidence.

Run from latent_programs with the local image caches. The first command rebuilds the shared table. The search diagnostic needs the previous evidence directory. The last command needs only this run's extracted evidence.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_near /tmp/near_votes.json --workers 2
cmp /tmp/near_votes.json run/shared_vocab/near_votes.json
python3 -B -m unittest shared_vocab.test_near_shape
python3 -B -m shared_vocab.audit_near /path/to/previous/evidence cache/coverage/all.json
python3 -B -m shared_vocab.accuracy /path/to/evidence
```
