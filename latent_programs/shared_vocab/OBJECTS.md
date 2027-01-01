# Small cars and partially visible tables

[Full counts](../run/shared_vocab/objects.json) · [Previous pass](NEAR.md) · [Scoring protocol](COVERAGE.md)

Across 4,932 local photographs the automatic encoder matched **1,376 of 33,078 individual COCO objects**. Joint recall is **4.16%**, precision **54.73%** and F1 **7.73%**. Of the 22 new predictions, eight cars and five dining tables passed both checks. No earlier joint match was lost. The nine additional unmatched predictions count against precision.

The encoder must get the class right and match one reference with both its bounding box and visible mask. Each intersection over union must be at least 0.50. One prediction can match one reference. The separate box and mask rows below allow independent assignments. The score excludes training marks, reviewed labels, raw search candidates and crowd groups.

| Measurement | Prior matches | Current matches | Recall | Precision | After integer JSON replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,608 | 1,626 | 4.92% | 64.68% | 1,617 |
| Visible mask | 1,466 | 1,480 | 4.47% | 58.87% | 1,473 |
| Both | 1,363 | 1,376 | 4.16% | 54.73% | 1,368 |

All 13 additions survived serialization. Across the full inventory, rounding lost 19 and gained 11 relative to measured geometry. Only 1,036 photos have any correct joint match. In 82 photos all individual COCO instances match with no extra prediction. This does not certify completeness for parts, crowds, background or unannotated objects.

## Where the gains came from

| Group | Photos | Individuals | Prior matches | Current matches | Added predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expanded fitting pool | 3,165 | 20,160 | 888 | 895 | 15 |
| Outside the expanded pool | 1,767 | 12,918 | 475 | 481 | 7 |
| Original 35 | 35 | 240 | 38 | 39 | 1 |
| First 26 in the preceding error queue | 26 | 761 | 0 | 2 | 3 |

The last two rows overlap the first two. All photos are development data. Thresholds and diagnoses used photographs outside the fitting pool, so these figures cannot estimate performance on a blind test. Ten of the 26 priority photos already belonged to the original fitting pool. The 1,200 extra photographs used for cars exclude both the priority set and the original 35.

- **COCO 67178** gained the small car next to the bus. Both match. Moving the car leaves the bus and all four of its window outlines fixed.
- **COCO 36326** gained two individually editable cars. Seven annotated cars are still missing.
- **COCO 97667 and 93018** gained the first joint matches in the priority set. The new surfaces cover the tables. The individual dishes still lack labels.
- **COCO 59556** passes the table box test but fails the visible mask. The outline extends through food that the encoder has yet to separate.
- **COCO 87980** has a correct car on the right. One outline on the left merges two vehicles.
- **COCO 21217** retains the bowl but adds a table with no corresponding COCO dining table annotation.

## Testing the search before changing selection

The first edge templates used manual outlines for cars, chairs, cups and bottles. With as many as 12 peaks per view and a one-to-one box test, the priority set yielded plausible locations for just 2 of 25 cars, 3 of 53 chairs, 3 of 54 cups and 1 of 24 bottles. These were measurements of search coverage. None counted as labels. The chair, cup and bottle trials had many false alarms outside their fitting set. They remain excluded from the new automatic path.

The [diagnostic](audit_lineup.py) replays the revised car search in both directions. It found a candidate rectangle for four of the 25 cars. The whole-scene check left two, both with a nearby peak in the opposite orientation. Neither passed the remaining outline and support checks. Even a perfect choice among the current raw rectangles would still miss 21 cars in that group. The new table path found three of 18 boxes there. Two also passed the mask test.

## What the encoder measures

The [offline fitting code](measure_lineup.py) uses newly marked regions in RGB photographs. Manual marks, image IDs and the local fitting list stay outside the inference path. No frozen classifier, segmentation service, image filename or COCO label is an input to the runtime rules.

The [car search](lineup_shape.py) uses 146 manual boxes from 79 photos, including 105 additional boxes from three separate visual surveys. Two fitted templates score an arrangement of oriented edges at different scales. A local check compares opposed flanks, cabin boundaries and the transition to the road. Its 120 small trees were fitted on 16,045 observations from 648 fitting photos, including 884 positive samples with multiple positions around a mark. Unmarked candidates can contain overlooked cars. The measured support must persist below the body to reject shapes embedded in the side of a larger vehicle. Both horizontal directions must have compatible peaks. Nearby positions and scales vote on the extent of the outline. Each candidate is smoothed independently. The original trial let neighboring samples affect a border row. The current code pads each sample and includes a batch independence test.

The [table search](setting_shape.py) uses 216 manual support extents across the original 1,965 fitting images. Of these, 103 showed meal settings, 88 desks and 25 other surfaces. The rule compares the texture inside and outside projected rims. It requires distinct settings spread along a common surface, evidence of a raised rim, and a change in edge structure toward the far side. A large isolated round object is insufficient. The table goes behind the other geometry. Existing parent links shift together. A visible cup can stay fixed when its supporting surface is moved.

## Remaining errors

Eight photos gained their first visible name. Six gained a correct joint match. **2,076 photos still have no visible name**, containing 11,461 individual instances. Of 31,702 missed instances, 7,611 belong to 38 categories with no predictions anywhere. A further 20,018 have no candidate of the right class in their own photograph. There are 4,016 location or count failures and 57 cases with only experimental candidates.

The supplemental audit remains at 42 of 441 reviewed regions with 365 missing roles, 21 unmatched outlines and 13 incorrect parent links. The separate 24-photo review has seven matches among 239 regions. Of 331 crowd groups, three have proposals, one has a matching box and none has a matching visible mask. Across all individual objects, the encoder correctly identifies 14 of 1,264 cars and 10 of 640 dining tables.

## Reproduction

Run from `latent_programs` with the local image inventory. The training command needs SciPy and scikit-learn. The encoder uses only the exported [measurements and threshold tables](../run/shared_vocab/lineup_votes.json). The audit takes the previous and current result directories and reads COCO references after proposal extraction.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m shared_vocab.measure_lineup /tmp/lineup_votes.json
python3 -m unittest shared_vocab.test_lineup_shape
python3 -m shared_vocab.audit_lineup /workspace/selection/near /workspace/selection/objects
```

The scorecard uses the fixed 160-pixel audit frames. The normal `Observer.encode` path also reads the full-size source where available. On all 18 changed photos the two paths gave the same counts of cars and tables. Seventeen had identical saved car and table geometry. On 89999, three roof coordinates differed by one integer unit. Complete latents agreed on 13 of 18. The full observer added a canopy on 87980 and 97589 and a curtain on 89999. Its extra curtain label in a street scene is suspect. The other two differences preserved the same set of roles.

The final pass replayed proposals on all 4,932 frames and regenerated the earlier, selected and experimental latents on 111 frames, including every frame with a new proposal. All comparisons against the corresponding stored audit data passed. There were zero proposals from these new rules on 240 flat, striped, checkerboard, ring, noise and shuffled-image controls. Both tests check consistency or false alarms on specific inputs. Neither gives independent estimates of natural-image accuracy.
