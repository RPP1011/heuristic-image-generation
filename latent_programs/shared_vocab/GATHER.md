# Small figures, repeated objects and crowd masks

Move a single chair out of a row and keep the other seats fixed. Move several rows of books together without filling the gaps between shelves. Both operations use the same parent indices as a person with a head and two legs.

## What the encoder finds

[Inventory report](../run/shared_vocab/gather.json) · [Previous measurement](UPRIGHT.md) · [Matching protocol](COVERAGE.md)

| Full inventory | Previous | Current |
| --- | ---: | ---: |
| Photos without a visible named piece among 4,932 | 2,995 | 2,963 |
| Individual COCO predictions | 1,400 | 1,455 |
| One-to-one box matches among 33,078 | 815 | 850 |
| Visible mask matches among 33,078 | 713 | 744 |
| Photos with a box match | 636 | 664 |
| Photos with all non-crowd boxes matched | 57 | 57 |
| Box and mask hits among 240 objects in the original 35 | 33 / 29 | 33 / 29 |
| Strict supplemental region matches among 441 | 26 | 26 |
| Additional region matches in 24 busy scenes among 239 | 4 | 5 |

At the same-class threshold of 0.50 intersection over union, box precision is 58.42% and recall is 2.57%. Visible mask precision is 51.13% and recall is 2.25%. There are 605 unmatched box proposals and 711 unmatched mask proposals. All earlier matched instances retained their matches. Quantizing the new outlines to the editable 256-unit scene loses four box matches and gains four. It loses seven mask matches and gains five.

This is a development inventory. It has been used repeatedly to inspect failures and adjust rules. It gives no independent estimate of transfer. The [accuracy report](accuracy.py) compares predictions only to non-crowd instances. It excludes corrections, supplemental notes, parts and background from the COCO totals. Only 20 of 80 classes have any individual predictions. The other 60 account for 16,433 objects. A further 13,611 objects lack a same-class candidate in their own photo, 62 have only experimental candidates and 2,122 lack a matching box despite a same-class proposal. The 2,963 photos with no visible name contain 18,177 objects, including 4,745 people. Of the 32 newly named photos, 20 have a matching box and 18 have a matching mask.

## What changed

* [Small people](gather_shape.py). An early search grouped peaks of similar width and height. Trees against the sky and repeated edges around traffic lights also formed rows. Agreement across two resolutions preserved false claims on trees and a clock tower. The new pass tests each figure independently at five head widths, comparing opposite edge polarities across both flanks with those at the center and outside. These paired boundaries must continue down the legs and weaken above the head. It uses the same local directional votes, shoulder fit and stance as the larger profiles. A repeated head keeps one owner. Adding 50 people gained 31 boxes and 26 masks. A clock tower in 101703, a spine beside a clock in 99321 and a detail on a truck in 77399 still pass.
* [Chairs](chair_row_shape.py). Aligned arches also occur on vehicles. Each chair requires its own slats, transverse seat edge and supports. Three chairs in 90122 pass both tests. The chair model overall still has only six matching boxes among 1,473 chairs.
* [Parasols](umbrella_shape.py). The first six closed shapes missed all reference objects. The paired canopy rule measures a taper and a narrow support under the arch. Two canopies in 95559 match visible masks, one matches the box and one also matches a reviewed region. The poles remain unbound. Both the new chair and parasol rules retained all their detections under reflection, mild blur and 10% gain across the inventory. Each has only one positive real scene.
* [Spines](spine_shape.py) and [shelf groups](book_rows.py). Rows must have sustained vertical boundaries with irregular spacing, distinct patterns and their own horizontal support. Adjacent segments share a transform. Eleven segments in 10136, 69768 and 95308 yield three groups. Horizontal reflection loses 10136, blur loses all groups and gain preserves them. Some geometry extends onto dividers or a foreground subject. No individual book is counted.

## Independent checks and omissions

Two reviewers marked 399 head locations on 70 shuffled photographs with pixel rulers, including the 50 likely additions, eight competing candidates and 12 other controls. The [head audit](audit_profiles.py) requires a center error within 35% of the marked width and a width ratio of 0.60 to 1.50. Matched centers rise from 35 of 39 predictions to 68 of 89. The new rule matches 33 of 50 heads. Distant groups contain many uncertain marks only a few pixels wide. These estimates say nothing about facial detail. The small-figure search alone, before removing existing claims, matches 34 masks among 62 proposals. The same selected photos give 25 of 44 after reflection, 22 of 28 after blur, 32 of 59 after gain and zero of one upside down.

The [group audit](audit_collections.py) uses explicit group roots, visible child support and one-to-one assignments. It checks all 331 crowd masks and every group proposal, including proposals outside crowd photos. Of these masks, 294 fill less than half of their own tight bounding rectangle. Only the books in 10136 pass the group box test. Their visible mask IoU is 0.290. No group passes the mask test. The 32 crowds with any overlapping individual detection earn no additional credit. All 36 group regions from the busy-scene supplemental review remain pending. The atlas records all 331 comparisons for inspection. Those comparisons do not certify a complete visual review of all omissions.

## Manual control

This scene bypasses perception. The first row anchors a group and the lower row follows it. The chair stays fixed. Removing the parent field from the second piece leaves it behind on the same edit.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "book_group", "form": "paper", "outline": [32,32,100,32,100,56,32,56]},
    {"role": "book_row", "form": "paper", "parent": 0,
     "outline": [28,72,100,72,100,96,28,96]},
    {"role": "chair", "form": "wood", "outline": [152,104,196,104,196,180,152,180]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "book group", move=[16,8]))
```

Five automatic controls check every affected and unaffected transform. They lift the center chair of 90122, lift the left canopy in 95559, shift all four measured segments in 10136, shift one row in 69768 and move the figure with both legs and head in 70702. The output is schematic. The rest of the beach in 70702 remains unnamed.

## Reproduction

Run the [inventory procedure](COVERAGE.md#reproduce-the-audit) from the same cache and then use the following checks. Inference consumes the unpadded image. Scoring runs afterward. The audit uses a working frame of 160 pixels on the long side and preserves the earlier extra search at 320 pixels on 2,932 photos with larger originals. Unchanged measurements were reused. Fresh three-mode encodings matched on all 220 rechecked photos, including all changed cases and the original 35. A separate observer check used the largest available image for all measurements. Of 51 comparisons, 44 had identical latents and 49 had identical named role sets. The full observer added a spurious canopy to 90122 and a canopy and wall to 101703. The JavaScript compiler validated 5,832 automatic bindings and 33,850 separate reference bindings.

```sh
python3 -B -m shared_vocab.accuracy "$out"
python3 -B -m shared_vocab.audit_collections "$archive" "$out"
python3 -B -m shared_vocab.audit_profiles "$out" --gather
python3 -B -m shared_vocab.review_parts "$out/automatic.zip" "$out/additional.json" --sample omissions24
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```
