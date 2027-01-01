# Can the encoder find an outline before it knows the name?

The [sixth semantic audit](CONTEXT.md) leaves 3,086 photos without visible labels. This separate experiment asks whether an unnamed proposal could fit a missed object if a perfect selector could choose the right polygon. **No additional automatic detections are credited.** The shape search produces alternatives for investigation. They can overlap or contradict one another.

## Finding the boundary

[outline_search.py](outline_search.py) searches an unpadded grayscale working frame with a maximum side of 160 pixels. Six combinations of smoothing, edge thresholds and gap widths trace both connected edge regions and the spaces between them. Each polygon has at most 12 vertices. The search compares bounding boxes with an overlap threshold of 0.72. It prefers outlines that recur across multiple settings, with a smaller preference for large areas. It keeps at most 96 distinct candidates per frame. This is a programmed rule. It uses no category information, pretrained features, filenames or review records to choose shapes.

The [evaluator](audit_outlines.py) converts candidates to unnamed panel pieces using the same 256-unit editable latent and projects them back into the working frame. It scores individual footprints in isolation. The normal automatic audit instead uses names, attachments and visible area after occlusion. The JavaScript compiler checked all 4,932 candidate sets and reported zero named bindings. Repeating the search reproduced the candidate file byte for byte.

One-to-one assignments maximize the number of overlaps at IoU of at least 0.50. Matching ignores names and tests boxes and masks independently. One candidate can claim at most one target within each evaluation set. Only the evaluator sees the answers. The control rotates the same projected proposals 180 degrees around the frame center without moving the targets. It preserves count, size and shape complexity, and can still match centered or symmetric objects.

| Set | Regions | Best mask matches in first ten | Best matches using all proposals | Rotated control |
| --- | ---: | ---: | ---: | ---: |
| All individual COCO instances | 33,078 | 1,412 | 2,825 | 628 |
| Individuals in photos without names | 19,182 | 922 | 1,770 | 403 |
| Individuals in original 35 | 240 | 7 | 16 | 8 |
| Original supplemental regions | 441 | 39 | 83 | 16 |
| Further review of 24 blank scenes | 239 | 28 | 42 | 16 |
| COCO crowds counted as groups | 331 | 4 | 4 | 4 |

The rows overlap. The search generated 359,099 proposals. Only 2,825 could be selected for an individual mask match, even allowing the evaluator to choose. Of those, 82 refer to instances with a mask hit from the main encoder. The other 2,743 include 503 people, 127 chairs, 103 dining tables and 86 cups. In the other direction, 517 real automatic mask hits had no corresponding match through this search. Crowds use the full decoded group mask resized by area and thresholded at half occupancy. The control ties the real proposals there. All crowds remain open.

See the [breakdown](../run/shared_vocab/outline_audit.json) for each class. In 1,264 of the 3,086 blank photos the evaluator can find at least one unnamed shape that fits a COCO mask. In the other 1,822 a better name selector alone cannot recover an object from this particular bank at this threshold.

## Additional omissions

Three agents each inspected eight shuffled photos with ruler ticks and no predictions. The sample covered the first 18 blank photos in the sixth review queue, ordered by unresolved instance count, and the next six blank photos with crowd annotations. It is deliberately biased toward busy scenes. The [239 approximate regions](../run/shared_vocab/omissions24.json) are independent of the [original 441](../run/shared_vocab/scene_notes35.json). The added review is partial. Each row gives the role, kind, geometry in source pixels and, for a part, the parent role. Coordinates are polygon vertices or opposite corners for a rectangle. Group marks describe a visible collection without implying an individual count. They are independent of COCO's crowd categories.

| Type | Marked | Candidates that fit | Rotated control |
| --- | ---: | ---: | ---: |
| Background | 51 | 20 | 6 |
| Object | 87 | 16 | 6 |
| Part | 65 | 3 | 2 |
| Group | 36 | 3 | 2 |

The actual semantic audit misses all 239 roles in these previously blank scenes. The agents were least certain about overlapping bags, small kitchen fixtures, produce varieties, distant seats, vehicles and crowds. The numbers measure agreement with their estimates. They establish neither exhaustive coverage nor a new vocabulary.

* In 13417 the first and fourth proposals fit two ceiling lights at 0.90 and 0.87. The person is missing.
* In 88759 the washer has a match at 0.88. The first proposal follows the smaller inner window. It covers 257 pixels of the 518-pixel door estimate, or 0.496 IoU, before and after rounding. It remains a miss. The next structural test should distinguish a rim from its inset by looking for another aligned enclosing boundary.
* In 22222 and 90744 no proposal reaches the threshold for the ten reviewed regions in either scene. The crossing, umbrellas, bins and produce show why an object can need several connected pieces.
* In 1573 two oven doors match at 0.62 and 0.94. Their ranks are 9 and 34. The search still needs a way to select and bind the doors to an appliance using local evidence.

## Reproduction

Use the local research checkout and [inventory caches](COVERAGE.md#reproduce-the-audit). Set `audit` to the directory of the sixth semantic run and `study` to a new output directory. The annotation cache is used only by the second module.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$study"
python3 -B -m shared_vocab.outline_search "$study/proposals.jsonl"
python3 -B -m shared_vocab.audit_outlines "$audit" "$study/proposals.jsonl" cache/coverage/all.json "$study"
python3 -B -m unittest shared_vocab.test_outline_search
```

Rows in proposals.jsonl contain the photo key, viewport and proposals. Each proposal stores the number of supporting settings, the chosen setting index and integer pixel indices. Add 0.5 to recover pixel centers. In scores.jsonl each match triple gives the zero-based proposal index, zero-based index in that row's target IDs and rounded IoU. Thresholding uses unrounded values. The review.json file records the 59 reviewed candidate sets and their measurements. Its scene entries are deliberately unnamed.
