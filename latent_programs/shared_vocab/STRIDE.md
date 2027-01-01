# Person outlines, giraffes, glasses and walls

[Inventory](../run/shared_vocab/stride.json) · [Earlier measurements](SILHOUETTES.md) · [Full protocol](COVERAGE.md)

In 92975 an adult sits behind a child. The finer search recovered the adult's head. The first fit then put both of the adult's legs over the child. Rejecting a pair that crosses a separate head preserved the child's silhouette. Other people, the dogs and much of the background remain unnamed.

## How much is recognized

Each prediction can count once per test. Match an automatic prediction to a same-class non-crowd reference at intersection over union of at least 0.50. Compare the box and the visible mask after occlusion separately. For a joint match both assignments must pair the same prediction and reference. Recall divides hits by 33,078 objects and precision divides by 1,762 predictions. Every split has informed development. These are measurements on the local inventory, with no estimate of accuracy on unseen images.

| Test | Earlier hits | Current hits | Recall | Precision | Hits replaying saved integers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,041 | 1,085 | 3.28% | 61.58% | 1,082 |
| Visible mask | 920 | 975 | 2.95% | 55.33% | 973 |
| Both | 846 | 898 | 2.71% | 50.96% | 898 |

No earlier measured hit was lost. Replaying saved outlines loses seven joint hits and gains seven others. Of 4,932 photos, 710 contain a joint hit, 67 have one for every individual object, and 62 have no extra predictions alongside those matches. That last count excludes any judgment of crowd completeness, parts or backgrounds. A further 2,807 photos have no visible label. Of the 21 newly named photos, 14 have a joint hit. Across the inventory the encoder emitted predictions for 28 of 80 categories. Of 32,180 missed objects, 13,705 belong to the remaining 52 categories.

The original 35 contain 240 objects. Boxes stayed at 36 and masks rose from 32 to 33. The counter in 55398 interrupts the new outline and the mask now passes. The wall in 64463 brought the strict supplemental review to 29 of 441. The separate 24 busy photos still have 5 matches in 239 reviewed regions. The crowd audit remains at one box and zero mask matches among 331 groups. Reviewed regions are only used in evaluation.

## Where the fit broke

* **Second scale.** The existing 320-pixel search on 2,932 larger originals checked 7,957 candidate heads. Reusing its candidates with the 160-pixel context tests produced 65 extra proposals, 29 box matches and 24 mask matches in an isolated diagnostic. Only 20 passed both. Scoring reflections of the same patch barely changed that ranking. The [refinement](stride_shape.py) now requires an especially strong response, a cropped body or a nearby independently measured head of similar width and height in the image. Decisions in this pass cannot support one another. After integration, 22 predictions added 17 box, 16 mask and 15 joint matches. Seven were in previously unnamed frames. Six smaller unheaded outlines were removed because they lay almost entirely inside larger measured figures.
* **Where the body stops.** In 134 partial or failed fits with no legs and plausible head overlap, the outline stopped at least 0.8 head widths early. Blindly extending every silhouette reached through tables, chairs and counters. Inference now checks the local edge directions on both sides below the waist. A transverse edge or the frame limits the continuation. A severe pinch rejects a fit to a narrower object, as in 97530. A widening silhouette needs consistent edge polarity, preventing an extension onto a horse in 94055. In 53339, putting the lower of two overlapping, similarly scaled heads in front restored both masks.
* **Separate legs.** A second family of 420 candidate poses measures both sides of each shin, knee support and sole evidence. Four people gained two individually editable legs. In 101065 the body now passes both tests, but the shins extend beyond the shoes and the reaching arm is missing. A passing person mask cannot establish correct leg geometry.

An agent marked [112 visible people](../run/shared_vocab/stride_review.json) in 30 selected photographs with coordinate rulers and no model output. Each entry gives head center x and y, width, lowest visible body y and number of visible legs. The [audit](audit_stride.py) matched 57 of 64 estimated heads to marks using the existing one-to-one center and size test. Among 23 matched people with a changed lower boundary, 22 improved and one got worse in 95455. Median absolute error dropped from 1.91 to 0.23 head widths. All four new pairs correspond to two marked visible legs. These checks use a small diagnostic sample that includes known failures. The reviewer supplied no training signals or proposals.

## Other searches

| Search | Original | Reflected | Mild blur | 10% gain |
| --- | ---: | ---: | ---: | ---: |
| [Giraffe](giraffe_shape.py) | 6 | 6 | 3 | 5 |
| [Wine glass](stemware_shape.py) | 6 | 6 | 5 | 6 |
| [Backing wall](interior_shape.py) | 13 | 12 | 9 | 11 |

These are standalone proposal counts over 4,932 photos per condition. Every listed giraffe and glass proposal passed both whole-object tests. The variants repeat the same photos. Giraffe recall is 6/165. The rule checks for irregular patches along a neck, then a projecting head and muzzle. The second giraffe in 89121 is missed and its neighbor has only 0.511 mask IoU. Wine glass recall is 6/270. Paired bowl contours, a rim and a narrow stem are required. Only one of the six glasses has a measured foot. In 90569 the stems end at the hands.

Walls have no inventory-wide COCO reference. The rule searches for an exposed backing plane around a supported frame. Manual inspection found plausible but incomplete walls in 13 photographs. Earlier room geometry already covered five of them. Eight wall bindings were added, five in previously blank images. On blur one extra response covers bathroom partitions. No wall enters the individual object score.

## Editing without a source photograph

The following small example bypasses perception. Change the upper neck offset by 16 units horizontally and 8 vertically. The head should follow, with the root transform fixed. Removing the head's parent link keeps the head still. The three pieces reuse standard material forms.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "giraffe", "form": "hide", "outline": [44,216,72,148,108,156,100,216]},
    {"role": "giraffe_neck", "form": "hide", "parent": 0,
     "outline": [72,148,112,60,140,72,108,156]},
    {"role": "giraffe_head", "form": "clay", "parent": 1,
     "outline": [112,60,136,44,192,72,188,92,132,80]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "giraffe neck", move=[16,8]))
```

The automatic examples move a leg in 101065, a neck and head in 92680, one glass in 90569, a television and display in 49573 and one person in 91045. All unrelated transforms remain fixed. The shared decoder still produces schematic outlines. Of 18 examples, 13 full observer latents agree exactly with the structural audit and 17 agree on the roles. In 87248 the observer adds a canopy.

## Reproduction and cost

Run the [inventory procedure](COVERAGE.md#reproduce-the-audit) with the local photos. Save the preceding audit separately to compare the two sets of head matches.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.accuracy "$out" > "$out/accuracy.json"
python3 -B -m shared_vocab.audit_stride "$previous" "$out" > "$out/stride_parts.json"
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```

All new searches ran over their eligible images. The inventory reused unaffected output, re-encoded 310 possible changes and rescored every image. A fresh three-mode replay agreed on 366 photos, including the original 35 and 24 early cases in the low-coverage queue. After resolving the conflicts, 112 candidates were checked again and all 12 changed cases passed a second three-mode replay. JavaScript checked 6,672 automatic bindings and 33,850 reference bindings separately. The isolated fine scan took about 157 seconds on two local CPU workers. No frozen detector or paid service was used.
