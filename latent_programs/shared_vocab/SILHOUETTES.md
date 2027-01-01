# People, birds, chairs and rackets

[Inventory and controls](../run/shared_vocab/silhouettes.json) · [Previous measurements](TRANSIT.md) · [Protocol](COVERAGE.md)

In photo 54163 the encoder now places the catcher and batter independently. Moving the catcher moves the head and upper body, leaving the batter in place. The catcher still has no measured legs. Passing an object test is compatible with substantial omissions.

## Results on the local inventory

Evaluate 33,078 non-crowd instances across all 4,932 local COCO photographs. Assign each prediction to at most one same-class reference at intersection over union of 0.50 or higher. Use the visible silhouette after occlusion for the mask, including attached pieces. A joint hit requires the same prediction to match the same reference in the separate box and mask assignments. All results are development measurements. Photos in every split have informed rule choices.

| Metric | Earlier | Current | Current recall | Current precision | Integer replay hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boxes | 956 | 1,041 | 3.15% | 60.03% | 1,039 |
| Visible masks | 848 | 920 | 2.78% | 53.06% | 917 |
| Both on the same object | 779 | 846 | 2.56% | 48.79% | 845 |

There are 1,734 automatic object proposals, up from 1,596. Every earlier box and mask match survived. Integer replay loses eight joint matches and gains seven. Of the 85 newly named photos, 55 have a box match, 48 a mask match and 44 a joint match. In total 1,224 photos have a scored proposal, 677 have a joint match and 64 have every individual object matched on both tests. Requiring no extra predictions leaves 59 photos, up from 55. This test omits structural details, crowds and backgrounds.

The 2,828 photos with no visible name contain 16,991 individual objects, including 4,389 people and 764 chairs. Across the whole inventory, 14,140 objects belong to the 54 classes with no proposals. The first 35 photos improved from 35 to 36 box matches and 31 to 32 masks among 240 objects. The stricter supplemental review remains at 28 of 441. The 24 busy scenes still have five matches among 239 reviewed regions. Three proposed book groups yield one box and zero masks among 331 crowds.

| Search | New proposals | New boxes | New masks | Total class targets |
| --- | ---: | ---: | ---: | ---: |
| Head and body context | 125 | 72 | 59 | 9,181 |
| Bird contour | 5 | 5 | 5 | 460 |
| Slatted chair | 4 | 4 | 4 | 1,473 |
| Tennis racket | 4 | 4 | 4 | 148 |

The 2,932 additional, confirmation and extension photos gained 47 boxes and 40 masks across 81 additional proposals. None supplied examples to the new head fit. No frozen model or paid service was used.

## Separating recognition from body extent

Replaying the earlier top five candidate peaks per photo found 296 unnamed photos where at least one rejected candidate could produce a matching person mask. This is a diagnostic upper bound for that particular set of poses. The everyday search still checks all distinct peaks above its floor.

1. **Training observations.** Rank peaks from the development and reserved photos excluding the original 35. In 1,440 local views centered on automatic peaks, manually classify 592 as heads, 688 as distractors and set aside 160 uncertain cases. Add 1,125 random lower-ranked peaks as noisy negatives. The [2,405 training positions](../run/shared_vocab/outline_samples.json) span 1,321 frames. Each row records image ID, center x, center y, width and judgment. The judgments are 1 for a head, −1 for a reviewed distractor and −2 for a sampled distractor. No COCO class or mask enters this fit. The separate head audit never supplies votes.
2. **Shared measurements.** The [profile rule](outline_shape.py) evaluates direction, stability across scales, crown, jaw and shoulder responses, opposing contrast across the trunk, repetition around the candidate and symmetric directional cells. Each candidate uses 1,057 scalar measurements. The [offline fit](measure_outline.py) learns regularized linear weights and 192 weighted threshold comparisons. Inference reads only [shared numerical coefficients](../run/shared_vocab/outline_votes.json) for this new score. Each observation enters as an unpadded image. No lookup by identity or saved crop occurs.
3. **Controls.** On the strongest 200 remaining candidate windows outside fitting, the initial geometric ranking produced 64 box and 51 mask overlaps. Combining the learned context and directional features yielded 87 and 71. These ranking diagnostics permit repeated targets. The inventory uses one-to-one matching. The final admission cutoff is 1.7 when the lower frame edge is less than 4.35 head widths below the center and 2.6 otherwise. Both cutoffs were chosen during development.
4. **Extent.** With the same 125 admitted heads, using the original torso scale produced 64 box, 51 mask and 46 joint matches. For candidates lacking a supported stance, keep the head fixed and refit the body contours at 1.18 times the original width. This gives 72, 59 and 54. In the cropped subset one fewer box passes and two more masks pass. In 101065 the visible arms and lower legs remain missing.
5. **Conflict.** In 99443 the added person covered two clock faces, losing both earlier matches. Apply the existing two-dial exclusion to this new person rule. Both centers must fall inside the proposed torso and each face must span more than 30% of its width. This restored both matches. A separate neighboring person survives the synthetic control. In 91045 two people match but an older third outline still duplicates part of the pair. Two stuffed bears in 90520 also confuse the person searches.

Three reviewers examined unmarked photographs with rulers. The [72-photo survey](../run/shared_vocab/outline_review.json) mixes selected candidates and controls. It tests center distance within 35% of head width and a width ratio from 0.60 to 1.50. Of 260 marked heads, 67 match among 93 predictions. The new rule contributes 43 matches from 61 predictions, including 30 of 44 outside the new fit. Multiple centers match in ten photos among 34 with multiple marks. In 97861 the 32 tiny crowd estimates are especially uncertain and none matches. These results describe this sample only.

## Structural controls

* **Birds.** Measure the crown, flank, tail and thin bill from the contour. A bounded secondary edge can complete the pale underside. In 35927 the box IoU rose from 0.524 to 0.688 and the mask from 0.510 to 0.816. The legs are still missing. Of 460 birds, 380 are smaller than the current contour filter in at least one dimension.
* **Chairs.** Search for aligned slats terminating on rails. Require separate evidence for the seating plane and legs. The lower rail vetoes the headboard in 99938. The four detections come from three photos, including a repeated scene in 51403. In 54260 only one chair is measured. A sitting person is never required.
* **Rackets.** Fit an oval with periodic texture inside the rim, a fork and a projecting handle. The grid is one editable piece. The original 16-point hoop exceeded the 12-point latent limit. The final 12-point version passes both measures in all four photos. A 320-pixel scan of the 2,932 larger originals finds three additional rackets. An experimental 480-pixel scan introduced a false detection on a clock tower and found no extra matches.

Standalone searches before cross-rule arbitration report proposals, box matches and mask matches in that order. Bird, chair and racket controls cover the inventory. Head controls cover the 72 survey frames, including earlier head proposals before duplicate suppression. A half turn gives four person proposals with one box and zero mask matches.

| Rule | Original | Reflected | Mild blur | 10% gain |
| --- | ---: | ---: | ---: | ---: |
| Person | 78 / 42 / 36 | 57 / 34 / 29 | 49 / 32 / 24 | 75 / 44 / 36 |
| Bird | 5 / 5 / 5 | 5 / 5 / 5 | 4 / 2 / 2 | 4 / 4 / 4 |
| Chair | 4 / 4 / 4 | 2 / 2 / 2 | 3 / 2 / 1 | 1 / 1 / 1 |
| Racket | 4 / 4 / 4 | 4 / 4 / 4 | 1 / 1 / 1 | 3 / 3 / 3 |

## One manual control

The head should move with the bird. Removing the link should leave the head fixed. The chair should remain fixed in both cases.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "bird", "form": "hide", "outline": [24,100,84,88,112,64,120,96,92,120,64,120]},
    {"role": "bird_head", "form": "bark", "parent": 0,
     "outline": [96,64,104,52,120,52,128,64,120,80,104,80]},
    {"role": "chair", "form": "wood", "outline": [168,96,212,96,212,172,168,172]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "bird", move=[16,8]))
```

Automatic edit checks move the catcher in 54163, a head with its beak in 100064, the whole bird in 35927, the left chair in 51403 and the racket in 95533. Each affected transform follows the edit. All unrelated transforms remain fixed. The decoded scenes remain schematic.

## Reproduction

Follow the [inventory procedure](COVERAGE.md#reproduce-the-audit) using the existing image cache. The offline refit uses the top five candidates used to collect judgments and preserves the original scalar precision. Rebuilding from photos reproduced the coefficients byte for byte.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_outline cache/refit.json
cmp cache/refit.json run/shared_vocab/outline_votes.json
python3 -B -m shared_vocab.accuracy "$out" > "$out/accuracy.json"
python3 -B -m shared_vocab.audit_profiles "$out" --outline
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```

All new searches scanned the full inventory, including 25,757 head peaks. The audit reused unaffected measurements and ran the full search directly on 137 frames. Independent three-mode re-encoding agreed on 207 frames before the two-dial fix. Both multi-dial frames were then re-encoded, changing only 99443. JS checked 6,561 automatic and 33,850 reference bindings separately.

The complete observer and the audit now both resize RGB before computing grayscale for the 160-pixel search. This restored the chair in 87629. Twelve of 18 full observer latents agree exactly, with the same measured role sets in 17. In 40971 the catalog path recognizes a bird but skips the measured head, bill and legs. The inventory measures the structural search independently of catalog selection.
