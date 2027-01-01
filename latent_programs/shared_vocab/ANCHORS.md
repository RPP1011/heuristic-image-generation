# Finding displays in cluttered scenes

[Full results](../run/shared_vocab/anchors.json) · [Previous run](ROWS.md) · [Scoring protocol](COVERAGE.md)

## How many objects are right?

The automatic structural encoder now matches **1,250 of 33,078 non-crowd objects** in 4,932 local photographs. Of 2,328 predictions, 1,078 fail at least one check. That gives 3.78% recall, 53.69% precision and 7.06% F1. A joint match requires the same prediction to be assigned to the same reference in independent one-to-one box and visible-mask tests. Both require the correct class and at least 0.50 intersection over union. These are development measurements. The photographs have been examined repeatedly during rule development.

| Check | Previous hits | Hits | Recall | Precision | Hits after integer replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,450 | 1,488 | 4.50% | 63.92% | 1,479 |
| Visible mask | 1,307 | 1,346 | 4.07% | 57.82% | 1,341 |
| Both | 1,212 | 1,250 | 3.78% | 53.69% | 1,244 |

All 38 new joint matches survive integer replay. No previous joint match was lost in either comparison. Across the entire inventory, rounding loses 16 and gains 10. The number of photos with any joint match rises from 917 to 943. Only 74 photos match all annotated individuals without an extra detection. Those 74 may still be missing background regions, parts or unannotated objects.

The number of photographs with no visible automatic name falls from 2,168 to 2,152. Of the sixteen newly named photographs, fourteen gained a correct individual object. The 2,152 remaining unnamed photographs contain 12,078 individual references. The rule set predicts 41 of 80 classes. The 39 classes without proposals account for 7,855 missed instances. In another 20,210 cases, a class has been proposed elsewhere in the inventory but is missing in the relevant photo.

| Partition | Photos | Objects | Prior hits | Hits | Additional hits / predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitting pool | 1,965 | 11,686 | 476 | 501 | 25 / 31 |
| Outside this fit | 2,967 | 21,392 | 736 | 749 | 13 / 20 |
| Original 35, included in the preceding row | 35 | 240 | 38 | 38 | 0 / 0 |

The outside pool informed visual inspection and threshold choices. It cannot establish performance on unseen photographs. The 35-photo structural review remains at 42 of 441 regions. There are 365 missing roles, 21 unmatched outlines and 13 parent mismatches. The 24-photo omissions audit remains at seven of 239. The separate 331 crowd groups have three group proposals, one matching box and no matching mask.

## Where recognition failed

Three agents inspected shuffled, unannotated full photographs from the fitting pool and measured 507 regions across 340 photos. They marked 96 vehicles, 173 animal heads, 72 TVs or monitors, 70 open laptops, 69 laptop lids and 27 separate keyboards. Head marks cover only the head. A laptop and its lid can have separate overlapping regions. These marks are fitting evidence. They never enter runtime inference or the match counts.

An initial search tried to reuse one grid of local edge orientations at thirteen sizes. It learned symmetric linear votes from the new measurements, then repeated the fit twice with distracting peaks as negative examples. The highest ranked results included a motorcycle for a long vehicle and a sofa cushion for a display. Among the top ten frontal cat and dog peaks outside the fitting pool, neither set contained a photo with the corresponding COCO animal class. The generic scan remains an offline experiment. Its results warrant no new animal or vehicle labels.

A separate test isolated candidate generation. The narrow quadrilateral search found a fitting contour in 26 monitor photos and 19 laptop lid photos. Allowing smaller frames, closing short gaps and testing additional thresholds increased those counts to 34 and 26. A fitting contour here means a bounding box overlap above 0.45 with a direct panel mark. Several contours can explain the same panel. This diagnostic is distinct from the one-to-one 0.50 tests above.

## How a screen becomes a scene

1. Search for convex quadrilaterals in the unpadded 160-pixel grayscale photograph. Measure the four bezel transitions separately. Compare the picture, surrounding area and support beneath it.
2. Apply fitted linear votes and lists of single-measurement threshold tests. The local checks estimate evidence for a display, a laptop lid and a stationary monitor. A separate context check summarizes edge changes across the full scene. It can veto a local candidate and cannot supply coordinates. Strong vertical bars and nearly featureless bright openings count against the display.
3. For a laptop, measure the projecting deck under its hinge. Where one side is obscured, search for a shared front edge beneath it. An independent texture test can add a keyboard. A separate stem and base test can add a monitor stand.
4. Suppress competing detections at the same center and keep neighboring screens. Remove an anonymous panel when its geometry is already explained by the device. Reconnect child indices after removals. Store editable polygons with named parent and child roles. The latent contains no image tiles, edge maps, review marks or reference IDs.

The number of joint TV or monitor matches rose from 16 of 20 proposals to 39 of 55. Laptop matches rose from 10 of 10 to 25 of 26. In 66853, three laptops and a television each own a separate display. In 93402, the adjacent laptop and monitor can be moved independently. In 100586, the leftmost monitor remains missing. In 99498, two groups of phones produce false TV labels. In 25846, the top-down view of a laptop deck is mistaken for a screen. Overlapping rectangles alone are insufficient to distinguish these surfaces.

## Checks and reproduction

The screen rule produced 72 proposals on 53 photos before resolving conflicts with the existing scene. Of those original proposals, 68 reappeared under horizontal reflection, 59 under a 10% intensity increase and 39 after a 3 by 3 Gaussian blur with sigma 0.65. All three controls ran on all 4,932 photos and require a one-to-one same-role box overlap of at least 0.50 after mapping back to the original coordinates. This measures repeatability, independent of correctness.

The audit reused unchanged earlier measurements and ran the complete structural pass again on the 53 candidate photos. A fresh comparison on 147 photos covered those 53, the original 35, the previous 26 lowest-coverage cases and a random sample of unaffected photos. Saved and fresh latents agreed in all three modes. Five edits checked moved and stationary pieces individually.

The separate full observer reproduced 12 of the 18 sampled structural latents exactly. It also found a wall in 97964 and a canopy in 100586. The other four differences preserved the sets of named roles. The structural numbers above apply to the automatic audit path.

Rebuilding the table requires the local fitting images. The runtime needs only the fitted display table for this detector. The accuracy command reads the extracted evidence directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_bezel /tmp/bezel.json
cmp /tmp/bezel.json run/shared_vocab/bezel_votes.json
python3 -B -m unittest shared_vocab.test_anchor_shape
python3 -B -m shared_vocab.accuracy /path/to/evidence
```
