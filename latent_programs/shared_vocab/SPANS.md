# Bed outlines and the cost of fitting on the evaluation set

[Counts and comparisons](../run/shared_vocab/fronds.json) · [Previous surface study](PLANES.md) · [Scoring protocol](COVERAGE.md)

The encoder can move a bed while keeping a window, a wall or the occupant in place. The new rule added 89 bed outlines. **42 passed both localization tests and 47 did not.** This gain is heavily concentrated in photos used to fit the rule.

## What changed across the collection

The 4,932 photographs contain 33,078 individual COCO annotations. A joint match requires the correct class, a box and a visible mask that both reach 0.50 intersection over union with the same instance, and one-to-one assignment. The inventory uses the automatic structural path. Raw proposals, unverified review marks and crowd groups never enter the match count.

| Check | Earlier | Current | Current recall | Current precision | Matches after integer JSON replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,626 | 1,683 | 5.09% | 64.66% | 1,674 |
| Visible mask | 1,480 | 1,523 | 4.60% | 58.51% | 1,516 |
| Both | 1,376 | 1,418 | 4.29% | 54.48% | 1,410 |

All 42 additional joint matches survived quantization. None of the previous joint matches was lost. The total number of object predictions rose from 2,514 to 2,603. Precision fell from 54.73%. There are 31,660 misses and 1,185 unmatched predictions. The current bed total, including four earlier matches, is 46 of 205 from 93 predictions.

* In the original 35, joint matches rose from 39 to 42 of 240. In the previous 26 lowest-coverage photographs the encoder still missed all 753 annotated objects, including eight beds.
* Photos without any visible name fell from 1,803 to 1,773. Only 15 of the 30 newly named photos have a verified new object. There are 1,075 photos with a joint match and 89 with all individual targets matched and no extra prediction.
* The supplemental reviews remain at 44 of 441 and 9 of 239. Only two of 331 crowd groups have at least half their area covered. That check alone cannot certify a correct group label.

## Transfer

Three agents independently inspected separate sets of 1,100 shuffled photos without annotation overlays. They marked 98 beds and 91 open canopies. Their [box records](../run/shared_vocab/span_marks.json) use left, top, right and bottom in tenths of image width and height. Ambiguous or omitted instances create noise in the negatives.

The fitting pool excludes the original 35 and the 26 previous priority cases. I inspected another 500 photos while setting thresholds. The remaining 1,071 were held aside for this addition. Other experiments have used these photos. The subsets are disjoint except for the full total and the diagnostic refit.

| Photos | Annotated beds | New predictions | New joint matches | Same-box rectangle matches |
| --- | ---: | ---: | ---: | ---: |
| Fitting pool of 3,300 | 148 | 74 | 36 | 34 |
| Original 35 | 6 | 3 | 3 | 2 |
| Priority 26 | 8 | 0 | 0 | 0 |
| Inspected 500 | 13 | 1 | 1 | 1 |
| Separate 1,071 | 30 | 11 | 2 | 2 |
| All 4,932 | 205 | 89 | 42 | 39 |
| Four-fold refit on the 3,300 | 148 | 30 | 5 | 4 |

The four-fold check held out each quarter when fitting the bed-specific scene score, local checks and motif weights. It kept the unsupervised edge dictionary, thresholds and earlier detectors fixed. The 5 matches in this diagnostic replace the fitting pool's 36 for comparison only. They add nothing to the inventory. **The 42 extra matches on the full collection overstate how often the rule will work on new photos.**

For a shape control, I replaced each new polygon with its enclosing rectangle, at the same position in the same scene, preserving all other geometry. This retained 39 matches. The extra contour detail had little effect on the separate sample. The [independent scorer](audit_span.py) can repeat this check from the two archives.

## How an outline is produced

[The fitter](measure_span.py) learns 48 recurring edge arrangements from 75,000 image patches in 600 fitting photos. [The descriptor](edge_words.py) measures changes in orientation in four-by-four groups of cells at three scales. It pools counts and deviations within each group across broad regions of an image. A regularized linear fit scores the arrangement. It receives no image ID, category annotation, color name or external model at inference.

[The detector](span_shape.py) combines that score with an independent room-layout estimate and local tree votes on a 12 by 12 grid. The local targets are approximate boxes. This limits how well the detector can infer fine contours. A horizontal transition can extend a low-texture foreground. A gap may be bridged between patches reaching the same depth on opposite sides. Weak scene evidence on this path requires an independently located wall and window. The resulting contour becomes one fabric piece in front of the wall and behind the foreground. Its form gives a default material. There are no separate pillows, sheets, bedposts or person-to-bed support relations in this addition.

The [shared parameters](../run/shared_vocab/span_votes.json) use 218,002 bytes. The input patches, source image, training marks and score grids are absent from the editable scene. Each accepted outline adds at most 12 vertices. It occupies one slot in the existing 96-piece budget.

## Diagnostic examples

| Photo | Box IoU | Mask IoU | Finding |
| --- | ---: | ---: | --- |
| 49573 | 0.970 | 0.838 | A broad foreground lies beneath the TV. A rectangle works equally well. |
| 64463 | 0.685 | 0.508 | Joining the flanks under the window barely passes. A rectangle fails the mask check. |
| 66253 | 0.761 | 0.652 | The outline includes some wall above the quilt. |
| 87230 | 0.884 | 0.554 | The new room passes, but the headboard has no independent binding. |
| 89555 | 0.730 | 0.638 | The partially visible bed passes. The animal is still missing. |
| 99785 | 0.623 | Below 0.50 | The contour covers too much wall behind the children. |
| 101223 | No match | No match | The wing and mountains are mistaken for a bed. |

For each of the 89 new predictions I changed the input and compared the corresponding outline after undoing any reflection. With an overlap requirement of 0.50, horizontal reflection preserved 62 outlines including 27 matches. Intensity inversion preserved 58 including 28 matches. Reducing contrast to 72% preserved 75 including 40 matches. Requiring agreement under all three changes kept only 24 matches in 47 predictions. This is a diagnostic. The normal encoder makes a single pass.

The umbrella experiment tested arc normals on the crest and lower rim and then measured contrast along and across the candidate fabric. In 26 priority photos the revised search reached only 6 of 67 boxes among the top 30 candidates per image. Equalizing negative sampling across images still left faces, bowls and signs among the leading proposals. The experimental search is excluded from inference. Earlier umbrella rules remain in place.

## Editing and replay

This manually specified scene bypasses perception. The shift moves the bed while leaving the wall fixed. The same operation works on detected pieces by name.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"form": "plaster", "role": "wall", "outline": [0,0,256,0,256,168,0,168]},
        {"form": "fabric", "role": "bed", "outline": [12,216,48,104,188,112,240,220]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "bed", move=[0, 20]))
```

The five automatic edits in the evidence archive moved only the selected bed. Full-resolution Observer calls produced identical JSON in 12 of 18 comparisons. In 19888 the Observer matched a catalog bed and skipped the room pass, so the wall disappeared. The other five differences retained the same roles. The inventory measures the 160-pixel structural path throughout.

Recomputing the room score from uncached inputs changed 239 linear coefficients by one unit of 0.00001. The motif centers, motif weights and local thresholds were identical. The maximum score change across all 4,932 frames was 0.00068. All proposal decisions and contours were unchanged. Fresh integrated replay on 163 photos reproduced the three audit modes. The independent archive scorer preserved every match. Rounding the stored evidence polygons to three decimals changed two mask overlaps in photo 24457 by at most 0.0002.

From the latent_programs directory, the fitter needs the local photo cache and compilation requires the vocabulary files. Scoring reads reference geometry only after the two automatic archives are complete.

```sh
python3 -B -m shared_vocab.measure_span --workers 2 /tmp/span_votes.json
python3 -B -m shared_vocab.audit_span /workspace/selection/planes/automatic.zip /workspace/selection/fronds/automatic.zip cache/coverage/all.json /tmp/bed_control.json
python3 -B -m unittest shared_vocab.test_span_shape
```
