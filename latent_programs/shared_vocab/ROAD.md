# Screens, cups, bicycles and pedestrians

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

[Current results](../run/shared_vocab/road.json) · [Earlier results](GATHER.md) · [Matching protocol](COVERAGE.md)

A correct object name can hide a bad part, and a good part can be hidden by an extra surface. In COCO 44138 the encoder localized three displays, yet none of the three monitor masks matched. Dropping duplicate anonymous panels let all three monitors and the laptop pass both tests. Each screen remains editable.

## Inventory

One prediction and one reference can participate in at most one match within each test. Both require the same class and intersection over union of at least 0.50. The mask uses the visible region after occlusion, including attached children. The 331 crowd groups are separate from the 33,078 individual objects. These are development results on repeatedly inspected photographs.

| Across 4,932 photos | Previous | Current |
| --- | ---: | ---: |
| Individual object proposals | 1,455 | 1,516 |
| Box matches | 850 | 895 |
| Mask matches | 744 | 788 |
| Photos with one or more box matches | 664 | 698 |
| Photos where every target box matched | 57 | 58 |
| Photos without any visible name | 2,963 | 2,936 |
| Classes with predictions out of 80 | 20 | 23 |
| Original 35 photos, boxes out of 240 | 33 | 35 |
| Original 35 photos, masks out of 240 | 29 | 31 |
| Supplemental regions with correct role, parent and overlap out of 441 | 26 | 27 |

Box recall is 2.71% and precision is 59.04%. Visible-mask recall is 2.38% and precision is 51.98%. Integer replay of the JSON recovers 894 boxes and 786 masks. Five box matches disappear and four appear. Eight mask matches disappear and six appear. In the measured comparison with the earlier run, no earlier matches disappeared.

Only 20 of the 27 newly named photos gained a verified box, and 18 gained a verified mask. The 2,936 unnamed photos contain 18,005 targets. There are still 15,067 targets whose class has no prediction anywhere and a further 14,861 with no same-class candidate in their own photo. These counts overlap the unnamed-photo count. The three proposed book groups still yield one box and zero crowd mask matches. The audit found 294 sparse masks among 331 groups.

| Rule | Targets | Extra proposals | Extra boxes | Extra masks |
| --- | ---: | ---: | ---: | ---: |
| Monitor or television | 279 | 20 | 16 | 16 |
| Cup | 816 | 6 | 6 | 6 |
| Bicycle | 271 | 5 | 5 | 5 |
| Standing person | 9,181 | 30 | 18 | 17 |

On the 2,932 photos outside the new silhouette fit, box matches rose from 517 to 533 and mask matches from 445 to 462. The 400-photo confirmation subset gained one match on each test. The broader inventory has informed rule design, so these differences describe transfer within the development set.

## Tracing errors

* **Monitor visibility.** A generic four-edge panel could hide the more informative case and display. With all 20 device proposals fixed, the earlier ordering yielded ten box and one mask match. Discard an unlabelled panel only when its convex outline has at least 0.55 IoU with the detected display or TV case. This changed 21 photos including laptop scenes. In 3823, the monitor and laptop both match, and the newly recovered inner display has 0.9025 overlap in the supplemental review. In 89238 a second laptop is still called a television.
* **Cup openings.** The original code measured a projected circle but saved only the near arc. All five rim boxes missed the independently estimated full extent. Keep the measured outer ellipse and give the inner opening its own child outline. All five now match, including after replay. The review informed this fix. It checks extent, leaving rim thickness unverified. The depth below a rim is extrapolated. A view from the side can instead use the aperture of a handle and the taper of the cup.
* **Bicycle view.** A pair of side-on wheel edges with compatible spacing and frame support works on five photos. The two wheels remain filled shapes and the frame is coarse. The front view in 51643 is missed. A bookshelf and bench become false positives under a gain change.
* **Pedestrians.** A head-like peak alone accepts streetlights and branches. An upright template alone accepts tree tips and repeated edges. Require a separate local crown response, an upright orientation advantage, opposing side edges and a drop in contrast below the feet. The legs extrapolate from the measured end of the figure. The bird on a wire in 97201 and the tree in 99540 still pass.

### Learning from earlier proposals

The previous automatic archive supplies 123 standing examples from 106 photos. Each has a head, leg support and a plausible height in head widths. Keep the horizontal foot position, baseline and height. The fit uses the 1,965 development and reserved frames outside the original 35, including background samples. Estimate a 13 by 7 grid of orientation weights from the difference of means and regularized covariance. Mine competing peaks in three rounds. Inference scans eleven scales and reads only the resulting 728 coefficients. It has no access to training photos, per-image landmarks or review files.

A parallel experiment used 27 manually estimated vehicle anchors from 18 photographs. Its strongest candidates included buses, signs and a boat. Only nine of the top 100 car windows outside the seed photos overlapped a car box by half, even allowing reuse of a target. This is a diagnostic ranking. The car branch is excluded from inference.

## Independent part reviews

Reviewers saw shuffled photographs with rulers and no proposals. The samples mix detections and controls, so the rates in this table do not estimate inventory-wide recall. Boxes require a matching part and immediate parent role. Screen and wheel boxes measure only extent.

| Survey | Reviewed | Predicted | Matched | Matched after integer replay |
| --- | ---: | ---: | ---: | ---: |
| Monitor displays, 28 photos | 24 | 20 | 17 | 17 |
| Laptop displays, same 28 | 11 | 4 | 4 | 4 |
| Wheels, 20 photos | 21 | 10 | 10 | 10 |
| Cup rims, same 20 | 8 | 5 | 5 | 5 |
| Handles, same 20 | 4 | 1 | 1 | 1 |

The separate 40-photo head review marks 125 centers, some uncertain in crowds. It requires a center within 35% of the estimated head width and a plausible diameter. Total matches went from 11 to 26. Only 15 of 30 new heads matched, including 6 of 17 outside the fitting set. Multiple centers matched in three photos, while 23 photos had multiple marks. There is still a large gap in group scenes.

The standalone monitor, cup and bicycle rules proposed 20, 6 and 5 objects across all photos. Mirroring preserved these counts. Blur reduced them to 14, 5 and 3. Raising intensity by 10% gave 22, 5 and 7. On the 40-photo head sample the standalone pedestrian rule found 27 matching person boxes, 24 after mirroring, 12 after blur and 2 after a half turn. These controls precede duplicate suppression and occlusion.

## One hand-written edit

Move a case and its display together. Removing the parent key leaves the display fixed. The third piece must stay fixed in both runs.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "tv", "form": "frame", "outline": [32,32,136,32,136,104,32,104]},
    {"role": "display", "form": "panel", "parent": 0,
     "outline": [40,40,128,40,128,96,40,96]},
    {"role": "chair", "form": "wood", "outline": [168,96,212,96,212,172,168,172]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "tv", move=[16,8]))
```

Five automatically constructed scenes test the same operation on the center monitor of 44138, the display alone in 3823, a mug and handle in 42735, a bicycle with two wheels in 97321 and a standing person in 101100. The decoder remains schematic.

## Reproduce

Follow the [inventory procedure](COVERAGE.md#reproduce-the-audit) with the existing image cache. The working image is unpadded with a 160-pixel long side. The earlier 320-pixel search remains available on 2,932 photographs. Unchanged measurements were reused. Fresh three-mode re-encoding agreed on all 168 rechecked frames including the original 35. On 17 examples using the full observer and the largest available input, ten latents agreed exactly and 14 had identical role sets. Background labels differed in 90103, 95418 and 99540. The JavaScript compiler checked 6,024 automatic bindings and 33,850 separate reference bindings.

```sh
python3 -B -m shared_vocab.measure_traffic /tmp/pedestrian.json --automatic "$previous/automatic.zip"
cmp /tmp/pedestrian.json run/shared_vocab/pedestrian_votes.json
python3 -B -m shared_vocab.accuracy "$out"
python3 -B -m shared_vocab.audit_road "$out"
python3 -B -m shared_vocab.audit_profiles "$out" --road
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```

Use the previous automatic archive from the small-figure and row experiment for the first command. Omitting the optional archive uses the saved landmark triples. Both routes reproduced identical weights.
