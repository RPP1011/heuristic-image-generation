# Constructing a missing display

The [child grammar](child_grammar.py) asks whether an ordered parent contour can supply a missing display and whether the photograph supports that placement. It is an experiment. Every one of the 26 TV and 16 laptop parents in development already has a display in the automatic rows. Hiding those children tests completion. A second experiment starts from anonymous RGB frames and tests for missing displays without using those parent detections.

## What the grammar learns

The [Cawl Inferior learner](https://github.com/RPP1011/cawl-inferior/blob/main/src/rulelab/rewrite.py) projects each output onto reusable argument values and intersects the compatible expressions over demonstrations. Here the arguments are ordered parent vertices. The learner enumerates one-to-one vertex sequences near the demonstrated corners, intersects them by parent vertex count, and abstains if the common expression is ambiguous. Each child corner then moves along its two incident face edges by the median fractions observed in training, rounded to 1/256.

| Parent vertices | Learned sequence, zero-based | Training pairs |
| --- | --- | ---: |
| 4 | 0, 1, 2, 3 | 14 |
| 6 | 0, 1, 2, 5 | 9 |

The six-vertex expression skips two deck corners. Changing those two coordinates leaves the predicted screen fixed. The tests exercise that intervention, ambiguity, translation, a blank image and duplicate suppression. The operator family, four output corners and candidate roles are programmed. The 23 examples are automatic predictions across 21 photos. They carry the biases of the prior detector.

A verification pass adjusts the inset of each side by up to 1/32 of a face edge to increase coherent contrast, then checks all four sides. For anonymous quadrilaterals an additional filter asks for a reversal of edge polarity across the bezel on at least three sides. Its accepted aspect range, 1.123–1.998, and minimum support, 0.439, are the observed range and median border response on training displays.

## Two different tests

Of 3,270 development photos, take the 70 focus photos, 44138 and every third photo from the remaining 3,200 starting at index zero, deduplicated. This gives 1,138 test photos and 2,132 training photos. The earlier encoder has seen development data. We examined failure cases before trying the extra border filter. These are development results. Reference regions and COCO labels never enter the grammar or image measurements.

**Completion given a named device.** Hide each of 19 automatic display contours across ten test photos and give the grammar only the parent. Count an abstention as zero overlap. The earlier pipeline sometimes built the casing from the same display, so agreement can reflect that geometry. Compare separately with independently reviewed display footprints in 36 photos.

| Construction | Mean IoU against hidden output | Hidden matches | Independent matches |
| --- | ---: | ---: | ---: |
| Entire parent | .631 | 15/19 | 5/9 |
| First four vertices and fixed inset | .591 | 13/19 | 5/9 |
| First three and final vertex with fixed inset | .909 | 19/19 | 7/9 |
| Learned sequence and inset | .935 | 19/19 | 7/9 |
| Learned plus image verification | .874 | 18/19 | 6/9 |
| Same verification on flipped pixels | .288 | 6/19 | 2/9 |

The informed fixed inset is 15/256 on each incident edge. Among seven matches with independent reviews its summed IoU was 5.430 compared with 5.316 for the learned inset. There is no demonstrated independent advantage.

**Discovery from unnamed frames.** Start from generic four-line intersections in the earlier RGB-only frame pass. Score all nine reviewed displays in the original 35 photos plus the 44138 guide. Map display, screen, monitor screen and laptop screen to a shared region type. Use one-to-one footprint assignment at IoU ≥ .50. This does not test device classification or ownership.

| Search | Proposals on 36 | Matched | Proposals on 1,138 | Without a TV or laptop label |
| --- | ---: | ---: | ---: | ---: |
| Entire frame | 38 | 7 | 427 | 343 |
| Learned plus image verification | 38 | 7 | 388 | 304 |
| Also require learned aspect | 14 | 7 | 158 | 112 |
| Also require return edges | 9 | 6 | 69 | 44 |
| Fixed inset with the same checks | 9 | 6 | 70 | 45 |

The extra filter finds the missing monitor in 69768 at IoU .819 and three monitors in 44138. It misses the laptop in 44138 and accepts a street detail in 51643. The absence of a labeled device is a warning about false proposals. COCO has no separate display label. This experiment receives no production credit.

## Reproduce

Run `python3 -B -m unittest shared_vocab.test_child_grammar` from `latent_programs`. The evidence folder `cache/child_grammar` contains `part.py`, `measure.py`, `show.py`, rule and threshold JSON, metrics and overlays. With the historical caches use `PYTHONPATH=.:cache/court` plus local dependencies and run the measurement and visualization scripts in that order. Measurement after loading took about six seconds on one local CPU. The two rule tables and thresholds require less than 1 KB. No external model or paid service was used.
