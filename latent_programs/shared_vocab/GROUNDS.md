# What a newly labeled photo means

The [fourth inventory pass](../run/shared_vocab/grounds.json) adds 137 photos with a visible name. Of those, 124 acquired only sky and six acquired only walls. Seven acquired a sheep or sink proposal. These numbers include false positives. Six of the previously blank photos with new sky outlines fail the independent overlap check. A sky label leaves the objects in the photo unresolved.

The [previous pass](MULTIPLE.md) used the same 4,932 unpadded COCO photos and 33,078 non-crowd instances. These are development results. Images from multiple splits informed the rules and thresholds. No photograph is certified as fully understood.

| Measure | Previous | Current |
| --- | ---: | ---: |
| No visible name | 3,269 | 3,132 |
| Photos with an object proposal | 824 | 833 |
| Photos with at least one matching box | 456 | 464 |
| Photos with every non-crowd box matched | 31 | 31 |
| COCO object proposals | 993 | 1,003 |
| One-to-one box hits | 513 | 522 |
| One-to-one visible mask hits | 450 | 459 |
| No visible name among the original 35 | 9 | 6 |
| Box hits in those 35, out of 240 | 21 | 24 |
| Mask hits in those 35 | 17 | 20 |
| Additional reviewed regions matched, out of 441 | 14 | 20 |

All nine new box hits also pass visible-mask IoU of 0.50. No earlier hit was lost. After quantization 521 boxes and 458 masks match. Of the 1,003 proposals, 481 lack a box match. All 331 crowd groups remain open. The remaining six original photos with no names are 1573, 47178, 63648, 11398, 57138 and 29643. These include two cats, a child, a kitchen, stuffed bears and a banana plant.

## Trace the three recovered cases

* **64348** had no applicable sheep detector. The two nearest animals touch. The stripe search lacked repeated stripes and the sky search rejected the narrow opening. The [new detector](flock_shape.py) searches upper contours at several levels of luminance, fits a back over a shaded underside, then requires two distinct narrow supports on common ground. The two foreground visible masks score 0.74 and 0.80. Each has two leg regions. Neither has a separate head. The distant animal remains unresolved. Across all 407 annotated sheep there are six proposals and five hits. The remaining proposal in 94293 has no individual match.
* **11638** had no sink detector. The existing toilet geometry excluded a small rim at the image edge and the tiny drain. The [sink rule](washbasin_shape.py) starts at a compact hole and searches around it for a continuous rim. In this near-overhead view the rise marks an inner edge. Keep that ellipse as a basin child and estimate the lip width. The basin and drain score 0.89 and 0.75 against the supplemental regions. Three other accepted fixtures had evidence only for the outer rim and drain. All four match both box and mask among 264 sinks. A 3 by 3 blur at sigma 0.6 loses one and adds nine false positives. Treat this as a narrow, fragile rule.
* **66253** had no supported screen or curtain folds, so the earlier wall search never ran. A [second search](corner_shape.py) tests a vertical seam ending at a transverse edge, exposed planes on both sides and sustained detail below. The three adjacent surfaces score 0.88, 0.88 and 0.75. The cat and quilt remain unidentified. The inventory produced 19 wall candidates in nine photos. [Layering](object_shapes.py) removed three that were over 80% covered by earlier walls. Closet panels and blinds are confounds. Reflecting the frames retained 17 of 19 before deduplication. Blur at sigma 0.65 retained 13 and introduced an outdoor fence.

All three object and room rules are programmed. Absolute intensity still matters for finding bright coats. A [control](flock_control.py) allowed an underside edge of either polarity without the smooth shading requirement. It retained the back, ground and support checks. It produced 70 hypotheses and five hits on each measure. It recovered a sheep in 87483 and lost the one in 78522. The selected rule requires both supports even with a strong shading ramp. Its recall on dark coats and unfamiliar views is unproven.

### Test an edit

Start with the automatic 64348 scene. Moving the left sheep by (−20, 24) shifts its two measured legs. The second sheep, its two leg regions and the sky stay fixed. Moving the sink shifts its basin and drain. Raising the center wall leaves the flanking planes unchanged. Displacements use four-unit steps in a 256-unit frame. These checks compare expanded transforms. The decoder still shows coarse shapes.

A hand-written control bypasses detection. It represents a sink, two attached regions and a separate wall. The root and both children should move. The wall should remain fixed.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "wall", "form": "plaster", "outline": [0,0,256,0,256,88,0,88]},
    {"role": "sink", "form": "clay", "outline": [24,64,128,64,128,152,24,152]},
    {"role": "sink_basin", "form": "metal", "parent": 1,
     "outline": [36,76,116,76,116,140,36,140]},
    {"role": "sink_drain", "form": "detail", "parent": 1,
     "outline": [72,110,80,110,80,118,72,118]},
]}}
moved = lib.edit(z, "sink", move=[16,12])
before, after = lib.expand(z), lib.expand(moved)
```

## Sky evidence and independent review

The [old search](sky_shape.py) accepted five of 97 development photos marked with some top-connected sky. Forty-two failed before a skyline could be proposed and 50 failed later verification. I estimated [ten depths per photograph](../run/shared_vocab/sky_marks.json) on the development contact sheets, leaving out six uncertain examples and the original 35. There are 595 fitting photos including 498 marked negatives. Each character is a height in tenths at one column center, from left to right. A zero indicates an obstruction at the top, and `a` spans the full height. The marks are coarse and can miss fine gaps.

[Discrete AdaBoost](measure_sky.py) selects [100 integer threshold votes](../run/shared_vocab/sky_checks.json) on edge direction, texture, relative luminance, position and neighboring bands. Votes have units of 1/4096. [Inference](sky_cells.py) follows contiguous positive bands down each column, adjusts the boundary to supported edges and checks for distributed texture below. A separate narrow-ridge rule handles a horizon thinner than one cell. The previous fit takes priority. Each scene stores at most one sky outline of up to 12 vertices. Inference reads no review marks, photo IDs, category annotations or pretrained weights.

Three agents each saw 90 shuffled photographs with ruler ticks and no detections. The [independent estimates](../run/shared_vocab/sky_review.json) use the same convention plus `h` for a very thin opening, scored as 4% of the frame height. [Scoring](audit_sky.py) treats the ten columns as strips and compares their union to the measured piece. This approximates a visible upper region, with gaps, wires, haze and fine branches particularly uncertain. Selection included all accepted skies and 23 controls with a positive average top vote. It cannot estimate population recall.

| Sky proposals | Count | Some sky marked | IoU at least 0.50 |
| --- | ---: | ---: | ---: |
| Earlier skyline | 84 | 84 | 84 |
| Band votes with edge checks | 158 | 150 | 145 |
| Narrow ridge | 5 | 5 | 5 |
| All | 247 | 239 | 234 |

Of the 163 new regions, 150 passed. Outside the new fitting set, 135 of 146 additions passed. The same total passes after scene rounding. The bedroom wall in 27030 and the water in 84803 are false positives. Eleven controls had some marked sky. Replacing just the estimated grid with the review grid let three of these through. The other eight still failed the checks on the original pixels. For example, 98612 still fails with corrected depths. This localizes a remaining problem downstream of the votes.

[Perturbation tests](sky_controls.py) processed all 4,932 frames. Reflection preserves 246 of 247 regions at IoU of 0.50 or better. A 3 by 3 blur at sigma 0.65 preserves 182 and introduces 19 proposals. Increasing intensity 10% preserves 206 and introduces 25. Stability is separate from accuracy.

## Reproduction

Use the research checkout and local training cache. Run the [inventory protocol](COVERAGE.md#reproduce-the-audit) with a new output directory. Keep the previous run available. Run the following commands from latent_programs. The recorded pass reused cached per-rule predictions and checked 90 photos from scratch in three modes. It compiled 4,379 named automatic bindings and 33,850 reference bindings. The full observation path also ran on the original 35. The structural benchmark excludes the optional appearance fit and catalog matching.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_sky cache/sky_checks.json
cmp cache/sky_checks.json run/shared_vocab/sky_checks.json
python3 -B -m shared_vocab.audit_sky "$out"
python3 -B -m shared_vocab.sky_controls "$out"
python3 -B -m shared_vocab.flock_control "$out" cache/knowledge/annotations.zip
python3 -B -m shared_vocab.compare_audits "$previous" "$out" "$out/comparison.json"
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```
