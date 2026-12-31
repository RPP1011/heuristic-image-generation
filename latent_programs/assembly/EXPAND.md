# Can five selection bits carry a whole semantic edit through a turn?

## Protocol fixed before confirmation

Use the existing ShapeNetPart identity filter, **test ranks 1281–1408** inclusive, after [resampling](RESAMPLE.md). Use the frozen [local model](../run/assembly_local.npz), depth only. Follow [persistence](persist_eval.py) with the same seeded [split](rotate_data.py). Two disjoint sets of 640 surface samples provide calibrated source and rotated target depth shells. Hold out the remaining 768 points as probes. Center and scale are shared, the source is upright and the target rotation is unknown. [Observe](persist.py) estimates the rotation and updates the five-record program using the source partition. Use no fitting, labels, probe positions or true pose for inference.

Use one simulated 3D click per eligible semantic label, including all its disconnected components together. The [questions](persist_eval.py) routine with `components=False` requires at least 16 source and 20 probe points per label. Click its source point closest to the source label centroid and snap to the nearest decoded source sample. External labels and the reserved probe are only used to form evaluation questions and score answers.

The frozen [expansion](selection.py) enumerates all nonempty subsets of five source pieces containing the snapped piece. Keep the one with highest point-set IoU against the clicked adaptive [height band](partition.py) on the source decoding. Break ties by lowest bit mask. Carry this five-bit selection through the index permutation when refreshing the code. No thresholds or sample indices need to accompany the selection.

| Method | Geometry | Selection |
|---|---|---|
| expand | refreshed | Transport the five-bit union |
| clicked | refreshed | Transport just the snapped source piece |
| height_refresh | refreshed | Apply the clicked source band directly using both original continuous Y thresholds |
| nearest | refreshed | Piece nearest to the snapped source position after alignment |
| height | independently encoded target | Original persistence control using those same Y thresholds |
| replay | original source | Apply the five-bit union and update pose only |

Score 3D IoU at probes by nearest decoded point after estimated alignment. Average over eligible clicks per object. For visible edits use only the largest eligible label by probe count, move it 4/32 in X toward the center according to the source click, paint orange, and rotate. Compare against the equivalently edited probe rotated by the true pose. Average painted-region IoU over the same three cameras, with empty unions scored zero. Also record silhouette IoU as a diagnostic.

**Gate.** For both 3D and painted-region IoU, require positive lower endpoints of paired 95% percentile intervals for expand minus each of clicked and height_refresh, all four tests together. Report the nearest, height and replay comparisons as additional controls. Resample identities 10,000 times with seed 573 using [compare](local_study.py). This test measures repeating a semantic edit on the same rigid object under resampling and rotation. It does not test discovery of semantic labels, segmentation of individual instances, or articulation.

Reproduce locally from `latent_programs` with the pinned data and frozen weights present.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m assembly.expand_eval
```

## Confirmation results

**All four checks passed.** Across 128 eligible objects and 336 clicks, the five-bit union improved 3D selection and visible edits on refreshed geometry. Replaying that same union on the original source program scored higher still. A rigid object can keep its original geometry when only the pose needs to change.

[Evaluation code](expand_eval.py) · [Scores, masks, program bytes and per-view results](../run/assembly_expand.json)

Differences below are expansion minus the method in the row, with paired 95% intervals. All three scores are IoUs. The silhouette covers the whole edited object.

| Method | Semantic 3D | Difference in 3D | Visible paint | Difference in paint | Silhouette |
|---|---:|---:|---:|---:|---:|
| expand | 0.6014 | — | 0.4440 | — | 0.5911 |
| clicked | 0.4851 | +0.1163 [+0.0933, +0.1392] | 0.3864 | +0.0576 [+0.0397, +0.0767] | 0.5886 |
| height_refresh | 0.5639 | +0.0375 [+0.0112, +0.0646] | 0.3575 | +0.0865 [+0.0613, +0.1130] | 0.5917 |
| nearest | 0.4831 | +0.1183 [+0.0945, +0.1417] | 0.3842 | +0.0598 [+0.0414, +0.0797] | 0.5889 |
| height | 0.5577 | +0.0437 [+0.0170, +0.0710] | 0.3499 | +0.0941 [+0.0648, +0.1239] | 0.5870 |
| replay | 0.6087 | −0.0073 [−0.0149, −0.0014] | 0.4742 | −0.0302 [−0.0444, −0.0158] | 0.6196 |

The selection included multiple pieces on 211 of 336 clicks and 65 of 128 visible edits. In the visible comparison with clicked, expansion improved 50 objects, tied 64 and hurt 14. Two extremes illustrate the risk. On row 1375 the selected pieces changed from {3} to {0, 2, 3} and painted IoU rose from 0.141 to 0.546. On row 1370 adding piece 0 to piece 1 reduced it from 0.480 to 0.361. The height heuristic cannot reliably infer which parts the user intends to edit together.

Whole-object silhouette differences against both primary controls had intervals spanning zero. The evidence supports grouping the existing pieces for a requested edit. It does not establish improved reconstruction, or that the pieces individually correspond to semantic parts.
