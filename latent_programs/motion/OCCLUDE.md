# Can a motion code warn of occlusion one frame ahead?

## Decision rule written before evaluation

Use MOVi-E 128×128 v1.0.0 test shard 2 for development and test shard 4 once for confirmation. Use no fitting. The predictor receives only previous and present RGB. Freeze the rule before opening shard 4. Treat the test as a screening experiment.

**Pass if mean per-clip AUROC exceeds the speed-only control by at least 0.05 on shard 4 and the lower endpoint of the paired 95% clip-bootstrap interval is above zero.** Use 10,000 resamples with seed 1703. The baseline is the norm of the same two-byte DIS velocity used by the proposed rule. Use one score per point and half credit for exact ranking ties.

Follow `motion.pilot.masks` at zero-based frames 2, 6, 10, 14, 18 and 22. Use the point at (4x+2, 4y+2) in each 4×4 cell. Score initially dynamic objects whose true next point rounds inside the image. A change in simulator instance ID there flags likely occlusion. Exits are excluded from both methods. Pool eligible points across the six times within a clip. Average clips equally, omitting clips without both outcomes from paired metrics and reporting their counts.

Secondary checks are average precision, precision and recall at a 10% alert budget, individual cues and an interior-only comparison. For the latter require a constant 3×3 neighborhood of the instance ID at both ends and a non-background destination. Use labels exclusively for scoring. Neither auxiliary rankings nor retrospective results can trigger the gate.

## Forecast fixed before confirmation

For a cell ending at position p, take its velocity v from `motion.edit.encode_motion`. Use the medium full-resolution OpenCV Dense Inverse Search preset. Store signed quarter-pixel motion, two bytes per cell. Predict its next position as p+v. The rule averages five terms, each bounded as x/(x+h).

| x | Half response h |
|---|---:|
| Speed in pixels | 4 |
| Increase in projected overlap with other cells | 0.5 |
| Mean velocity distance to eight neighboring cells, pixels | 1 |
| Error returning through the previous frame to the present, pixels | 1 |
| Mean RGB5 distance to eight neighboring pixels of the present frame | 4 |

For projected centers up to eight pixels apart, measure overlap at spacing d by exp(−d²/18). Sum only positive increases from current to projected overlap. This cue cannot tell which cell passes in front. Uniform translation contributes zero. The fourth term uses an additional reversed DIS pass on the same two frames. Interpolate its quantized field at p−v with replicated borders. The fifth term uses current pixels rounded to five bits per channel. The motion-only control uses the first three terms and only one velocity grid.

On development shard 2 the edge cue alone beat the rule. I kept the rule and gate unchanged. I added paired comparisons against edge-only and reversed speed. Only three changes survived the interior filter on shard 2, so I added a separate shard 4 diagnostic requiring a non-background destination without the 3×3 filter. These checks cannot trigger a pass.

## Result

**The rule passed the fast-first speed comparison, but current-frame edges ranked these events better.** I would keep the cell visible and flag uncertain boundaries for another check. Suppressing edits on the strength of these forecasts would discard many usable tracks.

| Cue | Development AUROC | Fresh AUROC | Fresh average precision | Fresh precision at 10% | Fresh recall at 10% |
|---|---:|---:|---:|---:|---:|
| Speed | .416 | .399 | .055 | 1.2% | 3.0% |
| Projected overlap | .579 | .492 | .075 | 6.6% | 11.6% |
| Velocity disagreement | .580 | .570 | .103 | 5.2% | 15.6% |
| Past round-trip error | .551 | .573 | .104 | 8.3% | 12.8% |
| Motion only | .541 | .503 | .083 | 3.5% | 12.0% |
| Five-cue rule | .615 | .568 | .102 | 4.9% | 14.0% |
| Current RGB5 edge only | .757 | .715 | .171 | 9.6% | 24.0% |

On all 16 fresh clips the five-cue rule beat speed. The mean difference was +.169 AUROC (paired 95% clip bootstrap +.130 to +.211). Simply reversing the speed ranking scored .601. The rule's difference from reversed speed was −.033 (−.171 to +.101) and from edges alone −.147 (−.198 to −.098). The motion-only score was close to chance. An overlap forecast gives no depth ordering, and local image edges can flag a pixel likely to change ID due to rounding alone.

All 16 clips per shard had both outcomes. There were 142 changes among 3,803 development points and 121 among 4,156 fresh points. Clip sizes ranged from 20 to 1,060 eligible points on the fresh shard. Giving clips equal weight yields 6.24% mean prevalence versus 2.91% across pooled points. In clip 571, for example, 7 of 20 points changed ID. The rule scored .352 and fast-first speed .000. This contributes as much as clip 416, with 17 changes among 1,060 points.

Average precision weights each distinct threshold's precision by its recall increment. The alert check takes the highest-ranked tenth of eligible points per clip, with fractional weight on cutoff ties. Scores use no future inputs. The budget and eligibility are evaluation constructs, so these percentages cannot be interpreted as a live threshold on all grid cells.

## What the proxy misses

Of the 121 fresh ID changes, **91 landed on background**. Sampling near object silhouettes can cause this, and a point hidden behind another surface of its own object can keep the same ID. Requiring a non-background destination left 30 events in 8 clips with both outcomes. AUROC there was .580 for the rule and .730 for edges. With the stricter 3×3 interior requirement, only three events remained in three fresh clips. This provides too little evidence for forecasting real occlusion away from ambiguous boundaries.

The next check should track the same physical surface through depth ordering and return to visibility. Keep the edge-only and both speed directions as controls. Separate correctly retained edits, false suppressions and identity switches.

## Reproduce

From `latent_programs/` use the [motion dependencies](requirements.txt). Evaluation used OpenCV 4.11.0, NumPy 2.3.5 and one OpenCV thread locally. No fitting, remote compute or additional shards were used. [JSON](../run/motion_occlude.json) records both shard digests, per-clip scores and paired intervals. The development scores were retained for the final report, and shard 4 was evaluated once.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest motion.test_occlude
OPENBLAS_NUM_THREADS=1 python -m motion.occlude
```
