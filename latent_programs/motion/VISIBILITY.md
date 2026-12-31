# Does depth ordering forecast disappearance?

## Commitment before opening either shard

Use MOVi-E 128×128 test shard 2 for development and shard 5 once for fresh evaluation. No fitting. At t = 1…22 use the current surface point at pixel (4x+2, 4y+2), restricted in evaluation to initially dynamic objects. Windows overlap. Report clip means and bootstrap whole clips, never points. Every predictor scores the whole lattice without instance IDs.

Lift each point into object coordinates and transform it with the simulator's rigid poses using [surface.py](surface.py). Score only projections in front of the camera in [0,127]² at t+1. At the nearest pixel:

- Positive if the measured surface belongs to an object and its range is more than 2% closer than the projected point's range. This includes possible self-occlusion.
- Negative if the original instance is present within the 2% tolerance of `project_tracks`.
- Omit ambiguous cases and exits. Report the count and check the median discrepancy against simulator forward flow on dynamic anchors.

For a stricter check require a nearer occupied surface at all four surrounding raster samples for positives. Also check different-object positives separately. Both keep the original negatives. Nearest-pixel depth can be misleading near silhouettes or steep depth gradients.

**Forecast gate.** On shard 5 require at least 30 primary positives across at least eight clips with both outcomes. Mean within-clip AUROC of the ordered, moving depth forecast must beat the strongest aggregate RGB control by ≥0.05 and have a positive lower endpoint of its 95% paired clip bootstrap interval. Controls are fast-first and slow-first DIS speed, present RGB5 edge, and projected overlap without depth. To attribute value to motion, also require a positive lower endpoint over the same foreground test with motion disabled. Use 10,000 draws with seed 1703. This is a screening rule.

**Detection is separate.** After the next RGB observation, compare forward/backward mismatch, color residual and their fixed combination against the same present-only controls. None can trigger a forecast pass. Report average precision and recall/precision for the highest tenth of eligible scores as diagnostics, with fractional credit for ties. No future depth or simulator correspondence enters either predictor.

## Fixed methods

Estimate displacement from two raw RGB frames with [DIS](match.py). Negate the backward field and store signed quarter-pixel offsets clipped to [−32, +31.75] px. Here the forecast uses **dense** motion, 32,768 bytes per 128×128 field, to include thin potential blockers between the 1,024 query centers. For each query, consider all current pixels within ten pixels. Continue each motion one step. Assign each neighbor weight exp(−d²/12.5) at projected distance d from the query. Evaluate the following variants.

- **RGB only.** Sum positive increases in weight from current to projected locations. Controls rank large or small speeds first, or use mean distance from the current RGB5 pixel to its eight neighbors.
- **Depth assisted.** Sum projected weights only for pixels more than 2% nearer in the current range image. Assume their relative depth order persists for one frame. Compare with the same ordering at current positions and a reversed-order control using farther pixels. This privileged variant requires simulator range at t. No variant uses calibrated poses, identity, or simulator flow for prediction.
- **After observation.** Estimate fresh forward and backward RGB matches from t to t+1. Score round-trip displacement e, mean absolute channel mismatch c at the estimated destination, and the average of e/(1+e) and c/(24+c). Use bilinear samples with replicated borders. This detector never sees the next depth, segmentation or correct target location.

The evaluator [computes](visibility.py) the expected range from the Euclidean distance between the tracked point and the new camera in the object's coordinates. It uses simulator flow only to check the projection. Ranks are pooled over time per clip. Omit clips lacking either outcome from paired comparisons. The top 10% budget is retrospective over eligible points, with fractional ties. It is not a streaming threshold.

## Forecast results

**The depth-assisted forecast passed the gate. Most of the advantage came from knowing current range.** Among the 16 fresh clips, moving nearer pixels forward raised mean AUROC by .033 over keeping them fixed (95% paired clip bootstrap +.009 to +.062). Compared with the strongest RGB-only forecast, current color edges, the gain was .272 (+.212 to +.333). The intervals condition on the chosen controls. The present range map is privileged simulator data. This experiment leaves open whether a camera without a range sensor can supply a useful depth ordering.

| Forecast | Development AUROC | Fresh AUROC | Fresh average precision | Fresh precision at 10% | Fresh recall at 10% |
|---|---:|---:|---:|---:|---:|
| Fast first | .456 | .414 | .055 | 2.5% | 5.3% |
| Slow first | .544 | .586 | .108 | 11.2% | 16.0% |
| Current RGB5 edge | .675 | .665 | .204 | 12.4% | 23.4% |
| RGB projected overlap | .707 | .642 | .150 | 12.2% | 23.4% |
| Farther pixels projected | .535 | .446 | .061 | 4.1% | 9.8% |
| Nearer pixels, stationary | .894 | .904 | .493 | 33.6% | 66.9% |
| Nearer pixels projected | .907 | .937 | .552 | 35.0% | 71.1% |

On development shard 2 there were 452 blocked projections among 13,536 scored points. Fifteen of 16 clips contained both outcomes. On fresh shard 5 there were 15,162 initially dynamic anchors. Excluding 580 outside the scoring frame and 436 with ambiguous visibility left 593 blocked projections among 14,146 scored points across 16 clips. The pooled rate was 4.19%, versus 5.78% averaging per clip. Median discrepancy with forward flow was below .088 pixels in every fresh clip.

Motion improved on static ordering in 9 of 16 fresh clips. For example, in clip 81 it raised AUROC from .774 to .965, with 129 blocked points. In clip 747 it reduced AUROC from .847 to .831, with 55 blocked points. Both examples were chosen after scoring. Small sample counts also affect ranks. All three of these approaches, including the color edge control, were perfect on the four positives in clip 288.

| Fresh sensitivity check | Positives | Scored clips | Best RGB AUROC | Static depth | Moving depth | Paired motion gain, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| All four pixels nearer | 368 | 15 | .716 | .895 | .941 | +.046 [.019, .076] |
| Different instance nearer | 232 | 13 | .740 | .884 | .925 | +.042 [.016, .073] |

361 of 593 primary positives have the same instance ID. Steep or undersampled surfaces could mimic self-occlusion. The two sensitivity checks retain the ordering benefit. They also show why an instance-ID change alone is a poor visibility proxy.

## Detection after the next RGB frame arrives

| Observed-transition test | Development AUROC | Fresh AUROC | Fresh average precision | Fresh precision at 10% | Fresh recall at 10% |
|---|---:|---:|---:|---:|---:|
| Round trip | .642 | .612 | .135 | 12.1% | 24.1% |
| Color mismatch | .733 | .719 | .177 | 15.6% | 29.0% |
| Combined | .741 | .702 | .187 | 14.9% | 29.2% |

Color mismatch ranked disappearances better than the combination on fresh primary AUROC, but the present-only edge control still had higher average precision. An occluded point can match a similar texture elsewhere. A visible point may change color. There is no evidence here of recovering identity after a disappearance.

**Use the depth score to prioritize a second check when range is available.** Even the strongest forecast would incorrectly flag about two of every three alerts under this budget. A useful next test would replace exact range with noisy or sparse observations at the same time, retaining the reversed-order and no-motion controls.

## Reproduction

Use the [motion dependencies](requirements.txt) and run from `latent_programs/`. Local CPU evaluation used one OpenCV 4.11 thread, NumPy 2.3.5, and no training. The rule remained unchanged between the two shards, each evaluated once. [Results](../run/motion_visibility.json) include source SHA-256 digests and per-clip scores. The three method groups in JSON distinguish RGB forecasts, range-assisted forecasts and observed-transition detection.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest motion.test_visibility
OPENBLAS_NUM_THREADS=1 python -m motion.visibility
```
