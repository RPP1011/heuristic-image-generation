# Does a learned group keep an edit on the same surface?

**Keep independent tracks for now.** Four frames later, the learned hierarchy selected the correct destination 44.6% of the time, versus 46.9% with independent tracks. The paired 95% interval for the difference is −5.07 to −0.50 percentage points. This missed the [two-point improvement threshold](PROTOCOL.md#persistence-experiment). No further fitting followed.

## What the switch learned

[Runpod fit](cohesion.py) · [432 one-byte decisions and counts](../run/motion_cohesion.npz) · [Group construction](parts.py) · [Development data](../run/motion_persistence_2.json) · [Confirmation data](../run/motion_persistence_3.json)

Fit one conditional frequency table on the original ten RGB training clips at frame indices 2, 7, 12 and 17. Consider 1,984 neighboring pairs on each 32 × 32 grid. Observe how much the separation between two tracks changes after two further frames. Of 73,233 pairs passing both round trips, 2,296 changed separation by at least one pixel. This target only measures agreement between estimated tracks. It can reward common tracking errors or separate points on a rigid object undergoing perspective change.

Inputs are the distance between 5-bit cell colors, disagreement between backward displacements, maximum speed and maximum cycle error. The 6 × 6 × 4 × 3 table stores the chance of a change in separation. Each row borrows 24 observations from the pooled color and displacement bins. Of 432 possible contexts, 323 occurred. Inspect the counts directly with `numpy.load("run/motion_cohesion.npz")["counts"]`. Row 0 holds all valid pairs and row 1 the pairs that separated. Inference uses only the quantized probabilities.

At deployment, color and past motion set a boundary cost for each edge. Reuse the [binary merge tree](../branches/tree.py) from the photo editor. Each anchor requests the ancestor nearest nine cells by log area. At most 16 nearby members contribute a similarity transform estimated by cycle-weighted least squares. Reliable points mostly trust their own track. Group IDs remain fixed for the entire trajectory. The simpler controls use the same transport with square supports, RGB distance alone, or RGB distance divided by ten plus displacement disagreement. The independent control uses only the quarter-pixel DIS track.

## Four observed transitions

This experiment follows a point as new frames arrive. The earlier [single-step forecast](README.md) had to predict a completely unseen transition. Their percentages describe different tasks.

| Method | Shard 2 exact cell | Fresh shard 3 exact cell | Returned | Error in pixels ↓ |
|---|---:|---:|---:|---:|
| Independent track | 41.8% | **46.9%** | 38.6% | **5.42** |
| 3 × 3 square | 39.4% | 43.2% | 37.4% | 6.07 |
| Color tree | 41.8% | 45.4% | 36.4% | 5.75 |
| Fixed color and motion tree | 42.1% | 44.2% | 41.2% | 5.66 |
| Learned tree | 40.3% | 44.6% | 39.6% | 5.69 |

The [evaluator](persistence.py) lifts an initially dynamic surface point into object coordinates using the simulator's depth, camera and rigid poses, then projects it at each subsequent time. No pose, depth or segmentation goes into tracking. The [surface evaluator](surface.py) agrees with one-step ground-truth flow to within a median of 0.04 px or better in each fresh clip. It counts a point as visible when in frame with the correct object ID and range within 2% at the nearest pixel.

Fresh results cover 1,476 final visible points in 15 clips. Among the 1,357 continuously visible points, independent tracks selected the correct cell at **all four steps** 29.9% of the time. The learned tree reached 28.3%. The return subset contains 119 points in 14 clips with an intermediate visibility failure. Depth and silhouette noise can trigger this condition. Its evidence for persistence after real occlusion is weak. The initial learned groups shared the anchor's instance on 64.8% of neighboring members, compared with 70.3% for the fixed color and motion tree. Singletons score zero. Points from the same clip are correlated, so the intervals resample whole clips.

One CPU worker ran for about 66 seconds from creation to confirmed stop at $0.28 per hour. This corresponds to about $0.0051 at list price. No GPUs. Evaluation used local CPU. From `latent_programs` with [dependencies](requirements.txt) installed, reuse the committed fit or regenerate it with the first Python command.

```bash
export OPENBLAS_NUM_THREADS=1
python -m motion.cohesion
python -m motion.persistence 2
python -m motion.persistence 3
```
