# Reducing the number of RGB views

This exploratory test follows the six-camera measurements. Keep the earlier calibration and RGB solver unchanged. Try every subset of one, two and three views out of the six. Recompute the full six as a consistency check. Infer each frame independently. Give every robot and subset equal weight within a camera count. Compute the mean absolute error over 11 frames and all controls per robot and subset, then summarize the mean, 90th percentile and worst such error. As a working tolerance use .03 mean and .06 at the 90th percentile, or about 8 and 15 levels on the byte scale. The test concerns reading pose only. It does not reduce calibration or establish a minimum for discovery, appearance, edited images or forecasting.

## Follow-up on the same clips

After seeing the range of errors, select two and three directions using only the known camera orientations. For each subset maximize the determinant of the mean of I − vvᵀ, where v is a camera's unit viewing direction. This is the information matrix for estimating the position of a visible point under orthographic projection with equal noise. It favors complementary projections. It ignores occlusion, perspective and appearance. Replay the same 22 current-pose commands chosen in the six-view study, keeping their values and the three scoring cameras fixed. Compare pose error, change IoU and image error against the six-camera result. Treat as exploratory. No labels enter selection.

## Results

| RGB views per frame | Subsets per robot | Mean error | 90th percentile | Worst robot and subset |
|---|---:|---:|---:|---:|
| 1 | 6 | .0956 | .2433 | .3443 |
| 2 | 15 | .0429 | .0896 | .2530 |
| 3 | 20 | .0237 | .0394 | .2513 |
| 6 | 1 | .0181 | .0361 | .0374 |

Three was the smallest count to pass both tolerances. The worst triple used directions 0, 1 and 2 on Vision 60. Its mean absolute error spanned a quarter of the available range. Multiple views still leave ambiguous silhouettes. The six-view replay matched all the original bytes.

| Geometry choice | View indices | Mean control error ↓ | Current change IoU ↑ | Edited RGB error ↓ |
|---|---|---:|---:|---:|
| Pair | 1, 3 | .0486 | .6117 | 11.30 |
| Triple | 0, 2, 5 | .0194 | .6728 | 10.09 |
| All | 0–5 | .0181 | .6740 | 10.06 |

[View indices](FRESH.md) are zero-based. All six robots have the same camera directions. The selected triple kept the change IoU within .008 of the full set on every robot. The pair failed especially badly on Laikago, with .287 compared to .665. Pose error covers all 11 observed frames. Image error uses frame 10 and the original 22 fixed edit requests. The six-view result reproduced all five image metrics. These observations use the same six trajectories and camera layout. A new test needs different angles and subjects. Three is a reasonable budget for a new test on calibrated models. The experiment gives no guarantee for new assets.

[All subsets](../run/pose_subsets.json) · [Selected directions](../run/pose_directions.json) · [Pose inference](subsets.py) · [Selection and downstream replay](directions.py)
